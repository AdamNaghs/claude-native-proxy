"""Session engine: one Claude Code process per conversation, suspended while the client runs tools."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from . import convert as cv
from .config import Settings

log = logging.getLogger("proxy")

# One empty working directory for every session. The CLI describes it to the model in an environment block,
# so a fixed path keeps that block identical across sessions (stable cache prefix, no random temp names).
# The model has no file tools, so sharing it exposes nothing.
WORKDIR = Path(tempfile.gettempdir()) / "cnp-work"
WORKDIR.mkdir(exist_ok=True)
RESULT_CACHE_SECONDS = 300  # how long a finished turn can be re-attached by a retried request
# Starts the turn after a replay that ends in tool results. On resume the CLI answers a trailing user
# entry with a synthetic "No response requested.", so a bare "Continue." made models re-run the tool
# about 1 time in 6; this wording measured 16/16 (Haiku and Sonnet). Without the middle sentence Haiku
# commented on that line ("My previous reply didn't include this…") in 3 of 24 replays.
RESUME_PROMPT = ("Your tool calls above have completed and their results are shown. The \"No response requested.\" "
                 "line after them was added automatically when this conversation was restored; you didn't write it, "
                 "so don't mention it. Continue from where you left off.")
SWEEP_SECONDS = 30
# The CLI's hard ceiling for an inline MCP result; above it the result is saved to a file the model (no Read
# tool) can't open, so larger results take the replay path, which inlines them.
MAX_RESULT_CHARS = 500_000
# One CLI stdout JSON line; the SDK default (1 MiB) is exceeded by the echo of an escape-heavy tool result.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024


# ---------------- event log ----------------

class EventLog:
    """Append-only output of one turn. Any number of HTTP responses can read it."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.finished = False
        self.delivered = False  # a client received the whole finished turn
        self._cond = asyncio.Condition()

    async def add(self, ev: dict[str, Any]) -> None:
        async with self._cond:
            if self.finished:
                return
            self.events.append(ev)
            self.finished = ev["type"] in ("done", "error")
            self._cond.notify_all()

    async def follow(self) -> AsyncIterator[dict[str, Any]]:
        i = 0
        while True:
            async with self._cond:
                await self._cond.wait_for(lambda: len(self.events) > i)
                batch = self.events[i:]
            i += len(batch)
            for ev in batch:
                yield ev
            if batch[-1]["type"] in ("done", "error"):
                return

    async def first(self) -> dict[str, Any]:
        async with self._cond:
            await self._cond.wait_for(lambda: self.events)
            return self.events[0]

    async def wait_finished(self) -> list[dict[str, Any]]:
        async with self._cond:
            await self._cond.wait_for(lambda: self.finished)
            return list(self.events)


# ---------------- quota tracking ----------------

@dataclass
class QuotaTracker:
    windows: dict[str, dict[str, Any]] = field(default_factory=dict)

    def observe(self, info: Any) -> None:
        now = int(time.time())
        windows = {info.rate_limit_type or "unknown": {
            "status": info.status, "utilization": info.utilization, "resetsAt": info.resets_at}}
        windows.update((info.raw or {}).get("unifiedWindows") or {})  # per-window utilization lives here
        for name, w in windows.items():
            merged = {**self.windows.get(name, {}), **{k: v for k, v in {
                "status": w.get("status"), "utilization": w.get("utilization"),
                "resets_at": w.get("resetsAt")}.items() if v is not None}}
            merged["resets_at_iso"], merged["observed_at"] = _iso(merged.get("resets_at")), now
            self.windows[name] = merged


def _iso(ts: int | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat() if ts else None


def quota_error(info: Any | None, detail: str = "") -> cv.ProxyError:
    resets = getattr(info, "resets_at", None)
    retry = max(1, min(3600, int(resets - time.time()))) if resets else 60
    when = f"; resets at {_iso(resets)}" if resets else ""
    kind = getattr(info, "rate_limit_type", None) or "usage"
    return cv.ProxyError(429, f"Claude subscription {kind} limit reached{when}. {detail}".strip(),
                         "rate_limit_error", retry_after=retry)


def map_error(kind: str | None, status: int | None, text: str, rejected: Any | None) -> cv.ProxyError:
    if kind in ("rate_limit", "billing_error") or status == 429 or rejected is not None:
        return quota_error(rejected, text)
    if kind == "authentication_failed" or status in (401, 403):
        return cv.ProxyError(401, f"Claude authentication failed: {text}", "authentication_error")
    if kind == "invalid_request" or status in (400, 413):
        return cv.ProxyError(400, text or "invalid request", "invalid_request_error")
    if status == 529:
        return cv.ProxyError(503, text or "Claude is overloaded", "overloaded_error", retry_after=30)
    return cv.ProxyError(502, text or "upstream error", "api_error")


# ---------------- session ----------------

class _ReplayStore:
    """SessionStore that hands the CLI a synthesized transcript to resume from."""

    def __init__(self, entries: list[dict[str, Any]]):
        self.entries = entries

    async def append(self, key: Any, entries: Any) -> None:  # mirror copies are not needed
        return None

    async def load(self, key: Any) -> list[dict[str, Any]] | None:
        return self.entries


@dataclass
class _Waiter:
    name: str
    key: str
    fut: asyncio.Future


class Session:
    """One ClaudeSDKClient (one CLI process) plus the tool calls it is waiting on."""

    def __init__(self, model: str, system: str, tools: list[dict[str, Any]], tools_fp: str,
                 effort: str | None = None):
        self.id = str(uuid.uuid4())
        self.model, self.system, self.tools, self.tools_fp = model, system, tools, tools_fp
        self.effort = effort  # cv.reasoning_effort(): SDK effort level, "none", or None for the CLI default
        self.dir = Path(tempfile.mkdtemp(prefix="cnp-"))
        self.client: Any = None
        self.msgs: AsyncIterator[Any] | None = None
        self.state = "new"  # new | running | suspended | closed
        self.history_canon: list[Any] = []
        self.pending: dict[str, tuple[str, dict[str, Any]]] = {}  # tool_use id -> (client name, input)
        self._waiters: list[_Waiter] = []
        self._ready: list[tuple[str, str, list[dict[str, Any]]]] = []  # (name, key, blocks) not yet asked for
        self.suspended_at = 0.0
        self.broken = False  # its in-process MCP connection died under a waiting tool call

    # --- tool handler side (called by the CLI through the in-process MCP server) ---
    async def on_tool_call(self, sdk_name: str, args: dict[str, Any],
                           tool_use_id: str | None) -> list[dict[str, Any]]:
        # The CLI sends the tool_use id in request meta; name+args is only a fallback if that ever disappears.
        # The CLI runs parallel calls one at a time, so results usually arrive before later handlers do.
        name = cv.client_tool_name(sdk_name)
        key = tool_use_id or cv.canon_args(name, args)
        for match in (lambda r: r[1] == key, lambda r: not tool_use_id and r[0] == name):
            for r in self._ready:
                if match(r):
                    self._ready.remove(r)
                    return r[2]
        fut = asyncio.get_running_loop().create_future()
        self._waiters.append(_Waiter(name, key, fut))
        try:
            return await fut
        except asyncio.CancelledError:
            if self.state != "closed":
                self.broken = True
                log.warning("tool call cancelled under a live session", extra={"session": self.id})
            raise

    # --- client side (next HTTP request carries the results) ---
    def resolve(self, results: dict[str, list[dict[str, Any]]]) -> None:
        for tid, (name, args) in self.pending.items():
            blocks, akey = results[tid], cv.canon_args(name, args)
            w = next((w for w in self._waiters if w.key in (tid, akey)), None)
            if w:
                self._waiters.remove(w)
                if not w.fut.done():
                    w.fut.set_result(blocks)
            else:
                self._ready.append((name, tid, blocks))
        self.pending = {}

    async def close(self) -> None:
        if self.state == "closed":
            return
        self.state = "closed"
        for w in self._waiters:
            if not w.fut.done():
                w.fut.cancel()
        if self.client is not None:
            try:
                await asyncio.wait_for(self.client.disconnect(), 15)
            except BaseException as e:  # noqa: BLE001 - teardown must not raise
                log.warning(f"disconnect failed: {e!r}", extra={"session": self.id})
        shutil.rmtree(self.dir, ignore_errors=True)


# ---------------- SDK wiring ----------------

def mcp_carries(b: dict[str, Any]) -> bool:
    """An MCP tool result holds text and inline images only; URL images and PDFs need the replay path."""
    return b["type"] == "text" or (b["type"] == "image" and b["source"]["type"] == "base64")


def mcp_content(blocks: list[dict[str, Any]]) -> list[Any]:
    """Client tool-result blocks (all mcp_carries) -> MCP result content."""
    from mcp.types import ImageContent, TextContent
    out = [TextContent(type="text", text=b["text"]) if b["type"] == "text" else
           ImageContent(type="image", data=b["source"]["data"], mime_type=b["source"]["media_type"]) for b in blocks]
    return out or [TextContent(type="text", text="(empty)")]


def build_mcp_server(session: Session) -> Any:
    from mcp.server import Server
    from mcp.types import CallToolResult, ListToolsResult, Tool

    wire = [Tool(name=t["name"], description=t["description"], inputSchema=t["input_schema"],
                 _meta={"anthropic/maxResultSizeChars": MAX_RESULT_CHARS}) for t in session.tools]

    async def on_list_tools(ctx: Any, params: Any) -> ListToolsResult:
        return ListToolsResult(tools=wire)

    async def on_call_tool(ctx: Any, params: Any) -> CallToolResult:
        # No schema validation here: the client gets exactly what Claude produced (OpenAI semantics).
        meta = getattr(ctx, "meta", None) or {}
        tid = meta.get("claudecode/toolUseId") if isinstance(meta, dict) else None
        blocks = await session.on_tool_call(cv.sdk_tool_name(params.name), params.arguments or {}, tid)
        return CallToolResult(content=mcp_content(blocks))

    return Server(cv.MCP_SERVER, on_list_tools=on_list_tools, on_call_tool=on_call_tool)


def build_options(session: Session, settings: Settings, history: list[dict[str, Any]], thinking_off: bool) -> Any:
    from claude_agent_sdk import ClaudeAgentOptions, PermissionResultDeny
    from claude_agent_sdk._cli_version import __cli_version__
    from claude_agent_sdk.types import McpSdkServerConfig

    prompt_file = session.dir / "system.txt"
    prompt_file.write_text(session.system or "You are a helpful assistant.", encoding="utf-8")

    async def deny_all(tool_name: str, tool_input: dict[str, Any], ctx: Any) -> Any:
        return PermissionResultDeny(message=f"{tool_name} is not available")

    opts: dict[str, Any] = dict(
        model=session.model,
        system_prompt={"type": "file", "path": str(prompt_file)},
        tools=[],
        setting_sources=[],
        strict_mcp_config=True,
        permission_mode="dontAsk",
        can_use_tool=deny_all,  # backstop: anything not pre-approved is refused
        include_partial_messages=True,
        verbatim_prompts=True,
        max_buffer_size=MAX_MESSAGE_BYTES,
        cwd=str(WORKDIR),
        env={
            "ENABLE_TOOL_SEARCH": "false",
            "MCP_TOOL_TIMEOUT": str((settings.pending_ttl + 120) * 1000),
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
            "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
        },
        stderr=lambda line: log.debug("cli stderr", extra={"session": session.id, "line": line}),
    )
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        # Per-session config dir so transcripts are deleted with the session. Only with token auth:
        # a local `claude auth login` lives in the default config dir.
        opts["env"]["CLAUDE_CONFIG_DIR"] = str(session.dir / "config")
    if session.tools:
        opts["mcp_servers"] = {cv.MCP_SERVER: McpSdkServerConfig(
            type="sdk", name=cv.MCP_SERVER, instance=build_mcp_server(session))}
        opts["allowed_tools"] = [cv.sdk_tool_name(t["name"]) for t in session.tools]
    if thinking_off or session.effort == "none":
        # thinking_off: replayed tool turns can't carry the signed thinking block the API requires.
        opts["thinking"] = {"type": "disabled"}
    else:
        opts["thinking"] = {"type": "adaptive", "display": "summarized"}  # summaries stream as reasoning_content
    if session.effort:
        # "none": models with always-on thinking (Opus/Sonnet 5.6) can't disable it and the CLI drops
        # "disabled", so also ask for the lowest effort.
        level = "low" if session.effort == "none" else session.effort
        opts["effort"] = level
        opts["env"]["CLAUDE_CODE_EFFORT_LEVEL"] = level  # an inherited value would override --effort
    if history:
        msgs, _ = cv.history_to_anthropic(history)
        entries = cv.transcript_entries(msgs, session.id, opts["cwd"], session.model, __cli_version__)
        opts["session_store"] = _ReplayStore(entries)
        opts["resume"] = session.id
    return ClaudeAgentOptions(**opts)


def user_message(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "user", "message": {"role": "user", "content": blocks}, "parent_tool_use_id": None}


async def _once(blocks: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
    yield user_message(blocks)


# ---------------- turn runner ----------------

class TurnRunner:
    """Reads one turn of CLI messages into an EventLog; ends at tool_use (suspend) or result."""

    def __init__(self, engine: "Engine", session: Session, log_: EventLog, rid: str,
                 fallback: Callable[[], tuple[Session, Callable[[], Awaitable[None]]]] | None = None):
        self.engine, self.s, self.log, self.rid = engine, session, log_, rid
        self.fallback = fallback  # replay path, if this resumed session turns out to be broken
        self.resumed_ids: set[str] = set(session.pending) if fallback else set()
        self.rejected: Any = None
        self.tool_blocks: list[Any] = []
        self.stream_tool_starts = 0
        self.stream_stop_reason: str | None = None
        self.message_stopped = False
        self.streamed_ids: set[str] = set()  # messages whose text/thinking already arrived as stream deltas
        self.cur_msg_id: str | None = None
        self.usage: dict[str, Any] = {}
        self.text: list[str] = []

    async def emit_text(self, t: str) -> None:
        if t:
            self.text.append(t)
            await self.log.add({"type": "text", "text": t})

    async def emit_reasoning(self, t: str) -> None:
        if t:
            await self.log.add({"type": "reasoning", "text": t})

    async def fail(self, err: cv.ProxyError) -> None:
        await self.log.add({"type": "error", "status": err.status, "message": err.message,
                            "error_type": err.type, "retry_after": err.retry_after})
        await self.engine.discard(self.s)

    async def run(self, start: Callable[[], Awaitable[None]]) -> None:
        s, st = self.s, self.engine.settings
        t0 = time.monotonic()
        deadline = t0 + st.request_timeout
        try:
            await asyncio.wait_for(start(), max(1, deadline - time.monotonic()))
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    return await self.fail(cv.ProxyError(504, f"request exceeded {st.request_timeout}s", "timeout"))
                try:
                    msg = await asyncio.wait_for(anext(s.msgs), min(st.idle_timeout, left))
                except TimeoutError:
                    which = "request" if deadline - time.monotonic() <= 0 else "idle"
                    lim = st.request_timeout if which == "request" else st.idle_timeout
                    return await self.fail(cv.ProxyError(504, f"{which} timeout: no output for {lim}s", "timeout"))
                except StopAsyncIteration:
                    return await self.fail(cv.ProxyError(502, "Claude Code process ended unexpectedly"))
                try:
                    done = await self.handle(msg)
                except _Broken:
                    log.warning("resumed session lost its tool server; replaying",
                                extra={"rid": self.rid, "session": s.id})
                    await self.engine.discard(s)
                    s, start = self.fallback()
                    self.s, self.fallback, self.resumed_ids = s, None, set()
                    await asyncio.wait_for(start(), max(1, deadline - time.monotonic()))
                    continue
                if done:
                    return
        except TimeoutError:
            await self.fail(cv.ProxyError(504, "timed out starting Claude Code", "timeout"))
        except asyncio.CancelledError:
            await self.fail(cv.ProxyError(503, "server shutting down"))
            raise
        except cv.ProxyError as e:
            await self.fail(e)
        except Exception as e:  # noqa: BLE001
            log.exception("turn failed", extra={"rid": self.rid, "session": s.id})
            await self.fail(cv.ProxyError(502, f"Claude Code error: {e}"))
        finally:
            log.info("turn end", extra={"rid": self.rid, "session": s.id, "state": s.state,
                                        "latency_ms": int((time.monotonic() - t0) * 1000)})

    async def handle(self, msg: Any) -> bool:
        """Process one SDK message. True when the turn is over."""
        from claude_agent_sdk import (AssistantMessage, RateLimitEvent, ResultMessage, StreamEvent,
                                      TextBlock, ThinkingBlock, ToolResultBlock, ToolUseBlock, UserMessage)
        if isinstance(msg, UserMessage) and self.resumed_ids and not self.log.events:
            for b in msg.content if isinstance(msg.content, list) else []:
                if isinstance(b, ToolResultBlock) and b.tool_use_id in self.resumed_ids and b.is_error \
                        and "SDK MCP server" in str(b.content):
                    raise _Broken()
        if isinstance(msg, StreamEvent):
            if msg.parent_tool_use_id is None:
                await self.on_stream(msg.event)
        elif isinstance(msg, RateLimitEvent):
            self.engine.quota.observe(msg.rate_limit_info)
            if msg.rate_limit_info.status == "rejected":
                self.rejected = msg.rate_limit_info
        elif isinstance(msg, AssistantMessage):
            if msg.parent_tool_use_id is not None:
                return False
            if msg.error:
                text = " ".join(b.text for b in msg.content if isinstance(b, TextBlock))
                await self.fail(map_error(msg.error, None, text, self.rejected))
                return True
            for b in msg.content:
                if isinstance(b, ToolUseBlock):
                    self.tool_blocks.append(b)
                elif msg.message_id in self.streamed_ids:
                    continue  # partial events already streamed it
                elif isinstance(b, TextBlock):
                    await self.emit_text(b.text)
                elif isinstance(b, ThinkingBlock):
                    await self.emit_reasoning(b.thinking)
        elif isinstance(msg, ResultMessage):
            if msg.is_error:
                text = msg.result or "; ".join(msg.errors or []) or msg.subtype
                await self.fail(map_error(None, msg.api_error_status, text, self.rejected))
                return True
            if self.tool_blocks:  # turn ended with tool calls the CLI resolved itself (should not happen)
                log.warning("result after tool_use", extra={"rid": self.rid, "session": self.s.id})
            await self.log.add({"type": "done", "finish_reason": _finish(self.stream_stop_reason),
                                "usage": self.usage or msg.usage})
            await self.engine.finish(self.s)
            return True
        return await self.maybe_suspend()

    async def on_stream(self, ev: dict[str, Any]) -> None:
        et = ev.get("type")
        if et == "message_start":
            m = ev.get("message") or {}
            self.cur_msg_id = m.get("id")
            self.usage = dict(m.get("usage") or {})
            self.stream_tool_starts, self.stream_stop_reason, self.message_stopped = 0, None, False
        elif et == "content_block_start":
            if (ev.get("content_block") or {}).get("type") == "tool_use":
                self.stream_tool_starts += 1
        elif et == "content_block_delta":
            d = ev.get("delta") or {}
            if d.get("type") in ("text_delta", "thinking_delta") and self.cur_msg_id:
                self.streamed_ids.add(self.cur_msg_id)
            if d.get("type") == "text_delta":
                await self.emit_text(d.get("text", ""))
            elif d.get("type") == "thinking_delta":
                await self.emit_reasoning(d.get("thinking", ""))
        elif et == "message_delta":
            self.stream_stop_reason = (ev.get("delta") or {}).get("stop_reason")
            self.usage.update(ev.get("usage") or {})
        elif et == "message_stop":
            self.message_stopped = True

    async def maybe_suspend(self) -> bool:
        # The API message must be complete and every tool_use block must have arrived as a parsed block.
        if not (self.tool_blocks and self.message_stopped and self.stream_stop_reason == "tool_use"
                and len(self.tool_blocks) >= self.stream_tool_starts):
            return False
        s = self.s
        calls = []
        for i, b in enumerate(self.tool_blocks):
            name = cv.client_tool_name(b.name)
            s.pending[b.id] = (name, b.input)
            calls.append({"id": b.id, "type": "function", "function": {"name": name, "arguments": json.dumps(b.input)}})
            await self.log.add({"type": "tool_call", "index": i, "id": b.id, "name": name,
                                "arguments": json.dumps(b.input)})
        s.history_canon.append(cv.canon_message({"role": "assistant", "content": "".join(self.text), "tool_calls": calls}))
        await self.log.add({"type": "done", "finish_reason": "tool_calls", "usage": self.usage})
        self.engine.suspend(s)
        return True


class _Broken(Exception):
    pass


def _finish(stop_reason: str | None) -> str:
    return "length" if stop_reason in ("max_tokens", "model_context_window_exceeded") else "stop"


# ---------------- engine / registry ----------------

class Engine:
    def __init__(self, settings: Settings, client_factory: Callable[[Any], Any] | None = None):
        self.settings = settings
        self.quota = QuotaTracker()
        self.by_tool_id: dict[str, Session] = {}
        self.suspended: OrderedDict[str, Session] = OrderedDict()
        self.turns: dict[str, tuple[EventLog, float]] = {}
        self.active = 0
        self.tasks: set[asyncio.Task] = set()
        self._client_factory = client_factory
        self._sweeper: asyncio.Task | None = None

    def make_client(self, options: Any) -> Any:
        if self._client_factory:
            return self._client_factory(options)
        from claude_agent_sdk import ClaudeSDKClient
        return ClaudeSDKClient(options)

    # --- lifecycle ---
    def start(self) -> None:
        self._sweeper = asyncio.create_task(self._sweep_loop())

    async def stop(self) -> None:
        if self._sweeper:
            self._sweeper.cancel()
        for t in list(self.tasks):
            t.cancel()
        for s in list(self.suspended.values()):
            await s.close()

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(SWEEP_SECONDS)
            await self.sweep()

    async def sweep(self) -> None:
        now = time.monotonic()
        for s in [s for s in self.suspended.values() if now - s.suspended_at > self.settings.pending_ttl]:
            log.info("pending expired", extra={"session": s.id})
            await self.discard(s)
        for fp in [fp for fp, (_, exp) in self.turns.items() if exp < now]:
            del self.turns[fp]

    # --- registry transitions ---
    def suspend(self, s: Session) -> None:
        s.state, s.suspended_at = "suspended", time.monotonic()
        self.suspended[s.id] = s
        for tid in s.pending:
            self.by_tool_id[tid] = s
        while len(self.suspended) > self.settings.max_pending:
            _, old = self.suspended.popitem(last=False)
            log.info("pending evicted", extra={"session": old.id, "cap": self.settings.max_pending})
            self._spawn(self.discard(old))

    def _unregister(self, s: Session) -> None:
        self.suspended.pop(s.id, None)
        for tid in [t for t, v in self.by_tool_id.items() if v is s]:
            del self.by_tool_id[tid]

    async def discard(self, s: Session) -> None:
        self._unregister(s)
        self._spawn(s.close())  # off the caller's task: the runner may be the one reading this client

    async def finish(self, s: Session) -> None:
        await self.discard(s)

    def _spawn(self, coro: Awaitable[Any]) -> asyncio.Task:
        t = asyncio.ensure_future(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        return t

    # --- entry point ---
    async def submit(self, req: dict[str, Any], rid: str) -> EventLog:
        st = self.settings
        model = req.get("model") or st.default_model
        if model not in st.models:
            raise cv.ProxyError(404, f"model {model!r} not found; available: {', '.join(st.models)}",
                                "model_not_found")
        system, msgs = cv.split_system(req.get("messages"))
        tools = cv.parse_tools(req.get("tools"))
        effort = cv.reasoning_effort(req)
        if req.get("tool_choice") == "none":
            tools = []
        history, tail = cv.split_tail(msgs)
        tail_is_tools = tail[0]["role"] == "tool"
        # user content in the tail: the new message, or what a client added after tool results
        tail_blocks = [b for m in tail if m["role"] == "user" for b in cv.content_blocks(m.get("content"))]
        if not tail_is_tools and not tail_blocks:
            raise cv.bad_request("the last user message is empty")
        tools_fp = cv.fingerprint(tools)
        history_canon = [cv.canon_message(m) for m in history]
        fp = cv.fingerprint(model, system, tools_fp, history_canon, [cv.canon_message(m) for m in tail])
        ctx = {"rid": rid, "model": model, "tools": len(tools), "messages": len(msgs)}

        cached = self.turns.get(fp)
        if cached and not cached[0].delivered:
            log.info("duplicate request attached", extra=ctx)
            return cached[0]

        results = cv.tool_results(tail) if tail_is_tools else {}
        session = None
        if tail_is_tools:
            found = next((self.by_tool_id[t] for t in results if t in self.by_tool_id), None)
            if found:
                why = self._mismatch(found, model, system, tools_fp, history_canon, results)
                if why:
                    log.info("pending miss", extra={**ctx, "reason": why, "session": found.id})
                    await self.discard(found)
                else:
                    session = found
            else:
                log.info("pending miss", extra={**ctx, "reason": "no pending session"})

        if self.active >= st.max_concurrent:
            raise cv.ProxyError(503, "too many concurrent requests", "overloaded_error", retry_after=2)

        out = EventLog()
        self.turns[fp] = (out, time.monotonic() + RESULT_CACHE_SECONDS)

        def new_session() -> tuple[Session, Callable[[], Awaitable[None]]]:
            sess = Session(model, system, tools, tools_fp, effort)
            sess.history_canon = history_canon + [cv.canon_message(m) for m in tail]
            log.info("session start", extra={**ctx, "session": sess.id, "replay": bool(history), "effort": effort})

            async def start_new() -> None:
                sess.state = "running"
                # Replay ending in tool results: the results must be in the transcript (sent after resume,
                # the CLI marks the call interrupted), and a turn needs a user message to start it.
                transcript = history + [m for m in tail if m["role"] == "tool"] if tail_is_tools else history
                blocks = [{"type": "text", "text": RESUME_PROMPT}, *tail_blocks] if tail_is_tools else tail_blocks
                sess.client = self.make_client(build_options(sess, st, transcript, tail_is_tools))
                await sess.client.connect()
                sess.msgs = sess.client.receive_messages().__aiter__()
                await sess.client.query(_once(blocks))
            return sess, start_new

        fallback = None
        if session:
            log.info("pending hit", extra={**ctx, "session": session.id})
            self._unregister(session)
            session.state = "running"
            session.history_canon = history_canon + [cv.canon_message(m) for m in tail]
            fallback = new_session
            resumed = session

            async def start() -> None:
                if tail_blocks:
                    # Queued before the results go back, so the CLI delivers it in this same turn, the way
                    # Claude Code surfaces a message typed mid-turn (text and images both arrive).
                    await resumed.client.query(_once(tail_blocks))
                resumed.resolve(results)
        else:
            session, start = new_session()

        runner = TurnRunner(self, session, out, rid, fallback)
        self.active += 1

        async def run() -> None:
            try:
                await runner.run(start)
            finally:
                self.active -= 1
        self._spawn(run())
        return out

    def _mismatch(self, s: Session, model: str, system: str, tools_fp: str, history_canon: list[Any],
                  results: dict[str, list[dict[str, Any]]]) -> str | None:
        if s.state != "suspended":
            return f"session is {s.state}"
        if s.broken:
            return "tool server connection lost"
        if set(results) != set(s.pending):
            return "tool results do not match the pending tool calls"
        if not all(mcp_carries(b) for blocks in results.values() for b in blocks):
            return "a tool result has a URL image or PDF, which only replay can show"
        if any(sum(len(b["text"]) for b in blocks if b["type"] == "text") > MAX_RESULT_CHARS
               for blocks in results.values()):
            return "a tool result is too large to pass inline"
        if model != s.model:
            return "model changed"
        if system != s.system:
            return "system prompt changed"
        if tools_fp != s.tools_fp:
            return "tools changed"
        if history_canon != s.history_canon:
            return "history differs"
        return None
