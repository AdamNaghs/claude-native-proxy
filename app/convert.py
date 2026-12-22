"""Pure conversions: OpenAI chat request <-> Anthropic blocks / CLI transcript, and SSE chunks."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

MCP_SERVER = "client"
TOOL_PREFIX = f"mcp__{MCP_SERVER}__"
IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
_DATA_URL = re.compile(r"^data:([\w/+.-]+);base64,(.*)$", re.S)
_TOOL_ID_OK = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
log = logging.getLogger("proxy")


class ProxyError(Exception):
    def __init__(self, status: int, message: str, type_: str = "invalid_request_error",
                 retry_after: int | None = None):
        super().__init__(message)
        self.status, self.message, self.type, self.retry_after = status, message, type_, retry_after

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.type, "code": self.status}}


def bad_request(msg: str) -> ProxyError:
    return ProxyError(400, msg)


# ---------- tool names ----------

def sdk_tool_name(client_name: str) -> str:
    return TOOL_PREFIX + client_name


def client_tool_name(sdk_name: str) -> str:
    return sdk_name[len(TOOL_PREFIX):] if sdk_name.startswith(TOOL_PREFIX) else sdk_name


def parse_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """OpenAI `tools` -> [{name, description, input_schema}] with a schema the CLI accepts."""
    out, seen = [], set()
    for t in tools or []:
        if t.get("type") != "function":
            # e.g. LibreChat's provider web search ({"type": "web_search"}). Dropped on purpose: Claude must
            # never run server-side tools such as Anthropic's web search; client-run tools still work.
            log.warning("dropped non-function tool", extra={"tool_type": t.get("type")})
            continue
        if not isinstance(t.get("function"), dict):
            raise bad_request("tool of type 'function' is missing its 'function' object")
        fn = t["function"]
        name = fn.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise bad_request(f"invalid tool name: {name!r}")
        if name in seen:
            raise bad_request(f"duplicate tool name: {name}")
        seen.add(name)
        schema = dict(fn.get("parameters") or {})
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        out.append({"name": name, "description": fn.get("description") or "", "input_schema": schema})
    return out


# ---------- content ----------

def _pdf_block(data: str, title: Any = None) -> dict[str, Any]:
    b: dict[str, Any] = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}}
    if isinstance(title, str) and title:
        b["title"] = title
    return b


def _file_block(part: dict[str, Any]) -> dict[str, Any]:
    """OpenAI `file` part ({"file": {"file_data", "filename"}}) or Responses `input_file` -> PDF document."""
    f = part.get("file") if part.get("type") == "file" else part
    f = f if isinstance(f, dict) else {}
    m = _DATA_URL.match(f.get("file_data") or "")
    if not m or m.group(1).lower() != "application/pdf":
        raise bad_request("file parts must carry a PDF as a data: URL in file_data (file_id is not supported)")
    return _pdf_block(m.group(2), f.get("filename"))


def _image_block(url: str) -> dict[str, Any]:
    m = _DATA_URL.match(url)
    if m:
        mime = m.group(1).lower()
        if mime == "application/pdf":
            return _pdf_block(m.group(2))
        if mime not in IMAGE_TYPES:
            raise bad_request(f"unsupported image type {mime}; use jpeg, png, gif or webp")
        return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": m.group(2)}}
    if url.startswith(("http://", "https://")):
        return {"type": "image", "source": {"type": "url", "url": url}}
    raise bad_request("image_url must be a data: URL or an http(s) URL")


def content_blocks(content: Any) -> list[dict[str, Any]]:
    """OpenAI message content -> Anthropic content blocks (text/image/PDF document)."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        raise bad_request("message content must be a string or a list of parts")
    blocks = []
    for part in content:
        ptype = part.get("type") if isinstance(part, dict) else None
        if ptype in ("text", "input_text", "output_text"):
            if part.get("text"):
                blocks.append({"type": "text", "text": part["text"]})
        elif ptype == "image_url":
            iu = part.get("image_url")
            blocks.append(_image_block(iu.get("url", "") if isinstance(iu, dict) else str(iu or "")))
        elif ptype in ("file", "input_file"):
            blocks.append(_file_block(part))
        else:
            raise bad_request(f"unsupported content part type: {ptype!r}")
    return blocks


def text_of(content: Any) -> str:
    """Text of a tool/system message (string or text parts)."""
    return "".join(b["text"] for b in content_blocks(content) if b["type"] == "text")


# ---------- request shaping ----------

def split_system(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Pull system/developer messages out (joined) and return the rest."""
    if not isinstance(messages, list) or not messages:
        raise bad_request("messages must be a non-empty list")
    system, rest = [], []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise bad_request(f"invalid message: role {m.get('role') if isinstance(m, dict) else m!r}")
        if m["role"] in ("system", "developer"):
            system.append(text_of(m.get("content")))
        else:
            rest.append(m)
    if not rest:
        raise bad_request("at least one non-system message is required")
    return "\n\n".join(s for s in system if s), rest


def split_tail(msgs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(history, tail): tail is the trailing run of tool messages plus any user messages after them (clients
    put loaded skill text, tool-result images and mid-turn steering there), else the last user message."""
    j = len(msgs)
    while j > 0 and msgs[j - 1]["role"] == "user":
        j -= 1
    i = j
    while i > 0 and msgs[i - 1]["role"] == "tool":
        i -= 1
    if i < j:
        if i == 0 or msgs[i - 1]["role"] != "assistant" or not msgs[i - 1].get("tool_calls"):
            raise bad_request("tool messages must follow an assistant message with tool_calls")
        return msgs[:i], msgs[i:]
    if msgs[-1]["role"] != "user":
        raise bad_request("the last message must be from the user or a tool")
    return msgs[:-1], msgs[-1:]


def tool_calls_of(m: dict[str, Any]) -> list[dict[str, Any]]:
    """Assistant tool_calls -> [{id, name, input}]. Bad JSON arguments become {'_raw': str}."""
    out = []
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or "{}"
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            parsed = {"_raw": args}
        if not isinstance(parsed, dict):
            parsed = {"_raw": parsed}
        out.append({"id": tc.get("id") or "", "name": fn.get("name") or "", "input": parsed})
    return out


def tool_results(tail: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Trailing tool messages -> {tool_call_id: content blocks (text, images)}."""
    out = {}
    for m in tail:
        if m["role"] == "tool":
            if not m.get("tool_call_id"):
                raise bad_request("tool message missing tool_call_id")
            out[m["tool_call_id"]] = content_blocks(m.get("content"))
    return out


# ---------- canonical form (pending-session matching, request dedupe) ----------

def _canon_blocks(content: Any) -> list[Any]:
    out = []
    for b in content_blocks(content):
        if b["type"] == "text":
            t = " ".join(b["text"].split())
            if t:
                out.append(t)
        else:
            out.append("img:" + hashlib.sha256(json.dumps(b["source"], sort_keys=True).encode()).hexdigest())
    return out


def canon_message(m: dict[str, Any]) -> list[Any]:
    role = m["role"]
    if role == "tool":
        return ["tool", m.get("tool_call_id"), _canon_blocks(m.get("content"))]
    calls = [[c["id"], c["name"], json.dumps(c["input"], sort_keys=True)] for c in tool_calls_of(m)]
    return [role, _canon_blocks(m.get("content")), calls]


EFFORTS = ("low", "medium", "high", "xhigh", "max")


def reasoning_effort(req: dict[str, Any]) -> str | None:
    """Requested thinking level -> an SDK effort level, "none" (thinking off) or None (Claude Code's default).

    Reads OpenAI `reasoning_effort`, OpenRouter-style `reasoning.effort`, Anthropic `output_config.effort`,
    and Anthropic `thinking` (what LiteLLM forwards from /v1/messages): "disabled" -> off, `budget_tokens`
    -> a level."""
    def field(name: str, key: str) -> Any:
        d = req.get(name)
        return d.get(key) if isinstance(d, dict) else None
    v = req.get("reasoning_effort") or field("reasoning", "effort") or field("output_config", "effort")
    if v is None:
        if field("thinking", "type") == "disabled":
            return "none"
        budget = field("thinking", "budget_tokens")
        if isinstance(budget, int):
            # shortcut: budget buckets, chosen so LiteLLM's own effort->budget defaults (1024/2048/4096) round-trip.
            return "low" if budget <= 1024 else "medium" if budget <= 2048 else "high" if budget <= 16384 else "max"
        return None
    v = str(v).lower()
    if v in ("none", "minimal"):
        return "none"
    if v in EFFORTS:
        return v
    raise bad_request(f"unsupported reasoning_effort {v!r}; use none, minimal, {', '.join(EFFORTS)}")


def fingerprint(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def canon_args(name: str, args: dict[str, Any]) -> str:
    return json.dumps([name, args], sort_keys=True)


# ---------- transcript synthesis (replay) ----------

def _safe_tool_id(tid: str, mapping: dict[str, str]) -> str:
    if tid not in mapping:
        mapping[tid] = tid if _TOOL_ID_OK.match(tid) else "toolu_" + uuid.uuid4().hex[:24]
    return mapping[tid]


def history_to_anthropic(history: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """OpenAI history -> alternating Anthropic messages [{role, content: blocks}].

    Returns the messages and the tool-id remap (ids the API would reject get replaced).
    """
    msgs: list[dict[str, Any]] = []
    ids: dict[str, str] = {}

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"].extend(blocks)
        else:
            msgs.append({"role": role, "content": blocks})

    for m in history:
        if m["role"] == "user":
            push("user", content_blocks(m.get("content")))
        elif m["role"] == "tool":
            push("user", [{"type": "tool_result", "tool_use_id": _safe_tool_id(m.get("tool_call_id") or "", ids),
                           "content": content_blocks(m.get("content")) or "(empty)"}])
        else:
            blocks = [b for b in content_blocks(m.get("content")) if b["type"] == "text"]
            blocks += [{"type": "tool_use", "id": _safe_tool_id(c["id"], ids), "name": sdk_tool_name(c["name"]),
                        "input": c["input"]} for c in tool_calls_of(m)]
            push("assistant", blocks)
    # tool_results must sit at the front of their user message (API rule)
    for m in msgs:
        if m["role"] == "user":
            m["content"].sort(key=lambda b: b["type"] != "tool_result")
    if msgs and msgs[0]["role"] != "user":
        # shortcut: the API needs a user turn first; clients with an assistant greeting get a stub.
        msgs.insert(0, {"role": "user", "content": [{"type": "text", "text": "(conversation start)"}]})
    return msgs, ids


# What the CLI records on a tool_result entry for a pre-approved (allowed_tools) MCP call.
_PERMISSION = {"decision": "accept", "source": "config", "reasonType": "rule", "ruleSource": "cliArg"}


def transcript_entries(msgs: list[dict[str, Any]], session_id: str, cwd: str, model: str,
                       version: str) -> list[dict[str, Any]]:
    """Anthropic messages -> CLI transcript JSONL entries (the format `resume` loads).

    Mirrors what the pinned CLI writes for a native exchange (tests/fixtures/cli_tool_transcript.jsonl):
    one assistant entry per content block, sharing the message id; one user entry per tool_result,
    pointing back at the entry holding its tool_use. Left out: requestId/requestRef and timing/effort
    telemetry, which refer to API requests that never happened here. The chain is kept linear; the CLI
    itself branches parallel results off their own tool_use entries.
    """
    entries: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    tool_entry: dict[str, str] = {}  # tool_use id -> uuid of the assistant entry holding it
    prompt_id = str(uuid.uuid4())

    def add(type_: str, message: dict[str, Any], **extra: Any) -> dict[str, Any]:
        e = {"parentUuid": entries[-1]["uuid"] if entries else None, "isSidechain": False, "type": type_,
             "message": message, "uuid": str(uuid.uuid4()), "timestamp": now, **extra,
             "userType": "external", "entrypoint": "sdk-py", "cwd": cwd, "sessionId": session_id,
             "version": version, "gitBranch": "HEAD"}
        entries.append(e)
        return e

    for m in msgs:
        if m["role"] == "assistant":
            mid = "msg_" + uuid.uuid4().hex[:24]
            stop = "tool_use" if any(b["type"] == "tool_use" for b in m["content"]) else "end_turn"
            for i, b in enumerate(m["content"]):
                if b["type"] == "tool_use":
                    b = {**b, "caller": {"type": "direct"}}
                e = add("assistant", {
                    "model": model, "id": mid, "type": "message", "role": "assistant", "content": [b],
                    "container": None, "stop_reason": stop, "stop_sequence": None, "stop_details": None,
                    "usage": {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                              "output_tokens": 0},
                    "input_transformations": [], "diagnostics": None, "context_management": None,
                }, apiBlockIndex=i, requestedModel=model, madeBy="model")
                if b["type"] == "tool_use":
                    tool_entry[b["id"]] = e["uuid"]
            continue
        for b in m["content"]:
            if b["type"] != "tool_result":
                continue
            out = [{"type": "text", "text": b["content"]}] if isinstance(b["content"], str) else b["content"]
            add("user", {"role": "user", "content": [
                {"tool_use_id": b["tool_use_id"], "type": "tool_result", "content": out}]},
                promptId=prompt_id, toolUseResult=out, mcpCallNotReadOnly="no_hint",
                sourceToolAssistantUUID=tool_entry.get(b["tool_use_id"]), toolResultScreened=False,
                permissionDecision=dict(_PERMISSION))
        rest = [b for b in m["content"] if b["type"] != "tool_result"]
        if rest:
            prompt_id = str(uuid.uuid4())
            add("user", {"role": "user", "content": rest}, promptId=prompt_id)
    return entries


# ---------- OpenAI response shapes ----------

def new_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex


def usage_of(u: dict[str, Any] | None) -> dict[str, Any] | None:
    """Anthropic usage -> OpenAI usage. Cache counts go in prompt_tokens_details.cached_tokens (OpenAI) and
    the Anthropic-named fields, which LiteLLM carries through to /v1/messages."""
    if not u:
        return None
    read, write = u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0
    prompt = (u.get("input_tokens") or 0) + read + write
    comp = u.get("output_tokens") or 0
    out: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": comp, "total_tokens": prompt + comp,
                           "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": write},
                           "cache_read_input_tokens": read, "cache_creation_input_tokens": write}
    thinking = (u.get("output_tokens_details") or {}).get("thinking_tokens")
    if thinking:
        out["completion_tokens_details"] = {"reasoning_tokens": thinking}
    return out


def sse_chunk(cid: str, model: str, created: int, delta: dict[str, Any], finish: str | None = None,
              usage: dict[str, Any] | None = None) -> str:
    body: dict[str, Any] = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return f"data: {json.dumps(body)}\n\n"


def sse_events(events: list[dict[str, Any]], cid: str, model: str, created: int, start: int = 0) -> list[str]:
    """Engine events -> SSE strings. Events: reasoning / text / tool_call / done / error.
    `start` = index of events[0]."""
    out = []
    for i, ev in enumerate(events, start):
        if ev["type"] in ("text", "reasoning"):
            delta: dict[str, Any] = {"content" if ev["type"] == "text" else "reasoning_content": ev["text"]}
            if i == 0:
                delta["role"] = "assistant"
            out.append(sse_chunk(cid, model, created, delta))
        elif ev["type"] == "tool_call":
            tc = {"index": ev["index"], "id": ev["id"], "type": "function",
                  "function": {"name": ev["name"], "arguments": ev["arguments"]}}
            delta = {"tool_calls": [tc]}
            if i == 0:
                delta["role"] = "assistant"
            out.append(sse_chunk(cid, model, created, delta))
        elif ev["type"] == "done":
            out.append(sse_chunk(cid, model, created, {}, ev["finish_reason"], usage_of(ev.get("usage"))))
            out.append("data: [DONE]\n\n")
        elif ev["type"] == "error":
            out.append(f"data: {json.dumps(ProxyError(ev['status'], ev['message'], ev.get('error_type', 'api_error')).body())}\n\n")
            out.append("data: [DONE]\n\n")
    return out


def completion_body(events: list[dict[str, Any]], cid: str, model: str, created: int) -> dict[str, Any]:
    text = "".join(e["text"] for e in events if e["type"] == "text")
    calls = [{"id": e["id"], "type": "function", "function": {"name": e["name"], "arguments": e["arguments"]}}
             for e in events if e["type"] == "tool_call"]
    done = next((e for e in events if e["type"] == "done"), {"finish_reason": "stop"})
    msg: dict[str, Any] = {"role": "assistant", "content": text or None}
    reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
    if reasoning:
        msg["reasoning_content"] = reasoning
    if calls:
        msg["tool_calls"] = calls
    body = {"id": cid, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": done["finish_reason"]}]}
    u = usage_of(done.get("usage"))
    if u:
        body["usage"] = u
    return body


def now() -> int:
    return int(time.time())
