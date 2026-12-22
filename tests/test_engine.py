"""Engine tests against a fake CLI client that behaves like the real one observed live:
one AssistantMessage per content block, message_stop after the last block, tool handlers called one at a time."""
import asyncio
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from claude_agent_sdk import (AssistantMessage, RateLimitEvent, RateLimitInfo, ResultMessage, StreamEvent,
                              TextBlock, ThinkingBlock, ToolResultBlock, ToolUseBlock, UserMessage)

from app import engine as eng
from app.config import Settings

TERMINAL = {"type": "function", "function": {"name": "terminal", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}}}}


def se(event):
    return StreamEvent(uuid="u", session_id="s", event=event)


class FakeClient:
    """Plays a script: each step is ("tools", [(id, args)]) | ("text", str) | ("error", kind) | ("hang",) |
    ("ratelimit",)."""

    instances: list["FakeClient"] = []

    def __init__(self, opts, script):
        self.opts, self.script = opts, list(script)
        self.session = opts.session
        self.q: asyncio.Queue = asyncio.Queue()
        self.queries: list = []
        self.handler_results: list = []
        self.disconnected = False
        FakeClient.instances.append(self)

    async def connect(self):
        pass

    async def disconnect(self):
        self.disconnected = True

    async def receive_messages(self):
        while True:
            yield await self.q.get()

    async def query(self, it):
        async for m in it:
            self.queries.append(m)
        if len(self.queries) == 1:  # later queries arrive mid-turn: the real CLI queues them into the turn
            asyncio.ensure_future(self.play())

    async def play(self):
        while self.script:
            step = self.script.pop(0)
            kind = step[0]
            if kind == "hang":
                return
            if kind == "mcp_error":  # the CLI reports our tool call failed because the MCP server stopped
                await self.q.put(UserMessage(content=[ToolResultBlock(
                    step[1], "SDK MCP server 'client' stopped: BrokenResourceError", True)]))
                continue
            if kind == "error":
                await self.q.put(AssistantMessage(content=[TextBlock("nope")], model="m", error=step[1]))
                return
            if kind == "ratelimit":
                await self.q.put(RateLimitEvent(RateLimitInfo(status="rejected", resets_at=int(time.time()) + 120,
                                                              rate_limit_type="five_hour"), "u", "s"))
                await self.q.put(AssistantMessage(content=[TextBlock("limit")], model="m", error="rate_limit"))
                return
            await self.q.put(se({"type": "message_start", "message": {"id": "msg1", "usage": {"input_tokens": 7}}}))
            if kind == "text":
                if len(step) > 2:  # ("text", answer, thinking): a summarized thinking block streams first
                    await self.q.put(se({"type": "content_block_start", "content_block": {"type": "thinking"}}))
                    await self.q.put(se({"type": "content_block_delta",
                                         "delta": {"type": "thinking_delta", "thinking": step[2]}}))
                    await self.q.put(AssistantMessage(content=[ThinkingBlock(step[2], "sig")], model="m",
                                                      message_id="msg1"))
                await self.q.put(se({"type": "content_block_start", "content_block": {"type": "text"}}))
                await self.q.put(se({"type": "content_block_delta", "delta": {"type": "text_delta", "text": step[1]}}))
                await self.q.put(AssistantMessage(content=[TextBlock(step[1])], model="m", message_id="msg1"))
                await self.q.put(se({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                     "usage": {"output_tokens": 3}}))
                await self.q.put(se({"type": "message_stop"}))
                await self.q.put(ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
                                               num_turns=1, session_id="s"))
                return
            # tools: blocks arrive one by one; the CLI starts handler 1 right after block 1 (sequentially)
            calls = step[1]
            for tid, args in calls:
                await self.q.put(se({"type": "content_block_start", "content_block": {"type": "tool_use"}}))
                await self.q.put(AssistantMessage(content=[ToolUseBlock(tid, "mcp__client__terminal", args)],
                                                  model="m", message_id="msg1"))
            await self.q.put(se({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                                 "usage": {"output_tokens": 9}}))
            await self.q.put(se({"type": "message_stop"}))
            for tid, args in calls:
                self.handler_results.append(await self.session.on_tool_call("mcp__client__terminal", args, tid))


@pytest.fixture
def make_engine(monkeypatch):
    FakeClient.instances.clear()
    monkeypatch.setattr(eng, "build_options", lambda s, st, hist, thinking_off: SimpleNamespace(
        session=s, history=hist, thinking_off=thinking_off))
    engines = []

    def make(scripts, **kw):
        it = iter(scripts)
        e = eng.Engine(replace(Settings(), **{"models": ("m",), "default_model": "m", **kw}),
                       client_factory=lambda opts: FakeClient(opts, next(it)))
        engines.append(e)
        return e
    yield make


def req(msgs, tools=(TERMINAL,)):
    return {"model": "m", "messages": msgs, "tools": list(tools)}


def assistant_from(events):
    calls = [{"id": e["id"], "type": "function", "function": {"name": e["name"], "arguments": e["arguments"]}}
             for e in events if e["type"] == "tool_call"]
    text = "".join(e["text"] for e in events if e["type"] == "text")
    return {"role": "assistant", "content": text or None, "tool_calls": calls}


async def finished(log):
    evs = await asyncio.wait_for(log.wait_finished(), 5)
    log.delivered = True
    return evs


async def test_plain_text_turn(make_engine):
    e = make_engine([[("text", "hello")]])
    evs = await finished(await e.submit(req([{"role": "user", "content": "hi"}], tools=()), "r"))
    assert [x["type"] for x in evs] == ["text", "done"]
    assert evs[-1]["finish_reason"] == "stop" and evs[-1]["usage"]["output_tokens"] == 3
    assert not e.suspended


async def test_parallel_tool_calls_suspend_and_resume(make_engine):
    khal = {"command": "khal list | head -40; echo exit=$?", "timeout": 60}
    e = make_engine([[("tools", [("toolu_a", khal), ("toolu_b", {"command": "date"})]), ("text", "all done")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    assert evs[-1]["finish_reason"] == "tool_calls"
    calls = [x for x in evs if x["type"] == "tool_call"]
    assert [c["index"] for c in calls] == [0, 1]
    assert json.loads(calls[0]["arguments"])["timeout"] == 60
    assert set(e.by_tool_id) == {"toolu_a", "toolu_b"}

    msgs = [user, assistant_from(evs), {"role": "tool", "tool_call_id": "toolu_b", "content": "Sun"},
            {"role": "tool", "tool_call_id": "toolu_a", "content": "cal"}]
    evs2 = await finished(await e.submit(req(msgs), "r2"))
    assert "".join(x.get("text", "") for x in evs2) == "all done"
    assert len(FakeClient.instances) == 1  # same process resumed, no replay
    assert FakeClient.instances[0].handler_results == [[{"type": "text", "text": "cal"}],
                                                       [{"type": "text", "text": "Sun"}]]
    await asyncio.sleep(0.05)
    assert FakeClient.instances[0].disconnected and not e.suspended


async def test_user_message_after_tool_results_is_queued_into_the_resumed_turn(make_engine):
    # LibreChat loads a skill as a tool result plus a user message; Pi sends tool images and steering that way
    e = make_engine([[("tools", [("toolu_a", {"command": "x"})]), ("text", "used it")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    msgs = [user, assistant_from(evs), {"role": "tool", "tool_call_id": "toolu_a", "content": "loaded"},
            {"role": "user", "content": [{"type": "text", "text": "SKILL BODY"}, img]}]
    evs2 = await finished(await e.submit(req(msgs), "r2"))
    assert "".join(x.get("text", "") for x in evs2) == "used it"
    fc = FakeClient.instances[0]
    assert len(FakeClient.instances) == 1  # resumed, no replay
    assert fc.queries[1]["message"]["content"] == [
        {"type": "text", "text": "SKILL BODY"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]
    assert fc.handler_results == [[{"type": "text", "text": "loaded"}]]


async def test_replay_of_tool_results_plus_user_message(make_engine):
    e = make_engine([[("text", "fine")]])
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "toolu_x", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "toolu_x", "content": "r"},
            {"role": "user", "content": "now say hi"}]
    evs = await finished(await e.submit(req(msgs), "r"))
    assert evs[-1]["finish_reason"] == "stop"
    fc = FakeClient.instances[0]
    assert fc.opts.history == msgs[:3] and fc.opts.thinking_off
    assert fc.queries[0]["message"]["content"] == [{"type": "text", "text": eng.RESUME_PROMPT},
                                                   {"type": "text", "text": "now say hi"}]


def test_mcp_content_carries_text_and_inline_images():
    out = eng.mcp_content([{"type": "text", "text": "a"},
                           {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}])
    assert [o.model_dump(by_alias=True, exclude_none=True) for o in out] == [
        {"type": "text", "text": "a"}, {"type": "image", "data": "AAAA", "mimeType": "image/png"}]
    assert eng.mcp_content([])[0].text == "(empty)"


async def test_tool_result_with_url_image_replays(make_engine):
    # an MCP result can't hold a URL image (or a PDF), so the replay path shows it instead
    e = make_engine([[("tools", [("toolu_a", {"command": "x"})])], [("text", "seen")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    tool = {"role": "tool", "tool_call_id": "toolu_a",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/shot.png"}}]}
    evs2 = await finished(await e.submit(req([user, assistant_from(evs), tool]), "r2"))
    assert "".join(x.get("text", "") for x in evs2) == "seen"
    assert len(FakeClient.instances) == 2 and FakeClient.instances[1].opts.history[-1] == tool


async def test_tool_result_over_the_cli_ceiling_replays(make_engine):
    # the CLI would spill it to a file the model can't read; replay inlines it
    e = make_engine([[("tools", [("toolu_a", {"command": "x"})])], [("text", "seen")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    tool = {"role": "tool", "tool_call_id": "toolu_a", "content": "x" * (eng.MAX_RESULT_CHARS + 1)}
    evs2 = await finished(await e.submit(req([user, assistant_from(evs), tool]), "r2"))
    assert "".join(x.get("text", "") for x in evs2) == "seen"
    assert len(FakeClient.instances) == 2 and FakeClient.instances[1].opts.history[-1] == tool


async def test_edited_history_discards_and_replays(make_engine):
    e = make_engine([[("tools", [("toolu_a", {"command": "x"})])], [("text", "replayed")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    msgs = [{"role": "user", "content": "go (edited)"}, assistant_from(evs),
            {"role": "tool", "tool_call_id": "toolu_a", "content": "out"}]
    evs2 = await finished(await e.submit(req(msgs), "r2"))
    assert "".join(x.get("text", "") for x in evs2) == "replayed"
    second = FakeClient.instances[1]
    assert second.opts.thinking_off and second.opts.history[-1]["role"] == "tool"  # results in transcript
    assert second.queries[0]["message"]["content"] == [{"type": "text", "text": eng.RESUME_PROMPT}]
    await asyncio.sleep(0.05)
    assert FakeClient.instances[0].disconnected


async def test_failover_unknown_ids_replays(make_engine):
    e = make_engine([[("text", "fine")]])
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "toolu_other_instance", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "toolu_other_instance", "content": "r"}]
    evs = await finished(await e.submit(req(msgs), "r"))
    assert evs[-1]["finish_reason"] == "stop"


async def test_duplicate_attaches_until_delivered(make_engine):
    e = make_engine([[("hang",)], [("text", "second")]])
    r = req([{"role": "user", "content": "same"}], tools=())
    a = await e.submit(r, "r1")
    b = await e.submit({**r, "stream": True, "temperature": 0.2}, "r2")  # retry with other params
    assert a is b
    await a.add({"type": "done", "finish_reason": "stop"})
    a.delivered = True
    c = await e.submit(r, "r3")  # regenerate after delivery -> new turn
    assert c is not a
    assert (await finished(c))[0]["text"] == "second"


async def test_duplicate_tool_result_retry_gets_same_continuation(make_engine):
    e = make_engine([[("tools", [("toolu_a", {"command": "x"})]), ("text", "cont")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    msgs = [user, assistant_from(evs), {"role": "tool", "tool_call_id": "toolu_a", "content": "out"}]
    first = await e.submit(req(msgs), "r2")
    retry = await e.submit(req(msgs), "r3")  # e.g. stream failed client-side, retried non-streaming
    assert retry is first
    assert "".join(x.get("text", "") for x in await finished(retry)) == "cont"
    assert len(FakeClient.instances) == 1


async def test_expiry_and_cap(make_engine):
    e = make_engine([[("tools", [(f"toolu_{i}", {"command": str(i)})])] for i in range(3)], max_pending=2)
    for i in range(3):
        await finished(await e.submit(req([{"role": "user", "content": f"q{i}"}]), f"r{i}"))
    assert len(e.suspended) == 2 and "toolu_0" not in e.by_tool_id  # oldest evicted
    await asyncio.sleep(0.05)
    assert FakeClient.instances[0].disconnected
    e.settings = replace(e.settings, pending_ttl=0)
    await e.sweep()
    assert not e.suspended and not e.by_tool_id


async def test_rate_limit_maps_to_429(make_engine):
    e = make_engine([[("ratelimit",)]])
    evs = await finished(await e.submit(req([{"role": "user", "content": "q"}]), "r"))
    err = evs[-1]
    assert err["type"] == "error" and err["status"] == 429 and 60 < err["retry_after"] <= 120
    assert "five_hour" in err["message"] and "resets at" in err["message"]
    assert e.quota.windows["five_hour"]["status"] == "rejected"


async def test_auth_error_maps_to_401(make_engine):
    e = make_engine([[("error", "authentication_failed")]])
    evs = await finished(await e.submit(req([{"role": "user", "content": "q"}]), "r"))
    assert evs[-1]["status"] == 401


async def test_idle_timeout(make_engine):
    e = make_engine([[("hang",)]], idle_timeout=0.2)
    evs = await finished(await e.submit(req([{"role": "user", "content": "q"}]), "r"))
    assert evs[-1]["status"] == 504 and "idle" in evs[-1]["message"]


async def test_concurrency_limit(make_engine):
    e = make_engine([[("hang",)], [("hang",)]], max_concurrent=1)
    await e.submit(req([{"role": "user", "content": "a"}]), "r1")
    with pytest.raises(eng.cv.ProxyError) as ex:
        await e.submit(req([{"role": "user", "content": "b"}]), "r2")
    assert ex.value.status == 503


async def test_unknown_model_and_bad_parts(make_engine):
    e = make_engine([])
    with pytest.raises(eng.cv.ProxyError) as ex:
        await e.submit({"model": "gpt-4", "messages": [{"role": "user", "content": "x"}]}, "r")
    assert ex.value.status == 404
    with pytest.raises(eng.cv.ProxyError) as ex:
        await e.submit({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "file", "file": {"file_id": "file-123"}}]}]}, "r")
    assert ex.value.status == 400


async def test_resumed_session_with_dead_tool_server_replays_transparently(make_engine):
    e = make_engine([[("tools", [("toolu_a", {"command": "x"})]), ("mcp_error", "toolu_a"), ("hang",)],
                     [("text", "replayed ok")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    msgs = [user, assistant_from(evs), {"role": "tool", "tool_call_id": "toolu_a", "content": "out"}]
    evs2 = await finished(await e.submit(req(msgs), "r2"))
    assert "".join(x.get("text", "") for x in evs2) == "replayed ok"
    assert FakeClient.instances[1].opts.history[-1] == msgs[-1]  # replay carried the client's result


async def test_broken_flag_forces_replay(make_engine):
    e = make_engine([[("tools", [("toolu_a", {"command": "x"})])], [("text", "fresh")]])
    user = {"role": "user", "content": "go"}
    evs = await finished(await e.submit(req([user]), "r1"))
    e.by_tool_id["toolu_a"].broken = True
    msgs = [user, assistant_from(evs), {"role": "tool", "tool_call_id": "toolu_a", "content": "out"}]
    evs2 = await finished(await e.submit(req(msgs), "r2"))
    assert "".join(x.get("text", "") for x in evs2) == "fresh" and len(FakeClient.instances) == 2


async def test_thinking_streams_once_as_reasoning_and_effort_reaches_session(make_engine):
    e = make_engine([[("text", "Rainy.", "Paris weather?")]])
    r = {**req([{"role": "user", "content": "hi"}], tools=()), "reasoning_effort": "high"}
    evs = await finished(await e.submit(r, "r"))
    assert [(x["type"], x.get("text")) for x in evs[:2]] == [("reasoning", "Paris weather?"), ("text", "Rainy.")]
    assert sum(x["type"] == "reasoning" for x in evs) == 1  # not repeated from the AssistantMessage
    assert FakeClient.instances[0].session.effort == "high"


@pytest.mark.parametrize("effort,thinking_off,want_thinking,want_effort", [
    (None, False, {"type": "adaptive", "display": "summarized"}, None),
    ("high", False, {"type": "adaptive", "display": "summarized"}, "high"),
    ("none", False, {"type": "disabled"}, "low"),
    ("low", True, {"type": "disabled"}, "low")])
async def test_build_options_thinking_and_effort(effort, thinking_off, want_thinking, want_effort):
    s = eng.Session("m", "sys", [], "fp", effort)
    try:
        o = eng.build_options(s, Settings(), [], thinking_off)
        assert o.thinking == want_thinking and o.effort == want_effort
        assert o.env.get("CLAUDE_CODE_EFFORT_LEVEL") == want_effort
        assert o.max_buffer_size >= 32 * 1024 * 1024  # 1 MiB default broke on a ~450K-char escape-heavy result
    finally:
        await s.close()
