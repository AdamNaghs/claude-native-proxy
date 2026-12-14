import json

import pytest

from app import convert as c

KHAL = ("TZ=America/New_York khal -c ~/.config/khal/config list today 3d --format "
        "'{start} | {end} | {title} | {location} | {calendar}' 2>&1 | head -40; echo exit=$?")


def test_tool_name_mapping_roundtrip():
    assert c.sdk_tool_name("terminal") == "mcp__client__terminal"
    assert c.client_tool_name("mcp__client__terminal") == "terminal"
    assert c.client_tool_name("other") == "other"


def test_parse_tools_fills_schema_and_rejects_bad():
    tools = c.parse_tools([{"type": "function", "function": {"name": "noargs"}},
                           {"type": "function", "function": {"name": "t", "description": "d",
                            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}])
    assert tools[0]["input_schema"] == {"type": "object", "properties": {}}
    assert tools[1]["input_schema"]["properties"]["x"] == {"type": "integer"}
    with pytest.raises(c.ProxyError):
        c.parse_tools([{"type": "function", "function": {"name": "bad name"}}])
    with pytest.raises(c.ProxyError):
        c.parse_tools([{"type": "function", "function": {"name": "a"}}] * 2)


def test_content_blocks_images_and_files():
    blocks = c.content_blocks([{"type": "text", "text": "hi"},
                               {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
    assert blocks[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    for bad in ([{"type": "file", "file": {}}],
                [{"type": "image_url", "image_url": {"url": "data:application/pdf;base64,AAAA"}}]):
        with pytest.raises(c.ProxyError) as e:
            c.content_blocks(bad)
        assert e.value.status == 400 and "extracted text" in e.value.message


def test_split_system_and_tail():
    sys_, rest = c.split_system([{"role": "system", "content": "A"}, {"role": "developer", "content": "B"},
                                 {"role": "user", "content": "q"}])
    assert sys_ == "A\n\nB" and rest == [{"role": "user", "content": "q"}]
    asst = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]}
    hist, tail = c.split_tail([{"role": "user", "content": "q"}, asst,
                               {"role": "tool", "tool_call_id": "call_1", "content": "out"}])
    assert hist[-1] is asst and tail[0]["role"] == "tool"
    with pytest.raises(c.ProxyError):
        c.split_tail([{"role": "user", "content": "q"}, {"role": "tool", "tool_call_id": "x", "content": ""}])


def test_history_to_anthropic_tool_roundtrip():
    args = json.dumps({"command": KHAL, "timeout": 60})
    hist = [{"role": "assistant", "content": "hello"},
            {"role": "user", "content": "check"},
            {"role": "assistant", "content": "ok", "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "terminal", "arguments": args}},
                {"id": "bad id!", "type": "function", "function": {"name": "terminal", "arguments": "{oops"}}]},
            {"role": "tool", "tool_call_id": "call_a", "content": "A"},
            {"role": "tool", "tool_call_id": "bad id!", "content": [{"type": "text", "text": "B"}]},
            {"role": "user", "content": "more"}]
    msgs, ids = c.history_to_anthropic(hist)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"][0]["text"] == "hello"  # greeting after stub user
    tu = msgs[3]["content"][1]
    assert tu["name"] == "mcp__client__terminal" and tu["input"] == {"command": KHAL, "timeout": 60}
    assert msgs[3]["content"][2]["input"] == {"_raw": "{oops"}
    remapped = ids["bad id!"]
    assert remapped.startswith("toolu_")
    tr = msgs[4]["content"]
    assert [b["type"] for b in tr] == ["tool_result", "tool_result", "text"]
    assert tr[1]["tool_use_id"] == remapped and tr[1]["content"] == "B"


def test_transcript_entries_chain():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "x", "input": {}}]}]
    es = c.transcript_entries(msgs, "sid", "/tmp/w", "claude-x", "2.1")
    assert es[0]["parentUuid"] is None and es[1]["parentUuid"] == es[0]["uuid"]
    assert es[1]["message"]["stop_reason"] == "tool_use" and es[1]["sessionId"] == "sid"


def test_canon_ignores_whitespace_and_arg_order():
    a = {"role": "assistant", "content": "x  y", "tool_calls": [
        {"id": "1", "function": {"name": "t", "arguments": '{"a":1,"b":2}'}}]}
    b = {"role": "assistant", "content": "x y", "tool_calls": [
        {"id": "1", "function": {"name": "t", "arguments": '{"b": 2, "a": 1}'}}]}
    assert c.canon_message(a) == c.canon_message(b)
    b["content"] = "edited"
    assert c.canon_message(a) != c.canon_message(b)


def test_sse_and_body_formatting():
    args = json.dumps({"command": KHAL, "timeout": 60})
    events = [{"type": "text", "text": "Checking."},
              {"type": "tool_call", "index": 0, "id": "toolu_1", "name": "terminal", "arguments": args},
              {"type": "tool_call", "index": 1, "id": "toolu_2", "name": "terminal", "arguments": "{}"},
              {"type": "done", "finish_reason": "tool_calls", "usage": {"input_tokens": 10, "output_tokens": 5}}]
    sse = c.sse_events(events, "id1", "m", 1)
    assert sse[-1] == "data: [DONE]\n\n"
    chunks = [json.loads(s[6:]) for s in sse[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"content": "Checking.", "role": "assistant"}
    assert chunks[2]["choices"][0]["delta"]["tool_calls"][0]["index"] == 1
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    body = c.completion_body(events, "id1", "m", 1)
    msg = body["choices"][0]["message"]
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"])["timeout"] == 60
    assert msg["content"] == "Checking."


def test_error_event_sse():
    sse = c.sse_events([{"type": "error", "status": 429, "message": "quota"}], "i", "m", 1)
    assert json.loads(sse[0][6:])["error"]["code"] == 429 and sse[1] == "data: [DONE]\n\n"
