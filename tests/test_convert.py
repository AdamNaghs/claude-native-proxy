import json
from pathlib import Path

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
    with pytest.raises(c.ProxyError):
        c.parse_tools([{"type": "function"}])


def test_parse_tools_drops_non_function_tools():
    # LibreChat's provider web search: dropped so Claude never searches through Anthropic's servers
    tools = c.parse_tools([{"type": "web_search"}, {"type": "function", "function": {"name": "t"}}])
    assert [t["name"] for t in tools] == ["t"]


def test_content_blocks_images_and_pdfs():
    pdf = {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}
    blocks = c.content_blocks([
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBE", "filename": "a.pdf"}},
        {"type": "input_file", "file_data": "data:application/pdf;base64,JVBE"},
        {"type": "image_url", "image_url": {"url": "data:application/pdf;base64,JVBE"}}])
    assert blocks[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    assert blocks[2] == {"type": "document", "source": pdf, "title": "a.pdf"}
    assert blocks[3] == blocks[4] == {"type": "document", "source": pdf}
    for bad in ([{"type": "file", "file": {"file_id": "file-123"}}],
                [{"type": "file", "file": {"file_data": "data:text/plain;base64,aGk="}}]):
        with pytest.raises(c.ProxyError) as e:
            c.content_blocks(bad)
        assert e.value.status == 400 and "PDF" in e.value.message


def test_split_system_and_tail():
    sys_, rest = c.split_system([{"role": "system", "content": "A"}, {"role": "developer", "content": "B"},
                                 {"role": "user", "content": "q"}])
    assert sys_ == "A\n\nB" and rest == [{"role": "user", "content": "q"}]
    asst = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]}
    hist, tail = c.split_tail([{"role": "user", "content": "q"}, asst,
                               {"role": "tool", "tool_call_id": "call_1", "content": "out"}])
    assert hist[-1] is asst and tail[0]["role"] == "tool"
    # a user message after the results (skill text, tool images, steering) stays in the tail
    msgs = [{"role": "user", "content": "q"}, asst, {"role": "tool", "tool_call_id": "call_1", "content": "out"},
            {"role": "user", "content": "skill body"}, {"role": "user", "content": "and this"}]
    hist, tail = c.split_tail(msgs)
    assert hist == msgs[:2] and tail == msgs[2:]
    hist, tail = c.split_tail([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
    assert tail == [{"role": "user", "content": "b"}]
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
    assert tr[1]["tool_use_id"] == remapped and tr[1]["content"] == [{"type": "text", "text": "B"}]


def test_tool_results_keep_images():
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    tool = {"role": "tool", "tool_call_id": "call_a", "content": [{"type": "text", "text": "shot"}, img]}
    want = [{"type": "text", "text": "shot"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]
    assert c.tool_results([tool]) == {"call_a": want}
    asst = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]}
    msgs, _ = c.history_to_anthropic([{"role": "user", "content": "go"}, asst, tool])
    assert msgs[-1]["content"][0]["content"] == want
    # an image change is a different history
    other = {**tool, "content": [{"type": "text", "text": "shot"},
                                 {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}]}
    assert c.canon_message(tool) != c.canon_message(other)


# Captured from the pinned CLI (2.1.346): a native turn with two parallel MCP tool calls and their results.
# Only user/assistant entries kept; cwd scrubbed. Its first assistant entry's parent was an attachment.
CLI_FIXTURE = Path(__file__).parent / "fixtures" / "cli_tool_transcript.jsonl"
# Written by the CLI but left out by transcript_entries: they refer to API requests that never happened.
CLI_TELEMETRY = {"requestId", "requestRef", "toolInputStreamMs", "promptCacheRequested", "effort", "perTurnEffort",
                 "attributionMcpServer", "attributionMcpTool"}


def _first_block(e):
    return e["message"]["content"][0]["type"]


def test_transcript_ending_in_tool_result_has_cli_shape():
    cli = [json.loads(line) for line in CLI_FIXTURE.read_text(encoding="utf-8").splitlines()]
    cli_use = next(e for e in cli if e["type"] == "assistant" and _first_block(e) == "tool_use")
    cli_result = next(e for e in cli if e["type"] == "user" and _first_block(e) == "tool_result")

    msgs = [{"role": "user", "content": [{"type": "text", "text": "run both"}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Running."},
                {"type": "tool_use", "id": "toolu_1", "name": "mcp__client__terminal", "input": {"command": "uptime"}},
                {"type": "tool_use", "id": "toolu_2", "name": "mcp__client__terminal", "input": {"command": "whoami"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "up 3 days"},
                                         {"type": "tool_result", "tool_use_id": "toolu_2", "content": "demo-user"}]}]
    es = c.transcript_entries(msgs, "sid", "/tmp/w", "claude-x", "2.1.346")
    assert [(e["type"], _first_block(e)) for e in es] == [
        ("user", "text"), ("assistant", "text"), ("assistant", "tool_use"), ("assistant", "tool_use"),
        ("user", "tool_result"), ("user", "tool_result")]

    # every field the CLI writes on these entries, minus request telemetry; same message and block fields
    for ours, theirs in [(es[2], cli_use), (es[4], cli_result)]:
        assert set(ours) == set(theirs) - CLI_TELEMETRY
        assert set(ours["message"]) == set(theirs["message"])
        assert set(ours["message"]["content"][0]) == set(theirs["message"]["content"][0])
    for k in ("permissionDecision", "mcpCallNotReadOnly", "toolResultScreened", "isSidechain", "userType"):
        assert es[4][k] == cli_result[k]
    assert es[2]["message"]["content"][0]["caller"] == cli_use["message"]["content"][0]["caller"]
    assert es[2]["madeBy"] == cli_use["madeBy"] and es[2]["requestedModel"] == "claude-x"

    # one entry per assistant block, sharing the message id
    assert len({e["message"]["id"] for e in es[1:4]}) == 1 and [e["apiBlockIndex"] for e in es[1:4]] == [0, 1, 2]
    assert all(e["message"]["stop_reason"] == "tool_use" for e in es[1:4])
    # results: list-of-blocks content, mirrored in toolUseResult, linked to their tool_use entry, same prompt
    for res, use in [(es[4], es[2]), (es[5], es[3])]:
        block = res["message"]["content"][0]
        assert block["tool_use_id"] == use["message"]["content"][0]["id"]
        assert block["content"] == res["toolUseResult"] and block["content"][0]["type"] == "text"
        assert res["sourceToolAssistantUUID"] == use["uuid"] and res["promptId"] == es[0]["promptId"]
    assert es[4]["toolUseResult"] == cli_result["toolUseResult"]  # "up 3 days", same as the capture
    # linear chain
    assert es[0]["parentUuid"] is None
    assert all(b["parentUuid"] == a["uuid"] for a, b in zip(es, es[1:]))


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
    assert chunks[-1]["usage"]["prompt_tokens"] == 10 and chunks[-1]["usage"]["total_tokens"] == 15
    body = c.completion_body(events, "id1", "m", 1)
    msg = body["choices"][0]["message"]
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"])["timeout"] == 60
    assert msg["content"] == "Checking."


def test_usage_reports_cache_and_thinking_tokens():
    u = c.usage_of({"input_tokens": 2, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 100,
                    "output_tokens": 50, "output_tokens_details": {"thinking_tokens": 30}})
    assert u["prompt_tokens"] == 1002 and u["total_tokens"] == 1052
    assert u["prompt_tokens_details"] == {"cached_tokens": 900, "cache_write_tokens": 100}
    assert u["cache_read_input_tokens"] == 900 and u["cache_creation_input_tokens"] == 100
    assert u["completion_tokens_details"] == {"reasoning_tokens": 30}


@pytest.mark.parametrize("req,want", [
    ({}, None), ({"reasoning_effort": "high"}, "high"), ({"reasoning_effort": "MINIMAL"}, "none"),
    ({"reasoning_effort": "none"}, "none"), ({"reasoning": {"effort": "xhigh"}}, "xhigh"),
    ({"reasoning_effort": "max"}, "max"), ({"output_config": {"effort": "low"}}, "low"),
    ({"thinking": {"type": "disabled"}}, "none"), ({"thinking": {"type": "enabled", "budget_tokens": 4096}}, "high"),
    ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "low"), ({"thinking": {"type": "adaptive"}}, None),
    ({"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}, "high")])
def test_reasoning_effort_mapping(req, want):
    assert c.reasoning_effort(req) == want


def test_reasoning_effort_rejects_unknown():
    with pytest.raises(c.ProxyError) as e:
        c.reasoning_effort({"reasoning_effort": "turbo"})
    assert e.value.status == 400


def test_reasoning_streams_as_reasoning_content():
    events = [{"type": "reasoning", "text": "Thinking about Paris."}, {"type": "text", "text": "Rainy."},
              {"type": "done", "finish_reason": "stop", "usage": {"input_tokens": 1, "output_tokens": 1}}]
    chunks = [json.loads(s[6:]) for s in c.sse_events(events, "i", "m", 1)[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"reasoning_content": "Thinking about Paris.", "role": "assistant"}
    assert chunks[1]["choices"][0]["delta"] == {"content": "Rainy."}
    msg = c.completion_body(events, "i", "m", 1)["choices"][0]["message"]
    assert msg["content"] == "Rainy." and msg["reasoning_content"] == "Thinking about Paris."


def test_error_event_sse():
    sse = c.sse_events([{"type": "error", "status": 429, "message": "quota"}], "i", "m", 1)
    assert json.loads(sse[0][6:])["error"]["code"] == 429 and sse[1] == "data: [DONE]\n\n"
