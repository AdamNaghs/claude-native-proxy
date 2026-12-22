#!/usr/bin/env python3
"""Live integration test against a running instance (stdlib only).

    python scripts/integration_test.py --base-url http://claude-native:8000/v1 --api-key $API_KEY [--model claude-sonnet-5-6]

Runs: two-step terminal exchange (streaming + non-streaming), two parallel tool calls in one turn,
stream-abort-then-retry idempotency, replay of history this instance never saw, a 40 KB system prompt,
a PDF upload, and auth/models/usage endpoints. Exits non-zero on any failure.
"""
import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request

KHAL = ("TZ=America/New_York khal -c ~/.config/khal/config list today 3d --format "
        "'{start} | {end} | {title} | {location} | {calendar}' 2>&1 | head -40; echo exit=$?")
TERMINAL = {"type": "function", "function": {
    "name": "terminal", "description": "Run a shell command on the user's machine and return its output.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "Shell command"},
        "timeout": {"type": "integer", "description": "Timeout in seconds"}}, "required": ["command"]}}}
SYSTEM = "You are an agent with a terminal tool. When asked to run a command, call the tool; never write tool calls as text."
STEP1 = ("Two steps. Step 1: run `date` with the terminal tool. Step 2, after you see its output: run exactly this "
         f"command with the terminal tool and timeout 60, copying it character for character:\n{KHAL}")
TOOLCALL_TEXT = ("```tool_calls", '"tool_calls"', '"arguments"', "<function", "<tool_use")

failures: list[str] = []


def tiny_pdf(text: str) -> str:
    """A one-page PDF showing `text`, as a data: URL."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>", "",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    stream = f"BT /F1 18 Tf 20 50 Td ({text}) Tj ET"
    objs[3] = f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"
    out, offsets = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return "data:application/pdf;base64," + base64.b64encode(out.encode()).decode()


def check(cond: bool, msg: str) -> None:
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        failures.append(msg)


class Client:
    def __init__(self, base: str, key: str, model: str):
        self.base, self.key, self.model = base.rstrip("/"), key, model

    def req(self, method: str, path: str, body: dict | None = None, key: str | None = None):
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(self.base + path, data=data, method=method, headers={
            "Authorization": f"Bearer {self.key if key is None else key}", "Content-Type": "application/json"})
        return urllib.request.urlopen(r, timeout=700)

    def chat(self, messages: list, tools=(TERMINAL,), stream=False, abort_after_first_chunk=False, **extra):
        body = {"model": self.model, "messages": messages, "stream": stream, **extra}
        if tools:
            body["tools"] = list(tools)
        try:
            resp = self.req("POST", "/chat/completions", body)
        except urllib.error.HTTPError as e:
            return {"status": e.code, "error": e.read().decode()}
        if not stream:
            out = json.load(resp)
            ch = out["choices"][0]
            return {"status": 200, "content": ch["message"].get("content") or "",
                    "tool_calls": ch["message"].get("tool_calls") or [], "finish": ch["finish_reason"],
                    "usage": out.get("usage")}
        content, calls, finish, usage = "", {}, None, None
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            chunk = json.loads(line[6:])
            if "error" in chunk:
                return {"status": "stream-error", "error": chunk["error"]}
            if abort_after_first_chunk:
                resp.close()
                return {"status": "aborted"}
            usage = chunk.get("usage") or usage
            ch = chunk["choices"][0]
            d = ch.get("delta") or {}
            content += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                f = tc.get("function") or {}
                slot["function"]["name"] += f.get("name") or ""
                slot["function"]["arguments"] += f.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
        return {"status": 200, "content": content, "tool_calls": [calls[i] for i in sorted(calls)],
                "finish": finish, "usage": usage}


def assert_tool_turn(r: dict, label: str, n: int | None = None) -> list:
    check(r["status"] == 200, f"{label}: HTTP 200 (got {r['status']} {r.get('error', '')})")
    if r["status"] != 200:
        return []
    check(r["finish"] == "tool_calls", f"{label}: finish_reason tool_calls (got {r['finish']})")
    check(bool(r["tool_calls"]), f"{label}: structured tool_calls present")
    if n:
        check(len(r["tool_calls"]) == n, f"{label}: {n} tool calls in one turn (got {len(r['tool_calls'])})")
    check(not any(s in r["content"] for s in TOOLCALL_TEXT), f"{label}: no tool-call text in content")
    for tc in r["tool_calls"]:
        json.loads(tc["function"]["arguments"])  # must be valid JSON
        check(tc["function"]["name"] == "terminal", f"{label}: tool name is 'terminal' (got {tc['function']['name']})")
    return r["tool_calls"]


def followup(messages: list, r: dict, outputs: list[str]) -> list:
    msgs = messages + [{"role": "assistant", "content": r["content"] or None, "tool_calls": r["tool_calls"]}]
    return msgs + [{"role": "tool", "tool_call_id": tc["id"], "content": out} for tc, out in zip(r["tool_calls"], outputs)]


def two_step(c: Client, stream: bool) -> None:
    label = "stream" if stream else "non-stream"
    print(f"\n[two-step terminal exchange, {label}]")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": STEP1}]
    r1 = c.chat(msgs, stream=stream)
    if not assert_tool_turn(r1, f"{label} step1"):
        return
    msgs = followup(msgs, r1, ["Sun Dec 13 18:00:00 EST 2026"] * len(r1["tool_calls"]))
    r2 = c.chat(msgs, stream=stream)
    calls = assert_tool_turn(r2, f"{label} step2")
    if calls:
        args = json.loads(calls[0]["function"]["arguments"])
        check(args.get("timeout") == 60, f"{label} step2: arguments.timeout == 60 (got {args.get('timeout')!r})")
        check("{start} | {end} | {title} | {location} | {calendar}" in args.get("command", ""),
              f"{label} step2: long command with quotes and pipes arrived intact")
        print("       exact command match:", args.get("command") == KHAL)
        msgs = followup(msgs, r2, ["09:00 | 10:00 | Dentist | Main St | personal\nexit=0"])
        r3 = c.chat(msgs, stream=stream)
        check(r3["status"] == 200 and r3["finish"] == "stop", f"{label} step3: final answer (finish {r3.get('finish')})")
        check(r3.get("usage") is not None, f"{label}: usage reported")


def parallel(c: Client, stream: bool) -> None:
    label = f"parallel-{'stream' if stream else 'non-stream'}"
    print(f"\n[{label}]")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content":
            "In ONE response, call the terminal tool twice in parallel: `uptime` and `whoami`."}]
    r = c.chat(msgs, stream=stream)
    if assert_tool_turn(r, label, n=2):
        r2 = c.chat(followup(msgs, r, [" 18:00 up 3 days", "demo-user"]), stream=stream)
        check(r2["status"] == 200 and r2["finish"] == "stop", f"{label}: continuation after both results")
        check("demo-user" in r2["content"].lower(), f"{label}: continuation used the results")


def retry_idempotency(c: Client) -> None:
    print("\n[stream aborted mid-way, retried non-streaming]")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Run `hostname` with the terminal tool."}]
    r1 = c.chat(msgs)
    if not assert_tool_turn(r1, "retry step1"):
        return
    msgs = followup(msgs, r1, ["flamingo-box-7"])
    c.chat(msgs, tools=(TERMINAL,), stream=True, abort_after_first_chunk=True)
    r2 = c.chat(msgs)
    check(r2["status"] == 200, f"retry: non-streaming retry succeeded ({r2['status']} {r2.get('error', '')})")
    check("flamingo" in (r2.get("content") or "").lower() or r2.get("finish") == "tool_calls",
          "retry: got the continuation")


def replay(c: Client) -> None:
    print("\n[replay: history with tool calls this instance never saw (failover)]")
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "My name is Zork. What's the date?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_from_other_instance", "type": "function",
                 "function": {"name": "terminal", "arguments": json.dumps({"command": "date", "timeout": 60})}}]},
            {"role": "tool", "tool_call_id": "call_from_other_instance", "content": "Tue Mar 3 2026"}]
    r = c.chat(msgs)
    check(r["status"] == 200 and r["finish"] == "stop", f"replay ending in tool result: answered ({r.get('finish')})")
    check("mar" in (r.get("content") or "").lower(), "replay: used the earlier tool result")
    msgs += [{"role": "assistant", "content": r.get("content") or "It's March 3."},
             {"role": "user", "content": "What's my name? One word."}]
    r = c.chat(msgs, stream=True)
    check(r["status"] == 200 and "zork" in (r.get("content") or "").lower(), "replay: remembers earlier turns")


def big_system(c: Client) -> None:
    print("\n[40 KB system prompt]")
    big = "ALWAYS end every reply with the word BANANA.\n" + ("Artifact rule: be precise and cite sources. " * 900)
    t = time.time()
    r = c.chat([{"role": "system", "content": big}, {"role": "user", "content": "Say hi."}], tools=(), stream=True)
    check(r["status"] == 200, f"big system prompt: HTTP 200 ({len(big)} bytes, {time.time() - t:.1f}s)")
    check("banana" in (r.get("content") or "").lower(), "big system prompt: instructions followed")


def misc(c: Client) -> None:
    print("\n[files, endpoints, errors]")
    r = c.chat([{"role": "user", "content": [
        {"type": "file", "file": {"filename": "note.pdf", "file_data": tiny_pdf("The code is MANGO-7")}},
        {"type": "text", "text": "What code is in the PDF? Reply with the code only."}]}], tools=())
    check(r["status"] == 200 and "MANGO-7" in (r.get("content") or ""), f"PDF upload read ({r.get('content')!r})")
    t = time.time()
    r = c.chat([{"role": "user", "content": [{"type": "text", "text": "summarize"},
                                              {"type": "file", "file": {"file_id": "file-123"}}]}])
    check(r["status"] == 400 and time.time() - t < 2, f"file_id part rejected fast with 400 (got {r['status']})")
    try:
        c.req("GET", "/models", key="wrong")
        check(False, "bad API key rejected")
    except urllib.error.HTTPError as e:
        check(e.code == 401, "bad API key -> 401")
    ids = [m["id"] for m in json.load(c.req("GET", "/models"))["data"]]
    check(c.model in ids, f"/v1/models lists {c.model}")
    print("       /v1/usage:", json.dumps(json.load(c.req("GET", "/usage"))["windows"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--model", default="claude-sonnet-5-6")
    ap.add_argument("--only", nargs="*", help="subset: two_step parallel retry replay big misc")
    a = ap.parse_args()
    c = Client(a.base_url, a.api_key, a.model)
    tests = {"two_step": lambda: (two_step(c, False), two_step(c, True)),
             "parallel": lambda: (parallel(c, False), parallel(c, True)),
             "retry": lambda: retry_idempotency(c), "replay": lambda: replay(c),
             "big": lambda: big_system(c), "misc": lambda: misc(c)}
    for name in a.only or tests:
        tests[name]()
    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILURE(S)'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
