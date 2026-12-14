"""Create N suspended sessions concurrently, then resume every one. Usage: stress_resume.py BASE KEY [N] [MODEL]"""
import concurrent.futures as cf
import json
import sys
import urllib.request

BASE, KEY = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
MODEL = sys.argv[4] if len(sys.argv) > 4 else "claude-haiku-5-5"
T = {"type": "function", "function": {"name": "terminal", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
BIG = "Artifact rule: be precise and cite sources. " * 900


def post(msgs):
    r = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(
        {"model": MODEL, "tools": [T], "messages": msgs}).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=300))["choices"][0]
    except urllib.error.HTTPError as e:
        return {"finish_reason": f"HTTP {e.code}: {e.read().decode()[:200]}"}


def convo(i):
    msgs = [{"role": "system", "content": BIG}, {"role": "user", "content": f"Run `echo {i}` with the terminal tool, then tell me what it printed."}]
    c = post(msgs)
    if c["finish_reason"] != "tool_calls":
        return f"{i}: step1 {c['finish_reason']}"
    m = c["message"]
    msgs += [m] + [{"role": "tool", "tool_call_id": tc["id"], "content": f"printed-{i}-ok"} for tc in m["tool_calls"]]
    c2 = post(msgs)
    ok = c2["finish_reason"] == "stop" and f"printed-{i}" in (c2["message"].get("content") or "")
    return f"{i}: {'ok' if ok else 'FAIL ' + str(c2['finish_reason'])}"


with cf.ThreadPoolExecutor(N) as ex:
    res = list(ex.map(convo, range(N)))
print("\n".join(res))
print("ALL OK" if all(r.endswith("ok") for r in res) else "FAILURES")
