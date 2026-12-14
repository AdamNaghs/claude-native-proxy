import json
import os

os.environ.setdefault("API_KEY", "test-key")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.engine import EventLog  # noqa: E402

H = {"Authorization": "Bearer " + os.environ["API_KEY"]}


def scripted(events):
    async def submit(body, rid):
        log = EventLog()
        for ev in events:
            await log.add(ev)
        return log
    return submit


@pytest.fixture
def client(monkeypatch):
    with TestClient(main.app) as c:
        yield c


def test_auth_and_health(client):
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    ids = [m["id"] for m in client.get("/v1/models", headers=H).json()["data"]]
    assert "claude-opus-5-5" in ids


def test_stream_tool_calls(client, monkeypatch):
    monkeypatch.setattr(main.engine, "submit", scripted([
        {"type": "tool_call", "index": 0, "id": "toolu_1", "name": "terminal", "arguments": '{"timeout": 60}'},
        {"type": "done", "finish_reason": "tool_calls", "usage": {"input_tokens": 1, "output_tokens": 2}}]))
    r = client.post("/v1/chat/completions", headers=H, json={"model": "claude-opus-5-5", "stream": True,
                                                              "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    lines = [l for l in r.text.split("\n\n") if l]
    assert lines[-1] == "data: [DONE]"
    first = json.loads(lines[0][6:])["choices"][0]["delta"]
    assert first["role"] == "assistant" and first["tool_calls"][0]["index"] == 0
    assert json.loads(lines[-2][6:])["choices"][0]["finish_reason"] == "tool_calls"


def test_quota_error_before_first_token_is_429(client, monkeypatch):
    monkeypatch.setattr(main.engine, "submit", scripted([
        {"type": "error", "status": 429, "message": "limit; resets at X", "error_type": "rate_limit_error",
         "retry_after": 1234}]))
    for stream in (True, False):
        r = client.post("/v1/chat/completions", headers=H, json={"stream": stream, "messages": []})
        assert r.status_code == 429 and r.headers["retry-after"] == "1234"
        assert "resets at" in r.json()["error"]["message"]


def test_bad_request_is_400(client):
    r = client.post("/v1/chat/completions", headers=H, json={"model": "claude-opus-5-5", "messages": [
        {"role": "user", "content": [{"type": "file", "file": {}}]}]})
    assert r.status_code == 400 and "extracted text" in r.json()["error"]["message"]
