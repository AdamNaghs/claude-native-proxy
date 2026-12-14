"""HTTP layer: OpenAI-compatible chat completions over the session engine."""
from __future__ import annotations

import hmac
import json
import logging
import sys
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import convert as cv
from .config import settings
from .engine import Engine, EventLog

_STD = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        out = {"ts": round(r.created, 3), "level": r.levelname, "logger": r.name, "msg": r.getMessage()}
        out.update({k: v for k, v in r.__dict__.items() if k not in _STD})
        if r.exc_info:
            out["exc"] = self.formatException(r.exc_info)
        return json.dumps(out, default=str)


def setup_logging() -> None:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    logging.basicConfig(level=settings.log_level, handlers=[h], force=True)
    # our allowed_tools entries shadow can_use_tool on purpose; can_use_tool is only a backstop
    warnings.filterwarnings("ignore", message=".*can_use_tool will not be invoked.*")


log = logging.getLogger("proxy")
engine = Engine(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    if not settings.api_key:
        raise RuntimeError("API_KEY must be set")
    engine.start()
    yield
    await engine.stop()


app = FastAPI(lifespan=lifespan)


def error_response(e: cv.ProxyError) -> JSONResponse:
    headers = {"Retry-After": str(e.retry_after)} if e.retry_after else None
    return JSONResponse(e.body(), status_code=e.status, headers=headers)


@app.middleware("http")
async def auth(request: Request, call_next):
    if request.url.path != "/health":
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {settings.api_key}".encode()):
            return error_response(cv.ProxyError(401, "invalid API key", "authentication_error"))
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "pending_sessions": len(engine.suspended), "active": engine.active}


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {"object": "list", "data": [{"id": m, "object": "model", "created": 0, "owned_by": "anthropic"}
                                       for m in settings.models]}


@app.get("/v1/usage")
async def usage() -> dict[str, Any]:
    return {"windows": engine.quota.windows, "note": "last values observed in Claude Code rate-limit events"}


def _err_event(ev: dict[str, Any]) -> cv.ProxyError:
    return cv.ProxyError(ev["status"], ev["message"], ev.get("error_type", "api_error"), ev.get("retry_after"))


@app.post("/v1/chat/completions")
async def chat(request: Request):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.monotonic()
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise cv.bad_request("request body must be a JSON object")
        out: EventLog = await engine.submit(body, rid)
    except json.JSONDecodeError:
        return error_response(cv.bad_request("invalid JSON body"))
    except cv.ProxyError as e:
        log.info("request rejected", extra={"rid": rid, "status": e.status, "error": e.message})
        return error_response(e)

    model = body.get("model") or settings.default_model
    cid, created = cv.new_completion_id(), cv.now()

    def done_log(status: int, events: list[dict[str, Any]]) -> None:
        last = events[-1] if events else {}
        log.info("request done", extra={
            "rid": rid, "model": model, "stream": bool(body.get("stream")), "status": status,
            "finish_reason": last.get("finish_reason"), "error": last.get("message"),
            "tool_calls": sum(e["type"] == "tool_call" for e in events),
            "latency_ms": int((time.monotonic() - t0) * 1000)})

    if not body.get("stream"):
        events = await out.wait_finished()
        if events[-1]["type"] == "error":
            done_log(events[-1]["status"], events)
            return error_response(_err_event(events[-1]))
        out.delivered = True
        done_log(200, events)
        return JSONResponse(cv.completion_body(events, cid, model, created))

    # Hold the status line until the first event so quota/auth failures still get real status codes.
    first = await out.first()
    if first["type"] == "error":
        done_log(first["status"], [first])
        return error_response(_err_event(first))

    async def gen():
        seen: list[dict[str, Any]] = []
        async for ev in out.follow():
            for chunk in cv.sse_events([ev], cid, model, created, start=len(seen)):
                yield chunk
            seen.append(ev)
        if seen[-1]["type"] == "done":
            out.delivered = True
        done_log(200, seen)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def run() -> None:
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=settings.port, workers=1, log_config=None)


if __name__ == "__main__":
    run()
