# claude-native-proxy

An OpenAI-compatible `/v1/chat/completions` endpoint that serves a Claude subscription through the
Claude Agent SDK (which runs the real Claude Code CLI), with **native** tool calling.

It replaces `ttlequals0/claude-code-openai-wrapper` behind LiteLLM.

## How it differs from the text-based wrapper

The old wrapper put tool definitions in the system prompt, asked the model to write a fenced
```` ```tool_calls ```` JSON block, and parsed that text. When the JSON was slightly malformed, the
block reached the client as reply text with `finish_reason: "stop"` and the tool never ran.

Here, nothing is parsed from text:

- Each client tool is registered with the Agent SDK as an in-process MCP tool (`McpSdkServerConfig`
  backed by an `mcp` `Server`), using the client's JSON schema as is. Claude calls it through native
  tool use, so arguments arrive as structured objects.
- `tool_calls` are built from the assistant message's `tool_use` blocks: ids are the `tool_use` ids,
  arguments are the JSON-encoded input, and `finish_reason` is `"tool_calls"`. All parallel calls in a
  turn are returned together.
- The proxy does not check arguments against the schema. The client gets exactly what Claude produced,
  as with the OpenAI API.
- All built-in Claude Code tools are disabled (`tools=[]`, `permission_mode="dontAsk"`, a deny-all
  `can_use_tool` backstop, no settings/CLAUDE.md/MCP config loaded, tool search off). The model has no
  way to touch the container filesystem. `@path` mentions in client text are not expanded
  (`verbatim_prompts`).

### Suspend and resume

A tool turn does not end the Claude Code session. Each tool handler waits on its result while the
session stays open in a registry keyed by every tool_call_id of the turn. When the client's next
request ends with `role: "tool"` messages for exactly those ids, and the rest of the history matches
what the session has seen, the results are handed to the waiting handlers. Claude's continuation then
streams back in the new HTTP response, and it may contain more tool calls.

The CLI runs parallel tool calls one at a time (verified live), so results that arrive before their
handler is called are held until it is.

### Replay (no matching pending session)

When there is no pending session to resume, the proxy starts a fresh session and replays the
history. This covers: plain multi-turn chat, a container restart, an expired or evicted session,
failover from the other instance, and history the client compacted or edited.

The OpenAI history is converted into a Claude Code transcript (user text and images, assistant text,
real `tool_use` blocks, real `tool_result` blocks) and loaded through the SDK's `SessionStore` +
`resume`. Earlier tool calls stay native tool calls; they are not described in text.

**What a replay loses compared with an uninterrupted session:**

- **Thinking blocks** from earlier turns. Clients never have them, and their signatures can't be
  rebuilt. When a replay ends in tool results, thinking is **off** for that turn, because the API
  requires the signed thinking block of the tool-calling turn.
- **A short extra user turn.** When a replay ends in tool results, a user message `Continue.` follows
  them. Claude Code needs a user message to start a turn, and results sent after resume are treated
  as interrupted.
- **Prompt cache.** The first replayed turn reads the whole history uncached, which uses more
  subscription quota.
- **Odd tool_call ids.** Ids the Anthropic API would reject (outside `[A-Za-z0-9_-]`) are remapped
  inside the transcript. The client never sees the remapped ids.
- **Leading assistant messages.** A history that starts with an assistant message (a greeting) gets a
  stub `(conversation start)` user message in front.
- **Non-text tool results.** Tool message content is replayed as text only.
- **Malformed history arguments.** Tool-call arguments in the history that aren't valid JSON are
  replayed as `{"_raw": "<original string>"}`.

Replay depends on Claude Code's transcript format, which isn't a public contract, so
`claude-agent-sdk` is pinned in `pyproject.toml`. After upgrading it, run the integration test,
which includes replay cases.

### Duplicate and retried requests

Each turn's output goes to an append-only event log. HTTP responses read that log, and a client
disconnecting doesn't cancel the turn. A request identical to a turn that is still running, or that
finished without a client receiving all of it, attaches to the same log. This covers Hermes' "stream,
then retry without streaming" and LiteLLM retries: they get the same continuation, never a second
resume.

Once a turn was fully delivered, an identical request is treated as a regenerate and replays fresh,
so LibreChat's regenerate button works. The comparison ignores `stream` and sampling parameters.
Finished logs are kept for 5 minutes.

### Errors and status codes

The HTTP status is held back until the first token, so failures that happen before output still get
real status codes:

| Situation | Response |
|---|---|
| Subscription quota exhausted | `429`, `Retry-After` = seconds until the real reset (capped at 3600), body names the window and the reset time |
| Auth failure | `401` |
| Bad request, or file/PDF content | `400` (files: "send extracted text instead"), returned immediately |
| Unknown model | `404` |
| Request or idle timeout | `504` |
| Too many concurrent requests | `503` + `Retry-After` |

An error after streaming has started is sent as an SSE `{"error": ...}` event followed by
`data: [DONE]`. It never appears as assistant text.

## Endpoints

- `POST /v1/chat/completions`: streaming (SSE) and non-streaming. `temperature`, `top_p` and the
  like are accepted and ignored.
- `GET /v1/models`
- `GET /health`: no auth, no upstream call.
- `GET /v1/usage`: last observed quota windows (status, utilization, reset time), taken from Claude
  Code rate-limit events. It's empty until the first request.

Everything except `/health` requires `Authorization: Bearer $API_KEY`.

## Configuration

| Variable | Default | |
|---|---|---|
| `API_KEY` | required | Bearer key clients must send |
| `CLAUDE_CODE_OAUTH_TOKEN` | required in Docker | from `claude setup-token`; one per subscription/instance |
| `PORT` | `8000` | |
| `MODELS` | `claude-fable-5-2,claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5` | allowed model ids |
| `DEFAULT_MODEL` | `claude-sonnet-5-5` | used when a request has no `model` |
| `REQUEST_TIMEOUT_SECONDS` | `600` | hard cap per request |
| `IDLE_TIMEOUT_SECONDS` | `120` | no output from Claude for this long → 504 |
| `PENDING_TTL_SECONDS` | `600` | how long a suspended session waits for tool results |
| `MAX_PENDING_SESSIONS` | `32` | when exceeded, the oldest suspended session is evicted (it replays later) |
| `MAX_CONCURRENT_REQUESTS` | `8` | turns generating at once |
| `LOG_LEVEL` | `INFO` | |

### Memory

Every open session is one Claude Code process. Measured in the Debian image: **~30 MB private memory
per suspended session**. That was the same with ~61k tokens of context. The ~120 MB CLI binary image
is shared between processes. With 12 sessions pending, the container peaked at 429 MB.

At `MAX_PENDING_SESSIONS=32` plus 8 active turns, an instance stays well under its 2 GB `mem_limit`,
so two instances fit comfortably on a 16 GB LXC shared with other services.

## Setup

1. On any machine with Claude Code, run `claude setup-token` once per subscription.
2. Create `claude-native.env` and `claude-native-2.env` from `claude-native.env.example`, with the
   same `API_KEY` and each subscription's token.
3. Add the two services from `docker-compose.example.yml` to the stack. No ports are published;
   LiteLLM reaches them over the compose network.
4. `docker compose up -d --build claude-native claude-native-2`

The image runs a single uvicorn worker, because the session registry lives in process memory. Each
session gets its own temp directory (and, with token auth, its own Claude config directory), deleted
when the session ends.

## LiteLLM config change

Only `api_base` changes. Point the existing entries at the new containers:

```yaml
model_list:
  - model_name: claude-opus
    litellm_params:
      model: custom_openai/claude-opus-5-5
      api_base: http://claude-native:8000/v1      # was the old wrapper container
      api_key: os.environ/CLAUDE_NATIVE_API_KEY
    model_info: {priority: 1}   # keep your existing priority/order settings
  - model_name: claude-opus
    litellm_params:
      model: custom_openai/claude-opus-5-5
      api_base: http://claude-native-2:8000/v1
      api_key: os.environ/CLAUDE_NATIVE_API_KEY
```

Failover works because quota exhaustion returns a real `429` with `Retry-After`. A tool-result request
that fails over to the other instance takes the replay path there.

## Tests

```bash
pip install -e ".[test]"
pytest                      # unit tests: conversion, tool mapping, SSE, engine/registry with a fake CLI, HTTP
python scripts/integration_test.py --base-url http://claude-native:8000/v1 --api-key "$API_KEY" --model claude-opus-5-5
python scripts/stress_resume.py http://claude-native:8000/v1 "$API_KEY" 16   # 16 concurrent suspend/resume cycles
```

The integration test covers:
- a two-step `terminal` exchange (streaming and non-streaming), ending in the long khal command with
  `"timeout": 60`
- two parallel tool calls in one turn
- a streaming request aborted mid-way and retried without streaming
- replay of history from another instance
- a 40 KB system prompt
- PDF rejection, plus the auth, models and usage endpoints

## Logs

JSON lines on stdout with request id, model, tool count, pending hits and misses (with the reason),
session start/replay, latency, status and errors.
