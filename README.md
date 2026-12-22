# claude-native-proxy

An OpenAI-compatible `/v1/chat/completions` server that serves your Claude subscription (Pro/Max)
through the [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python), with
**native** tool calling.

Any OpenAI-compatible client can use it: agent frameworks, chat UIs, or a router such as
[LiteLLM](https://github.com/BerriAI/litellm). Authentication goes through the real Claude Code CLI
that the SDK bundles. Your OAuth token is never used for direct API calls.

> Built for single-user personal use: you, your own Claude subscription(s), and your own clients.
> That keeps it within Anthropic's terms, which limit subscriptions to individual use. Don't share
> access, expose it to other people, or offer it as a service. Usage limits apply as normal.

## Why native tool calling matters

Many OpenAI-compatible wrappers around Claude Code implement function calling in text: they put
tool definitions in the system prompt, ask the model to write tool calls as JSON in a fenced block,
and parse that text. When the model writes slightly malformed JSON (easy to do with a long shell
command full of quotes and pipes), the parse fails. The block then reaches the client as plain reply
text with `finish_reason: "stop"`, and the tool never runs.

This proxy parses nothing from text:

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
  way to touch the host or container filesystem. `@path` mentions in client text are not expanded
  (`verbatim_prompts`).

## Quick start

### Docker (recommended)

```bash
claude setup-token                                  # on any machine with Claude Code; prints a long-lived token
cp claude-native.env.example claude-native.env      # set API_KEY and CLAUDE_CODE_OAUTH_TOKEN
docker build -t claude-native-proxy .
docker run -d --name claude-native --env-file claude-native.env -p 8000:8000 claude-native-proxy
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "claude-sonnet-5-6", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Without Docker

```bash
pip install .
API_KEY=change-me python -m app.main
```

If `CLAUDE_CODE_OAUTH_TOKEN` is not set, the bundled CLI uses the machine's existing `claude auth
login`.

## How it works

### Suspend and resume

A tool turn does not end the Claude Code session. Each tool handler waits on its result while the
session stays open in a registry keyed by every tool_call_id of the turn. When the client's next
request ends with `role: "tool"` messages for exactly those ids, and the rest of the history matches
what the session has seen, the results are handed to the waiting handlers. Claude's continuation then
streams back in the new HTTP response, and it may contain more tool calls.

The CLI runs parallel tool calls one at a time, so results that arrive before their handler is called
are held until it is.

Tool results can carry images (`image_url` parts in a `role: "tool"` message); they reach Claude as
images. A resumed tool call can return only text and inline (`data:` URL) images, so a tool result
with a URL image or a PDF takes the replay path instead. So does a single tool result over 500,000
characters of text: Claude Code's ceiling for an inline tool result. Above it, Claude Code saves the
result to a file, and the model has no tool to read that file. Replay puts the result straight into
the transcript. Some clients add a user message right after the tool results: LibreChat puts a loaded skill's
text there, Pi puts tool-result images and messages typed mid-turn there. That still resumes the
session: the message is queued into the running turn before the results go back, and Claude Code
delivers it the way it delivers a message typed mid-turn ("The user sent a new message while you were
working: …"), images included.

### Replay (no matching pending session)

When there is no pending session to resume, the proxy starts a fresh session and replays the
history. This covers: plain multi-turn chat, a restart, an expired or evicted session, a request
routed to a different instance, and history the client compacted or edited.

The OpenAI history is converted into a Claude Code transcript (user text and images, assistant text,
real `tool_use` blocks, real `tool_result` blocks) and loaded through the SDK's `SessionStore` +
`resume`. Earlier tool calls stay native tool calls; they are not described in text.

**What a replay loses compared with an uninterrupted session:**

- **Thinking blocks** from earlier turns. Clients never have them, and their signatures can't be
  rebuilt. When a replay ends in tool results, thinking is **off** for that turn, because the API
  requires the signed thinking block of the tool-calling turn.
- **A short extra user turn.** When a replay ends in tool results, the results go into the
  transcript and a short user message follows them ("Your tool calls above have completed…
  Continue from where you left off."). Claude Code needs a user message to start a turn, and
  results sent after resume are treated as interrupted. On resume, Claude Code also puts a
  synthetic assistant line ("No response requested.") between the results and that message, so
  the message tells Claude that line was inserted automatically and not to mention it.
- **Nothing on the prompt cache, in practice.** Claude Code sets its own cache breakpoints, and a
  replayed history matches what was cached before: a second fresh-session replay of a ~28k-token
  conversation read 27,270 tokens from cache. Only the first time a history is seen is it written.
- **Odd tool_call ids.** Ids the Anthropic API would reject (outside `[A-Za-z0-9_-]`) are remapped
  inside the transcript. The client never sees the remapped ids.
- **Leading assistant messages.** A history that starts with an assistant message (a greeting) gets a
  stub `(conversation start)` user message in front.
- **Malformed history arguments.** Tool-call arguments in the history that aren't valid JSON are
  replayed as `{"_raw": "<original string>"}`.

Replay depends on Claude Code's transcript format, which isn't a public contract, so
`claude-agent-sdk` is pinned in `pyproject.toml`. After upgrading it, run the integration test,
which includes replay cases.

### Duplicate and retried requests

Each turn's output goes to an append-only event log. HTTP responses read that log, and a client
disconnecting doesn't cancel the turn. A request identical to a turn that is still running, or that
finished without a client receiving all of it, attaches to the same log. This covers clients that
stream first and retry without streaming on error, and retries by a router in front of the proxy:
they get the same continuation, never a second resume.

Once a turn was fully delivered, an identical request is treated as a regenerate and replays fresh,
so chat UIs' regenerate buttons work. The comparison ignores `stream` and sampling parameters.
Finished logs are kept for 5 minutes.

### Errors and status codes

The HTTP status is held back until the first token, so failures that happen before output still get
real status codes:

| Situation | Response |
|---|---|
| Subscription quota exhausted | `429`, `Retry-After` = seconds until the real reset (capped at 3600), body names the window and the reset time |
| Auth failure | `401` |
| Bad request (including a file part that isn't a PDF `data:` URL) | `400`, returned immediately |
| Unknown model | `404` |
| Request or idle timeout | `504` |
| Too many concurrent requests | `503` + `Retry-After` |

An error after streaming has started is sent as an SSE `{"error": ...}` event followed by
`data: [DONE]`. It never appears as assistant text.

## Endpoints

- `POST /v1/chat/completions`: streaming (SSE) and non-streaming. Images in `image_url` parts (data or
  http(s) URLs) are passed as native image blocks, and PDFs (`file` / `input_file` parts with a
  `data:application/pdf` URL in `file_data`) as native document blocks. `file_id` references aren't
  supported. Tools other than `type: "function"` (such as LibreChat's provider web-search switch,
  `{"type": "web_search"}`) are dropped and logged, so Claude never runs a server-side tool like
  Anthropic's web search; search tools the client runs itself work normally. `temperature`, `top_p`
  and the like are accepted and ignored.
- `GET /v1/models`
- `GET /health`: no auth, no upstream call.
- `GET /v1/usage`: last observed quota windows (status, utilization, reset time), taken from Claude
  Code rate-limit events. It's empty until the first request.

Everything except `/health` requires `Authorization: Bearer $API_KEY`.

### Thinking, effort and usage

- **Effort / thinking level.** Any of these sets Claude Code's effort for the turn:
  `reasoning_effort` (OpenAI), `reasoning.effort` (OpenRouter style), `output_config.effort`, or an
  Anthropic `thinking` object (what LiteLLM forwards from `/v1/messages`). Levels: `low`, `medium`,
  `high`, `xhigh`, `max`. `none`, `minimal` or `thinking: {"type": "disabled"}` ask for thinking off
  at `low` effort; models with always-on thinking (Opus and Sonnet 5.6) can't turn it off, so they
  think at `low`. A `thinking.budget_tokens` value maps to a level: ≤1024 low, ≤2048 medium, ≤16384
  high, more is max. Without any of these, Claude Code's default applies (or `CLAUDE_CODE_EFFORT_LEVEL`
  if set in the container's environment). Unknown levels get a 400.
- **Thinking text.** Thinking is adaptive with summaries, streamed as `reasoning_content` deltas (and
  `message.reasoning_content` when not streaming). LiteLLM turns these into thinking blocks on
  `/v1/messages`. Clients that don't know the field ignore it.
- **Usage.** `prompt_tokens` includes cached tokens, as in OpenAI's format. The cache split is in
  `prompt_tokens_details.cached_tokens` / `cache_write_tokens`, and in `cache_read_input_tokens` /
  `cache_creation_input_tokens`. Thinking tokens are in `completion_tokens_details.reasoning_tokens`.
- **Not forwarded:** a client's `cache_control` marks and `anthropic-beta` headers. Claude Code sets
  its own breakpoints and betas, and caching works without them (see the replay notes).

### What Claude Code adds to the request

The request Claude sees is built by Claude Code, and it adds a few things to yours:

- A first system block, "You are a Claude agent, built on Anthropic's Claude Agent SDK.", followed by
  your system prompt. This identifies the SDK client and isn't removable without misreporting the
  client.
- Context reminders: an environment block (working directory, OS, shell), the model name and date,
  and the signed-in account's email. The working directory is a fixed empty folder (`<tmp>/cnp-work`)
  so this block is identical across sessions. The total-tokens reminder is turned off.
- Your tool names are prefixed `mcp__client__` on the wire (MCP naming); the prefix is removed in
  responses.

No other tools or instructions are added: Claude Code's built-in tools, CLAUDE.md files, memory and
settings files are all off.

## Configuration

| Variable | Default | |
|---|---|---|
| `API_KEY` | required | Bearer key clients must send |
| `CLAUDE_CODE_OAUTH_TOKEN` | required in Docker | from `claude setup-token`; one per subscription/instance |
| `PORT` | `8000` | |
| `MODELS` | `claude-fable-5-2,claude-opus-5-6,claude-sonnet-5-6,claude-haiku-5-5,claude-opus-5-5,claude-sonnet-5-5` | allowed model ids |
| `DEFAULT_MODEL` | `claude-sonnet-5-6` | used when a request has no `model` |
| `REQUEST_TIMEOUT_SECONDS` | `600` | hard cap per request |
| `IDLE_TIMEOUT_SECONDS` | `120` | no output from Claude for this long → 504 |
| `PENDING_TTL_SECONDS` | `600` | how long a suspended session waits for tool results |
| `MAX_PENDING_SESSIONS` | `32` | when exceeded, the oldest suspended session is evicted (it replays later) |
| `MAX_CONCURRENT_REQUESTS` | `8` | turns generating at once |
| `LOG_LEVEL` | `INFO` | |

The server runs a single uvicorn worker, because the session registry lives in process memory. To
scale, run more instances (see below) rather than more workers. Each session gets its own temp
directory for its system prompt (and, with token auth, its own Claude config directory), deleted
when the session ends. All sessions share one empty working directory.

### Memory

Every open session is one Claude Code process. Measured in the Docker image: **~30 MB private memory
per suspended session**. That was the same with ~61k tokens of context. The ~120 MB CLI binary image
is shared between processes.

With the defaults (32 pending + 8 active), an instance stays well under a 2 GB memory limit. Lower
`MAX_PENDING_SESSIONS` on small hosts.

## Multiple subscriptions and failover

Run one instance per subscription, each with its own `CLAUDE_CODE_OAUTH_TOKEN`.
`docker-compose.example.yml` shows two instances on a compose network with no published ports.

Because quota exhaustion returns a real `429` with `Retry-After`, a router can fail over to the next
instance. A tool-result request that lands on an instance that never saw the conversation takes the
replay path there and works normally.

### Using with LiteLLM

Point a `custom_openai/` model at each instance and use your usual priority/fallback settings:

```yaml
model_list:
  - model_name: claude-opus
    litellm_params:
      model: custom_openai/claude-opus-5-6
      api_base: http://claude-native:8000/v1
      api_key: os.environ/CLAUDE_NATIVE_API_KEY
      allowed_openai_params: ["reasoning_effort", "thinking"]
  - model_name: claude-opus
    litellm_params:
      model: custom_openai/claude-opus-5-6
      api_base: http://claude-native-2:8000/v1
      api_key: os.environ/CLAUDE_NATIVE_API_KEY
      allowed_openai_params: ["reasoning_effort", "thinking"]
```

`allowed_openai_params` is needed for thinking levels: without it LiteLLM rejects `reasoning_effort`
(and `thinking` from `/v1/messages`) for `custom_openai` models.

LiteLLM bridges its Responses API to `/v1/chat/completions`, which is all this server implements.
When migrating from another OpenAI-compatible Claude wrapper, usually only `api_base` changes.

## Client setup

Hermes, LibreChat, Pi and Pi Roam run their own skills, plugins and MCP servers on the client side.
Claude sees each skill as text plus ordinary function tools, and the client runs those tools on your
machine. So skills and plugins work through this proxy as they do with any other provider. Claude
Code's own skills and built-in tools stay off in the proxy on purpose: they would act on the
container's empty working folder, not your files, and give Claude a second set of tools to choose
from.

To use skills you wrote for Claude Code, point the client at the folder they're in (for example
`~/.claude/skills`). These clients read the same `SKILL.md` format.

The same numbers apply to every client: the models run with a **1,000,000-token** context window and
up to **128,000** output tokens. Thinking levels go through as `reasoning_effort` (`low` to `max`).

### Hermes Agent

Add the LiteLLM endpoint as a custom OpenAI-compatible provider, then set these in Hermes' config:
- **Context length:** 1,000,000. Hermes guesses from the model id, and an alias without the version
  in it (`claude-opus`) is guessed at 200K.
- **Vision:** mark the models as supporting vision. Otherwise Hermes describes images with another
  model instead of sending them.
- **Pricing:** leave it unset. With pricing known, Hermes sends cache keep-alive requests, and each
  one would be a full Claude Code run.
- **Skills:** nothing to change. To include Claude Code skills, add their folder to
  `skills.external_dirs`.

Hermes' `cache_control` marks are accepted and ignored; Claude Code places its own.

### LibreChat

Add the LiteLLM endpoint under `endpoints.custom` with the real model ids:
- Don't set `defaultParamsEndpoint: anthropic`: it switches LibreChat to Anthropic-style requests.
- Thinking shows up as reasoning, read from `reasoning_content`.
- Set the token config's context to 1,000,000 so summarization starts at the right point.
- Uploaded PDFs work. Images returned by MCP tools are sent to a custom endpoint only when you allow
  image types for it in `fileConfig`.
- Web search: use LibreChat's own Web Search or an MCP search server. Its provider web-search
  switch sends a non-function tool, which this proxy drops.
- Skills, MCP servers and agent tools need nothing extra. Skill scripts need LibreChat's Code
  Interpreter, as with any provider.

### Pi and Pi Roam

Add a provider to Pi's `models.json` (Pi Roam: Settings → Model provider → Compatible endpoint) that
uses the Chat Completions API:

```json
{"providers": {"claude-proxy": {
  "baseUrl": "http://litellm:4000/v1", "api": "openai-completions", "apiKey": "<your LiteLLM key>",
  "compat": {"supportsStore": false},
  "models": [{"id": "claude-sonnet-5-6", "reasoning": true, "input": ["text", "image"],
              "contextWindow": 1000000, "maxTokens": 128000,
              "thinkingLevelMap": {"xhigh": "xhigh", "max": "max"}}]}}}
```

- Don't add `promptCache` to these models. Pi then keeps the cache warm by re-sending the last
  request, and each of those would be a full Claude Code run.
- Pi's mid-turn messages and tool-result images arrive in the running turn (see Suspend and resume).
- Skills: add `~/.claude/skills` to Pi's `skills` setting to include Claude Code skills; Pi Roam reads
  `~/.agents/skills`.

## Tests

```bash
pip install -e ".[test]"
pytest                      # unit tests: conversion, tool mapping, SSE, engine/registry with a fake CLI, HTTP
python scripts/integration_test.py --base-url http://localhost:8000/v1 --api-key "$API_KEY" --model claude-sonnet-5-6
python scripts/stress_resume.py http://localhost:8000/v1 "$API_KEY" 16   # 16 concurrent suspend/resume cycles
```

The integration test runs against a live instance and uses your subscription quota. It covers:
- a two-step `terminal` tool exchange (streaming and non-streaming), ending in a long shell command
  with quotes, pipes and `"timeout": 60`
- two parallel tool calls in one turn
- a streaming request aborted mid-way and retried without streaming
- replay of history from another instance
- a 40 KB system prompt
- a PDF upload, a rejected `file_id` part, plus the auth, models and usage endpoints

## Logs

JSON lines on stdout with request id, model, tool count, pending hits and misses (with the reason),
session start/replay, latency, status and errors.
