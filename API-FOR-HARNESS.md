# kv-server: contract for the Go client (`github.com/damz/harness`)

One process serves one model (Inkling-2-Mini). A conversation is a **session**: the server keeps its
messages, its token stream and its KV state. The client owns the lifecycle of that state. Reference:
`README.md`, `openapi.json`. This file is what a client author needs.

JSON in and out, `Content-Type: application/json`, bodies up to 64 MiB (`--max-body-mb`; beyond: 413 `payload_too_large`), at most 65,536 messages per request, no authentication. Every error is
`{"error": {"code", "message", "details": [{"field", "code", "message"}]}}`.

## Endpoints

| request | use |
|---|---|
| `PUT /sessions` body `{}` or `{"context_tokens": N}` | create a session; 201 with the session, `Location`, `ETag` |
| `GET /sessions` | every session: `id`, `etag`, `tier`, `kv_tokens`, `n_tokens`, `context_tokens`, `busy`, ... |
| `GET /sessions/{id}` | one session with its `messages` and its `history` of transitions |
| `POST /sessions/{id}/continuation` | one turn: new messages in, the assistant's reply out (JSON or a stream) |
| `PATCH /sessions/{id}` body `{"tier": ...}` and/or `{"context_tokens": N}` | move the KV state, resize the context |
| `DELETE /sessions/{id}/continuation` | cancel the turns of the session; 200 with the session and its etag once they have ended; 409 `not_generating` |
| `DELETE /sessions/{id}` | end of the conversation; cancels a generation in progress; 204 |
| `GET /stats` | sessions per tier, memory in use, queue, cache hit rate, throughput |
| `GET /health` | `{"status": "ok"}` |

## The rule: the server never manages the KV state for you

A continuation does exactly one thing: it appends messages and generates. It never loads a state,
never grows a context, never evicts another session. When it cannot run, it fails with a 409 that
changes nothing and says which call to make:

| 409 code | meaning | the client's move |
|---|---|---|
| `not_resident` | the session's state is in `memory`, `disk` or `none` (`details[0].code` is the tier) | `PATCH {"tier": "vram"}`, then repeat |
| `context_full` | prompt + `max_tokens` + 16 does not fit (`details[0].message` is the number of tokens needed) | `PATCH {"context_tokens": N}` with N at least that number, or lower `max_tokens`, or compact |
| `vram_full` | no room for a context (a first turn, `PATCH vram`, a resize) | park or delete another session (`PATCH {"tier": "memory"}` or `"disk"`), then repeat |
| `memory_full`, `disk_full` | `PATCH memory` / `PATCH disk` beyond `--memory-budget-mb` / `--disk-budget-mb` | move or delete another session |
| `session_busy` | `PATCH` while the session generates | wait (`Retry-After`), or cancel the turn |
| `context_too_small` | `PATCH context_tokens` below what the session holds | |
| `state_lost` | `PATCH memory` found a damaged state file; the session is now in tier `none` | `PATCH {"tier": "vram"}` rebuilds the state from the stored tokens |

Tiers: `vram` (a live context, ready to continue), `memory` (the serialized state in host RAM), `disk`
(the state in a file), `none` (no state: only `PATCH vram` helps, and it processes every token again).
A session that never had a turn is in `vram` without a context; its first continuation creates the
context (`vram_full` is possible there).

The server changes a tier on its own in exactly these cases, each recorded in `history`:

- graceful shutdown (`SIGTERM`): every state is written to disk; after the restart every session is
  in `disk` and nothing returns to VRAM until the client asks (`event: shutdown`);
- a crash: states that were in VRAM or RAM are gone, the sessions are in `none` (`event: startup`);
- a turn cancelled while its prompt was being processed, on a server started with
  `--canonical-state off`: the context cannot be rolled back and is released (`event: state_lost`).
  With the default (`on`) the context is restored and nothing changes.

`history` (in `GET /sessions/{id}`) is the last 32 transitions:
`{"at", "event": created|moved|resized|shutdown|startup|engine_changed|state_lost, "from", "to", "kv_tokens", "context_tokens", "detail"}`.
`detail` of a move to `vram` is `state loaded` or `rebuilt from the tokens`.

### Costs, to plan with

Measured figures are in `results/kv-server.md`. Orders of magnitude: a context of 8,192 tokens costs
about 0.4 GiB of VRAM on each GPU, of 24,576 tokens about 0.9 GiB; a state is 164 MiB plus 32 KiB per
token; `PATCH vram` from memory or disk takes about one second for a few thousand tokens; rebuilding from
tokens costs what the prompt cost.

Speed on 2 x RTX A4000, default flags: prompt processing 500 to 530 tok/s (a tool result of 2,000
tokens takes 4 s before the first token); decoding 58 tok/s for one session, and the same total
shared between the sessions that generate at once (28 each for two, 14 each for four). The first
token of a turn that adds a short message comes after 0.4 s at 4,000 tokens of history and 0.8 s at
18,000. A turn after tool results reuses the whole history from the KV state (534 of 556 prompt tokens
in the test with two tools).

## A turn

```
POST /sessions/{id}/continuation
{"etag": "<the session's etag>",
 "messages": [{"role": "user", "content": "..."}],
 "max_tokens": 512, "stream": true,
 "temperature": 0, "top_p": 1, "top_k": 40, "min_p": 0, "seed": 0,
 "frequency_penalty": 0, "presence_penalty": 0, "stop": ["..."],
 "tools": [{"name": "...", "description": "...", "parameters": {<JSON schema>}}],
 "tool_choice": "auto", "parallel_tool_calls": true}
```

Only `messages` is required besides the etag. Unknown members are a 422. `temperature` 0 is greedy and
the default. Headers: `If-Match: "<etag>"` may replace the `etag` member; `X-Priority: low|normal|high`;
`X-Request-Id` (echoed, and in the server's log lines).

**Etag.** Every turn carries the etag the client last saw. A mismatch is 412 and changes nothing; no
etag is 428. The etag is a function of the messages only: lowercase hex SHA-256 of
`"kvstore-etag-v1"` followed, for each message, by `u64_be(len(c))` and `c`, where `c` is the compact
JSON of the message with keys sorted bytewise. The client can compute it. The stored messages are the
request's messages exactly as sent (unknown members included) and the server's replies exactly as
returned, so a history round-trips: sending the same messages to a new session gives the same etags.

**Messages.** `{"role": "system"|"user"|"assistant"|"tool", "content": string | [{"type": "text", "text": ...}]}`.
An assistant message may carry `reasoning_content` and
`tool_calls: [{"id", "type": "function", "function": {"name", "arguments": "<JSON as a string>"}}]`
(`content` may then be `null`); a tool result is `{"role": "tool", "tool_call_id": "<id>", "content": "..."}`.

**Response without stream** (200, `ETag` header):

```
{"etag": "<new etag>",
 "message": {"role": "assistant", "content": "...", "reasoning_content": "...", "tool_calls": [...]},
 "usage": {"prompt_tokens": 1531, "generation_tokens": 32, "reasoning_tokens": 21, "total_tokens": 1563, "cached_tokens": 1500},
 "tier": "vram", "kv_tokens": 1562, "context_tokens": 8192,
 "diagnostics": {"state_source": "moved", "cached_tokens": 1500, "prefix_mismatch": false,
                 "stop_reason": "stop", "malformed_tool_calls": [], "unparsed": false,
                 "timings_ms": {"queue": 0.1, "seat": 210.4, "prefill": 320.9, "generate": 1180.9, "total": 1181.3}}}
```

`reasoning_content` and `tool_calls` are absent when empty. `usage.reasoning_tokens` is the part of
`generation_tokens` that is thinking: the tokens inside the thinking blocks, without the two markers
of a block; the rest is the answer, the tool calls and the markers. `usage.cached_tokens` is the number of
prompt tokens the KV state already covered. `stop_reason`: `stop` (the model ended its turn, or a stop
string), `length` (`max_tokens`), `tool_calls`, `cancelled`. `timings_ms` are cumulative from the
arrival of the request; `prefill` is the time to the first token.

**Stream** (`"stream": true`): `text/event-stream`, each event `event: <name>` + `data: <json>`.

| event | data | when |
|---|---|---|
| `start` | `{"session", "state_source", "prompt_tokens", "cached_tokens", "tier", "context_tokens"}` | the preconditions hold; before the prompt is processed |
| `delta` | `{"reasoning_content": "..."}` or `{"content": "..."}` | text the model wrote; thinking comes first |
| `tool_call` | `{"index", "id", "name"}` | the model began a call |
| `tool_call_delta` | `{"index", "arguments": "<fragment>"}` | the next piece of its JSON arguments |
| `tool_call_done` | `{"index", "id", "name", "arguments", "valid"}` | the call is complete |
| `done` | the response body above | the reply is committed; the last event |
| `error` | an error object | the turn failed after `start`; the last event |

A refusal before the turn starts (404, 409, 412, 422, 428, 429, 503) is an ordinary JSON error
response, never a stream. `done.message` is the authority: the deltas add up to it.

**Tools.** `tools` are rendered with the model's own chat template, at the start of the prompt. They
are therefore part of the prompt: send the same list on every turn of a session. A turn whose list
differs from the previous turn's processes the whole conversation again (`prefix_mismatch: true`,
`cached_tokens: 0`); it is correct, only slow. The reply's calls have ids `call_<24 hex>`; send one
`tool` message per call in the next continuation. That turn processes only the results:
`cached_tokens` equals the session's `kv_tokens` before it. `tool_choice`: `auto`, `none`, `required`.
`parallel_tool_calls: false` limits a reply to one call.

A call whose arguments are not a JSON object (a reply cut by `max_tokens`, or a model error) is
returned as the model wrote it, never dropped: its index is in `diagnostics.malformed_tool_calls`, and
`tool_call_done.valid` is false. Do not execute it. `diagnostics.unparsed: true` means the model's
output could not be read by its parser at all; `content` is then its raw text.

**Stop strings** apply to the answer text only, not to thinking and not to tool calls. The answer ends
before the string; `stop_reason` is `stop`.

**Cancellation.** Generation stops within one token. Two ways:

- `DELETE /sessions/{id}/continuation` from any connection. It answers when the turn has ended, with
  the session: `etag`, `messages`, `last_stop_reason`. The stream of the cancelled turn, when it is
  still open, ends with its `done` event (`diagnostics.stop_reason: "cancelled"`, the same `etag`).
  This is the way to cancel and keep going: both answers give the etag to continue from.
- Close the HTTP connection of the turn (streamed or not). No end event reaches the client.

What the session holds afterwards:

- At least one token was generated: the request's messages and the partial reply are committed. The
  etag advances and covers the partial reply, `last_stop_reason` is `cancelled`, the session stays in
  `vram`, and a continuation with that etag goes on after the partial reply (all of it cached).
- No token was generated yet: nothing is committed; etag and messages are unchanged.

A client that never saw the end of its turn (closed connection, lost network, its own crash) does
`GET /sessions/{id}`: `busy` false means that the turn has ended; `etag` and `messages` are what the
session holds; `last_stop_reason` says how the last reply ended (`cancelled`: it is partial). When
`busy` is still true, `DELETE /sessions/{id}/continuation` ends the turn and returns the same data.

`DELETE` on a generating session cancels and deletes. A server shutdown gives turns in flight
`--shutdown-grace` seconds (10), then cancels them the same way; streams end with `done`.

**One turn at a time per session.** A second continuation for a generating session waits for the first
and then fails with 412, because the etag moved.

## Concurrency, queue, capacity signals

- Up to `--max-active` (4) turns are evaluated at once, the others wait in arrival order within
  their priority. A turn whose prompt is long is processed in chunks between the tokens of the
  others, so no stream stalls for a whole prompt.
- 429 `queue_full` (more than `--max-queue` waiting) and 503 `overloaded` (waited longer than
  `--queue-timeout`) and 503 `shutting_down` carry `Retry-After` in seconds, and so do 409 `vram_full`, `memory_full`, `disk_full` and `session_busy` (1 second: another client's call, or the end of the turn, lifts them). These, and the 409s
  of the table above after the stated move, are the retryable errors.
- `GET /stats`: `turns.active`, `turns.queued`, `limits`, `sessions.by_tier`,
  `memory.vram_free_bytes`, `memory.vram_contexts_bytes`, `memory.ram_states_bytes`,
  `memory.disk_states_bytes`, `tokens.cache_hit_rate`, `throughput`, `states_lost`.
- A reply at temperature 0 does not depend on what else runs or where the state was parked when the
  server runs with `--fused-visit off` (13 to 16 % slower decoding) and the default
  `--canonical-state on`. With the default kernels a reply can differ between two runs of the same
  conversation. `--batching on --kv-unified on` gives more tokens per second in total for two or more
  sessions (78 against 55 for four) and makes a reply depend on what shares the batch.

## Recommended lifecycle for an agent

| event in the client | call |
|---|---|
| agent created | `PUT /sessions` with a `context_tokens` sized for the agent (resizing later costs a state copy) |
| every model call | `POST .../continuation` with the new messages only (the user message, or the tool results) and the etag of the previous response |
| waiting for a tool or a person, seconds to minutes | nothing |
| VRAM is needed for another agent (`vram_full`) | `PATCH {"tier": "memory"}` on the least recently used idle sessions (the client knows which), then repeat |
| idle for long | `PATCH {"tier": "disk"}` |
| resuming a parked agent | `PATCH {"tier": "vram"}`, then the continuation |
| `context_full` | compact, or `PATCH {"context_tokens": N}` |
| compaction (the history is rewritten) | `DELETE`, `PUT`, one continuation with the compacted history as its messages (assistant and tool messages are accepted in a request). The whole compacted prompt is processed once. |
| the user interrupts | close the connection; then `GET` the session for the etag and the partial reply |
| agent deleted | `DELETE /sessions/{id}` |
| server restarted | `GET /sessions`: every session is in `disk` (or `none` after a crash); `PATCH vram` the ones in use |

A state is a cache of the session's tokens. Losing it never loses the conversation.
