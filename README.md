# kv-server

A minimal HTTP server on top of llama.cpp for agent workloads: one process, one model, any number of
sessions. Each session keeps its conversation as the authority and its KV state as a cache that lives
in one of three tiers. The client moves that state; the server never does it behind the client's back.
Several sessions generate at once.

```
        PUT /sessions/{id}  ──►  messages (the authority)  ──►  etag = SHA-256 stream over the messages
                                   │ rendered with the chat template, tokenized
                                   ▼
                             KV state, a cache:   vram   a live context on the GPUs
                                                 memory   the serialized state in host RAM
                                                   disk   the serialized state in state.bin
                                                   none   lost or never built: rebuilt from the tokens on request
```

* Code: `src/`, tests: `tests/` (unit, HTTP API, GPU), build: `CMakeLists.txt`
* Contract for a client author: `API-FOR-HARNESS.md`
* The API as an OpenAPI 3.1 document: `openapi.json`
* Results and measurements: `../../results/kv-server.md`

## Build and run

```sh
cmake -S tools/kv-server -B tools/kv-server/build && cmake --build tools/kv-server/build -j8
tools/kv-server/bin/kv-server --model models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf --port 8080
```

Everything of this project is compiled with `-std=c++20 -Wall -Wextra -Wpedantic -Werror`. The build
uses the tree `llama.cpp-serve` (a worktree of branch `visit-fused` at `8fc4df9`: the placement fix,
the kernel fusions, the prompt-processing changes and the fused layer visit; headers,
`vendor/nlohmann`, `vendor/cpp-httplib`, and the libraries in `build-cuda/bin`). Nothing in that tree
is modified.

```sh
curl -s -X PUT localhost:8080/sessions -H 'Content-Type: application/json' -d '{"context_tokens": 8192}'
# {"context_tokens":8192,"etag":"c9c48981...","id":"6148f314...","kv_tokens":0,"tier":"vram","history":[...],...}
curl -sN -X POST localhost:8080/sessions/6148f314.../continuation -H 'Content-Type: application/json' \
     -d '{"etag": "c9c48981...", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 64, "stream": true}'
curl -s -X PATCH localhost:8080/sessions/6148f314... -H 'Content-Type: application/json' -d '{"tier": "disk"}'
```

### Flags

| flag | default | meaning |
|---|---|---|
| `--engine fake\|llama` | `llama` | `fake`: no model and no GPU (tests) |
| `--model FILE` | | the GGUF model, required with `--engine llama` |
| `--data DIR` | `/mnt/nvme/optimize/kv-server-data` | sessions live in `DIR/sessions/<id>/` |
| `--host H` `--port N` | `127.0.0.1:8080` | listen address; a port in use makes the server exit 1 |
| `--max-active N` | `4` | turns that are evaluated at once; the others wait |
| `--max-queue N` | `64` | turns that may wait; beyond: 429 `queue_full` |
| `--max-body-mb N` | `64` | the largest request body; beyond: 413 `payload_too_large` |
| `--queue-timeout S` | `120` | a turn that waited this long fails with 503 `overloaded` |
| `--prefill-chunk N` | `0` (the micro-batch) | prompt tokens per evaluation while other turns wait |
| `--batching on\|off` | `off` | `on`: one context with one sequence per live session, all active turns in one evaluation (see "Several turns at once") |
| `--slots N`, `--slot-context-tokens N` | `4`, `16384` | with `--batching on`: sessions in vram at once, and the largest `context_tokens` |
| `--kv-unified on\|off` | `off` | with `--batching on`: one pool of KV cells for all sessions, not one stream each. The mode that gains throughput with the number of sessions |
| `--fused-visit on\|off` | `on` | `off`: the fused layer visit of the kernels is not used (sets `GGML_CUDA_FUSION_DISABLE=visit`). Decoding is 13 to 16 % slower, and replies are bit-identical across runs and state moves (see "Exact replies") |
| `--vram-reserve-mb N` | `512` | VRAM that stays free on every GPU when a context is created; a context that would leave less is refused with 409 `vram_full`. An evaluation allocates work buffers, and the library aborts the process when that fails |
| `--canonical-state on\|off` | `on` (`off` with `--batching on`) | every turn continues from a restored state, so the reply does not depend on where the state was parked (one save and load of the state per turn) |
| `--state-moves on\|off` | `on` | `off`: never trust a saved state; `PATCH vram` always processes the tokens again |
| `--max-context-tokens N` | `65536` | the upper bound of `context_tokens` |
| `--memory-budget-mb N`, `--disk-budget-mb N` | `0` (no limit) | beyond: `PATCH memory` answers 409 `memory_full`, `PATCH disk` 409 `disk_full` |
| `--shutdown-grace S` | `10` | turns in flight get this long after `SIGINT` / `SIGTERM` |
| `--ubatch N` | `64` | micro-batch of the model: 64 = little VRAM per context, 512 = faster prompt processing (trade-off below) |
| `--threads N` | `16` | CPU threads of the model, at most 16 |
| `--fake-vram-mib N`, `--fake-corrupt-states`, `--fake-channels`, `--fake-step-us N` | | fake engine test hooks: emulated VRAM; saved states fail validation; half of every reply is thinking; every evaluation takes this long |
| `--debug-feed`, `--debug-verify-state`, `--debug-logits DIR` | `off` | test hooks: a log line per prompt evaluation; every loaded state is read back and compared; the logits that select the first token of each reply |

One server per data directory: a second server on the same directory exits at startup (the directory
is locked).

## Tests

```sh
tools/kv-server/tests/run.sh          # no GPU: unit tests in two build configurations, the offline test (the
                                     # model's vocabulary) and the HTTP API test
tools/kv-server/tests/run-gpu.sh agent   # the real model: one stage per call, one GPU job under the shared lock
```

* `bin/kv-unit-tests` (release, and ASan + UBSan): SHA-256, the etag stream, canonical JSON, the
  validation layer, the header tokenizers, the record on disk, the state layout reader, and the service
  against the fake engine: the manual lifecycle (`not_resident`, `context_full`, `vram_full`, budgets,
  the history of transitions), restarts, lost and invalid states, the canonical round trip and its
  failure, the scheduler (a long prompt among generating turns, queue limits, priorities, busy
  sessions, cancellation in each phase), stop strings, tool calls (one, several, malformed, changed
  tools).
* `tests/api_test.py`: real HTTP against the fake engine, stdlib only. The etags are compared with a
  Python re-implementation of the definition, every field of the responses with `openapi.json`. It
  covers the stream (events, their order, what they add up to), tool call events, stop strings,
  cancellation by closing the connection (streamed and not, while generating and while the prompt is
  processed), four turns at once against the same turns alone, the queue (429), the budgets and the
  shutdown.
* `bin/kv-offline-tests`: the real engine on the vocabulary of the model alone, no weights and no GPU:
  the rendering of a prompt, the prompt of the next turn against the full rendering, the model's parser
  on every shape of reply, the rendering of tools, the parsing of one, several and cut-off tool calls,
  the prompt after a tool result.
* `tests/run-gpu.sh` (real model): `agent` (`tests/gpu_agent_test.py`: stream, tools, stop, seed,
  cancellation, lifecycle), `bench-{4k,16k}-{serial,plain,batching}` (throughput of 1, 2 and 4
  sessions), and the stages of `tests/gpu_test.py`: `final` (the six measurements (a) to (f) and the
  A/B test of state moves with the default settings), `plain`, `diag`, `diag2` (the A/B test with plain
  contexts and other micro-batches). `KV_FAKE=1` runs the Python scripts against the fake engine.
* `bench/sched-bench-run` (`bin/kv-sched-bench`): the library alone, without the server: one context
  per session in turn, one thread per session, or one batch.

## API

JSON in and out. Every error is `{"error": {"code": "...", "message": "...", "details": [ {...} ]}}`.

| request | success | errors |
|---|---|---|
| `PUT /sessions` body `{}` or `{"context_tokens": 1024..65536}` | **201** session, `Location`, `ETag` | 400, 413, 415, 422 |
| `GET /sessions` | **200** `{"sessions": [summary, ...]}` | |
| `GET /sessions/{id}` | **200** session with `messages` and `history` | 400 (malformed id), 404 |
| `DELETE /sessions/{id}` | **204**; cancels a generation in progress, frees VRAM and RAM, removes the directory | 400, 404 |
| `PATCH /sessions/{id}` body `{"tier": "vram"\|"memory"\|"disk"}` and/or `{"context_tokens": N}` | **200** session | 400, 404, 409, 422 |
| `POST /sessions/{id}/continuation` | **200** reply, or a stream of events | 400, 404, 409, 412, 413, 415, 422, 428, 429, 503 |
| `DELETE /sessions/{id}/continuation` | **200** session: cancels the turns of the session and returns it with its etag | 400, 404, 409 `not_generating` |
| `GET /stats`, `GET /health` | **200** | |

A known path with another method is 405 with an `Allow` header; an unknown path is 404. Request bodies
must be JSON (`Content-Type: application/json`, parameters and `+json` types allowed): otherwise 415.
A body over 64 MiB (`--max-body-mb`) is 413: a replay of a long history fits. Every response of a route has `X-Request-Id` (the request's, or a new one).

**Session resource** (`GET /sessions/{id}`):

```json
{"id": "6148f314287505a8b6afe4ee7f4ee3b8", "etag": "c9c48981…", "tier": "vram", "busy": false,
 "n_messages": 0, "n_tokens": 0, "kv_tokens": 0, "context_tokens": 8192,
 "updated_at": "2026-11-26T16:01:19.154Z", "created_at": "2026-11-26T16:01:19.154Z",
 "messages": [],
 "usage": {"prompt_tokens": 0, "generation_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "requests": 0},
 "state": null,
 "history": [{"at": "2026-11-26T16:01:19.154Z", "event": "created", "from": "none", "to": "vram", "kv_tokens": 0, "context_tokens": 8192}]}
```

A summary (`GET /sessions`) has `id`, `etag`, `tier`, `busy`, `n_messages`, `n_tokens`, `kv_tokens`,
`context_tokens`, `updated_at`. `n_tokens` is the length of the session's token stream: the prompts and
everything the model sampled, as the context saw them. `kv_tokens` is how many of them the KV state
covers: all, except the last sampled token when the turn did not end by itself (it is fed with the
next turn). `state` describes a serialized state that exists, in RAM (tier `memory`) or in `state.bin`:
`{"bytes": ..., "sha256": ...}`. `history` is the last 32 transitions of the state (next section).

## The KV lifecycle is manual

A state changes its tier, a context its capacity and a session its existence by an explicit call only.
A request that would need one of these fails with a 409 that changes nothing and names the call.

| request | what the server refuses to do for it | answer |
|---|---|---|
| continuation, session in `memory`, `disk` or `none` | load or rebuild the state | 409 `not_resident`; `details[0]` is `{"field": "tier", "code": "<tier>"}` |
| continuation that needs more context than the session has | grow the context | 409 `context_full`; `details[0]` is `{"field": "context_tokens", "code": "needed_tokens", "message": "<N>"}` |
| a first turn, `PATCH vram`, or a resize, with no VRAM left | evict another session | 409 `vram_full` |
| `PATCH memory` / `PATCH disk` beyond a budget | demote or drop another state | 409 `memory_full` / `disk_full` |

| tier | what exists | how it gets there |
|---|---|---|
| `vram` | a live context holding the state, ready to continue | `PATCH {"tier": "vram"}`; a new session |
| `memory` | the serialized state in host RAM, no GPU context | `PATCH {"tier": "memory"}` |
| `disk` | the serialized state in `state.bin`, nothing large in RAM | `PATCH {"tier": "disk"}`; the shutdown |
| `none` | no state | a crash, a damaged state file, another engine's record, a cancelled prompt with `--canonical-state off` |

* A session without tokens has no state: its tier is `vram`, it holds no context until its first
  continuation (which may answer `vram_full`), and every `PATCH` of its tier is a no-op.
* `PATCH` to the current tier is a no-op. Tiers never change the record (messages, tokens, etag).
* **`PATCH vram`** creates the context, then loads the parked state when moves are allowed and a valid
  one exists, else processes the stored tokens again. The state is verified before and after the load:
  its size and SHA-256 against the record, its layout (it must hold exactly the tokens the record says
  the state covers), and the positions the context reports afterwards. Any mismatch discards it.
  The history entry says which happened: `detail` is `state loaded` or `rebuilt from the tokens`.
  A rebuild is one blocking call: other turns wait for it.
* **`PATCH context_tokens`** on a parked session changes the record. On a session in `vram` it creates
  the new context, copies the state into it and frees the old one; both exist for a moment, and when
  the new one does not fit the answer is `vram_full` with nothing changed (park the session, resize
  it, bring it back). 409 `context_too_small` below what the session holds.
* **A copy on disk outlives a move to `vram`** until the tokens change: a crash right after still finds
  the state. The next continuation removes it, as it belongs to an earlier turn.

The server moves a state on its own in three cases. Each is a history entry:

| event | when | transition |
|---|---|---|
| `shutdown` | `SIGINT` / `SIGTERM`: turns in flight get `--shutdown-grace`, then every state that is not on disk is written there | `vram` or `memory` to `disk` |
| `startup` | the tier found at the start is not the recorded one: the process died without a shutdown, or `state.bin` is damaged | to `none` |
| `state_lost` | `PATCH memory` found a state file that does not match its record (409 `state_lost`); or a turn was cancelled while its prompt was processed on a server with `--canonical-state off` | to `none` (or to the tier of a copy that is left) |

History entry: `{"at", "event", "from", "to", "kv_tokens", "context_tokens", "detail"}` with `event` one of
`created`, `moved`, `resized`, `shutdown`, `startup`, `engine_changed`, `state_lost`. The same lines are in
the server log (`session <id> event=moved from=vram to=memory ...`).

## A continuation

```json
{"etag": "<the session's etag>", "messages": [{"role": "user", "content": "..."}],
 "max_tokens": 512, "stream": false,
 "temperature": 0, "top_p": 1, "top_k": 40, "min_p": 0, "seed": 0,
 "frequency_penalty": 0, "presence_penalty": 0, "stop": ["\n\n"],
 "tools": [{"name": "get_weather", "description": "...", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
 "tool_choice": "auto", "parallel_tool_calls": true}
```

Only `messages` is required: a non-empty array of chat messages, text only (`content` is a string, an
array of `{"type": "text", "text": ...}` parts, or `null` for an assistant message; `tool_calls` on
assistant messages, `tool_call_id` on tool messages, `name` anywhere). Unknown members of a message
are allowed, stored, echoed and **hashed**. Everything else in a message is a 422, and so are unknown
members of the request body, wrong types (`1.0` and `"8"` are not integers) and values out of range
(`max_tokens` 1..32768, `temperature` 0..2, `0 < top_p <= 1`, `top_k` 1..65536, `min_p` 0..1, `seed`
0..2^32-1, the penalties -2..2, `stop` at most 16 non-empty strings, `tools` at most 256 with unique
non-empty names). A 422 lists every problem. `temperature` 0 is greedy; `top_p`, `top_k`, `min_p` and
`seed` apply above 0. A request is validated as a whole before anything happens.

The response:

```json
{"etag": "<new etag>", "message": {"role": "assistant", "content": "..."},
 "usage": {"prompt_tokens": 1531, "generation_tokens": 32, "reasoning_tokens": 21, "total_tokens": 1563, "cached_tokens": 1500},
 "tier": "vram", "kv_tokens": 1562, "context_tokens": 8192,
 "diagnostics": {"state_source": "moved", "cached_tokens": 1500, "prefix_mismatch": false,
                 "stop_reason": "length", "malformed_tool_calls": [], "unparsed": false,
                 "timings_ms": {"queue": 0.1, "seat": 180.2, "prefill": 310.4, "generate": 1180.9, "total": 1181.3}}}
```

The reply is what the model wrote, split by the model's own parser (the one llama-server uses) into
the answer (`content`), the thinking that came before it (`reasoning_content`, left out when there is
none) and its tool calls (`tool_calls`, left out when there are none). A reply that was cut off keeps
what it got to: when that is only thinking, `content` is `""`. The message is stored, returned and
hashed exactly in this form.

`state_source` says how the context came to hold the prompt's prefix: `reused` (the live context kept
it), `moved` (the round trip of `--canonical-state`), `reprefilled` (the rendered conversation did
not extend the stored tokens, `prefix_mismatch: true`: everything was processed again). `cached_tokens`
is the number of prompt tokens that were not processed again. The timings are milliseconds from the
arrival of the request, cumulative: `queue` (waiting for a place or for the session), `seat` (the
context is ready), `prefill` (the prompt is processed and the first token sampled: the time to the
first token), `generate` and `total`.

**Preconditions.** The etag is required, in the body or as `If-Match: "<etag>"` (strong comparison;
`*` matches; weak tags never match; several field lines are one list). Both may be sent; they must
agree. None: **428**. One that does not hold: **412**, and nothing changes. A malformed `If-Match` is
400. Order of the checks: 422, 404, 428 / 412, 409 `not_resident`, 409 `context_full`, 409 `vram_full`.

### Streaming

`"stream": true` answers with `text/event-stream`. Every event is two lines and a blank one:
`event: <name>`, `data: <one JSON object>`.

| event | data |
|---|---|
| `start` | `{"session", "state_source", "prompt_tokens", "cached_tokens", "tier", "context_tokens"}`: the preconditions hold; sent before the prompt is processed |
| `delta` | `{"reasoning_content": "..."}` or `{"content": "..."}`: thinking and answer are separate members; one per event |
| `tool_call` | `{"index", "id", "name"}` |
| `tool_call_delta` | `{"index", "arguments": "..."}`: the next fragment of the call's JSON arguments |
| `tool_call_done` | `{"index", "id", "name", "arguments", "valid"}` |
| `done` | the response body above: `etag`, `message`, `usage` (with `cached_tokens`), `tier`, `kv_tokens`, `diagnostics` (with `state_source` and `stop_reason`) |
| `error` | an error object; the turn failed after `start` |

Why server-sent events and not newline-delimited JSON: the event name is part of the framing, so a
client dispatches without parsing the payload; every HTTP stack and proxy knows `text/event-stream`
and does not buffer it; and the format has comment lines, which leaves room for a keep-alive without a
change of contract. The payloads are one JSON object each, so a client that prefers NDJSON reads the
`data:` lines.

A refusal before the turn starts is an ordinary error response with its status code, never a stream.
Nothing that was sent is taken back: text that could be the beginning of a stop string is held until it
is decided, and a UTF-8 character is never split. The message of `done` is the authority; the deltas
add up to it.

### Cancellation

Two ways to cancel a turn, with the same effect on the session; generation stops within one token.

* `DELETE /sessions/{id}/continuation` cancels the turn that generates (and the turns of the session
  that wait) and answers when they have ended, with the session: its `etag`, its `messages`, and
  `last_stop_reason`. An open stream of the turn ends with its `done` event, which carries the same
  etag. 409 `not_generating` when the session has no turn.
* Closing the connection of the request, streamed or not. The client then has no end event: it reads
  `GET /sessions/{id}`. `last_stop_reason: "cancelled"` says that the last message is a partial reply;
  `busy: false` says that the turn has ended.

* **After the first token**: the messages of the request and the partial reply are committed. The
  stored history is exactly the request's messages plus an assistant message made of the tokens that
  were generated; the etag advances; `stop_reason` is `cancelled`; the session stays in `vram` and the
  next turn continues from that state, from the etag of the partial reply.
* **Before the first token** (queued, or while the prompt is processed): nothing is committed. Etag and
  messages are unchanged. With `--canonical-state on` the context is loaded back to the state from
  before the turn, and the session is exactly as it was. With `off` a context that was fed part of a
  prompt cannot be taken back (a recurrent state has no rollback): it is released and the session goes
  to `none` (history `state_lost`).

`DELETE` cancels a generation in progress and deletes. A second continuation for a session that is
generating waits for the first and then answers 412: the etag moved.

### Tools

`tools` is a list of `{"name", "description", "parameters"}` (`parameters` is a JSON schema). They
are rendered with the model's own chat template (for Inkling: a `tool_declare` system block at the
start of the prompt), and the reply is parsed with the parser llama.cpp's `common_chat` builds for
that template and those tools, in streaming as well.

* A call in a reply: `{"id": "call_<24 hex>", "type": "function", "function": {"name", "arguments"}}`,
  `arguments` being the JSON text the model wrote. The id is made by the server. `stop_reason` is
  `tool_calls` when the model ended its turn with calls.
* The results go into the next continuation as `{"role": "tool", "tool_call_id": "<id>", "content": "..."}`,
  one per call. That turn processes only the results: everything before is in the KV state.
* The etag covers calls and results like any other member of a message, so a history with tool calls
  round-trips: the same messages give the same etags in any session.
* **The tools are part of the prompt.** The session records a hash of the list its tokens were rendered
  with (`prompt_key` in `meta.json`). A turn with another list renders the whole conversation and
  processes it again: `prefix_mismatch: true`, `cached_tokens: 0`. Keep the list constant.
* `tool_choice`: `auto` (the model decides), `none` (the tools stay in the prompt, the reply is not
  parsed or constrained for calls), `required` (the sampler is constrained to a call).
  `parallel_tool_calls: false`: at most one call per reply. With tools the sampler runs under the
  grammar the template's parser generates.
* **A malformed call is reported, not dropped**: when the arguments are not a JSON object (the reply
  was cut by `max_tokens` in the middle of a call), the call is returned as written, its index is in
  `diagnostics.malformed_tool_calls` and `tool_call_done.valid` is false. When the parser cannot read
  the output at all, `diagnostics.unparsed` is true and `content` is the raw text.

### Stop strings and sampling

`stop` ends the turn when one of its strings appears in the answer text. Thinking and tool calls are
not searched. The answer is cut before the string; `stop_reason` is `stop`. The token that completed
the string stays pending like the last token of a reply cut by `max_tokens`.

The sampler is llama.cpp's `common_sampler`: penalties, top-k, top-p, min-p, temperature, in this
order. `temperature` 0 selects the most probable token.

## Several turns at once

One engine thread makes every call into the model. It advances all active turns in rounds: per round,
one token for every turn that is generating, and one chunk (`--prefill-chunk`, by default the
micro-batch) of one prompt. A long prompt therefore delays the turns that generate by one chunk per
token instead of stalling them. Among several prompts, the one with the least left to process (of the
highest priority) goes first: a short prompt does not wait behind a long one, and rotating them would
delay all of them. A request for
another session (a `PATCH`, a `GET /stats`) waits for one round at most. At most `--max-active` turns
are active; the others wait in order of priority (`X-Priority: low|normal|high`), then of arrival. A
`low` turn takes every other round while a higher one is active.

| | `--batching off` (default) | `--batching on` |
|---|---|---|
| model contexts | one per session in `vram`, one sequence each | one for all, `--slots` sequences of `--slot-context-tokens` |
| a round | one evaluation per active turn, one after the other | one evaluation for all active turns |
| a reply at temperature 0 | the same as when the session runs alone, with `--fused-visit off` (see "Exact replies") | depends on what shares the batch (near-tie tokens flip) |
| the fused layer visit of the kernels | used (one token per evaluation) | not used when two or more turns share a batch |
| `context_tokens` | any, per session; resizable | at most `--slot-context-tokens` |
| `--canonical-state` default | `on` | `off` |

Measured throughput for both: `../../results/kv-server.md`. On this tree `--batching on` with a stream
per session is slower than the default for two and four sessions; `--batching on --kv-unified on`
is the mode that gains with the number of sessions (78 tok/s in total for four, against 55).

### Exact replies

Two things decide whether the same conversation gives the same reply at temperature 0:

* `--canonical-state on` (default) removes the difference between a live context and a restored one.
* `--fused-visit off` removes a difference that the fused layer visit of the kernels adds: with it
  (the default, 13 to 16 % faster), the same tokens in a context that was created after another one was
  freed can give other logits (differences of about 1 on single logits, and a changed reply in some
  turns). `tests/run-gpu.sh main` fails 4 to 6 of its 241 checks with the fused visit and none
  without it.

For bit-identical replies across runs, tiers and restarts: `--fused-visit off` with the default
`--canonical-state on`. For speed: the defaults, or `--canonical-state off` on top (first token about
240 ms earlier at 4,000 tokens, 650 ms at 18,000).

Speculative decoding with the DSpark drafter is not part of the scheduler (see the results file for
the reasons and the figures).

## Capacity signals

| status | code | meaning |
|---|---|---|
| 429 | `queue_full` | more than `--max-queue` turns wait; `Retry-After` |
| 503 | `overloaded` | the turn waited longer than `--queue-timeout`; `Retry-After` |
| 503 | `shutting_down` | the server received a stop signal; `Retry-After` |
| 409 | `vram_full`, `memory_full`, `disk_full` | a tier is full: the client parks or deletes (previous sections). `Retry-After: 1`: another client's call can make room |
| 409 | `session_busy` | a `PATCH` while the session generates; `Retry-After: 1` |

`GET /stats`: `sessions` (`total`, `busy`, `by_tier`), `turns` (`active`, `queued`, `completed`, `failed`,
`cancelled`, `queue_rejections`, `queue_timeouts`), `limits`, `state_source`, `tokens` (`prompt`,
`cached`, `prefilled`, `completion`, `cache_hit_rate`), `throughput` (`prefill_tokens_per_second`,
`decode_tokens_per_second_per_stream`, `decode_tokens_per_second_engine`, `evaluations`), `memory`
(`vram_contexts_bytes`, `vram_free_bytes`, `vram_total_bytes`, `ram_states_bytes`, `disk_states_bytes`),
`states_lost`.

Log lines are `<RFC 3339 time> <text>`; the lines of requests, turns and transitions are `key=value`:
`request id=... method=POST path=... status=200 ms=1181`,
`turn id=... session=... state=moved prompt_tokens=1531 cached_tokens=1500 completion_tokens=32 finish=stop queue_ms=0 seat_ms=210 prefill_ms=110 decode_ms=860 active=1`,
`session <id> event=moved from=vram to=disk kv_tokens=1562 context_tokens=8192`.

## The etag, exactly as implemented

The etag of a session is a pure function of its messages. The same history has the same etags in every
session, before and after a restart, after `DELETE` and `PUT`.

```
stream = "kvstore-etag-v1" || SUM over the messages m, in order:  u64_be(len(canonical(m))) || canonical(m)
etag   = lowercase hex of SHA-256(stream)          after the last message
```

`u64_be` is an unsigned 64-bit integer, big-endian (8 bytes). `canonical(m)` is the canonical JSON of
the message, produced by `nlohmann::ordered_json(message).dump()`:

* object members sorted by unsigned byte-wise lexicographic order of the keys, at every level
  (so U+007F precedes U+0080, and `"Z"` precedes `"a"`);
* compact: no whitespace; `ensure_ascii` is off, non-ASCII characters stay raw UTF-8;
* escaping: `\"`, `\\`, `\b`, `\f`, `\n`, `\r`, `\t`; every other control character (U+0000 to U+001F)
  as `\u00xx` with lowercase hex; U+007F and above are not escaped;
* integers (int64 and uint64) as integers; other numbers in the library's shortest round-trip form
  (`1.5`, `1000.0` for `1e3`, `1e+20`); `null`, `true`, `false` as such.

The value is the message as the library parsed it: the order of members and the whitespace of the
request do not matter. Tool calls (`tool_calls` with their ids, names and argument strings) and tool
results (`tool_call_id`, `content`) are members of messages and are hashed with them. A body with
invalid UTF-8, or a member named twice in one object, is refused with 400 (the library would otherwise
keep the last of the two, and two different requests would hash the same). The etag covers the
messages only: `tools` and the sampling parameters are not part of it.

The hash is progressive. With every message the server updates a streaming SHA-256 state and stores
**that state** with the session, so a continuation never needs the earlier messages for the etag. The
state is 112 bytes: the 8 hash words as big-endian u32 (32 bytes), the partial block (64), its length
(1), 7 zero bytes, and the number of bytes hashed so far as a big-endian u64 (8); it is kept in
`meta.json` as `hash_state`, base64. The SHA-256 is this project's own (FIPS 180-4), because an
OpenSSL context cannot be serialized; the tests check it against the NIST vectors, the block
boundaries, and OpenSSL on random inputs.

In HTTP the etag appears as a strong entity tag: `ETag: "<etag>"` on responses, `If-Match: "<etag>"`.

## What is hashed, what is stored, what is trusted

* **The record is the authority** (`meta.json`): the messages exactly as received, the etag and the
  hash state, the session's token ids, how many of them the state covers (`held_tokens`), the hash of
  the tools the tokens were rendered with (`prompt_key`), the usage, the capacity, the history, and a
  description of a serialized state when one exists. It is written atomically after every mutation:
  temporary file, `fsync`, `rename`, `fsync` of the directory. The same for `state.bin`.
* **The KV state is a cache.** It is never needed for correctness: without it the tokens are processed
  again, when the client asks for it.
* **At startup** every record is read strictly (schema version, types, ranges) and its etag is
  recomputed from its messages; a record that does not reproduce is skipped with a log line. A
  `state.bin` is accepted when its size and SHA-256 match the record, otherwise the session is `none`
  and the file is removed. A session last written by another engine or model keeps its messages and
  loses its tokens and state.

### Storage layout

```
<data>/.lock                     the directory lock (one server per data directory)
<data>/sessions/<id>/meta.json   the record, always
<data>/sessions/<id>/state.bin   the serialized state while one is parked on disk or kept as a copy
```

`meta.json` (version 1): `version`, `id`, `created_at`, `updated_at`, `context_tokens`, `messages`,
`tokens`, `held_tokens`, `hash_state` (base64, 112 bytes), `etag`, `usage`, `tier` (the tier at the last
write: the start compares it with what it finds), `state` (`{"bytes", "sha256"}` or `null`), `engine`
(the model backend's tag), `prompt_key`, `history`. Ids are 128 random bits in hex.

## How it works

**The reply.** The model writes its turn as blocks,
`<|message_model|><|content_thinking|>...<|end_message|>`,
`<|message_model|><|content_text|>...<|end_message|>` and
`<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`, and ends it
with `<|content_model_end_sampling|>`. The engine hands the sampled tokens (text and ids) to the PEG
parser the common library builds for the template and the request's tools (`common_chat_session`,
`common_chat_peg_parse`). A turn that is not complete (a stream in progress, a reply cut off) is
parsed in the parser's partial mode.

**A turn.** (1) Preconditions and refusals: etag, tier, capacity. Nothing has changed before this
point. (2) The prompt: the session's stored token stream, as it is, followed by what the chat template
renders after the last reply (its end-of-turn marker minus what the model already sampled of it, the
new messages). The stored stream is used instead of rendering the conversation again because it is
what the context holds and tokenizing the text again would not give the same ids: this model's
template has no generation prompt, the model samples the turn header and its channel tags itself, and
sampled pieces can merge. Where the reply ends in the rendering is found by rendering the conversation
up to it and counting the request parts. Without stored tokens, or with other tools than last time,
the whole conversation is rendered. (3) With `--canonical-state on`, a live context makes a round
trip with its state: saved, cleared, loaded back. (4) The tokens the state does not cover are fed in
chunks, between the evaluations of the other turns. (5) Generation, one token per round. The last
sampled token is **not** fed when the turn does not end by itself: it stays pending, so the next turn
always has something to feed after a restore (a saved state carries no logits, and a recurrent state
cannot be rolled back). (6) Commit: the record is written first, then the session.

**The model backend** (`src/llama_engine.cpp`). The model is loaded once (`n_gpu_layers = 99`,
`split_mode = layer`, `tensor_split = 0.235 / 0.765`, flash attention auto, which is on) and shared. Context
parameters where the library defaults are wrong for this model: `swa_full = false` (the default costs
four times the VRAM) and `kv_unified = false`. The conversation is rendered by the Jinja engine of the
tree's common library; text that came from a request is tokenized without special tokens, whatever a
user writes.

**The state layout** (`src/state_layout.{h,cpp}`) is the one model-specific assumption, kept in one
place: the reader must consume a state to its exact end. At startup the engine writes the state of one
token, parses it, validates it and loads it into another context; when that fails, no state is ever
trusted in this run and the log says so.

### Micro-batch: the trade-off

The VRAM of a context is dominated by its compute buffers, which scale with the micro-batch, not by
the KV cache. Measured for this model (GPU0 + GPU1, above the weights; `results/agent-store-test.md`,
section 6):

| n_ctx | micro-batch 512 (library default) | 256 | 64 (this server's default) | 16 |
|---:|---:|---:|---:|---:|
| 2048 | 672 + 1434 MiB | 392 + 774 | 200 + 294 | 152 + 174 |
| 8192 | 1512 + 1760 | 860 + 984 | 388 + 420 | 270 + 278 |
| 32768 | 4488 + 4736 | 2540 + 2664 | 1096 + 1128 | 736 + 744 |
| 65536 | does not fit | 4780 + 4904 | 2040 + 2072 | 1356 + 1364 |

Prompt processing speed per micro-batch with the kernels of this build: `results/kv-server.md`.

## Limitations

* **`--canonical-state` costs one save and load of the state per turn**, on the engine thread: the
  other turns wait for it. It is what makes a reply independent of where the state was parked, and
  what lets a cancelled prompt leave the session untouched. With `off`, a session that was parked
  continues slightly differently above 1024 tokens, with the new kernels as before (results file).
* `PATCH vram` without a usable state, and `PATCH context_tokens` with `--state-moves off`, process the
  session's tokens in one blocking call: every other turn waits.
* With `--batching on` the sum of the chunks of one round must fit the batch (2048 tokens): keep
  `--prefill-chunk` times `--max-active` below it.
* The stored token ids are the prefix of the next prompt as they are. The record is protected by the
  etag check for the messages; token ids edited outside the server are not noticed.
* The tools of a session are compared by hash, turn to turn. `tool_choice` and `parallel_tool_calls`
  are not part of that hash: this model's template does not render them.
* No grammar and no JSON schema for the answer; no images; one model per process; no authentication.
* The fake engine is a test double: byte tokens, a fixed chat layout, deterministic replies, scripted
  tool calls.
