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

A server for the end-to-end tests of a client, under the GPU lock of this host:

```sh
tools/kv-server/run-e2e-server.sh 18700     # prints the pid when the server answers on 127.0.0.1:18700
ssh -N -L 18700:127.0.0.1:18700 damz@10.66.0.10   # from the machine of the client
tools/kv-server/stop-e2e-server.sh 18700    # as soon as the tests are done
```

It runs through `bench/gpu-run.sh` and **holds the GPU lock until it stops**: no other GPU job of the
host runs meanwhile. It stops by itself after `KV_E2E_MAX_SECONDS` (7200). Settings: the model
`/mnt/nvme/optimize/models/variants/Inkling-2-Mini-a1-q8.gguf` (`KV_E2E_MODEL`), `--fused-visit off`
and `--canonical-state on` (the same conversation gives the same reply in any session, after `PUT
messages` and in a fork), data and logs under `/mnt/nvme/optimize/kv-server-data/e2e/<port>/`.
`KV_E2E_FLAGS` adds flags.

### Flags

| flag | default | meaning |
|---|---|---|
| `--engine fake\|llama` | `llama` | `fake`: no model and no GPU (tests) |
| `--model FILE` | | the GGUF model, required with `--engine llama` |
| `--data DIR` | `/mnt/nvme/optimize/kv-server-data` | sessions live in `DIR/sessions/<id>/` |
| `--host H` `--port N` | `127.0.0.1:8080` | listen address; a port in use makes the server exit 1 |
| `--max-active N` | `1` | turns that are evaluated at once, 1 to 64; the others wait. With `--batching off` (one context per session, evaluated in turn) more than 1 is time slicing between sessions, not more throughput |
| `--max-resident N` | `1` | sessions that hold a context in VRAM at once; `0`: no limit. An operation that would make one more resident is refused with 409 `vram_full` (see "Resident sessions") |
| `--empty-session-ttl-seconds N` | `60` | a session with no messages, no tokens and no state that nothing touched for N seconds is deleted by the server; `0`: never |
| `--empty-session-min-age-ms N` | `5000` | an untouched session younger than this is never deleted, whatever the ttl |
| `--max-queue N` | `64` | turns that may wait; beyond: 429 `queue_full` |
| `--max-body-mb N` | `64` | the largest request body; beyond: 413 `payload_too_large` |
| `--checkpoints N` | `8` (`0` with `--batching on`) | the snapshots of the last N turn starts a session keeps in host RAM, besides the compaction point, the pinned ones and the thinned older ones (see "Checkpoints"); `0`: none are kept |
| `--snapshot-device on\|off` | `on` | the newest snapshot of a context also lives on the GPU: 2 ms to take and to load instead of 100 and 37 ms |
| `--checkpoint-budget-mb N` | `16384` | host RAM for the snapshots of all sessions; the least valuable go first |
| `--checkpoint-session-share P` | `50` | percent of the snapshot budget one session may hold |
| `--checkpoint-interval N` | `0` | also take a snapshot every N tokens while a prompt is processed |
| `--prefix-cache-mb N` | `0` (off) | host RAM for the states of shared prompt prefixes (see "Prefix cache"). One state is 164 MiB + 32 KiB per token: 1.7 GiB at 52,000 tokens |
| `--prefix-cache-disk-mb N` | `0` | disk for the same states; written in the background, read again after a restart; counted in the total of the disk tier |
| `--prefix-rung N` | `0` | also keep a snapshot every N tokens of the prefix, so that a prompt that shares only the first part of it still saves that part |
| `--prefix-min-tokens N` | `4096` | a prefix shorter than this is not stored |
| `--prefix-lookup on\|off` | `on` | test hook: `off` stores prefixes and never uses them |
| `--pid-file PATH` | | the process id, written when the server is ready to listen |
| `--queue-timeout S` | `120` | a turn that waited this long fails with 503 `overloaded` |
| `--prefill-chunk N` | `0` (the micro-batch) | prompt tokens per evaluation while other turns wait |
| `--batching on\|off` | `off` | `on`: one context with one sequence per live session, all active turns in one evaluation (see "Several turns at once") |
| `--slots N`, `--slot-context-tokens N` | `4`, `16384` | with `--batching on`: sessions in vram at once, and the largest `context_tokens` |
| `--kv-unified on\|off` | `off` | with `--batching on`: one pool of KV cells for all sessions, not one stream each. Slower than a stream each (78 against 81 tok/s for four sessions), and it works for sessions whose sequences are not neighbours |
| `--fused-visit on\|off` | `on` | `off`: the fused layer visit of the kernels is not used (sets `GGML_CUDA_FUSION_DISABLE=visit`). Decoding is 13 to 16 % slower, and replies are bit-identical across runs and state moves (see "Exact replies") |
| `--vram-reserve-mb N` | `512` | VRAM that stays free on every GPU when a context is created; a context that would leave less is refused with 409 `vram_full`. An evaluation allocates work buffers, and the library aborts the process when that fails |
| `--canonical-state on\|off` | `on` (`off` with `--batching on`) | every turn continues from the layout of a restored state, so the reply does not depend on where the state was parked: the snapshot of the start of the turn (164 MiB, 2 to 100 ms at any depth) is loaded back in place |
| `--state-moves on\|off` | `on` | `off`: never trust a saved state; `PATCH vram` always processes the tokens again |
| `--max-context-tokens N` | `65536` | the upper bound of `context_tokens` |
| `--memory-budget-mb N`, `--disk-budget-mb N` | `0` (no limit) | beyond: `PATCH memory` answers 409 `memory_full`, `PATCH disk` 409 `disk_full` |
| `--shutdown-grace S` | `10` | turns in flight get this long after `SIGINT` / `SIGTERM` |
| `--ubatch N` | `64` | micro-batch of the model: 64 = little VRAM per context, 512 = faster prompt processing (trade-off below); the ceiling: a large context gets a smaller one ("Long contexts") |
| `--threads N` | `16` | CPU threads of the model, at most 16 |
| `--fake-vram-mib N`, `--fake-corrupt-states`, `--fake-channels`, `--fake-step-us N`, `--fake-snapshot-kib N` | | fake engine test hooks: emulated VRAM; saved states fail validation; half of every reply is thinking; every evaluation takes this long; a snapshot is N KiB larger |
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
  contexts and other micro-batches), `ephemeral` (an ephemeral turn and a cancelled one against a
  session that never had them: evaluated tokens, first-token logits, reply, etag), `long-sizes`
  (capacities and growth up to 400,000), `deep` (one session filled to 299,000 tokens in jobs of less
  than 10 minutes; `deep-reset` starts over; `deep-copy` measures a turn, an ephemeral turn and a committed
  turn at 299,000 tokens on a copy of that session), `rollback` and `rollback-20k` (PUT messages back to a
  turn start, and a committed turn cancelled during its prompt, against a session that never had them:
  first-token logits bit for bit at 4,300 and 23,600 tokens), `park` (memory and disk against a session that
  never moved), `prefix` (a session that starts from a stored prefix against one that computed it: whole hit
  and rung hit, first-token logits bit for bit) and `prefixbench` (first token of a new agent with the prompt of a
  real session, cold and warm), `overhead` (the start of a turn at 4k, 20k and 100k tokens; `KV_OVERHEAD_FLAGS`). `KV_FAKE=1` runs the Python scripts against the fake
  engine.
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
| `PUT /sessions/{id}/messages` body `{"etag", "messages": [...]}` | **200** session: the conversation is replaced, the KV state of the common prefix is kept, nothing is generated | 400, 404, 409, 412, 413, 415, 422, 428 |
| `POST /sessions/{id}/fork` body `{"etag", "context_tokens"?}` | **201** a new session with a copy of the messages and of the KV state, `Location`, `ETag` | 400, 404, 409, 412, 422, 428 |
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
 "state": null, "last_stop_reason": null, "checkpoints": [],
 "history": [{"at": "2026-11-26T16:01:19.154Z", "event": "created", "from": "none", "to": "vram", "kv_tokens": 0, "context_tokens": 8192}]}
```

Times are RFC 3339 in UTC with milliseconds, always in this form: `YYYY-MM-DDTHH:MM:SS.mmmZ`.
`updated_at` moves when the record changes: a committed turn, `PUT messages`. A tier move or a resize
does not move it (the history has their times). `last_stop_reason` is how the last reply ended
(`stop`, `length`, `tool_calls`, `cancelled`), `null` without one. `GET /sessions` is
`{"sessions": [...]}`, in the order of the ids, with nothing else in the object.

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
| a first turn, `PATCH vram`, a fork in `vram` or a resize, with no VRAM left, or with `--max-resident` sessions resident already | evict another session | 409 `vram_full`; `details` lists the residents |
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
* **`PATCH context_tokens`** on a parked session changes the record. On a session in `vram` it saves
  the state to host RAM, frees the old context, creates the new one and loads the state into it. The
  old context never coexists with the new one: the peak VRAM is the larger of the two, not their sum.
  When the new one does not fit, the old capacity is created again and refilled from the same state, and
  the answer is `vram_full` and the session keeps its record, its tier and its capacity (its context
  is a restored state, as after any move). 409 `context_too_small` below what the session holds.
* **A copy on disk outlives a move to `vram`** until the tokens change: a crash right after still finds
  the state. The next continuation removes it, as it belongs to an earlier turn.

### Resident sessions

At most `--max-resident` sessions (default 1) hold a context in VRAM. A session is resident when its
tier is `vram` and it has a live context; a session in `memory`, `disk` or `none`, and a new session
that has not been fed yet, hold none. These operations need a context for a session that has none, and
are refused with 409 `vram_full` and `Retry-After: 1` when the limit is reached:

| operation | counts as a new resident |
|---|---|
| first continuation of a session, ephemeral turn included | yes |
| `PATCH {"tier": "vram"}` | yes |
| `PUT .../messages` on a session without a context, with a non-empty conversation | yes |
| `POST .../fork` in `vram` (the parent stays resident, so the limit must be 2 or more) | yes |
| `PATCH context_tokens`, `PUT .../messages` or a continuation on the resident session | no, same session |
| `PUT /sessions` (create), `fork` to `memory` or `disk`, any `PATCH` to `memory` or `disk`, `DELETE` | no: no VRAM is used |

A create is always allowed: it allocates nothing, so it can run while another session is resident. Its
first call that needs a context is refused until a slot is free. An ephemeral turn on a parked session
is refused with `not_resident` first (promotion is the client's call). `details` of the refusal is the
list of the resident sessions, each `{"id", "tier", "kv_tokens", "context_tokens", "idle_seconds",
"busy"}`, so the client can choose which one to park or delete. The same list is attached when the
engine itself has no room. `GET /stats` has `sessions.max_resident`, `sessions.residents` and
`sessions.resident_sessions` (ids), `GET /sessions` has `max_resident` and `residents`.

The limit is checked on the engine thread, before the context is created, so no two requests can both
take the last slot. A session with a turn in progress keeps its slot until the turn ends.

**Empty sessions.** An exception to the manual lifecycle, a safety net for clients that leak: a
session with no messages, no tokens and no state, that no call has touched (create, `PATCH`, `PUT
messages`, a turn) for `--empty-session-ttl-seconds` (and at least `--empty-session-min-age-ms`), is
deleted by the server, resident context included. The log line starts with `info:` and names the id, the
idle time and whether it was resident. A session that was emptied by `PUT messages` with `[]` and still
holds a context is covered. A session with a parked state or any message is never deleted.

The server moves a state on its own in three cases. Each is a history entry:

| event | when | transition |
|---|---|---|
| `shutdown` | `SIGINT` / `SIGTERM`: turns in flight get `--shutdown-grace`, then every state that is not on disk is written there | `vram` or `memory` to `disk` |
| `startup` | the tier found at the start is not the recorded one: the process died without a shutdown, or `state.bin` is damaged | to `none` |
| `state_lost` | `PATCH memory` found a state file that does not match its record (409 `state_lost`); or a turn was cancelled while its prompt was processed on a server with `--canonical-state off` | to `none` (or to the tier of a copy that is left) |

History entry: `{"at", "event", "from", "to", "kv_tokens", "context_tokens", "detail"}` with `event` one of
`created`, `forked`, `moved`, `resized`, `rewritten`, `shutdown`, `startup`, `engine_changed`, `state_lost`. The same lines are in
the server log (`session <id> event=moved from=vram to=memory ...`).

## A continuation

```json
{"etag": "<the session's etag>", "messages": [{"role": "user", "content": "..."}],
 "max_tokens": 512, "stream": false,
 "temperature": 0, "top_p": 1, "top_k": 40, "min_p": 0, "seed": 0,
 "frequency_penalty": 0, "presence_penalty": 0, "stop": ["\n\n"],
 "tools": [{"name": "get_weather", "description": "...", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
 "tool_choice": "auto", "parallel_tool_calls": true,
 "thinking": {"effort": "high", "budget_tokens": 256}}
```

Only `messages` is required: an array of chat messages (empty only when the session's conversation
ends with a message that is not a reply, see "Changing a conversation"; else 409 `nothing_to_answer`),
text only (`content` is a string, an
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
  messages are unchanged. The context goes back to the snapshot of the start of the turn (`--checkpoints`
  above 0, or `--canonical-state on`), and the session is exactly as it was. Without a snapshot
  (`--checkpoints 0 --canonical-state off`) a context that was fed part of a prompt cannot be taken
  back: it is released and the session goes to `none` (history `state_lost`). A turn whose prompt did
  not extend the stored tokens (other tools) had cut the context back to an older snapshot already: the
  session then says what the context holds (`kv_tokens` lower, history `rewound`) and the next turn
  processes the rest.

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
* **The tools are part of the prompt, and they are its first part.** The template writes them as
  `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>` before every message: per tool
  `{"description", "name", "parameters", "type"}` with the keys of every object sorted, the tools in
  the order of the request. The rule for what counts as the same list is therefore the template's:
  - the **order of the tools** counts, and so does every byte of a name, a description and a schema;
  - the order of the members inside a tool or inside its schema does not;
  - `tool_choice` and `parallel_tool_calls` do not (the template renders nothing for them).
  The session records a key of that rendering (`prompt_key` in `meta.json`: the SHA-256 of what the
  template renders for a one-message conversation with the request's options; `thinking.effort` is in
  it as well). A turn whose key is the session's continues from the state.
* **A changed tool list keeps the session and loses the state.** The conversation is rendered again
  with the new list and the two token streams are compared: `prefix_mismatch: true`, and the turn
  processes the conversation from the last checkpoint inside the tokens they share. With the tools at
  the start of the prompt the shared part ends in the tool block (81 of 185 tokens in the offline
  test with one tool of two removed), and no checkpoint lies there unless `--checkpoint-interval` is
  small: in practice the conversation is processed from its first token. `PUT messages` with the new
  `tools` does the same without generating. The template leaves no way to make it cheaper: every
  token after the block depends on it through the state. Keep the list constant within a conversation.
* `tool_choice`: `auto` (the model decides), `none`, `required`. The template renders the same prompt
  for the three; they act on the sampler through the grammar the template's parser generates.
  `parallel_tool_calls: false`: at most one call per reply.
* **A malformed call is reported, not dropped**: when the arguments are not a JSON object (the reply
  was cut by `max_tokens` in the middle of a call), the call is returned as written, its index is in
  `diagnostics.malformed_tool_calls` and `tool_call_done.valid` is false. When the parser cannot read
  the output at all, `diagnostics.unparsed` is true and `content` is the raw text.

### Thinking

`"thinking": {"effort": "none|minimal|low|medium|high|max", "budget_tokens": N}`, both optional.

* **`effort`** is the template's `reasoning_effort`. Inkling's template writes it as a system line,
  `Thinking effort level: 0 | 0.1 | 0.2 | 0.7 | 0.9 | 0.99`, before the first message that is not a
  system message. Not sent: the template's default, 0.9, the same prompt as `high`. It is part of the
  prompt, near its start: a turn with another effort than the session's tokens were rendered with
  processes the conversation again (`prefix_mismatch`), like a changed tool list. Choose it at the
  first turn. It is advice to the model, not a switch: with `none` the model still thought for 103
  tokens on the test question (161 with the default).
* **`budget_tokens`** is enforced by the sampler and is not part of the prompt: it may change from turn
  to turn at no cost. The server counts the tokens the model samples between the marker that opens a
  thinking block (`<|content_thinking|>`) and the one that closes it (`<|end_message|>`). When the
  budget is spent, the next token of an open block is the closing marker, whatever the logits say, and
  for the rest of the reply the opening marker cannot be sampled (its logit is set to minus infinity).
  **`0` is the switch**: the reply has no thinking block at all. The thinking that was cut stays in
  `reasoning_content` as far as it got. The budget counts against `max_tokens` like every token.
  A model whose vocabulary does not have the two markers as single tokens: 400
  `thinking_budget_not_supported`.
* `usage.reasoning_tokens` is the count: the tokens inside thinking blocks, without the markers.

On the model, the question "What is 17 times 23?" (`tests/run-gpu.sh edit`): 161 thinking tokens of
195 by default; 0 of 29 with `budget_tokens: 0`; 24 of 56 with `budget_tokens: 24`; the answer is 391
in all three.

### Stop strings and sampling

`stop` ends the turn when one of its strings appears in the answer text. Thinking and tool calls are
not searched. The answer is cut before the string; `stop_reason` is `stop`. The token that completed
the string stays pending like the last token of a reply cut by `max_tokens`.

The sampler is llama.cpp's `common_sampler`: penalties, top-k, top-p, min-p, temperature, in this
order. `temperature` 0 selects the most probable token.

## Changing a conversation

### `PUT /sessions/{id}/messages`

```json
{"etag": "<the session's etag>", "messages": [ ...the whole conversation as it shall be... ]}
```

The messages of the body replace the conversation. Nothing is generated. `tools`, `tool_choice`,
`parallel_tool_calls` and `thinking.effort` may be sent as in a continuation; without them the
conversation is rendered with the options of the session's last turn. The answer is the session, with
the etag of the new messages. Uses: the replay after a cancelled or unwanted turn, a compaction, an
edited message, another tool list.

What happens to the KV state:

1. The server builds the token stream of the new conversation. As far as the old and the new
   conversation have the same messages it keeps the stored tokens (for a reply these are the ids the
   model sampled, which its text does not give back); the rest is rendered with the chat template.
2. It compares that stream with the stored one. The longest common **token** prefix is what the KV
   state could keep.
3. The context goes back in place to a **snapshot** (see "Checkpoints"): the snapshot of the largest
   boundary inside the common prefix is loaded and the full-attention cells after it are dropped
   (`seq_rm`), in 2 to 40 ms at any depth. Nothing is copied back and no second context is needed.
   When the new stream begins with everything the context holds, the context is not touched. When no
   snapshot lies inside the common prefix the context is emptied.
4. The tokens after that point are **not processed by this call**. The next continuation processes
   them, in chunks between the turns of other sessions, and reports them: its
   `usage.prompt_tokens - usage.cached_tokens`. The answer of the PUT says how many there are:
   `n_tokens - kv_tokens`.

| case | what is kept (`kv_tokens`) |
|---|---|
| the last turn dropped (a replay after a cancellation) | everything up to that turn: the snapshot of its start, **exact** |
| the last turn dropped, a new user message added | the same; the new message is processed by the next continuation |
| any earlier turn start that is still kept (the last 8, the pinned ones, one per power-of-two distance) | the snapshot of that boundary, **exact** |
| a point whose snapshot was thinned out | the nearest earlier snapshot; the gap is processed again by the next continuation (see below) |
| a compaction that keeps the system messages | the state after the system messages: the snapshot the first prompt left there |
| a change inside the first message (a system prompt edited near its end) | nothing, unless `--checkpoint-interval` put a snapshot before the change |
| another tool list, or another thinking effort | nothing: they open the prompt |
| the same messages | everything; nothing changes |

The rules of a continuation apply, and a refusal changes nothing: 428 / 412 on the etag, 409
`session_busy`, 409 `not_resident` (the session is not in `vram`: no state is loaded for this call),
409 `context_full` (the conversation does not fit the context; the detail gives the tokens needed),
409 `vram_full` (a session that never had a context gets one here). The history entry is `rewritten`,
with messages, tokens and `kv_tokens` before and after.

A conversation may end with a user message or a tool result. `POST continuation` with
`"messages": []` then generates the reply to it.

### Checkpoints: snapshots of earlier points

Only part of a session's state is not append-only: the sliding-window cells (the last 1,024 positions of
40 slots) and the recurrent state. The full-attention cells never change once written. That part is a
**snapshot**: 164 MiB at every depth for this model (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`). A live
session goes back to the point where it held N tokens by loading the snapshot of N and dropping the
full-attention cells from N on (`seq_rm`, in that order). The context is never copied, a second context is
never needed, and the result is bit-identical to the session at N (measured: `results/cheap-fork-design.md`
at 4k, 20k and 100k, and the stages `rollback`, `ephemeral` and `park` of `tests/run-gpu.sh`).

| snapshot | taken | cost |
|---|---|---|
| the start of every turn | with `--canonical-state on` (it is loaded back in place: that is the canonical state), or `--checkpoints` above 0 | 100 ms to host RAM; 2 ms more for the copy on the GPU (`--snapshot-device on`) |
| after the system messages that open a conversation (the compaction point) | once, while the first prompt is processed | one snapshot |
| every `--checkpoint-interval` tokens of a prompt (default: off) | while a prompt is processed | one snapshot each |
| a turn start pinned by the client: `"checkpoint": true` in the continuation | at the start of that turn | none more |

**What is kept** per session (`snapshot_policy.h`): every pinned snapshot, the compaction point, the
newest `--checkpoints` turn starts (default 8), and of the older ones the one nearest to each `head -
2^k` tokens for k = 13, 14, ... That is at most 8 + 1 + log2(head / 8,192) + pins snapshots: 14 at 300,000
tokens, 2.3 GiB. The thinning runs after every turn. Three bounds, all in host RAM: the snapshots of
one session together hold at most `--checkpoint-session-share` percent (default 50) of
`--checkpoint-budget-mb` (default 16384), and all sessions together at most the budget. Over a bound the
least valuable go first: thinned-out older ones, then recent ones (oldest first), then the compaction
point, then the pinned ones and the newest of a session. A snapshot that is also on disk gives up its RAM
only. They are a cache: a dropped snapshot costs processing time later and nothing else.

**A point whose snapshot was thinned out.** `PUT messages` (or a turn whose prompt shares a shorter prefix
with the stored stream) goes to the nearest earlier snapshot N0, and the next continuation processes the
stored tokens [N0, N) again as prompt. That replay is deterministic, but it is **not bit-identical to the
original turn** when the original generated those tokens one by one (decode kernels) and the replay
processes them as a prompt (prompt kernels). A boundary that still has its snapshot is exact; a replayed
one is exact only to itself (the same replay gives the same state). Pin the turns that matter.

**Parking and restarts.** A snapshot stays valid as long as the context holds the full-attention cells
below it. `PATCH memory` and `PATCH vram` keep the snapshots (they are in RAM; the state that comes back
holds the same cells). `PATCH disk` and a graceful shutdown write them next to the state
(`snapshots/<tokens>.bin`, listed with a SHA-256 in `meta.json`); after a restart they are on disk only
and are read when a rollback needs one. A crash loses the ones that were only in RAM (and the live state,
as before). A state that is rebuilt from the tokens (`state_lost`, a failed load, a resize that
reprocesses) drops all snapshots, because they belong to cells that the new context did not compute. A
fork has none. `GET /sessions/{id}` lists them (`checkpoints: [{"kv_tokens", "bytes", "pinned",
"compaction", "stored"}]`), `GET /stats` has the totals (`memory.checkpoints_bytes`,
`checkpoints_disk_bytes`).

### `POST /sessions/{id}/fork`

```json
{"etag": "<the session's etag>", "context_tokens": 16384}
```

Creates a session with the messages, the tokens and the options of this one, and a context of its own
in `vram` that holds a copy of the KV state: the state is serialized from the parent's context and
loaded into the new one. The parent's context is only read; the parent is not changed in any way.
The fork has the parent's etag, its own id, an empty usage and no snapshots. `context_tokens` is
optional (default: the parent's). 201 with `Location`.

It is for a side request: fork, run the turn on the fork (a summary of the conversation), delete the
fork. 409 `vram_full` when the second context does not fit or `--max-resident` is reached (nothing was
created; the default of 1 refuses every fork in `vram`: use `"commit": false`, or a fork to `memory`), 409 `not_resident`
when the parent is not in `vram`, 409 `session_busy`, 409 `context_too_small`, 428 / 412 on the etag.

`POST /sessions/{id}/fork` with `"tier": "memory"` or `"disk"` makes a parked copy and takes no VRAM: the
state is copied into host RAM (`memory`) or written to `state.bin` of the new session (`disk`), from the parent
in any tier that has a state (`vram`: serialized from the context; `memory`: the blob; `disk`: the file,
verified). The response has `tier` `memory` or `disk`; `PATCH vram` brings the copy into a context. 409
`memory_full` / `disk_full` when the copy does not fit its budget, 409 `not_resident` when the parent has no
state. Cost: one serialization of the parent's context (about 0.6 s per GiB) and, for `disk`, the write; no
second context and no VRAM, so a parent of 300,000 tokens can have any number of parked copies that the
budgets hold (each is a full state: the sealed chunk store of `results/cheap-fork-design.md` that would share
the prefix between copies is not built).

## Prefix cache

Every agent of a harness begins its prompt with the same tool declarations (`tools` are the first thing
the chat template renders), and for Beacon that is 53,478 of the first 54,231 tokens. The prefix cache keeps
the state of a context after that shared prefix and starts a new session from it: the prefix is loaded
(0.4 s per 1.7 GiB from RAM) instead of processed (110 s at 481 tokens/s).

* **What is stored.** When a session's context is empty (a new session, or one that goes back to nothing:
  `PUT messages` with other tools, a state that was lost), the server computes the *boundary* of the prompt:
  the tokens that every prompt with these tools shares, whatever its first message is (the tool block, found by
  rendering the options with a system probe and with a user probe, and keeping what is common). When the
  prompt processing reaches the boundary, the context goes through a snapshot and back in place (the
  canonical round trip, 2 ms) and its full state is saved as an entry. Entries are keyed by the SHA-256 of
  the engine tag, the micro-batch and the token ids.
* **What is used.** A prompt that begins with a stored entry loads the entry's state into the new context
  and processes only the rest (`diagnostics.prefix_cache.hit`, `kind: "whole"`, `usage.cached_tokens`). The
  state of an entry is valid at its own length only. A prompt that shares only the first `c` tokens of an
  entry (another tool list) is a miss, unless `--prefix-rung N` is set: then the entry also keeps the
  snapshot (164 MiB) at every multiple of N tokens below its boundary, and the new context loads the
  entry, goes back in place to the largest rung of at most `c` tokens (what a rollback does: load the
  snapshot, drop the full-attention cells above it) and processes from there (`kind: "rung"`). The cost of a
  partial match is the state load, the rollback (40 ms) and at most N tokens of replay.
* **Exactness.** The state at the boundary is the state of the context after the canonical round trip at
  that position, in every session that passes it: the session that computes the prefix, and the one that
  loads it, continue from the same bytes with the same micro-batches (the evaluation ends at each rung
  and at the boundary, in both). A new session with a cached prefix gives the same first-token logits, reply
  and etag as one that computed it (stage `prefix`). The numerics are those of a session that went through
  the round trip, so they differ from a server without the prefix cache by the usual live-against-restored
  difference (`--canonical-state` explains it); a server with `--prefix-cache-mb 0` never makes the round trip.
* **Budgets.** `--prefix-cache-mb` for RAM and `--prefix-cache-disk-mb` for disk; the least recently used
  entry goes first; an entry bigger than the RAM budget lives on disk only and is read when it is needed
  (SHA-256 checked). The disk bytes count in the total of the disk tier (`--disk-budget-mb`). Entries of the
  disk survive a restart; one of another engine tag or with a damaged file is removed.
* **Endpoints.** `GET /prefix-cache` (entries with `kv_tokens`, `state_bytes`, `rungs`, `stored`, `hits`;
  counters), `DELETE /prefix-cache/{id}`, `DELETE /prefix-cache`; `GET /stats` has `prefix_cache` and the bytes
  in `memory`. `--batching on` has no prefix cache.
* **The cost of storing**: one `save_state` on the engine thread when an entry is made (1.1 s at 1.7 GiB; the
  other sessions wait for it) and one 164 MiB snapshot per rung; the disk write runs in the background.

### Ephemeral turns: `"commit": false`

```json
{"etag": "<the session's etag>", "commit": false, "stream": true, "max_tokens": 1024,
 "messages": [{"role": "user", "content": "Summarize this conversation for a compaction."}]}
```

A continuation with `"commit": false` answers from the state of the session and then **rolls the
session back** to what it was before the request. For a side request on a long conversation, where a
fork is not possible: it needs no second context.

* The messages of the request are appended for this turn only. The reply is generated and returned as
  usual (stream, tools, thinking, sampling parameters). The response has `"committed": false`, and its
  `etag` is the etag the session had before the request and still has.
* Nothing is stored: `messages`, `etag`, `n_tokens`, `kv_tokens`, `usage`, `updated_at` and
  `last_stop_reason` of the session do not change.
* The KV state goes back exactly. The turn takes the snapshot of its start (the one `--canonical-state
  on` loads back for every turn; an ephemeral turn takes it whatever the flag says), and when the turn ends the
  snapshot is loaded again and the cells the turn wrote are dropped. The next turn starts from the same
  bytes as if the ephemeral turn had never run, so it computes the same reply. Tested as an A/B on the
  fake engine, over HTTP and on the model. No second context, no copy of the state.
* While it runs the session is `busy`: `PATCH`, `PUT messages` and `fork` answer 409 `session_busy`,
  and another continuation for the session waits (its etag still holds afterwards).
* A cancellation (`DELETE .../continuation`, a closed connection, a shutdown) rolls back in the same
  way; the partial reply is returned with `stop_reason: "cancelled"`.
* It leaves no snapshot and drops none.
* Cost over a normal turn: the snapshot and its load at the start and one load at the end: about 0.15 s
  at any depth (it was 2.3 to 8.8 s at 100,000 to 300,000 tokens with a full state). A turn whose prompt
  does not extend the stored tokens (other tools, another thinking effort) is processed from an older
  snapshot, overwriting full-attention cells; it keeps a full state for the end and loads it back, at the
  old cost.
* On an empty session the turn leaves an empty session, without a context. 400
  `ephemeral_not_supported` with `--state-moves off`. If the state does not load back, the session
  goes to `none` with a `state_lost` history entry, as for any turn that cannot be taken back.

Costs of these calls, measured: `../../results/kv-server.md`.

## Long contexts

`--max-context-tokens N` sets the upper bound of `context_tokens` (default 65536; the flag accepts up
to 16,777,216). What was checked for conversations of 200,000 to 400,000 tokens and contexts up to a
million:

* **Indexes.** Tokens and positions are 32-bit signed in the library and here; counts and byte sizes
  are 64-bit. Nothing counts in 16 bits. The unit test `long_contexts_and_the_share_of_one_session`
  runs a conversation of 600,000 tokens in a context of 1,000,000 on the fake engine: turns, a move to
  memory and back, checkpoints, an ephemeral turn.
* **Request bodies.** A replay of a conversation costs about 4 bytes of JSON per token: 1.2 MB for
  300,000 tokens, far below the 64 MiB of `--max-body-mb`. At most 65,536 messages per request.
* **The record.** `meta.json` holds the token ids as a JSON array and is rewritten at every committed
  turn: about 7 bytes per token (2.8 MB at 400,000 tokens).
* **State sizes.** 164 MiB plus 32 KiB per token: 3.2 GiB at 100,000 tokens, 6.3 GiB at 200,000, 9.3
  GiB at 300,000, 12.4 GiB at 400,000. A state is one buffer in host RAM while it is saved, loaded or
  parked in `memory`, and one file in `disk`. `PATCH memory` and `PATCH disk` hash it (SHA-256).
  A turn takes one snapshot (164 MiB) at its start, whatever the depth.
* **Snapshots.** Bounded by `--checkpoints`, `--checkpoint-session-share` and `--checkpoint-budget-mb`
  (see "Checkpoints"). 164 MiB each at every depth: with the defaults a session keeps 8 + log2(depth /
  8,192) + 1 of them (14 at 300,000 tokens, 2.3 GiB), and the budget of 16 GiB holds about 100. Without
  one `PUT messages` empties the context and the next continuation processes the conversation again.
* **VRAM** is the limit that binds. With the q8 model 8.5 GiB are free on the fuller GPU of this
  host. A context takes there 3.0 GiB at 100,000 tokens, 5.2 GiB at 200,000, 6.7 GiB at 300,000 and
  7.2 GiB at 350,000 (F16 cache, the micro-batch of the capacity, see below). Contexts up to 350,000
  tokens fit; 400,000 do not (409 `vram_full`). Measured figures, growth included:
  `../../results/kv-server.md`.
* **Micro-batch at depth.** The attention bias of a prompt evaluation is cells x tokens x 24 heads in
  F32, and the library reserves it for the whole capacity when it creates a context: 14.7 GB for a
  micro-batch of 512 at 300,000 cells, 1.8 GB for 64. A context therefore gets the micro-batch
  `micro_batch_for(capacity)` (`src/engine.h`): about 2^26 / (6 x capacity) tokens, a multiple of 8,
  at least 8, at most `--ubatch`. The bias then stays below 1 GiB. With the default 64: 64 up to
  174,762 tokens, 48 at 200,000, 32 at 300,000, 24 at 400,000, 8 at 1,000,000. The log line of a new
  context names it. The prompt chunk of a context is its micro-batch (`--prefill-chunk` sets the chunk,
  not the micro-batch). The value comes from the capacity, not from the cells in use: the reserve is
  made for the capacity, and the library splits a chunk larger than the micro-batch of the context.
  Two contexts of the same capacity compute the same; after a growth the prompts of the session are
  processed in the micro-batch of the new capacity.
* **Growth.** `PATCH context_tokens` on a session in `vram` saves the state to host RAM, frees the old
  context, creates the new one and loads the state into it. The peak VRAM is the larger of the two
  contexts, not their sum (the fake engine test `resident_growth_of_the_only_resident_frees_the_old_context_first`
  asserts it: 16,384 to 24,000 tokens peaks at the new context, 3,256 MiB, where both at once would be
  5,560 MiB). With the q8 model the growth of a session from 100,000 to 200,000 tokens needs 5.2 GiB
  of the 8.5 GiB free, where the old order needed 3.0 + 5.2 GiB. A growth whose new context does not fit
  alone (with the q8 model: 400,000 tokens) is refused with 409 `vram_full`, and the old capacity is created
  again from the saved state. The earlier measurements of the two-step way (`PATCH memory`, `PATCH
  context_tokens` on the record, `PATCH vram`: at 93,700 tokens 9.9 s + 0.03 s + 10.2 s, at 185,000
  tokens 19.4 s + 0.05 s + 22.9 s, with the SHA-256 of the parked state) are what a client pays when it
  wants the state on disk too. The one-call growth was not timed on the GPU.
* **Measured at depth** (`tests/run-gpu.sh deep`: one session filled through the API in four GPU
  jobs, parked on disk between them). 299,254 tokens in a context of 300,000 on the q8 model: prompt
  processing falls from 533 tok/s (first 23,000 tokens, micro-batch 64) to 164 tok/s (at 293,000,
  micro-batch 32), 1,176 s for the whole conversation; the state round trip of a turn takes 8.8 s
  there, a turn of 48 tokens 10.9 s, an ephemeral turn 13.4 s with the same reply; the shutdown
  writes the state in 62 s, `PATCH vram` from disk takes 34 s.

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

Measured throughput for both: `../../results/kv-server.md`. Decode in total at 4,000 tokens of
history: 59, 59 and 55 tok/s for one, two and four sessions by default; 51, 69 and 81 with `--batching
on`. The library puts sequences into one evaluation only when their ids are neighbours, in ascending
order: the server orders them and gives a new session the lowest free sequence, but two active
sessions on sequences 0 and 2 are evaluated one after the other.

### Exact replies

Two things decide whether the same conversation gives the same reply at temperature 0:

* `--canonical-state on` (default) removes the difference between a live context and a restored one: the
  snapshot of the start of every turn is loaded back in place (164 MiB, 2 to 100 ms), no full state
  round trip.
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
(the model backend's tag), `prompt_key`, `options` (the tools and the thinking effort the tokens were rendered
with), `turn_ends` (pairs `[n_messages, n_tokens]`: where a prefix of the messages ends in the tokens),
`last_stop_reason`, `history`. Ids are 128 random bits in hex.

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
the whole conversation is rendered. (3) The snapshot of the start of the turn is taken and, with `--canonical-state on`, loaded back in
place. (4) The tokens the state does not cover are fed in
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

* **`--canonical-state` costs one snapshot and one load of it per turn** (about 0.14 s at any depth, 4 ms
  with the device copy), on the engine thread: the other turns wait for it. It is what makes a reply
  independent of where the state was parked, and what lets a cancelled prompt leave the session untouched.
  With `off`, a session that was parked continues slightly differently above 1024 tokens, with the new kernels
  as before (results file).
* A rollback is exact to a boundary that has its snapshot. A boundary that was thinned out is reached by
  replaying a gap from the nearest earlier snapshot, which is deterministic but not identical to the
  original decode. A rollback needs the full-attention cells below the boundary: it works on a live
  context (and on one restored from a state), not across a rebuild from the tokens.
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
