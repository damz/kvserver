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
| `PUT /sessions/{id}/messages` body `{"etag", "messages": [...]}` | replace the conversation, keep the KV state of the common prefix, generate nothing; 200 with the session |
| `POST /sessions/{id}/fork` body `{"etag", "context_tokens"?}` | a new session in `vram` with a copy of the messages and of the KV state; 201 |
| `DELETE /sessions/{id}/continuation` | cancel the turns of the session; 200 with the session and its etag once they have ended; 409 `not_generating` |
| `DELETE /sessions/{id}` | end of the conversation; cancels a generation in progress; 204 |
| `POST /sessions/{id}/fork` body `{"etag", "tier": "memory"\|"disk"}` | a parked copy of the state: no VRAM, no context |
| `GET /prefix-cache`, `DELETE /prefix-cache`, `DELETE /prefix-cache/{id}` | the stored prompt prefixes (see "A new agent: the prefix cache") |
| `GET /stats` | sessions per tier, memory in use, queue, cache hit rate, throughput |
| `GET /health` | `{"status": "ok"}` |

Shapes a client may rely on (each is held by a test over HTTP):

- `GET /sessions` answers `{"sessions": [ ... ], "max_resident": N, "residents": K}` and nothing else in the object. Each element has
  exactly `id`, `etag`, `tier`, `busy`, `n_messages`, `n_tokens`, `kv_tokens`, `context_tokens`,
  `updated_at`, with the values `GET /sessions/{id}` gives. The order is the order of the ids.
- `updated_at`, `created_at` and `history[].at` are RFC 3339 in UTC with milliseconds:
  `2026-11-26T16:01:19.154Z`, always 24 characters. `updated_at` moves when a turn commits and on
  `PUT messages`; not on a tier move or a resize.
- `PATCH`, `PUT messages` and `fork` on a session that generates: 409 `session_busy` with
  `Retry-After: 1`, nothing changed. `DELETE /sessions/{id}` and `DELETE .../continuation` are the
  two calls that act on a busy session.
- `GET /sessions/{id}` also has `last_stop_reason` (`stop`, `length`, `tool_calls`, `cancelled`, or
  `null`) and `checkpoints` (the snapshots of earlier turn starts: `[{"kv_tokens", "bytes", "pinned", "compaction", "stored"}]`).

## The rule: the server never manages the KV state for you

A continuation does exactly one thing: it appends messages and generates. It never loads a state,
never grows a context, never evicts another session. When it cannot run, it fails with a 409 that
changes nothing and says which call to make:

| 409 code | meaning | the client's move |
|---|---|---|
| `not_resident` | the session's state is in `memory`, `disk` or `none` (`details[0].code` is the tier) | `PATCH {"tier": "vram"}`, then repeat |
| `context_full` | prompt + `max_tokens` + 16 does not fit (`details[0].message` is the number of tokens needed) | `PATCH {"context_tokens": N}` with N at least that number, or lower `max_tokens`, or compact |
| `vram_full` | no room for a context (a first turn, `PATCH vram`, a fork in `vram`, a resize), or `--max-resident` sessions hold one already. `details` lists the residents (see "One resident session at a time") | wait for the slot, or park or delete a resident session (`PATCH {"tier": "memory"}` or `"disk"`), then repeat |
| `memory_full`, `disk_full` | `PATCH memory` / `PATCH disk` beyond `--memory-budget-mb` / `--disk-budget-mb` | move or delete another session |
| `session_busy` | `PATCH` while the session generates | wait (`Retry-After`), or cancel the turn |
| `context_too_small` | `PATCH context_tokens` below what the session holds | |
| `state_lost` | `PATCH memory` found a damaged state file; the session is now in tier `none` | `PATCH {"tier": "vram"}` rebuilds the state from the stored tokens |

Tiers: `vram` (a live context, ready to continue), `memory` (the serialized state in host RAM), `disk`
(the state in a file), `none` (no state: only `PATCH vram` helps, and it processes every token again).
A session that never had a turn is in `vram` without a context; its first continuation creates the
context (`vram_full` is possible there).

## One resident session at a time

VRAM holds one session. The server starts with `--max-resident 1`: at most one session has a live
context (tier `vram` with `kv_tokens` held, or a context created for it). Any call that would create a
context for a second session fails with 409 `vram_full` and `Retry-After: 1`. These calls are the first
continuation of a session (ephemeral included), `PATCH {"tier": "vram"}`, `PUT .../messages` with a
conversation on a session that has no context, and `POST .../fork` in `vram`. `PUT /sessions`, a
fork or a `PATCH` to `memory` or `disk`, and `DELETE` use no VRAM and are always allowed.

```
409  Retry-After: 1
{"error": {"code": "vram_full", "message": "at most 1 session(s) may hold a context in VRAM ...",
  "details": [{"id": "6148f314...", "tier": "vram", "kv_tokens": 5209, "context_tokens": 312320,
               "idle_seconds": 840.2, "busy": false}]}}
```

How a client treats it:

- **Wait for the slot.** The holder is usually a session of the same client with a turn in progress
  (`busy: true`) or about to start. Wait for `Retry-After` and repeat. Do not create a replacement
  session, and do not abandon the one that was refused: it is intact, nothing was changed.
- **Choose a holder to park.** `details` has what is needed: `PATCH {"tier": "memory"}` (fast to come
  back) or `"disk"` on the one that is idle and not `busy`, then repeat. A busy resident cannot be
  moved (409 `session_busy`).
- **Replace a session** with `DELETE` of the old one, then a first call on the new one. `DELETE`
  frees the context before it answers.
- **Grow the resident** with `PATCH context_tokens`: the old context is freed before the new one is
  created, so the peak is the larger of the two. A growth that does not fit alone is refused with the
  session as it was.
- An ephemeral turn or a continuation on a session in `memory`, `disk` or `none` is refused with
  `not_resident` first: promote it (and wait for the slot) with `PATCH {"tier": "vram"}`.
- `GET /stats` has `sessions.max_resident`, `sessions.residents` and `sessions.resident_sessions`
  (ids). `GET /sessions` has `max_resident` and `residents`.

**The server deletes empty sessions.** A session with no messages, no tokens and no state that no call
touched for `--empty-session-ttl-seconds` (60 by default; never younger than 5 s) is deleted, with its
context if it has one. This is a safety net for clients that leak sessions, and the one exception to
"the server never deletes". A session that was emptied by `PUT messages` with `[]` is covered. Keep
using `DELETE` for sessions that are finished.

The server changes a tier on its own in exactly these cases, each recorded in `history`:

- graceful shutdown (`SIGTERM`): every state is written to disk; after the restart every session is
  in `disk` and nothing returns to VRAM until the client asks (`event: shutdown`);
- a crash: states that were in VRAM or RAM are gone, the sessions are in `none` (`event: startup`);
- a turn cancelled while its prompt was being processed, on a server started with `--checkpoints 0
  --canonical-state off`: the context cannot be rolled back and is released (`event: state_lost`). With
  the defaults the context goes back to the snapshot of the start of the turn and nothing changes.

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
 "tool_choice": "auto", "parallel_tool_calls": true,
 "thinking": {"effort": "high", "budget_tokens": 256}}
```

Only `messages` is required besides the etag. `messages` may be `[]` when the session's conversation
ends with a user message or a tool result (after `PUT messages`): the turn answers what the session
holds; otherwise an empty list is 409 `nothing_to_answer`. Unknown members are a 422. `temperature` 0 is greedy and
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

**Tools.** `tools` are rendered with the model's own chat template, as the first thing in the prompt:
`<|message_system|>tool_declare<|content_xml|>[{"description","name","parameters","type"}, ...]<|end_message|>`,
the keys of every object sorted, the tools in the order of the request. The reply's calls have ids
`call_<24 hex>`; send one `tool` message per call in the next continuation. That turn processes only
the results: `cached_tokens` equals the session's `kv_tokens` before it. `tool_choice`: `auto`,
`none`, `required`. `parallel_tool_calls: false` limits a reply to one call.

The identity of a tool list, exactly:

- Two lists are the same when the template renders them to the same text. The **order of the tools
  counts** (a client that sorts its tools by name sends a stable list), and so does every byte of a
  name, a description and a `parameters` schema.
- The order of the members inside a tool or inside a schema does not count (the template sorts
  them). `tool_choice` and `parallel_tool_calls` do not count (the template renders nothing for
  them): they may change on every turn at no cost.
- `thinking.effort` counts in the same way (see below).
- A turn, or a `PUT messages`, with **another list and the same messages keeps the session**: same id,
  same messages, same etag. The server renders the conversation with the new list, compares the
  token stream with the stored one, and reprocesses from the last checkpoint at or before the first
  changed token (`prefix_mismatch: true` on a turn; `usage.cached_tokens` is what was kept). The
  first changed token is inside the tool block, which opens the prompt, and with the default flags no
  checkpoint lies before it: **the whole conversation is processed again**. `--checkpoint-interval N`
  keeps at most the tokens before the change, which is a part of the tool block only. The template
  does not allow more: every token after the block depends on it. Change the list between
  conversations, not within one.

**Thinking.** `thinking.effort` (`none`, `minimal`, `low`, `medium`, `high`, `max`) is the template's
`reasoning_effort`: a system line near the start of the prompt (`Thinking effort level: 0` to
`0.99`). Not sent: `high`. It is part of the prompt like the tools: choose it at the first turn of a
session and keep it, or pay a full reprocessing. It is advice to the model: with `none` the model
still thinks. `thinking.budget_tokens` is the control that holds: the server counts the tokens the
model samples inside thinking blocks, and when the budget is spent it closes the open block (the
closing marker is the next token) and forbids the marker that opens another one for the rest of the
reply. `0` switches thinking off for the turn. It is not part of the prompt and may change on every
turn at no cost. `usage.reasoning_tokens` reports the count. The thinking that was cut stays in
`reasoning_content`. Measured on one question: 161 thinking tokens of 195 without a budget, 0 of 29
with `budget_tokens: 0`, 24 of 56 with `24`, the same answer in all.

A call whose arguments are not a JSON object (a reply cut by `max_tokens`, or a model error) is
not part of the stored message (the chat template cannot render it, and a session whose history held
one would answer 500 to every later turn): its index is in `diagnostics.malformed_tool_calls`, what the
model wrote is in `diagnostics.dropped_tool_calls` (`index`, `id`, `name`, `arguments`), and the stream
closes it with `tool_call_done.valid: false`. The session goes on; the next turn is processed from the
snapshot before the cut reply. Do not execute it. `diagnostics.unparsed: true` means the model's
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

## Changing a conversation: `PUT /sessions/{id}/messages`

```
PUT /sessions/6148f314.../messages
{"etag": "<the session's etag>",
 "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "Summary so far: ..."}]}

200  ETag: "<new etag>"
{"id": "6148f314...", "etag": "<etag of the new messages>", "tier": "vram",
 "n_messages": 2, "n_tokens": 1630, "kv_tokens": 1024, "context_tokens": 8192,
 "messages": [...], "checkpoints": [{"kv_tokens": 1024, "bytes": 205000000}],
 "last_stop_reason": null, "history": [..., {"event": "rewritten", "from": "vram", "to": "vram",
   "detail": "messages 9 -> 2, tokens 5210 -> 1630 (1031 in common), kv_tokens 5209 -> 1024", ...}], ...}
```

`messages` is the whole new conversation; it may end with any role, and it may be empty. Optional:
`tools`, `tool_choice`, `parallel_tool_calls`, `thinking.effort` (without any of them the options of
the session's last turn are used). Nothing is generated.

The server renders the new conversation, keeps the **longest common token prefix** with the stored
tokens as far as it has a state for it, and replaces the stored messages:

- Only part of the state is not append-only: the sliding-window cells and the recurrent state. The
  server keeps **snapshots** of it (164 MiB at every depth) for earlier turn starts, in host RAM. It
  loads the largest one that lies inside the common prefix and drops the full-attention cells after it,
  in place: 2 to 40 ms at any depth, no second context. `kv_tokens` of the answer is what the context
  holds now; it is at most the common prefix, and it is 0 when no snapshot lies inside it.
- The rest, `n_tokens - kv_tokens`, is processed **lazily, by the next continuation**, at the speed of
  prompt processing (about 500 tok/s), in chunks between the turns of other sessions. It shows there
  as `usage.prompt_tokens - usage.cached_tokens`. The PUT itself costs a snapshot load (under 0.1 s).
- As far as old and new conversation have the same messages, the stored tokens are kept as they are,
  so a reply the model generated keeps the ids it sampled.

Snapshots exist at: the start of every turn, the end of the system messages that open a conversation,
every `--checkpoint-interval` tokens of a prompt when that flag is set, and the start of a turn that
the client pinned with `"checkpoint": true`. A session keeps the last 8 turn starts (`--checkpoints`),
the compaction point, the pinned ones, and older turn starts thinned to one per power-of-two distance
from the head (14 at 300,000 tokens, 2.3 GiB); all sessions together 16 GiB
(`--checkpoint-budget-mb`). A session lists its own in `checkpoints`. They survive `PATCH memory`,
`PATCH disk` and a graceful restart (written next to the state); a crash loses the ones that were only
in RAM.

A boundary that has its snapshot is reached **exactly**: the next reply is the one the session would
have given at that point. A boundary whose snapshot was thinned out is reached through the nearest
earlier snapshot, and the gap is processed again as prompt. That replay is deterministic but not
identical to the original decode of those tokens (other kernels). Pin (`"checkpoint": true`) the turns
that you must be able to come back to exactly.

| the change | `kv_tokens` after the PUT | cost at the next continuation |
|---|---|---|
| the last turn dropped: replay after a cancelled turn | the snapshot of the start of that turn (exact) | the new messages only |
| an earlier turn start that is kept (the last 8, pinned, power-of-two spaced) | its snapshot (exact) | the new messages only |
| a point whose snapshot was thinned out | the nearest earlier snapshot | the gap, as prompt (not identical to the original decode) |
| compaction, system messages unchanged | the state after the system messages | everything after them |
| a system prompt changed near its end | 0 (with `--checkpoint-interval N`: the last multiple of N before the change) | the conversation from there |
| another tool list, another `thinking.effort` | 0 | the whole conversation |
| nothing changed | unchanged | nothing |

Errors, all without effect: 428 / 412 (etag), 409 `session_busy`, 409 `not_resident` (bring the session
to `vram` first), 409 `context_full` (`details[0].message` is the tokens needed), 409 `vram_full` (a
session that never had a context gets one here), 422.

Replay after a cancelled turn, two equivalent ways: `PUT` the messages up to the last good reply and
continue with the user message; or `PUT` them with the user message at the end and continue with
`"messages": []`.

## A side request: `POST /sessions/{id}/fork`

```
POST /sessions/6148f314.../fork
{"etag": "<the session's etag>"}

201  Location: /sessions/9b2c...  ETag: "<the same etag>"
{"id": "9b2c...", "etag": "<the same etag>", "tier": "vram", "kv_tokens": 5209, "n_tokens": 5210,
 "messages": [...the parent's...], "checkpoints": [], "history": [{"event": "forked", "detail": "from 6148f314...", ...}], ...}
```

A new session with the parent's messages, tokens and options, and a context of its own that holds a
copy of the KV state. The parent is read, never written: its etag, its state and its replies are what
they would be without the fork. `context_tokens` is optional (default: the parent's). Run the side
turn on the fork (`POST /sessions/9b2c.../continuation`), then `DELETE` it.

Errors: 428 / 412 (etag), 409 `not_resident` (the parent must be in `vram`), 409 `vram_full` (no room
for the second context, or `--max-resident` reached; nothing was created), 409 `session_busy`, 409 `context_too_small`.
With the default `--max-resident 1` a fork in `vram` is always refused (the parent is the resident):
use `"commit": false` for a side request, or a parked fork (`"tier": "memory"`).

With `--fused-visit off` and `--canonical-state on` the fork answers a message exactly as the parent
would (tested on the model, with the reply of the parent to the same message afterwards).

`"tier": "memory"` or `"disk"` makes the copy parked: the state is copied into host RAM, or written to
the new session's `state.bin`, and no context is created. The parent may be in any tier that has a state.
The response has that tier; `PATCH vram` brings the copy into a context when it is needed. 409
`memory_full` / `disk_full` when the copy does not fit. Use it to keep many branches of a long session
without VRAM; each parked copy is a whole state (32 KiB per token).

## A new agent: the prefix cache

The first prompt of a Beacon agent is 54,231 tokens, 53,478 of which are the declaration of the tools
(the template renders `tools` first). A server started with `--prefix-cache-mb` stores the state after the
tool block the first time any session processes it, and starts every later session with the same tools
from that state: 0.4 s to load instead of 110 s to process. Nothing in the requests changes. The turn's
`diagnostics.prefix_cache` says what happened:
`{"hit": true, "kind": "whole", "tokens": 53478, "entry": "<id>", "created": null, "load_ms": 410}`.
`usage.cached_tokens` counts the tokens from the cache. `kind: "rung"` (with `--prefix-rung`): the
tool lists share only the first part; the session started from the nearest snapshot below it and
processed the rest.

What the client must keep stable for a hit:

1. **The tools, byte for byte and in order, before anything else.** The cache key is the token ids of the
   tool block. A tool added, removed, reordered or reworded changes every token after it: with
   `--prefix-rung N` the part before the change is still used (rounded down to a multiple of N); without it,
   nothing. Put the tools that differ between agents (the sandbox tools) after the ones that all agents
   share, in a fixed order, and keep the whole list identical for agents of the same kind.
2. **`thinking.effort`.** It is rendered after the tools and does not change the tool block, but it
   does change what follows: the same entry serves any effort.
3. **Volatile text after the tools.** The system message (name, ids, dates, project fields) comes after the
   tool block in the prompt, so it may differ for every agent. Do not put anything that varies (a clock, a
   session id) into a tool description.
4. **The micro-batch.** An entry made by a session with micro-batch 64 serves sessions of capacity up to
   174,762 tokens; larger capacities have a smaller micro-batch and their own entries.

`GET /prefix-cache` lists the entries (`kv_tokens`, `state_bytes`, `rungs`, `stored`: `ram`, `ram+disk`,
`disk`, `hits`) and the counters; `DELETE /prefix-cache/{id}` removes one (the next session that needs it
processes the prefix again and stores it). A turn that makes an entry pays one state save (about 1.2 s
at 1.7 GiB) on the engine thread.

## A side request on a long conversation: `"commit": false`

```
POST /sessions/6148f314.../continuation
{"etag": "<the session's etag>", "commit": false, "stream": true, "max_tokens": 1024,
 "messages": [{"role": "user", "content": "Summarize this conversation for a compaction."}]}

200 (or the stream; its `done` event is this body)
{"etag": "<the same etag>", "committed": false, "message": {"role": "assistant", "content": "..."},
 "usage": {...}, "tier": "vram", "kv_tokens": <as before the request>, "diagnostics": {...}}
```

An ephemeral turn: the messages are appended for this turn only, the reply is generated and returned,
and then the session is rolled back to its state before the request. The etag does not change, the
history does not grow, the usage of the session does not change. The KV state (cells, recurrent
state, sliding-window cells) goes back to the snapshot of the turn's start (164 MiB, 2 to 100 ms at
any depth; the snapshot every turn loads back under `--canonical-state on`): a normal continuation afterwards computes
exactly what it would have computed without the ephemeral turn (A/B tests on the fake engine and on
the model: a fresh session against a session after an ephemeral turn).

- The session is busy while the turn runs: 409 `session_busy` for `PATCH`, `PUT messages`, `fork`; a
  second continuation waits and then runs (its etag still holds).
- Cancel (`DELETE .../continuation` or a closed connection) rolls back as well; the partial reply
  comes with `stop_reason: "cancelled"` and `committed: false`.
- It needs no second context, unlike a fork: use it when the history is long. It costs one state load
  at its end (0.5 s at 54,000 tokens; see the results file for more).
- Preconditions and refusals are those of any continuation (428 / 412, `not_resident`,
  `context_full`: the side request and its reply must fit the context).

### Ephemeral turn or fork

| | `"commit": false` | `POST .../fork` |
|---|---|---|
| VRAM | none beyond the session's context | a second context of the same capacity |
| host RAM while it runs | one serialized state (32 KiB per token) | one serialized state, during the copy |
| side work | one turn | several turns, tools, its own history |
| the session meanwhile | busy (409 `session_busy`, continuations wait) | free: the parent can run turns |
| at 150,000 tokens and more | the way to do it | does not fit beside the parent (409 `vram_full`) |

Use the ephemeral turn for the summary of a compaction: generate the summary with `"commit": false`,
then `PUT /sessions/{id}/messages` with `[system, summary]` (the checkpoint after the system
messages makes that rewrite cheap; see "Long conversations").

## Long conversations

For agents that compact at 200,000 tokens and stop at 300,000. Start the server with
`--max-context-tokens 400000` (default 65,536). Figures for the q8 model on 2 x A4000, F16 cache,
`--canonical-state on`; details in `README.md` ("Long contexts") and the results file.

- **What fits.** A context of up to 350,000 tokens fits in VRAM beside the model (6.6 GiB on the
  fuller GPU at 300,000), 400,000 does not (409 `vram_full`). The KV state is 32 KiB per token: one
  session at 200,000 tokens or more leaves room for small sessions only. Park the others first.
- **Size the context once.** A growth to 200,000 or more never fits live (two contexts), so it is
  `PATCH memory`, `PATCH context_tokens`, `PATCH vram`: 20 s at 94,000 tokens, 42 s at 185,000 (the state goes through host RAM).
  Create an agent's session with the capacity it may need (300,000 plus the reply).
- **Prompt speed falls with depth.** About 530 tok/s up to 23,000 tokens, 385 at 90,000, 250 at
  185,000, 200 at 207,000, 164 at 293,000 (the micro-batch of a context shrinks with its capacity:
  64, 48, 32). Processing 292,800 tokens took 1,130 s in all: a replay of a conversation of 300,000
  tokens takes about 20 minutes. Give requests a client timeout of an hour.
- **Every turn takes a snapshot** under `--canonical-state on` and loads it back in place: about 0.14 s
  at any depth (it was a full state round trip of 2.3 s at 94,000 tokens, 5.0 s at 185,000, 8.0 s at
  293,000). It is what makes a reply independent of where the state was parked.
- **Request bodies.** About 4 bytes of JSON per token: 1.2 MB for 300,000 tokens, far below the
  64 MiB limit.
- **Snapshots.** 164 MiB each at every depth, so a session of 300,000 tokens has its last 8 turn starts
  and the thinned older ones (2.3 GiB), and dropping the last turn of a long session by `PUT messages`
  is a 40 ms rollback, not a replay. The snapshot after the opening system messages stays: a compaction
  is cheap (`PUT [system, summary]` loads it and processes the summary only).
- **Compaction, the whole sequence.** `POST .../continuation` with `"commit": false` and the request
  for a summary; `PUT /sessions/{id}/messages` with `[system, summary]`; continue. No second context
  at any point.
- **Parking.** `PATCH memory` and `PATCH disk` hash the state (SHA-256): about 10 s per 3 GiB. A
  shutdown writes every state in VRAM to disk: 45 s at 207,000 tokens, 63 s at 293,000. A start
  then finds the session in `disk`; `PATCH vram` took 25 s at 207,000 tokens.

## Concurrency, queue, capacity signals

- Up to `--max-active` (1 by default) turns are evaluated at once, the others wait in arrival order
  within their priority. With `--batching off` a higher value is time slicing between sessions, not
  more throughput. A turn whose prompt is long is processed in chunks between the tokens of the
  others, so no stream stalls for a whole prompt.
- 429 `queue_full` (more than `--max-queue` waiting) and 503 `overloaded` (waited longer than
  `--queue-timeout`) and 503 `shutting_down` carry `Retry-After` in seconds, and so do 409 `vram_full`, `memory_full`, `disk_full` and `session_busy` (1 second: another client's call, or the end of the turn, lifts them). These, and the 409s
  of the table above after the stated move, are the retryable errors.
- `GET /stats`: `turns.active`, `turns.queued`, `limits`, `sessions.by_tier`, `sessions.residents`,
  `sessions.resident_sessions`,
  `memory.vram_free_bytes`, `memory.vram_contexts_bytes`, `memory.ram_states_bytes`,
  `memory.disk_states_bytes`, `tokens.cache_hit_rate`, `throughput`, `states_lost`.
- A reply at temperature 0 does not depend on what else runs or where the state was parked when the
  server runs with `--fused-visit off` (13 to 16 % slower decoding) and the default
  `--canonical-state on`. With the default kernels a reply can differ between two runs of the same
  conversation. `--batching on` gives more tokens per second in total for two or more
  sessions (78 against 55 for four) and makes a reply depend on what shares the batch.

## Recommended lifecycle for an agent

| event in the client | call |
|---|---|
| agent created | `PUT /sessions` with a `context_tokens` sized for the agent (resizing later costs a state copy) |
| every model call | `POST .../continuation` with the new messages only (the user message, or the tool results) and the etag of the previous response |
| waiting for a tool or a person, seconds to minutes | nothing |
| VRAM is needed for another agent (`vram_full`) | wait for `Retry-After` while the holder is `busy`; else `PATCH {"tier": "memory"}` on an idle resident from `details`, then repeat |
| a session is replaced | `DELETE` the old one first, then create the new one |
| idle for long | `PATCH {"tier": "disk"}` |
| resuming a parked agent | `PATCH {"tier": "vram"}`, then the continuation |
| `context_full` | compact, or `PATCH {"context_tokens": N}` |
| compaction, an edited history, a replay | `PUT /sessions/{id}/messages` with the new conversation; then the continuation. Only what follows the last checkpoint inside the common prefix is processed |
| a summary or another side request | a continuation with `"commit": false` (no second context; the session is rolled back). `POST .../fork` when the side work has several turns and the VRAM allows a second context |
| the user interrupts | `DELETE .../continuation` (the answer and the `done` event carry the etag of the partial reply), or close the connection and `GET` the session |
| agent deleted | `DELETE /sessions/{id}` |
| server restarted | `GET /sessions`: every session is in `disk` (or `none` after a crash); `PATCH vram` the ones in use |

A state is a cache of the session's tokens. Losing it never loses the conversation.
