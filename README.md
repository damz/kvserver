# kv-server

A minimal HTTP server on top of llama.cpp with an explicit KV cache management per session and
hash-checked continuations. One process, one model, any number of sessions; each session keeps its
conversation as the authority and its KV state only as a cache that lives in one of three tiers.

```
        PUT /sessions/{id}  ──►  messages (the authority)  ──►  etag = SHA-256 stream over the messages
                                   │ rendered with the chat template, tokenized
                                   ▼
                             KV state, a cache:   vram   a live context on the GPUs
                                                 memory   the serialized state in host RAM
                                                   disk   the serialized state in state.bin
                                                   none   lost or never built: rebuilt from the tokens
```

* Code: `src/`, tests: `tests/` (unit, HTTP API, GPU), build: `CMakeLists.txt`
* Results and measurements: `../../results/kv-server.md`
* The API as an OpenAPI 3.1 document: `openapi.json`

## Build and run

```sh
cmake -S tools/kv-server -B tools/kv-server/build && cmake --build tools/kv-server/build -j8
tools/kv-server/bin/kv-server --model models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf --port 8080
```

Everything of this project is compiled with `-std=c++20 -Wall -Wextra -Wpedantic -Werror`. The build
uses the tree `llama.cpp-master-pf` (headers, `vendor/nlohmann`, `vendor/cpp-httplib`, and the
libraries in `build-cuda/bin`); nothing in that tree is modified.

```sh
curl -s -X PUT localhost:8080/sessions -H 'Content-Type: application/json' -d '{"context_tokens": 8192}'
# {"context_tokens":8192,"created_at":"...","etag":"c9c48981...","id":"6148f314...","kv_tokens":0,...,"tier":"vram"}
curl -s localhost:8080/sessions/6148f314... | jq .etag          # the etag is needed for every continuation
curl -s -X POST localhost:8080/sessions/6148f314.../continuation -H 'Content-Type: application/json' \
     -d '{"etag": "c9c48981...", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 32}'
curl -s -X PATCH localhost:8080/sessions/6148f314... -H 'Content-Type: application/json' -d '{"tier": "disk"}'
```

### Flags

| flag | default | meaning |
|---|---|---|
| `--engine fake\|llama` | `llama` | `fake`: no model and no GPU (tests) |
| `--model FILE` | | the GGUF model, required with `--engine llama` |
| `--data DIR` | `/mnt/nvme/optimize/kv-server-data` | sessions live in `DIR/sessions/<id>/` |
| `--host H` `--port N` | `127.0.0.1:8080` | listen address; a port in use makes the server exit 1 |
| `--state-moves on\|off` | `on` | `off`: never trust a saved state, always prefill again (the conservative mode) |
| `--evict lru\|never` | `lru` | `never`: answer 409 `vram_full` instead of demoting the least recently used session |
| `--max-context-tokens N` | `65536` | a session never grows beyond this (also the upper bound of `context_tokens`) |
| `--ubatch N` | `64` | micro-batch of the model: 64 = little VRAM per context, 512 = faster prompt processing (trade-off below) |
| `--canonical-state on\|off` | `on` | every turn continues from a restored state, so the reply does not depend on where the state was parked (the state is saved and loaded back once per turn; see "Logits after a restore") |
| `--threads N` | `16` | CPU threads of the model, at most 16 |
| `--fake-vram-mb N` | `4096` | the fake engine's emulated VRAM |
| `--fake-corrupt-states on\|off`, `--fake-channels on\|off` | `off` | fake engine test hooks: saved states fail validation; half of every reply is thinking |
| `--debug-feed on\|off` | `off` | test hook: one log line per evaluation (tokens, positions, position count, n_ctx, state size) |
| `--debug-verify-state on\|off` | `off` | test hook: every loaded state is read back and compared cell by cell with what was set |
| `--debug-logits DIR` | | test hook: the logits that select the first token of each reply, one file per generation call |

One server per data directory: a second server on the same directory exits at startup (the directory
is locked). `SIGINT` / `SIGTERM` stop the server gracefully: requests in flight finish, every state
that is not on disk is written there, exit code 0.

## Tests

```sh
tools/kv-server/tests/run.sh          # no GPU: unit tests in two build configurations, the offline test (the
                                     # model's vocabulary) and the HTTP API test
flock /home/damz/Optimize/.gpu.lock tools/kv-server/tests/run-gpu.sh all    # Stage 2 on the GPUs (one job)
```

* `tests/run.sh` builds `build/` (release) and `build-asan/` (ASan + UBSan) and runs
  * `kv-unit-tests`: 45 tests, 3,422 checks, in both configurations: SHA-256 against the NIST
    vectors, the block boundaries and OpenSSL; the etag stream against a hand-assembled byte stream,
    streaming against one-shot, the persisted hash state; canonical JSON; the validation layer; the two
    header tokenizers; the record on disk; the state layout reader; the whole service against the fake
    engine (tiers, preconditions, growth, eviction, restarts, lost and invalid states, the etag chain,
     the canonical round trip and what happens when it fails).
  * `tests/api_test.py`: 1,015 checks over real HTTP against the fake engine, stdlib only. The etags are
    compared with a Python re-implementation of the definition (`hashlib`), and every field of the
    responses with `openapi.json`.
* `tests/run-gpu.sh` runs `tests/gpu_test.py` against the real model: stage `main` is the six
  measurements (a) to (f) of the brief; `diag`, `plain` and `diag2` are the A/B test of the
  after-move differences (a never-moved session against one moved through memory and one through disk,
  below and above the sliding window, at several micro-batches, with `--state-moves off`, with
  `--canonical-state on`); `final` is the main stage with the default settings.
  `KV_FAKE=1` runs the same script against the fake engine as a dry run (215 checks, with and without
  the canonical default).
  Measurements land in `results/raw/kv-server/stage2-*.json`; `tests/ab_table.py` turns the A/B logs
  into the table in `results/kv-server.md`.
* `bin/kv-offline-tests` (part of `tests/run.sh`): the real engine on the vocabulary of the model
  alone, no weights and no GPU, in a few seconds: the rendering of a prompt, the prompt of the next
  turn against the full rendering, the closing rule, and the model's parser on every shape of reply
  (6 tests, 58 checks).

## API

JSON in and out. Every error is `{"error": {"code": "...", "message": "...", "details": [ {...} ]}}`.

| request | success | errors |
|---|---|---|
| `PUT /sessions` body `{}` or `{"context_tokens": 1024..65536}` (optional) | **201** session, `Location`, `ETag` | 400, 413, 415, 422 |
| `GET /sessions` | **200** `{"sessions": [summary, ...]}` | |
| `GET /sessions/{id}` | **200** session with `messages` | 400 (malformed id), 404 |
| `DELETE /sessions/{id}` | **204**; frees VRAM and RAM and removes the directory | 400, 404 |
| `PATCH /sessions/{id}` body `{"tier": "vram"\|"memory"\|"disk"}` | **200** session | 400, 404, 409 `vram_full`, 409 `state_lost`, 422 |
| `POST /sessions/{id}/continuation` | **200** reply | 400, 404, 409, 412, 413, 415, 422, 428 |

A known path with another method is 405 with an `Allow` header; an unknown path is 404. Request bodies
must be JSON (`Content-Type: application/json`, parameters and `+json` types allowed): otherwise 415.
A body over 4 MiB is 413.

**Session resource** (`GET /sessions/{id}`):

```json
{"id": "6148f314287505a8b6afe4ee7f4ee3b8", "etag": "c9c48981…", "tier": "vram",
 "n_messages": 0, "n_tokens": 0, "kv_tokens": 0, "context_tokens": 8192,
 "updated_at": "2026-11-25T20:01:19.154Z", "created_at": "2026-11-25T20:01:19.154Z",
 "messages": [],
 "usage": {"prompt_tokens": 0, "generation_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "requests": 0},
 "state": null}
```

A summary (`GET /sessions`) has `id`, `etag`, `tier`, `n_messages`, `n_tokens`, `context_tokens`,
`updated_at`. `n_tokens` is the length of the session's token stream: the prompts and everything the
model sampled, as the context saw them. `kv_tokens` is how many of them the KV state covers: all,
except the last sampled token when the turn ended at `max_tokens` (it is fed with the next turn).
`state` describes a serialized state that
exists, in RAM (tier `memory`) or in `state.bin` (tier `disk`, or a copy on disk that is kept while the
session is live): `{"bytes": ..., "sha256": ...}`.

**Continuation.**

```json
{"etag": "<the session's etag>", "messages": [{"role": "user", "content": "..."}],
 "max_tokens": 512, "temperature": 0, "top_p": 1, "top_k": 40, "seed": 0}
```

Only `messages` is required: a non-empty array of OpenAI chat messages, text only (`content` is a
string, an array of `{"type": "text", "text": ...}` parts, or `null` for an assistant message;
`tool_calls` on assistant messages, `tool_call_id` on tool messages, `name` anywhere). Unknown members
of a message are allowed, stored, echoed and **hashed**. Everything else in a message is a 422, and so
are unknown fields of the request body, wrong types (`1.0` and `"8"` are not integers) and values out
of range (`max_tokens` 1..32768, `temperature` 0..2, `0 < top_p <= 1`, `top_k` 1..65536, `seed`
0..2^32-1). A 422 lists every problem: `details: [{"field": "messages[2].content[1].type", "code":
"part_type", "message": "..."}]`. `temperature` 0 is greedy; the other parameters apply only when it
is above 0. A request is validated as a whole before anything happens.

The response:

```json
{"etag": "<new etag>", "message": {"role": "assistant", "content": "..."},
 "usage": {"prompt_tokens": 1531, "generation_tokens": 32, "total_tokens": 1563},
 "context_tokens": 8192,
 "diagnostics": {"state_source": "moved", "cached_tokens": 1500, "grown": false, "grow_by_copy": false,
                 "prefix_mismatch": false, "evicted": [], "stop_reason": "length",
                 "timings_ms": {"seat": 180.2, "prefill": 310.4, "generate": 1180.9, "total": 1181.3}}}
```

The reply is what the model wrote, split by the model's own parser (the one llama-server uses) into
the answer (`content`) and the thinking that came before it (`reasoning_content`, left out when there
is none). This model decides itself whether it writes a thinking block, an answer block or both; a
reply that was cut off at `max_tokens` keeps what it got to: when that is only thinking, `content` is
`""` and `reasoning_content` holds the thinking. The message is stored, returned and hashed exactly in
this form, and a client may send an assistant message with `reasoning_content` itself.

`state_source` says where the KV state of the prompt came from: `reused` (the session was in VRAM),
`moved` (a saved state was loaded and validated) or `reprefilled` (it had to be rebuilt from the stored
tokens). `cached_tokens` is the number of prompt tokens that were not processed again. `usage` counts
the whole prompt, cached tokens included. The timings are milliseconds from the start of the request:
`seat` when the session had its context (with the default: after the round trip of its state),
`prefill` when the new prompt tokens were processed (inside the generation call), `generate` when
generation ended, `total` for the whole request.

**Preconditions.** The etag is required, in the body or as `If-Match: "<etag>"` (strong comparison;
`*` matches; weak tags never match; several field lines are one list). Both may be sent; they must
agree. None: **428**. One that does not hold: **412**, and nothing changes: there is no repair path,
the only way out is `DELETE` and a new session. A malformed `If-Match` is 400.

**Samples.** With the fake engine, `--fake-channels on` makes the first half of every reply its
thinking: the way to exercise all of this without a model.

**Capacity.** A continuation needs room for the prompt, `max_tokens` generated tokens and the
end-of-turn marker. When the session has less, its capacity is doubled (by copying the state into the
new context when moves are allowed, otherwise by feeding the tokens again) as long as that stays
within `--max-context-tokens`; beyond it: **409 `context_overflow`**, nothing changes.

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
request do not matter. Two bodies that differ only there have the same etag. A body with invalid
UTF-8, or a member named twice in one object, is refused with 400 (the library would otherwise keep
the last of the two, and two different requests would hash the same).

The hash is progressive. With every message the server updates a streaming SHA-256 state and stores
**that state** with the session, so a continuation never needs the earlier messages for the etag. The
state is 112 bytes: the 8 hash words as big-endian u32 (32 bytes), the partial block (64), its length
(1), 7 zero bytes, and the number of bytes hashed so far as a big-endian u64 (8); it is kept in
`meta.json` as `hash_state`, base64. The etag after a message is the finalization of a *copy* of that
state (`Sha256::digest()` leaves the stream intact). The SHA-256 is this project's own (FIPS 180-4),
because an OpenSSL context cannot be serialized; the tests check it against the NIST vectors, the
block boundaries, and OpenSSL on random inputs, that streaming equals one-shot for 1000 random
frames, and that a state serialized after k messages and restored gives the same etags as an
uninterrupted stream.

In HTTP the etag appears as a strong entity tag: `ETag: "<etag>"` on responses, `If-Match: "<etag>"`.

## Tiers

| tier | what exists | how it gets there |
|---|---|---|
| `vram` | a live llama.cpp context holding the state, ready to continue | a continuation, or `PATCH {"tier": "vram"}` |
| `memory` | the serialized state in host RAM, no GPU context | `PATCH {"tier": "memory"}`, or an LRU eviction |
| `disk` | the serialized state in `state.bin`, nothing large in RAM | `PATCH {"tier": "disk"}`, or the shutdown |
| `none` | no state: never built, or lost | a damaged state, a crash, another engine's record |

A session without tokens has no state and nothing to restore: its tier is `vram`, it holds no context
until its first continuation, and every `PATCH` on it is a no-op.

* `PATCH` to the current tier is a no-op. Tiers never change the record (messages, tokens, etag).
* **`PATCH vram`** creates the context, then loads the parked state when moves are allowed and a valid
  one exists, else feeds the stored tokens again. The state is verified before and after the load: its
  size and SHA-256 against the record, its layout (it must hold exactly the tokens the record says the
  state covers), and the positions the context reports afterwards. Any mismatch discards it.
* **A continuation promotes the session itself**: a session in `memory`, `disk` or `none` gets a
  context, its state loaded (or rebuilt) and continues; afterwards it is in `vram`. One call per turn.
  `diagnostics.state_source` is `moved` when a state was restored for the call, `reused` when the
  session was in VRAM and kept its context, `reprefilled` when the state had to be rebuilt from the
  tokens. With the default (`--canonical-state on`) that is `reused` for the first turn of a session
  and `moved` for every other one.
* **VRAM.** When a context does not fit, the least recently used sessions that hold a context are
  demoted to `memory` one by one (`diagnostics.evicted` lists them) until it does. With `--evict
  never`, or when nothing can be demoted: **409 `vram_full`**, and the request changes nothing.
* **Growth.** The state is copied into the doubled context (`grown: true, grow_by_copy: true,
  state_source: "moved"`). Without room for both contexts, or with `--state-moves off`, the tokens are
  fed again into the new one (`grow_by_copy: false, state_source: "reprefilled"`).
* **A copy on disk outlives a promotion** until the tokens change: `disk -> vram` keeps `state.bin`
  (and `state` in the resource), so a crash right after still finds the state. The next continuation
  removes it, as it belongs to an earlier turn.

The conservative mode, `--state-moves off`, never loads a saved state: every promotion feeds the
stored tokens again. It is always correct and slower; the record is the same either way.

## What is hashed, what is stored, what is trusted

* **The record is the authority** (`meta.json`): the messages exactly as received, the etag and the
  hash state, the session's token ids, how many of them the state covers (`held_tokens`), the usage,
  the capacity, and a description of a serialized state when one exists.
  It is written atomically after every mutation: temporary file, `fsync`, `rename`, `fsync` of the
  directory. The same for `state.bin`.
* **The KV state is a cache.** It is never needed for correctness: without it, or when it fails its
  verification, the tokens are fed again and the response says so.
* **At startup** every record is read strictly (schema version, types, ranges) and its etag is
  recomputed from its messages; a record that does not reproduce is skipped with a log line. A
  `state.bin` is accepted when its size and SHA-256 match the record, otherwise the session is `none`
  and the file is removed. A session last written by another engine or model keeps its messages and
  loses its tokens and state.
* **A crash** (`SIGKILL`) loses what was in VRAM or RAM: those sessions come back as `none`, with
  their records intact, and rebuild on the next turn. A graceful stop loses nothing.

### Storage layout

```
<data>/.lock                     the directory lock (one server per data directory)
<data>/sessions/<id>/meta.json   the record, always
<data>/sessions/<id>/state.bin   the serialized state while one is parked on disk or kept as a copy
```

`meta.json` (version 1): `version`, `id`, `created_at`, `updated_at`, `context_tokens`, `messages`,
`tokens` (the session's token stream: the prompts and everything sampled), `held_tokens` (how many of
them the state covers; `tokens[held_tokens..]` are fed first next time), `hash_state` (base64, 112
bytes), `etag`, `usage`, `tier` (informative on disk: the live tier is derived again at startup),
`state` (`{"bytes", "sha256"}` or `null`) and `engine` (the model backend's tag). Ids are 128 random
bits in hex.

## How it works

**The reply.** The model writes its turn as blocks, `<|message_model|><|content_thinking|>...<|end_message|>`
and `<|message_model|><|content_text|>...<|end_message|>`, and ends it with
`<|content_model_end_sampling|>`. The engine keeps these markers in what it generated and hands the
text to the model's parser, the PEG grammar the common library builds for this template
(`common_chat_peg_parse`, the call llama-server makes). The thinking blocks become
`reasoning_content`, the text blocks `content`. A turn that ended at `max_tokens` is not a complete
output: the parser is then run in its partial mode, which gives the blocks that were closed and the
text of the one that was not. Should the parser fail altogether, the generated text is the reply.

**Locks.** Three, always taken in this order:

* `engine_mutex_`: one mutating operation at a time. Every call into the model backend happens under
  it, so the backend never sees two calls at once.
* one mutex per session: readers (`GET`) take it shared, the operation that changes the session takes
  it unique while it touches the session's fields, and releases it during long engine work (a
  generation). A `GET` never waits for a generation: it returns the state before the turn.
* `registry_mutex_`: the id to session map only.

No exception leaves an HTTP handler: expected failures are `ApiError` (status, code, message,
details), anything else is logged and answered as 500 with a generic message.

**A turn.** (1) Preconditions, then a snapshot of the record: nothing has changed before this point.
(2) The prompt is built and the needed capacity computed; too much is 409 before anything happens.
The prompt is the session's stored token stream, as it is, followed by what the chat template renders
after the last reply. The stored stream is used instead of rendering the conversation again because
it is what the context holds and tokenizing the text again would not give the same ids: this model's
template has no generation prompt, the model samples the turn header and its channel tags itself
(`<|message_model|><|content_thinking|>...`), and sampled pieces can merge. What follows the reply
in the rendering is its end-of-turn marker (minus what the model already sampled of it), the newer
messages and the generation prompt; the reply is found in the rendering by its thinking and its text.
Without stored tokens (a new session), or when the template does not render the reply's text, the
whole conversation is rendered; that stream must then extend the stored tokens, else everything is
fed again (`prefix_mismatch`). (3) A context of that capacity is obtained. A session without one
gets one, and its parked state is loaded into it (or it is left empty when the tokens have to be fed
again). With the default a session that is already live makes a round trip with its state first, in
its own context: saved, context cleared, loaded back. With `--canonical-state off` a live session that
has a large enough context simply keeps it. (4) The tokens the state does not cover yet are fed.
(5) Generation. The last sampled token is **not** fed when the turn ends at `max_tokens`: it stays
pending, so the next turn always has something to feed after a restore. A saved state carries no
logits, and a recurrent state cannot be rolled back. (6) Commit: the record is written first, then
the session; its token stream is now the prompt and everything sampled.

If anything fails after the engine was touched, the record is untouched and the live context is
released: the session keeps what it had on disk or in RAM, or becomes `none` and rebuilds.

**The model backend** (`src/llama_engine.cpp`). The model is loaded once (`n_gpu_layers = 99`,
`split_mode = layer`, `tensor_split = 0.235 / 0.765`, flash attention auto = on) and shared. Every
session has its own context with a single sequence (`n_seq_max = 1`): a state only loads into a
context with the same number of KV streams, and two sequences in one context are not bit-identical for
this model. Context parameters where the library defaults are wrong for this model: `swa_full = false`
(the default costs four times the VRAM) and `kv_unified = false`.

The conversation is rendered by the Jinja engine of the tree's common library
(`common_chat_templates_apply`, linked from `libllama-common`): `llama_chat_apply_template()` of
libllama cannot apply this model's template (it answers -1; it only knows a fixed list). The engine
returns the prompt in parts, template text and request text; each part is tokenized on its own, and
special tokens inside request text are never parsed. Assistant tool calls and names are passed to the
template; the text parts of a content array are joined.

**The state layout** (`src/state_layout.{h,cpp}`) is the one model-specific assumption, kept in one
place: the reader must consume a state to its exact end, and it refuses cell extensions, cells shared
by several sequences, rollback snapshots and transposed tensors. At startup the engine writes the
state of one token, parses it, validates it and loads it into a fresh context; when that fails, no
state is ever trusted in this run (every promotion re-prefills) and the log says so.

### Micro-batch: the trade-off

The VRAM of a context is dominated by its compute buffers, which scale with the micro-batch, not by
the KV cache. Measured for this model (GPU0 + GPU1, above the weights; from
`results/agent-store-test.md`, section 6):

| n_ctx | micro-batch 512 (library default) | 256 | 64 (this server's default) | 16 |
|---:|---:|---:|---:|---:|
| 2048 | 672 + 1434 MiB | 392 + 774 | 200 + 294 | 152 + 174 |
| 8192 | 1512 + 1760 | 860 + 984 | 388 + 420 | 270 + 278 |
| 32768 | 4488 + 4736 | 2540 + 2664 | 1096 + 1128 | 736 + 744 |
| 65536 | does not fit | 4780 + 4904 | 2040 + 2072 | 1356 + 1364 |

With about 6.5 GiB free on the second GPU, micro-batch 512 allows three 8192-token sessions,
micro-batch 64 about fifteen. Prompt-processing speed and the VRAM of the context, measured by this
server (`tests/run-gpu.sh`, one first prompt of 4428 tokens per micro-batch):

| micro-batch | prompt processing | decode (8 tokens) | VRAM of an 8192-token context |
|---:|---:|---:|---|
| 16 | 230 tok/s | 29.3 tok/s | 270 + 278 MiB |
| 64 (default) | 405 tok/s | 28.7 tok/s | 388 + 420 MiB |
| 256 | 620 tok/s | 29.9 tok/s | 860 + 984 MiB |
| 512 (library default) | 735 to 745 tok/s (library-level measurement) | not measured | 1512 + 1760 MiB |

Micro-batch 256 processes prompts 1.5 times faster than 64 for 2.3 times the VRAM. With
`--canonical-state off`, the micro-batch also changes how far a parked session can differ from a
never-parked one above the sliding window (next section), but not monotonically, so it is not a knob
for that.

## Limitations

* **With `--canonical-state off`, a restored context and a live one are not bit-identical above the
  sliding window (1024 tokens).** A live context keeps the masked cells of its last micro-batch in
  the sliding-window cache; a saved state does not contain them, so a restored context sums a
  different number of rows in the attention kernel, and the routing between the model's experts
  amplifies that. Measured with the A/B test (stages `diag` and `plain`: three sessions with identical
  messages, 1626 tokens, replies of 64 tokens, first-token logits of a session moved through memory or
  disk against a never-moved one). Mean abs difference 0.149 with one follow-up question and 0.588
  with another, both at micro-batch 64; 0.29 at 256 and 512; 0.35 at 16. How much depends on what is
  processed after the move, not on the server: the same move gives 0.149 or 0.588. The reply stayed
  identical with 0.149, 0.295 and 0.352, and diverged with 0.588 (from character 75 of 257) and with
  0.292 and 0.478 (from character 166 of 276). Below the sliding window (576 tokens) every move is
  bit-identical: 0.0 over 64 tokens. The restore path of this server is exact in both cases: the same
  tokens at the same positions are evaluated, and every loaded state reads back byte-identical.
  `--state-moves off` is worse than either (mean 0.478): a re-prefill processes the prefix in
  multi-token micro-batches, so it is not token-exact either.
* **`--canonical-state` (on by default) removes the difference.** Every turn continues from a restored
  state, so no reply depends on where its state was before. A session that is live makes a round trip
  with its state at the start of the turn, in its own context: saved, context cleared, loaded back.
  When the context has to grow, or the round trip fails, the state goes through memory instead and the
  session is promoted like any parked one. Measured 0.0 and identical replies for both questions, and
  the round trip equals the restore into a fresh context exactly. It costs one save and load of the
  state per turn: 0.20 to 0.22 s at 1600 to 1700 tokens, 0.28 to 0.29 s at 4500, under 50 ms below
  100. It reports `state_source: "moved"` for every turn but the first.

* The stored token ids are the prefix of the next prompt as they are. The record is protected by the
  etag check for the messages; token ids edited outside the server are not noticed.
* One generation at a time: the engine mutex serialises all GPU work. Reads are never blocked by it.
* Growth copies the state through `llama_state_seq_get_data` / `set_data`. `llama_memory_seq_cp` is not
  a cross-context call in this tree (it works inside one memory and a single-sequence context has no
  second sequence to copy to).
* Generation stops at the model's end-of-generation token or at `max_tokens`. There is no streaming,
  no tool calling during generation, no stop strings, no grammar.
* The etag covers the messages only: sampling parameters, `max_tokens` included, are not part of it.
* `412` is final by design: there is no way to adopt a stale etag.
* A session in `vram` holds a context; sessions in `memory` hold host RAM (about 0.2 to 0.3 GiB for a
  few thousand tokens at f16). Nothing limits the number of sessions: watch `--evict` and the data
  directory.
* The fake engine is a test double: byte tokens, a fixed chat layout, deterministic replies.
