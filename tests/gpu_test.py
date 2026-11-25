#!/usr/bin/env python3
"""Stage 2: the real engine on the GPUs, stages (a) to (f) of the brief, through the HTTP API.

    tests/run-gpu.sh smoke          load the model, one turn (the cheap proof that the engine works)
    tests/run-gpu.sh main           stages (a) to (f): one server with micro-batch 64, restarted once for (d)
    tests/run-gpu.sh sweep          prompt processing at other micro-batches, one server each

Everything that is measured goes into a JSON file (results/raw/kv-server/stage2-<stage>.json): every
turn with the timings the server reports, every tier transition with its wall time, the logit
differences, and for the sweep the VRAM of a context read from the server's log.

The logits come from the server's test hook --debug-logits: the row that selects the first token of
each reply, one file per generation call in call order. With a context above the sliding window
(1024 tokens) a restored context is expected to differ slightly in the logits while producing the same
tokens (results/agent-store-test.md, section 3); the script reports both and requires the tokens.

KV_FAKE=1 runs the same script against the fake engine (no GPU): a dry run of the test itself.
"""
import array
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import api_test as T  # noqa: E402  (the helpers of the Stage 1 test: client, server, checks)

OPT = "/home/damz/Optimize"
FAKE = os.environ.get("KV_FAKE") == "1"
T.BIN = os.environ.get("KV_SERVER_BIN", os.path.join(os.path.dirname(HERE), "bin", "kv-server"))   # tools/kv-server/bin
MODEL = os.environ.get("KV_MODEL", OPT + "/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf")
PORT = int(os.environ.get("KV_TEST_PORT", "18520"))
DATA = os.environ.get("KV_TEST_DATA", "/tmp/damz-kvserver/gpu-test" if FAKE else "/mnt/nvme/optimize/kv-server-data/stage2")
RESULTS = os.environ.get("KV_RESULTS", "/tmp/damz-kvserver/results" if FAKE else OPT + "/results/raw/kv-server")
LOGITS = os.path.join(DATA, "logits")
TEXT = os.environ.get("KV_TEXT", OPT + "/bench/ppl-text.txt")
# sizes of the prompts in characters (about 4 characters per token for this text)
LONG = int(os.environ.get("KV_LONG_CHARS", "6000"))    # about 1500 tokens: above the sliding window
# The fake engine counts bytes as tokens: there the same prompts are shrunk so that the stages mean
# the same thing (above the limit of a 2048 context, a long context) without overflowing it.
GROW = int(os.environ.get("KV_GROW_CHARS", "1800" if FAKE else "8000"))    # does not fit into 2048 with 256 generated tokens
BIG = int(os.environ.get("KV_BIG_CHARS", "300" if FAKE else "16500"))      # about 4000 tokens

T.DATA_PARENT = DATA
servers = []
records = []        # one per turn
transitions = []    # one per tier change asked for through PATCH
logit_rows = []     # one per pair of generation calls compared
sweep = []
calls = {"next": 1}  # generation calls are numbered by the server; the counter restarts with the server
call_of = {}
passage = open(TEXT, encoding="utf-8").read()


def long_text():
    return passage[:LONG]


def start(name, *flags):
    os.makedirs(LOGITS, exist_ok=True)
    engine = "fake" if FAKE else "llama"
    extra = [] if FAKE else ["--model", MODEL, "--debug-logits", LOGITS]
    s = T.Server(name, PORT + 1 + len(servers), *extra, *flags, data=os.path.join(DATA, name), engine=engine)
    s.start()
    servers.append(s)
    calls["next"] = 1
    return T.Client(s.port), s


def patch(c, sid, tier, label):
    """A tier change through PATCH, timed on the client (it is one HTTP request)."""
    t0 = time.time()
    r = c.patch(sid, tier)
    ms = (time.time() - t0) * 1000
    if not T.check_eq(r.status, 200, label + " (PATCH %s): " % tier + r.describe()):
        return None
    T.check_eq(r.json["tier"], tier, label + ": tier afterwards")
    row = {"label": label, "ms": round(ms, 1), "tier": tier, "kv_tokens": r.json["kv_tokens"],
           "state_bytes": (r.json.get("state") or {}).get("bytes")}
    transitions.append(row)
    return row


def turn(c, sid, message, max_tokens, label):
    """One continuation; returns the text of the reply and records what the server reported."""
    before = c.get(sid).json
    t0 = time.time()
    r = c.cont(sid, [message], before["etag"], max_tokens)
    wall = (time.time() - t0) * 1000
    if not T.check_eq(r.status, 200, label + ": " + r.describe()):
        return None
    call_of[label] = calls["next"]
    calls["next"] += 1
    after = c.get(sid).json
    d = r.json["diagnostics"]
    records.append({
        "label": label, "wall_ms": round(wall, 1), "timings_ms": d["timings_ms"], "state_source": d["state_source"],
        "cached_tokens": d["cached_tokens"], "prompt_tokens": r.json["usage"]["prompt_tokens"],
        "generated": r.json["usage"]["generation_tokens"], "stop_reason": d["stop_reason"], "grown": d["grown"],
        "grow_by_copy": d["grow_by_copy"], "prefix_mismatch": d["prefix_mismatch"], "context_tokens": r.json["context_tokens"],
        "kv_tokens_before": before["kv_tokens"], "kv_tokens_after": after["kv_tokens"], "n_tokens": after["n_tokens"],
        "tier_before": before["tier"], "tier_after": after["tier"],
    })
    T.check_eq(after["tier"], "vram", label + ": the session is in vram after the turn")
    T.check(0 <= after["kv_tokens"] <= after["n_tokens"], label + ": the state covers the token stream (the pending token excepted)")
    return r.json["message"]["content"]


def compare_logits(a, b, label):
    """max and mean |difference| of two logged logits rows, and whether they select the same token."""
    rows = []
    for call in (a, b):
        path = os.path.join(LOGITS, "call-%d.bin" % call)
        if not os.path.exists(path):
            return None
        row = array.array("f")
        row.frombytes(open(path, "rb").read())
        rows.append(row)
    x, y = rows
    T.check_eq(len(x), len(y), label + ": same vocabulary")
    best_x = max(range(len(x)), key=lambda i: x[i])
    best_y = max(range(len(y)), key=lambda i: y[i])
    diffs = [abs(p - q) for p, q in zip(x, y)]
    res = {"label": label, "calls": [a, b], "max_abs": max(diffs), "mean_abs": sum(diffs) / len(diffs),
           "n_diff": sum(1 for d in diffs if d > 0), "argmax_same": best_x == best_y,
           "margin": sorted(x, reverse=True)[0] - sorted(x, reverse=True)[1]}
    logit_rows.append(res)
    return res


# ---- the stages -----------------------------------------------------------------------------------------------------
def stage_a(c):
    print("(a) one session, tier vram, four turns")
    sid = c.put_session(8192).json["id"]
    messages = [T.user(long_text()), T.user("Summarize the passage above in one sentence."), T.user("Now say it as a haiku."),
                T.user("Thank you.")]
    texts = [turn(c, sid, m, 32, "a%d" % (i + 1)) for i, m in enumerate(messages)]
    history = []
    for m, text in zip(messages, texts):
        history += [m, {"role": "assistant", "content": text}]
    T.check_eq(c.get(sid).json["etag"], T.etag_of(history), "(a) the etag equals the Python etag of the conversation")
    for i in range(4):
        rec = records[len(records) - 4 + i]
        T.check_eq(rec["state_source"], "reused", "(a) turn %d reused the state" % (i + 1))
        T.check_eq(rec["cached_tokens"], rec["kv_tokens_before"], "(a) turn %d: everything the context held was cached" % (i + 1))
    return {"sid": sid, "messages": messages, "texts": texts, "history": history}


def park_all(c):
    """Every session of the server goes to disk: the next stage gets the VRAM to itself."""
    for summary in c.call("GET", "/sessions").json["sessions"]:
        if summary["tier"] == "vram" and summary["n_tokens"] > 0:
            r = c.patch(summary["id"], "disk")
            T.check_eq(r.status, 200, "parking session %s for the next stage" % summary["id"][:8])


def stage_b(c, ref):
    print("(b) the same conversation, parked in memory and on disk between the turns")
    park_all(c)
    sid = c.put_session(8192).json["id"]
    messages, texts = ref["messages"], []
    texts.append(turn(c, sid, messages[0], 32, "b1"))
    patch(c, sid, "memory", "b: vram -> memory")
    texts.append(turn(c, sid, messages[1], 32, "b2"))
    T.check_eq(records[-1]["state_source"], "moved", "(b) turn 2 continued from memory")
    patch(c, sid, "disk", "b: memory -> disk")
    texts.append(turn(c, sid, messages[2], 32, "b3"))
    T.check_eq(records[-1]["state_source"], "moved", "(b) turn 3 continued from disk")
    patch(c, sid, "memory", "b: vram -> memory, again")
    patch(c, sid, "vram", "b: memory -> vram through PATCH")
    texts.append(turn(c, sid, messages[3], 32, "b4"))
    T.check_eq(records[-1]["state_source"], "reused", "(b) turn 4 reused the state loaded by PATCH")
    for i in range(4):
        T.check_eq(texts[i], ref["texts"][i], "(b) the text of turn %d is identical to (a)" % (i + 1))
    T.check_eq(c.get(sid).json["etag"], T.etag_of(ref["history"]), "(b) same conversation, same etag")
    for i in range(4):
        res = compare_logits(call_of["a%d" % (i + 1)], call_of["b%d" % (i + 1)], "turn %d: vram against parked" % (i + 1))
        if res:
            T.check(res["argmax_same"], "(b) turn %d: the first token is selected by both" % (i + 1))
            print("    turn %d: max |dlogit| %.3g, mean %.3g, %d logits differ; the texts are identical" %
                  (i + 1, res["max_abs"], res["mean_abs"], res["n_diff"]))
    return {"sid": sid, "texts": texts}


def stage_c(c):
    print("(c) two sessions taking turns in separate contexts, each against a run of its own")
    park_all(c)
    first, second = c.put_session().json["id"], c.put_session().json["id"]
    m_first = [T.user("Name three prime numbers."), T.user("Now their sum."), T.user("Spell that sum in English.")]
    m_second = [T.user("List two colors."), T.user("Which of them is darker?"), T.user("A poem about the darker one, two lines.")]
    got = {"first": [], "second": []}
    for i in range(3):
        got["first"].append(turn(c, first, m_first[i], 32, "c-first%d" % (i + 1)))
        got["second"].append(turn(c, second, m_second[i], 32, "c-second%d" % (i + 1)))
    for name, messages, prefix in (("first", m_first, "c-first"), ("second", m_second, "c-second")):
        alone = c.put_session().json["id"]
        for i in range(3):
            text = turn(c, alone, messages[i], 32, "c-alone-%s%d" % (name, i + 1))
            T.check_eq(text, got[name][i], "(c) %s turn %d is the same alone as interleaved" % (name, i + 1))
            res = compare_logits(call_of["%s%d" % (prefix, i + 1)], call_of["c-alone-%s%d" % (name, i + 1)],
                                 "%s turn %d: interleaved against alone" % (name, i + 1))
            if res:
                T.check_eq(res["max_abs"], 0.0, "(c) %s turn %d: the logits are identical" % (name, i + 1))


def stage_d(c, phase):
    """Before the restart: two sessions, one parked in memory. After it: both continue from disk."""
    m_e = [T.user(long_text()), T.user("Summarize the passage in one sentence."), T.user("Give the summary a title.")]
    m_f = [T.user("Write a short paragraph about the sea."), T.user("Now a title for that paragraph."), T.user("Translate the title into French.")]
    if phase == "before":
        print("(d) before the restart: a session in vram, one in memory, and two references that are never parked")
        park_all(c)
        e, f = c.put_session().json["id"], c.put_session().json["id"]
        ref_e, ref_f = c.put_session().json["id"], c.put_session().json["id"]
        texts = {}
        for i in range(2):
            texts["e%d" % (i + 1)] = turn(c, e, m_e[i], 32, "d-e%d" % (i + 1))
            texts["f%d" % (i + 1)] = turn(c, f, m_f[i], 32, "d-f%d" % (i + 1))
        for i in range(3):
            texts["eref%d" % (i + 1)] = turn(c, ref_e, m_e[i], 32, "d-eref%d" % (i + 1))
            texts["fref%d" % (i + 1)] = turn(c, ref_f, m_f[i], 32, "d-fref%d" % (i + 1))
        patch(c, f, "memory", "d: vram -> memory")
        state = {"e": e, "f": f, "etag_e": c.get(e).json["etag"], "etag_f": c.get(f).json["etag"], "texts": texts}
        print("    stopping the server (SIGTERM) and starting it again on the same data directory")
        return state
    print("(d) after the restart")
    e, f, texts = phase["e"], phase["f"], phase["texts"]
    for sid, name in ((e, "e"), (f, "f")):
        g = c.get(sid)
        T.check_eq(g.json["tier"], "disk", "(d) %s was parked on disk by the shutdown" % name)
        T.check_eq(g.json["etag"], phase["etag_" + name], "(d) the etag of %s survived" % name)
    te = turn(c, e, m_e[2], 32, "d-e3")
    tf = turn(c, f, m_f[2], 32, "d-f3")
    T.check_eq(records[-2]["state_source"], "moved", "(d) e continued from the state parked by the shutdown")
    T.check_eq(records[-1]["state_source"], "moved", "(d) f continued from the state parked by the shutdown")
    T.check_eq(te, texts["eref3"], "(d) the third reply of e is the one of the never-parked reference")
    T.check_eq(tf, texts["fref3"], "(d) the third reply of f is the one of the never-parked reference")
    compare_logits(call_of["d-e3"], call_of["d-eref3"], "d: e after the restart against the reference")
    compare_logits(call_of["d-f3"], call_of["d-fref3"], "d: f after the restart against the reference")
    return None


def stage_e(c):
    print("(e) growth by copy: 2048 -> 4096")
    park_all(c)
    sid = c.put_session(2048).json["id"]
    turn(c, sid, T.user("Hello."), 16, "e1")
    T.check_eq(records[-1]["context_tokens"], 2048, "(e) starts with 2048")
    r = c.cont(sid, [T.user(passage[:GROW])], c.get(sid).json["etag"], 256)
    T.check_eq(r.status, 200, "(e) a request that needs more context: " + r.describe())
    d = r.json["diagnostics"]
    T.check_eq((d["grown"], d["grow_by_copy"], d["state_source"]), (True, True, "moved"), "(e) grown by copying the state")
    T.check_eq(r.json["context_tokens"], 4096, "(e) the capacity doubled")
    T.check_eq(c.get(sid).json["context_tokens"], 4096, "(e) the session keeps the new capacity")
    call_of["e2"] = calls["next"]
    calls["next"] += 1
    after = c.get(sid).json
    records.append({"label": "e2", "wall_ms": None, "timings_ms": d["timings_ms"], "state_source": d["state_source"],
                    "cached_tokens": d["cached_tokens"], "prompt_tokens": r.json["usage"]["prompt_tokens"],
                    "generated": r.json["usage"]["generation_tokens"], "stop_reason": d["stop_reason"], "grown": d["grown"],
                    "grow_by_copy": d["grow_by_copy"], "prefix_mismatch": d["prefix_mismatch"], "context_tokens": r.json["context_tokens"],
                    "kv_tokens_before": None, "kv_tokens_after": after["kv_tokens"], "n_tokens": after["n_tokens"],
                    "tier_before": "vram", "tier_after": after["tier"]})
    turn(c, sid, T.user("Thanks."), 16, "e3")
    T.check_eq(records[-1]["state_source"], "reused", "(e) the grown context is reused")
    T.check_eq(records[-1]["context_tokens"], 4096, "(e) still 4096")


def stage_f(c):
    print("(f) a session of about %d tokens: the transitions, and a continuation with a reused against a re-prefilled state" % BIG)
    park_all(c)
    sid = c.put_session(8192).json["id"]
    first = turn(c, sid, T.user(passage[:BIG]), 16, "f1")
    n = c.get(sid).json["kv_tokens"]
    T.check(n > BIG // 6, "(f) the session holds a long context (%d tokens)" % n)
    turn(c, sid, T.user("In one word: what is the passage about?"), 16, "f2")
    T.check_eq(records[-1]["state_source"], "reused", "(f) the second turn reused the state")
    T.check_eq(records[-1]["cached_tokens"], n, "(f) everything was cached")
    patch(c, sid, "memory", "f: vram -> memory")
    patch(c, sid, "disk", "f: memory -> disk")
    patch(c, sid, "vram", "f: disk -> vram")
    turn(c, sid, T.user("And in two words?"), 16, "f3")
    T.check_eq(records[-1]["state_source"], "reused", "(f) the state loaded by PATCH is reused")
    patch(c, sid, "disk", "f: vram -> disk")
    patch(c, sid, "memory", "f: disk -> memory")
    patch(c, sid, "vram", "f: memory -> vram")
    turn(c, sid, T.user("Name its topic."), 16, "f4")
    # the state is lost: everything is prefetched again
    patch(c, sid, "disk", "f: vram -> disk (before the loss)")
    path = os.path.join(DATA, servers[-1].name, "sessions", sid, "state.bin")
    blob = bytearray(open(path, "rb").read())
    blob[len(blob) // 2] ^= 0xFF
    open(path, "wb").write(blob)
    r = c.patch(sid, "memory")
    T.is_error(r, 409, "state_lost")
    T.check_eq(c.get(sid).json["tier"], "none", "(f) the damaged state is gone")
    turn(c, sid, T.user("One adjective for it."), 16, "f5")
    T.check_eq(records[-1]["state_source"], "reprefilled", "(f) the lost state was rebuilt")
    T.check_eq(records[-1]["cached_tokens"], 0, "(f) nothing was cached")
    for label in ("f2", "f3", "f4", "f5"):
        rec = next(x for x in records if x["label"] == label)
        print("    %s: %-11s cached %5s  seat %6.1f ms  prefill %7.1f ms  generate %6.1f ms" %
              (label, rec["state_source"], rec["cached_tokens"], rec["timings_ms"]["seat"], rec["timings_ms"]["prefill"],
               rec["timings_ms"]["generate"]))
    return first


def stage_sweep(ubatch):
    print("sweep: micro-batch %d" % ubatch)
    c, server = start("sweep-%d" % ubatch, "--ubatch", str(ubatch))
    sid = c.put_session(8192).json["id"]
    turn(c, sid, T.user(passage[:BIG]), 16, "sweep-%d" % ubatch)
    rec = dict(records[-1])
    rec["ubatch"] = ubatch
    rec["prompt_tok_s"] = rec["timings_ms"]["prefill"] and rec["prompt_tokens"] / (rec["timings_ms"]["prefill"] / 1000.0)
    rec["decode_tok_s"] = rec["generated"] / (rec["timings_ms"]["generate"] / 1000.0) if rec["timings_ms"]["generate"] else None
    log = open(server.log, encoding="utf-8", errors="replace").read()
    for line in log.splitlines():
        if "n_ctx 8192 takes" in line:   # the first two contexts are the startup check
            rec["context_vram"] = line.split("takes", 1)[1].strip()
        if "model " in line and " loaded in " in line:
            rec["model_load_ms"] = int(line.split("loaded in", 1)[1].split("ms", 1)[0].strip())
    sweep.append(rec)
    print("    prefill %d tokens in %.0f ms (%.0f tok/s), decode %.1f tok/s, context %s, model load %s ms" %
          (rec["prompt_tokens"], rec["timings_ms"]["prefill"], rec["prompt_tok_s"], rec["decode_tok_s"] or 0,
           rec.get("context_vram", "?"), rec.get("model_load_ms", "?")))
    return rec


# ---- main -----------------------------------------------------------------------------------------------------------
def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    out = {"engine": "fake" if FAKE else "llama", "model": None if FAKE else MODEL, "text": TEXT,
           "long_chars": LONG, "grow_chars": GROW, "big_chars": BIG}
    ubatch = os.environ.get("KV_UBATCH", "64")

    if what in ("smoke", "all"):
        print("smoke: load the model, one turn")
        c, server = start("smoke", "--ubatch", ubatch)
        sid = c.put_session(8192).json["id"]
        text = turn(c, sid, T.user("Complete this sentence in five words: The capital of France is"), 12, "smoke")
        print("    reply: %r" % text)
        T.check(text and len(text) > 0, "the reply is not empty")
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
        log = open(server.log, encoding="utf-8", errors="replace").read()
        out["smoke_log"] = [line for line in log.splitlines() if "state layout" in line or "context 1:" in line or "loaded in" in line]
        for line in out["smoke_log"]:
            print("    " + line)

    if what in ("main", "all"):
        c, server = start("main", "--ubatch", ubatch)
        out["ubatch"] = int(ubatch)
        ref = stage_a(c)
        stage_b(c, ref)
        stage_c(c)
        state = stage_d(c, "before")
        stage_e(c)
        stage_f(c)
        T.check_eq(server.stop(), 0, "(d) exit code after SIGTERM")
        T.check(os.path.exists(os.path.join(DATA, "main", "sessions", state["e"], "state.bin")), "(d) the live state was written to disk")
        server.start()
        c = T.Client(server.port)
        stage_d(c, state)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM (second run)")

    if what in ("sweep", "all"):
        for ub in (256, 512):
            stage_sweep(ub)
        # the sweep entry of the main run's micro-batch, for the table
        if any(x["label"] == "f1" for x in records):
            rec = dict(next(x for x in records if x["label"] == "f1"))
            rec["ubatch"] = int(ubatch)
            rec["prompt_tok_s"] = rec["prompt_tokens"] / (rec["timings_ms"]["prefill"] / 1000.0)
            sweep.insert(0, rec)

    out["turns"] = records
    out["transitions"] = transitions
    out["logits"] = logit_rows
    out["sweep"] = sweep
    out["checks"] = T.checks
    out["failures"] = list(T.failures)
    path = os.path.join(RESULTS, "stage2-%s%s.json" % (what, "-fake" if FAKE else ""))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("%d checks, %d failed; results in %s" % (T.checks, len(T.failures), path))
    for f_ in T.failures[:25]:
        print("  - " + f_[:220])
    for s in servers:
        s.close()
    return 1 if T.failures else 0


if __name__ == "__main__":
    # whatever happens, the servers this script started must not outlive it (they are its children)
    import atexit
    import subprocess
    atexit.register(lambda: subprocess.run(["pkill", "-P", str(os.getpid()), "-x", "kv-server"]))
    sys.exit(main())
