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
import re
import sys
import threading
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
ab = []             # one entry per configuration of the A/B test
calls = {"next": 1}  # generation calls are numbered by the server; the counter restarts with the server
call_of = {}
passage = open(TEXT, encoding="utf-8").read()


def long_text():
    return passage[:LONG]


SERVER_FLAGS = os.environ.get("KV_SERVER_FLAGS", "").split()   # the configuration under test


def plain_contexts():
    """True when the server runs with --canonical-state off: a session that stays in vram then keeps its
    context and reports "reused". With the default every turn continues from a restored state: "moved"."""
    return "--canonical-state" in SERVER_FLAGS and SERVER_FLAGS[SERVER_FLAGS.index("--canonical-state") + 1] == "off"


LIVE = "reused" if plain_contexts() else "moved"   # what a turn of a session that is in vram reports


def log_mark(server):
    return os.path.getsize(server.log)


def log_after(server, mark):
    with open(server.log, encoding="utf-8", errors="replace") as f:
        f.seek(mark)
        return f.read()


def start(name, *flags):
    os.makedirs(LOGITS, exist_ok=True)
    engine = "fake" if FAKE else "llama"
    extra = [] if FAKE else ["--model", MODEL, "--debug-logits", LOGITS]
    extra += SERVER_FLAGS
    extra += T.legacy_limits(extra + list(flags))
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


def make_room(c, sid, call):
    """The server evicts nothing. This client's policy when VRAM is full: every other session that is in
    vram and idle goes to memory, then the call is made again."""
    r = call()
    if r.status == 409 and r.json["error"]["code"] == "vram_full":
        for summary in c.call("GET", "/sessions").json["sessions"]:
            if summary["id"] != sid and summary["tier"] == "vram" and summary["n_tokens"] > 0 and not summary["busy"]:
                c.patch(summary["id"], "memory")
        r = call()
    return r


def turn(c, sid, message, max_tokens, label):
    """One turn as a client of the manual lifecycle makes it: the state is brought to vram first when it is
    parked (PATCH), the context is resized when the server says it is too small (PATCH), then the
    continuation. Returns the reply and records what happened. `state_source` of the record is how the state
    of the prompt got into the context: "moved" (a state was loaded, by PATCH or by the round trip of
    --canonical-state), "reprefilled" (PATCH rebuilt it from the tokens), "reused" (the context kept it)."""
    before = c.get(sid).json
    t0 = time.time()
    brought = None
    patch_ms = 0.0
    if before["tier"] != "vram":
        p = make_room(c, sid, lambda: c.patch(sid, "vram"))
        patch_ms = (time.time() - t0) * 1000
        if not T.check_eq(p.status, 200, label + " (PATCH vram before the turn): " + p.describe()):
            return None
        brought = "moved" if p.json["history"][-1].get("detail") == "state loaded" else "reprefilled"
    r = make_room(c, sid, lambda: c.cont(sid, [message], before["etag"], max_tokens))
    grown = False
    if r.status == 409 and r.json["error"]["code"] == "context_full":
        needed = int(r.json["error"]["details"][0]["message"])
        capacity = before["context_tokens"]
        while capacity < needed:
            capacity *= 2
        g = c.resize(sid, capacity)
        if not T.check_eq(g.status, 200, label + " (PATCH context_tokens %d): " % capacity + g.describe()):
            return None
        grown = True
        r = c.cont(sid, [message], before["etag"], max_tokens)
    wall = (time.time() - t0) * 1000
    if not T.check_eq(r.status, 200, label + ": " + r.describe()):
        return None
    call_of[label] = calls["next"]
    calls["next"] += 1
    after = c.get(sid).json
    d = r.json["diagnostics"]
    timings = dict(d["timings_ms"])
    for key in ("seat", "prefill", "generate", "total"):
        timings[key] = round(timings[key] + patch_ms, 1)   # the PATCH is part of what the turn cost
    source = brought or ("moved" if grown and "--state-moves" not in SERVER_FLAGS else d["state_source"])
    records.append({
        "label": label, "wall_ms": round(wall, 1), "timings_ms": timings, "state_source": source,
        "cached_tokens": 0 if brought == "reprefilled" else d["cached_tokens"], "prompt_tokens": r.json["usage"]["prompt_tokens"],
        "generated": r.json["usage"]["generation_tokens"], "stop_reason": d["stop_reason"], "grown": grown,
        "grow_by_copy": grown, "prefix_mismatch": d["prefix_mismatch"], "context_tokens": r.json["context_tokens"],
        "kv_tokens_before": before["kv_tokens"], "kv_tokens_after": after["kv_tokens"], "n_tokens": after["n_tokens"],
        "tier_before": before["tier"], "tier_after": after["tier"], "patch_ms": round(patch_ms, 1),
    })
    T.check_eq(after["tier"], "vram", label + ": the session is in vram after the turn")
    T.check(0 <= after["kv_tokens"] <= after["n_tokens"], label + ": the state covers the token stream (the pending token excepted)")
    return r.json["message"]   # the whole reply: the answer and, when the model wrote any, its thinking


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


# ---- the A/B test: three sessions with identical messages -----------------------------------------------------------
EVAL = re.compile(r"eval ctx=(\d+) n_ctx=(\d+) pos_max_before=(-?\d+) state_bytes=(\d+) new_tokens=(\d+): (.*)")
RESTORE = re.compile(r"restore ctx=(\d+): set (\d+) bytes, read back: (.*); the sequence now holds (\d+) tokens")


def said(message):
    """The answer and the thinking as one text: a reply cut off in its thinking has an empty answer, so
    comparing answers alone would not show whether two sampled streams diverged."""
    return message["content"] + ("\n" + message["reasoning_content"] if message.get("reasoning_content") else "")


def first_difference(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def stage_ab(c, server, chars, tag, turn1_tokens=32, turn2_tokens=64):
    """A never moves. Between turn 1 and turn 2, B goes vram -> memory -> vram and C vram -> disk -> vram
    (with --state-moves off those promotions re-prefill instead). Turn 2 is then an ordinary continuation
    for all three, so the move itself is what differs. Everything that goes into turn 2 is compared."""
    print("ab %s: first prompt %d characters, turn 1 %d tokens, turn 2 %d tokens; server flags %s" %
          (tag, chars, turn1_tokens, turn2_tokens, " ".join(SERVER_FLAGS) or "(defaults)"))
    print("    second turn: %r" % os.environ.get("KV_AB_QUESTION", "In one sentence: what is the passage about?"))
    ids = {name: c.put_session(8192).json["id"] for name in "ABC"}
    first = T.user(passage[:chars])
    t1 = {name: turn(c, ids[name], first, turn1_tokens, "ab-%s-%s1" % (tag, name)) for name in "ABC"}
    for name in "BC":
        T.check_eq(t1[name], t1["A"], "ab %s: turn 1 of %s is identical to A's (no move yet)" % (tag, name))
    n_after_turn1 = c.get(ids["A"]).json["n_tokens"]
    kv_after_turn1 = c.get(ids["A"]).json["kv_tokens"]
    T.check_eq(c.get(ids["B"]).json["n_tokens"], n_after_turn1, "ab %s: B holds the same number of tokens as A" % tag)

    mark = log_mark(server)
    b_memory = patch(c, ids["B"], "memory", "ab %s: B vram -> memory" % tag)
    c_disk = patch(c, ids["C"], "disk", "ab %s: C vram -> disk" % tag)
    T.check_eq(b_memory["state_bytes"], c_disk["state_bytes"], "ab %s: the state of B and of C has the same size" % tag)
    b_vram = patch(c, ids["B"], "vram", "ab %s: B memory -> vram" % tag)
    c_vram = patch(c, ids["C"], "vram", "ab %s: C disk -> vram" % tag)
    restores = log_after(server, mark)
    mark = log_mark(server)

    second = T.user(os.environ.get("KV_AB_QUESTION", "In one sentence: what is the passage about?"))
    t2 = {name: turn(c, ids[name], second, turn2_tokens, "ab-%s-%s2" % (tag, name)) for name in "ABC"}
    lines = [EVAL.search(line) for line in log_after(server, mark).splitlines()]
    evals = [m.groups() for m in lines if m]
    reprefills = [line for line in log_after(server, mark).splitlines() if "eval prefill" in line]
    T.check_eq(len(evals), 3, "ab %s: turn 2 evaluated exactly once per session" % tag)
    result = {"tag": tag, "chars": chars, "server_flags": list(SERVER_FLAGS), "tokens_after_turn1": n_after_turn1,
              "kv_tokens_after_turn1": kv_after_turn1, "turn1_tokens": turn1_tokens, "turn2_tokens": turn2_tokens,
              "evals": [dict(zip(("ctx", "n_ctx", "pos_max_before", "state_bytes", "new_tokens", "tokens"), e)) for e in evals],
              "reprefill_lines": reprefills, "restore_lines": [RESTORE.search(l).groups() for l in restores.splitlines() if RESTORE.search(l)],
              "sources": [r["state_source"] for r in records[-3:]], "feed_ms": [r["timings_ms"]["prefill"] - r["timings_ms"]["seat"] for r in records[-3:]],
              "sessions": {k: v for k, v in ids.items()}}
    for line in restores.splitlines():
        if "restore ctx=" in line:
            print("    " + line.split(" ", 2)[2][:200])
    if len(evals) == 3:
        names = "ABC"
        keys = ("n_ctx", "pos_max_before", "state_bytes", "tokens")
        result["identical_to_A"] = {name + "." + key: evals[i][1 + j] == evals[0][1 + j] for i, name in enumerate(names) if i for j, key in enumerate(keys)}
        for i, name in enumerate(names):
            e = evals[i]
            shown = e[5] if len(e[5]) < 400 else e[5][:300] + " ..."
            print("    %s turn 2: n_ctx %s, position count %s, state %s bytes, %s new tokens: %s" % (name, e[1], int(e[2]) + 1, e[3], e[4], shown))
        for i, name in ((1, "B"), (2, "C")):
            same = all(result["identical_to_A"][name + "." + key] for key in keys)
            T.check(same, "ab %s: what is evaluated in turn 2 of %s is identical to A's (tokens, positions, position count, n_ctx, state size)" % (tag, name))
            res = compare_logits(call_of["ab-%s-A2" % tag], call_of["ab-%s-%s2" % (tag, name)], "ab %s: turn 2, A against %s" % (tag, name))
            if res:
                k = first_difference(said(t2[name]), said(t2["A"]))
                res["text_identical"] = t2[name] == t2["A"]   # answer and thinking, exactly
                res["first_difference_char"] = k if not res["text_identical"] else None
                res["generated"] = records[-3 + i]["generated"]
                result[name] = {"logits": res, "state_source": records[-3 + i]["state_source"]}
                print("    %s against A: state_source %s, first-token logits max |d| %.4g mean %.4g argmax same %s; reply %s" %
                      (name, records[-3 + i]["state_source"], res["max_abs"], res["mean_abs"], res["argmax_same"],
                       "IDENTICAL" if res["text_identical"] else "DIFFERENT from character %d of %d" % (k, len(said(t2["A"])))))
    ab.append(result)
    return result


def next_call():
    """The number the server gives its next generation call: one more than the last logits file. A cancelled
    turn may or may not have reached its first sample, so the files are counted, not the turns."""
    numbers = [int(m.group(1)) for m in (re.match(r"call-(\d+)\.bin$", name) for name in os.listdir(LOGITS)) if m]
    return max(numbers, default=0) + 1


def stage_ephemeral(c, server, chars, tag):
    """A has two turns. B has the same first turn, then an ephemeral turn (`commit: false`), then the second
    turn. C the same, with an ephemeral turn that is cancelled while it generates. The second turn of B and of
    C must be A's: the same tokens evaluated, the same first-token logits, the same reply and etag."""
    print("ephemeral %s: first prompt %d characters; server flags %s" % (tag, chars, " ".join(SERVER_FLAGS) or "(defaults)"))
    for name in os.listdir(LOGITS):   # the files of an earlier server: its numbers are not this server's
        os.remove(os.path.join(LOGITS, name))
    ids ={name: c.put_session(8192).json["id"] for name in "ABC"}
    first = T.user(passage[:chars])
    t1 = {name: turn(c, ids[name], first, 32, "eph-%s-%s1" % (tag, name)) for name in "ABC"}
    for name in "BC":
        T.check_eq(t1[name], t1["A"], "ephemeral %s: turn 1 of %s is A's" % (tag, name))
    before = {name: c.get(ids[name]).json for name in "ABC"}
    side = T.user("Summarize the passage above in three sentences, for a compaction of this conversation.")

    t0 = time.time()
    e = c.cont(ids["B"], [side], before["B"]["etag"], 96, commit=False)
    eph_ms = (time.time() - t0) * 1000
    T.check_eq((e.status, e.json.get("committed"), e.json.get("etag")), (200, False, before["B"]["etag"]),
               "ephemeral %s: B's ephemeral turn answers with the etag it had: %s" % (tag, e.describe()[:200]))
    T.check_eq(c.get(ids["B"]).json, before["B"], "ephemeral %s: B is exactly what it was, checkpoints included" % tag)
    calls["next"] = next_call()

    result = {"tag": tag, "chars": chars, "server_flags": list(SERVER_FLAGS), "ephemeral_ms": round(eph_ms, 1),
              "ephemeral_timings_ms": e.json["diagnostics"]["timings_ms"], "ephemeral_reply": said(e.json["message"])[:300]}
    # C: the same ephemeral turn, cancelled once it generates
    done = {}

    def run():
        done["r"] = T.Client(c.port).cont(ids["C"], [side], before["C"]["etag"], 400, commit=False)
    worker = threading.Thread(target=run)
    worker.start()
    deadline = time.time() + 120
    if FAKE:
        time.sleep(0.2)   # with --fake-step-us 2000 the turn generates for 0.8 s
    while not FAKE and time.time() < deadline and not os.path.exists(os.path.join(LOGITS, "call-%d.bin" % calls["next"])):
        time.sleep(0.05)   # the first sample of C's turn writes its logits file
    time.sleep(0.5)
    d = c.call("DELETE", "/sessions/%s/continuation" % ids["C"])
    worker.join(300)
    r = done.get("r")
    T.check(r is not None and r.status == 200, "ephemeral %s: C's cancelled turn answers 200" % tag)
    if r is not None and r.status == 200:
        T.check_eq((r.json["diagnostics"]["stop_reason"], r.json["etag"]), ("cancelled", before["C"]["etag"]),
                   "ephemeral %s: C's turn was cancelled and kept the etag" % tag)
        result["cancelled_generated"] = r.json["usage"]["generation_tokens"]
    T.check_eq(d.status, 200, "ephemeral %s: DELETE continuation: %s" % (tag, d.describe()[:200]))
    T.check_eq(c.get(ids["C"]).json, before["C"], "ephemeral %s: C is exactly what it was after the cancel" % tag)
    calls["next"] = next_call()

    mark = log_mark(server)
    second = T.user("In one sentence: what is the passage about?")
    t2 = {name: turn(c, ids[name], second, 64, "eph-%s-%s2" % (tag, name)) for name in "ABC"}
    evals = [m.groups() for m in (EVAL.search(line) for line in log_after(server, mark).splitlines()) if m]
    T.check_eq(len(evals), 3, "ephemeral %s: turn 2 evaluated exactly once per session" % tag)
    if len(evals) == 3:
        for i in (1, 2):
            T.check_eq(evals[i][1:], evals[0][1:], "ephemeral %s: turn 2 of %s evaluates what A's evaluates" % (tag, "ABC"[i]))
    for name in "BC":
        res = compare_logits(call_of["eph-%s-A2" % tag], call_of["eph-%s-%s2" % (tag, name)], "ephemeral %s: turn 2, A against %s" % (tag, name))
        T.check(FAKE or (res is not None and res["max_abs"] == 0.0), "ephemeral %s: the first-token logits of %s are A's, bit for bit" % (tag, name))
        T.check_eq(t2[name], t2["A"], "ephemeral %s: the reply of %s is A's" % (tag, name))
        T.check_eq(c.get(ids[name]).json["etag"], c.get(ids["A"]).json["etag"], "ephemeral %s: the etag of %s is A's" % (tag, name))
        result[name] = {"logits": res, "text_identical": t2[name] == t2["A"]}
        if res:
            print("    %s against A: first-token logits max |d| %.4g, %d values differ; reply %s" %
                  (name, res["max_abs"], res["n_diff"], "IDENTICAL" if t2[name] == t2["A"] else "DIFFERENT"))
    print("    ephemeral turn: %.0f ms in all, %d tokens; cancelled one: %s tokens" % (eph_ms, e.json["usage"]["generation_tokens"], result.get("cancelled_generated")))
    ab.append(result)
    return result


def stage_rollback(c, server, chars, tag):
    """Rollback in place. A has two turns: the reference. B has turn 1, then a different second turn (the session
    moves on), then PUT messages back to the end of turn 1 (the snapshot of the start of turn 2 is the boundary),
    then A's second turn. C has turn 1, then a committed turn that is cancelled while its long prompt is
    processed (the context goes back to the snapshot of the start), then A's second turn. The second turn of
    B and of C must be A's: the same tokens evaluated, the same first-token logits bit for bit, the same reply
    and etag. The snapshot is loaded back at the start of every turn (--canonical-state on), so the turn that
    follows a rollback starts from the very same bytes."""
    print("rollback %s: first prompt %d characters; server flags %s" % (tag, chars, " ".join(SERVER_FLAGS) or "(defaults)"))
    for name in os.listdir(LOGITS):
        os.remove(os.path.join(LOGITS, name))
    capacity = int(chars / 3.0) + 24576   # room for the long prompt that C cancels
    ids = {name: c.put_session(capacity).json["id"] for name in "ABC"}
    first = T.user(passage[:chars])
    t1 = {name: turn(c, ids[name], first, 16, "rb-%s-%s1" % (tag, name)) for name in "ABC"}
    for name in "BC":
        T.check_eq(t1[name], t1["A"], "rollback %s: turn 1 of %s is A's" % (tag, name))
    after1 = {name: c.get(ids[name]).json for name in "ABC"}
    second = T.user("In one sentence: what is the passage about?")
    result = {"tag": tag, "chars": chars, "server_flags": list(SERVER_FLAGS), "kv_tokens": after1["A"]["kv_tokens"]}

    # A: the reference second turn
    t2 = {"A": turn(c, ids["A"], second, 48, "rb-%s-A2" % tag)}

    # B: another second turn, then back to the end of turn 1 by PUT messages, then A's turn
    other = turn(c, ids["B"], T.user("List three names that appear in the passage."), 48, "rb-%s-Bx" % tag)
    T.check(other is not None, "rollback %s: B's other turn answered" % tag)
    t0 = time.time()
    r = c.call("PUT", "/sessions/%s/messages" % ids["B"], {"etag": c.get(ids["B"]).json["etag"], "messages": after1["B"]["messages"]})
    put_ms = (time.time() - t0) * 1000
    T.check_eq(r.status, 200, "rollback %s: PUT messages: %s" % (tag, r.describe()[:200]))
    T.check_eq((r.json["etag"], r.json["kv_tokens"]), (after1["A"]["etag"], after1["A"]["kv_tokens"]),
               "rollback %s: B is back at the boundary: the etag of A's turn 1 and all its tokens in the context" % tag)
    result["put_ms"] = round(put_ms, 1)
    calls["next"] = next_call()
    t2["B"] = turn(c, ids["B"], second, 48, "rb-%s-B2" % tag)

    # C: a committed turn cancelled while its prompt is processed
    stats_before = T.stats(c)["states_lost"]
    before_c = c.get(ids["C"]).json
    status, _, ev = T.stream(c, ids["C"], [T.user(passage[1000:1000 + (60000 if not FAKE else 3000)])], before_c["etag"], 8, close_after=1)
    T.check_eq((status, ev[0][0]), (200, "start"), "rollback %s: the cancelled turn started" % tag)
    deadline = time.time() + 120
    while time.time() < deadline and T.stats(c)["turns"]["active"] > 0:
        time.sleep(0.1)
    after_c = c.get(ids["C"]).json
    T.check_eq((after_c["etag"], after_c["kv_tokens"], after_c["tier"], after_c["busy"]), (before_c["etag"], before_c["kv_tokens"], "vram", False),
               "rollback %s: C is as it was after the cancelled prompt" % tag)
    T.check_eq(T.stats(c)["states_lost"], stats_before, "rollback %s: the cancel lost no state" % tag)
    calls["next"] = next_call()
    t2["C"] = turn(c, ids["C"], second, 48, "rb-%s-C2" % tag)

    for name in "BC":
        res = compare_logits(call_of["rb-%s-A2" % tag], call_of["rb-%s-%s2" % (tag, name)], "rollback %s: turn 2, A against %s" % (tag, name))
        T.check(FAKE or (res is not None and res["max_abs"] == 0.0), "rollback %s: the first-token logits of %s are A's, bit for bit" % (tag, name))
        T.check_eq(t2[name], t2["A"], "rollback %s: the reply of %s is A's" % (tag, name))
        T.check_eq(c.get(ids[name]).json["etag"], c.get(ids["A"]).json["etag"], "rollback %s: the etag of %s is A's" % (tag, name))
        result[name] = {"logits": res, "text_identical": t2[name] == t2["A"]}
        if res:
            print("    %s against A: first-token logits max |d| %.4g, %d values differ; reply %s" %
                  (name, res["max_abs"], res["n_diff"], "IDENTICAL" if t2[name] == t2["A"] else "DIFFERENT"))
    print("    PUT messages back to the boundary: %.0f ms" % put_ms)
    ab.append(result)
    return result



# ---- the prefix cache -------------------------------------------------------------------------------------------------
def synthetic_tools(n):
    """n tool declarations of about 100 tokens each, all different."""
    tools = []
    for i in range(n):
        tools.append({"name": "tool_%03d" % i, "description": passage[i * 380:(i + 1) * 380].replace("\n", " "),
                      "parameters": {"type": "object", "properties": {"arg_%d" % j: {"type": "string", "description": "argument %d of tool %d" % (j, i)} for j in range(3)},
                                     "required": ["arg_0"]}})
    return tools


def prefix_turn(c, sid, system, tools, question, label, max_tokens=24, drop=False):
    """A first turn with a system message and tools. Returns the response."""
    before = c.get(sid).json
    t0 = time.time()
    r = c.cont(sid, [{"role": "system", "content": system}, T.user(question)], before["etag"], max_tokens, tools=tools)
    wall = (time.time() - t0) * 1000
    T.check_eq(r.status, 200, label + ": " + r.describe()[:300])
    if r.status != 200:
        return None
    call_of[label] = calls["next"]
    calls["next"] += 1
    d = r.json["diagnostics"]
    records.append({"label": label, "wall_ms": round(wall, 1), "timings_ms": d["timings_ms"], "cached_tokens": d["cached_tokens"],
                    "prompt_tokens": r.json["usage"]["prompt_tokens"], "prefix_cache": d["prefix_cache"], "state_source": d["state_source"]})
    print("    %-22s prompt %6d  cached %6d  prefill %8.0f ms  load %6.0f ms  prefix_cache %s" %
          (label, r.json["usage"]["prompt_tokens"], d["cached_tokens"], d["timings_ms"]["prefill"], d["prefix_cache"]["load_ms"],
           ("%s %d" % (d["prefix_cache"]["kind"], d["prefix_cache"]["tokens"])) if d["prefix_cache"]["hit"] else "miss"))
    if drop:
        c.call("DELETE", "/sessions/" + sid)   # the contexts of 71,680 tokens are big: one at a time
    return r.json


def prefix_cache_flag(name):
    return SERVER_FLAGS[SERVER_FLAGS.index(name) + 1] if name in SERVER_FLAGS else None


def stage_prefix(c, server, n_tools, tag):
    """A session that starts from a stored prefix is a session that computed it: the same first-token logits bit
    for bit, the same reply. Cold: the cache is empty. Warm: another session (another system text) stored the
    prefix. Whole hit: the same tools. Rung hit (when --prefix-rung is set): the tools without one tool."""
    print("prefix %s: %d tools; server flags %s" % (tag, n_tools, " ".join(SERVER_FLAGS) or "(defaults)"))
    for name in os.listdir(LOGITS):
        os.remove(os.path.join(LOGITS, name))
    tools = synthetic_tools(n_tools)
    tools_less = tools[:n_tools // 2] + tools[n_tools // 2 + 1:]
    system_a = "You are agent one, a careful assistant for the logistics team. " + passage[100:400]
    system_b = "You are agent two, who writes poems about trains. " + passage[900:1200]
    question = "In one sentence: what is the first tool you can call?"
    new = lambda: c.put_session(16384).json["id"]
    result = {"tag": tag, "tools": n_tools, "server_flags": list(SERVER_FLAGS)}

    # whole hit
    c.call("DELETE", "/prefix-cache")
    cold = prefix_turn(c, new(), system_b, tools, question, "pfx-%s-cold" % tag)
    T.check(cold is not None and cold["diagnostics"]["prefix_cache"]["created"] is not None, "prefix %s: the cold session stored its prefix" % tag)
    T.check(cold is not None and not cold["diagnostics"]["prefix_cache"]["hit"], "prefix %s: the cold session found nothing" % tag)
    c.call("DELETE", "/prefix-cache")
    seed = prefix_turn(c, new(), system_a, tools, question, "pfx-%s-seed" % tag)
    warm = prefix_turn(c, new(), system_b, tools, question, "pfx-%s-warm" % tag)
    again = prefix_turn(c, new(), system_b, tools, question, "pfx-%s-warm2" % tag)
    if seed and warm and cold and again:
        pc = warm["diagnostics"]["prefix_cache"]
        T.check_eq((pc["hit"], pc["kind"]), (True, "whole"), "prefix %s: the second system text starts from the stored prefix" % tag)
        T.check(pc["tokens"] >= 500 and warm["usage"]["cached_tokens"] == pc["tokens"], "prefix %s: cached_tokens is the prefix" % tag)
        for name, other in (("warm", warm), ("warm2", again)):
            res = compare_logits(call_of["pfx-%s-cold" % tag], call_of["pfx-%s-%s" % (tag, name)], "prefix %s: cold against %s" % (tag, name))
            T.check(res is not None and res["max_abs"] == 0.0, "prefix %s: the first-token logits of %s are the cold session's, bit for bit" % (tag, name))
            T.check_eq(other["message"], cold["message"], "prefix %s: the reply of %s is the cold session's" % (tag, name))
            T.check_eq(other["etag"], cold["etag"], "prefix %s: the etag of %s is the cold session's" % (tag, name))
            if res:
                print("    cold against %s: max |d| %.4g, %d values differ" % (name, res["max_abs"], res["n_diff"]))
                result["logits_" + name] = res
        result["cold_prefill_ms"] = cold["diagnostics"]["timings_ms"]["prefill"]
        result["warm_prefill_ms"] = warm["diagnostics"]["timings_ms"]["prefill"]

    # rung hit
    if prefix_cache_flag("--prefix-rung") not in (None, "0"):
        c.call("DELETE", "/prefix-cache")
        cold2 = prefix_turn(c, new(), system_b, tools_less, question, "pfx-%s-rung-cold" % tag)
        c.call("DELETE", "/prefix-cache")
        prefix_turn(c, new(), system_a, tools, question, "pfx-%s-rung-seed" % tag)
        warm2 = prefix_turn(c, new(), system_b, tools_less, question, "pfx-%s-rung-warm" % tag)
        if cold2 and warm2:
            pc = warm2["diagnostics"]["prefix_cache"]
            T.check_eq((pc["hit"], pc["kind"]), (True, "rung"), "prefix %s: the tools without one tool start from a rung" % tag)
            res = compare_logits(call_of["pfx-%s-rung-cold" % tag], call_of["pfx-%s-rung-warm" % tag], "prefix %s: cold against rung" % tag)
            T.check(res is not None and res["max_abs"] == 0.0, "prefix %s: the first-token logits after a rung are the cold session's, bit for bit" % tag)
            T.check_eq(warm2["message"], cold2["message"], "prefix %s: the reply after a rung is the cold session's" % tag)
            T.check_eq(warm2["etag"], cold2["etag"], "prefix %s: the etag after a rung is the cold session's" % tag)
            if res:
                print("    cold against rung: max |d| %.4g, %d values differ" % (res["max_abs"], res["n_diff"]))
                result["logits_rung"] = res
    listing = c.call("GET", "/prefix-cache").json
    result["cache"] = listing
    ab.append(result)
    return result


def stage_prefixbench(c, server, tag):
    """Time to the first token of a new agent with a cold and a warm prefix cache, with the prompt of a real session
    (KV_PREFIX_META: a copy of a session record): its tools and its system text; B has another system text; D the
    tools without the last one; C the tools without the sandbox tools."""
    meta = json.load(open(os.environ["KV_PREFIX_META"]))
    c.timeout = 580   # a cold first prompt of 54,000 tokens takes two minutes
    tools = meta["options"]["tools"]
    system = meta["messages"][0]["content"]
    question = meta["messages"][1]["content"]
    sandbox = {"bash", "edit", "list", "read", "write", "web_fetch", "web_search"}
    new = lambda: c.put_session(71680).json["id"]
    system_b = system.replace("e2e-chat", "other-name").replace("agt_dc4cr8hv76lalsippe70", "agt_zzzzzzzzzzzzzzzzzzzz")
    c.call("DELETE", "/prefix-cache")
    out = {"tag": tag, "server_flags": list(SERVER_FLAGS)}
    rows = {}
    rows["cold"] = prefix_turn(c, new(), system, tools, question, "bench-%s-A-cold" % tag, 16, drop=True)
    rows["warm"] = prefix_turn(c, new(), system_b, tools, question, "bench-%s-B-warm" % tag, 16, drop=True)
    rows["warm_same"] = prefix_turn(c, new(), system, tools, question, "bench-%s-A-warm-same" % tag, 16, drop=True)
    rows["last_tool"] = prefix_turn(c, new(), system, tools[:-1], question, "bench-%s-D-without-last-tool" % tag, 16, drop=True)
    if os.environ.get("KV_PREFIX_SANDBOXLESS", "1") == "1":
        less = [t for t in tools if t["name"] not in sandbox]
        rows["sandboxless_cold"] = prefix_turn(c, new(), system, less, question, "bench-%s-C-cold" % tag, 16, drop=True)
        rows["sandboxless_warm"] = prefix_turn(c, new(), system_b, less, question, "bench-%s-C-warm" % tag, 16, drop=True)
    out["cache"] = c.call("GET", "/prefix-cache").json
    out["stats"] = c.call("GET", "/stats").json
    out["rows"] = {k: (v and {"prompt_tokens": v["usage"]["prompt_tokens"], "cached_tokens": v["usage"]["cached_tokens"],
                              "timings_ms": v["diagnostics"]["timings_ms"], "prefix_cache": v["diagnostics"]["prefix_cache"]}) for k, v in rows.items()}
    ab.append(out)
    return out


def stage_channels(c, tag):
    """One real turn: the model's own parser splits what it wrote into the answer and its thinking."""
    print("channels: one real turn on the model; server flags %s" % (" ".join(SERVER_FLAGS) or "(defaults)"))
    sid = c.put_session(8192).json["id"]
    question = T.user("What is the capital of France? Answer with the city name only.")
    r = c.cont(sid, [question], T.EMPTY_ETAG, int(os.environ.get("KV_CHANNELS_TOKENS", "512")))
    T.check_eq(r.status, 200, "the turn succeeds: " + r.describe())
    if r.status != 200:
        return None
    message = r.json["message"]
    T.check_eq(message["role"], "assistant", "the reply is an assistant message")
    T.check(isinstance(message["content"], str), "content is a string")
    T.check(set(message.keys()) <= {"role", "content", "reasoning_content"}, "the reply has only role, content and, when there is thinking, reasoning_content")
    stop = r.json["diagnostics"]["stop_reason"]
    # the split worked: no block marker is left in the answer or in the thinking, and something was parsed
    markers = ("<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>")
    T.check(not any(m in message["content"] or m in message.get("reasoning_content", "") for m in markers),
            "the block markers were taken out by the model's parser")
    T.check(message["content"] != "" or message.get("reasoning_content", "") != "", "there is an answer or thinking")
    if "reasoning_content" in message:
        T.check(message["reasoning_content"] != "", "reasoning_content is only there when there is thinking")
    row = {"tag": tag, "server_flags": list(SERVER_FLAGS), "stop_reason": stop, "usage": r.json["usage"], "message": message,
           "timings_ms": r.json["diagnostics"]["timings_ms"]}
    print("    stop_reason %s, %d generated tokens in %.0f ms; reply %d chars, thinking %d chars" %
          (stop, r.json["usage"]["generation_tokens"], r.json["diagnostics"]["timings_ms"]["generate"], len(message["content"]),
           len(message.get("reasoning_content", ""))))
    print("    answer  : %r" % message["content"][:200])
    print("    thinking: %r" % message.get("reasoning_content", "")[:200])
    # the reply, with its thinking, is part of the conversation: the next turn reuses the state
    second = T.user("And which river runs through it? One word.")
    r2 = c.cont(sid, [second], r.json["etag"], int(os.environ.get("KV_CHANNELS_TOKENS", "512")))
    T.check_eq(r2.status, 200, "the next turn succeeds: " + r2.describe())
    if r2.status == 200:
        d = r2.json["diagnostics"]
        T.check_eq(d["state_source"], LIVE, "the state of the first turn is what the second turn continues from")
        T.check_eq(d["prefix_mismatch"], False, "the reply was found in the rendering of the conversation")
        T.check_eq(r2.json["etag"], T.etag_of([question, message, second, r2.json["message"]]), "the etag covers the reply with its thinking")
        row["second"] = {"diagnostics": d, "message": r2.json["message"], "stop_reason": d["stop_reason"]}
        print("    second turn: %s, %d of %d prompt tokens cached, stop %s; answer %r" %
              (d["state_source"], d["cached_tokens"], r2.json["usage"]["prompt_tokens"], d["stop_reason"], r2.json["message"]["content"][:120]))
    ab.append(row)
    return row


def stage_speed(c, server, tag):
    """One clean measurement of prompt processing: a session whose first prompt is BIG characters."""
    print("speed %s: a first prompt of %d characters; server flags %s" % (tag, BIG, " ".join(SERVER_FLAGS) or "(defaults)"))
    sid = c.put_session(8192).json["id"]
    text = turn(c, sid, T.user(passage[:BIG]), 8, "speed-" + tag)
    rec = records[-1]
    t = rec["timings_ms"]
    feed_ms = t["prefill"] - t["seat"]
    row = {"tag": tag, "server_flags": list(SERVER_FLAGS), "ubatch": int(os.environ.get("KV_UBATCH", "64")), "prompt_tokens": rec["prompt_tokens"],
           "seat_ms": t["seat"], "feed_ms": round(feed_ms, 1), "prompt_tok_s": rec["prompt_tokens"] / (feed_ms / 1000.0) if feed_ms > 0 else None,
           "generated": rec["generated"], "generate_ms": round(t["generate"] - t["prefill"], 1)}
    row["decode_tok_s"] = rec["generated"] / (row["generate_ms"] / 1000.0) if row["generate_ms"] > 0 else None
    for line in log_after(server, 0).splitlines():
        if "n_ctx 8192, " in line:
            row["context_vram"] = line.split("takes", 1)[1].split(" of VRAM")[0].strip()
        if " loaded in " in line:
            row["model_load_ms"] = int(line.split("loaded in", 1)[1].split("ms", 1)[0].strip())
    sweep.append(row)
    print("    prompt %d tokens in %.0f ms (%.0f tok/s); %d tokens generated in %.0f ms (%.1f tok/s); context %s; model load %s ms" %
          (row["prompt_tokens"], feed_ms, row["prompt_tok_s"] or 0, row["generated"], row["generate_ms"], row["decode_tok_s"] or 0,
           row.get("context_vram", "?"), row.get("model_load_ms", "?")))
    return row


# ---- the stages -----------------------------------------------------------------------------------------------------
def stage_a(c):
    print("(a) one session, tier vram, four turns")
    sid = c.put_session(8192).json["id"]
    messages = [T.user(long_text()), T.user("Summarize the passage above in one sentence."), T.user("Now say it as a haiku."),
                T.user("Thank you.")]
    texts = [turn(c, sid, m, 32, "a%d" % (i + 1)) for i, m in enumerate(messages)]
    history = []
    for m, text in zip(messages, texts):
        history += [m, text]   # the reply exactly as the server stored it
    T.check_eq(c.get(sid).json["etag"], T.etag_of(history), "(a) the etag equals the Python etag of the conversation")
    for i in range(4):
        rec = records[len(records) - 4 + i]
        T.check_eq(rec["state_source"], "reused" if i == 0 else LIVE, "(a) turn %d: %s" % (i + 1, "a new session has no state to restore" if i == 0 else "the state of the turn before"))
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
    T.check_eq(records[-1]["state_source"], LIVE, "(b) turn 4 continued from the state loaded by PATCH")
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
    refused = c.cont(sid, [T.user(passage[:GROW])], c.get(sid).json["etag"], 256)
    T.is_error(refused, 409, "context_full")
    T.check_eq(c.get(sid).json["context_tokens"], 2048, "(e) a continuation does not grow the context")
    turn(c, sid, T.user(passage[:GROW]), 256, "e2")
    T.check_eq((records[-1]["grown"], records[-1]["state_source"], records[-1]["context_tokens"]), (True, "moved", 4096),
               "(e) PATCH context_tokens copied the state into a context of 4096")
    T.check_eq(c.get(sid).json["context_tokens"], 4096, "(e) the session keeps the new capacity")
    turn(c, sid, T.user("Thanks."), 16, "e3")
    T.check_eq(records[-1]["state_source"], LIVE, "(e) the grown context is what the next turn continues from")
    T.check_eq(records[-1]["context_tokens"], 4096, "(e) still 4096")


def stage_f(c):
    print("(f) a session of about %d tokens: the transitions, and a continuation with a reused against a re-prefilled state" % BIG)
    park_all(c)
    sid = c.put_session(8192).json["id"]
    first = turn(c, sid, T.user(passage[:BIG]), 16, "f1")
    n = c.get(sid).json["kv_tokens"]
    T.check(n > BIG // 6, "(f) the session holds a long context (%d tokens)" % n)
    turn(c, sid, T.user("In one word: what is the passage about?"), 16, "f2")
    T.check_eq(records[-1]["state_source"], LIVE, "(f) the second turn continued from the state")
    T.check_eq(records[-1]["cached_tokens"], n, "(f) everything was cached")
    patch(c, sid, "memory", "f: vram -> memory")
    patch(c, sid, "disk", "f: memory -> disk")
    patch(c, sid, "vram", "f: disk -> vram")
    turn(c, sid, T.user("And in two words?"), 16, "f3")
    T.check_eq(records[-1]["state_source"], LIVE, "(f) the state loaded by PATCH is what the next turn continues from")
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
        if "n_ctx 8192, " in line:   # the first two contexts are the startup check
            rec["context_vram"] = line.split("takes", 1)[1].strip()
        if "model " in line and " loaded in " in line:
            rec["model_load_ms"] = int(line.split("loaded in", 1)[1].split("ms", 1)[0].strip())
    sweep.append(rec)
    print("    prefill %d tokens in %.0f ms (%.0f tok/s), decode %.1f tok/s, context %s, model load %s ms" %
          (rec["prompt_tokens"], rec["timings_ms"]["prefill"], rec["prompt_tok_s"], rec["decode_tok_s"] or 0,
           rec.get("context_vram", "?"), rec.get("model_load_ms", "?")))
    return rec


def stage_resident(c, server, out):
    """--max-resident 1 on the model: the second session is refused and listed, a park frees the slot, a
    promoted session continues exactly like one that never moved, the only resident grows, a replacement
    session takes the slot of the deleted one. Short: two sessions of 8192 tokens and a handful of turns."""
    print("resident: one session in VRAM at a time")
    first_q, second_q, third_q = T.user("Name three prime numbers."), T.user("Now their sum."), T.user("Spell that sum in English.")
    log_start = log_mark(server)
    stats = c.call("GET", "/stats").json
    T.check_eq((stats["limits"]["max_resident"], stats["limits"]["max_active"]), (1, 1), "the server runs with --max-resident 1 and --max-active 1")
    a, b = c.put_session(8192).json["id"], c.put_session(8192).json["id"]
    reply_a1 = turn(c, a, first_q, 32, "r-a1")
    T.check_eq(c.call("GET", "/stats").json["sessions"]["resident_sessions"], [a], "a is the one resident")
    before = {x: c.get(x).json for x in (a, b)}
    e = T.is_error(c.cont(b, [first_q], before[b]["etag"], 8), 409, "vram_full")
    T.check_eq([d["id"] for d in e["details"]], [a], "the refusal lists a")
    T.check_eq((e["details"][0]["tier"], e["details"][0]["busy"], e["details"][0]["context_tokens"]), ("vram", False, 8192), "what the refusal says of a")
    for x in (a, b):
        T.check_eq(c.get(x).json, before[x], "the refusal changed nothing (%s)" % x[:8])
    patch(c, a, "memory", "r: a vram -> memory")
    turn(c, b, first_q, 32, "r-b1")
    parked = c.get(a).json
    e = T.is_error(c.patch(a, "vram"), 409, "vram_full")
    T.check_eq([d["id"] for d in e["details"]], [b], "the promotion of a lists b")
    T.check_eq(c.get(a).json, parked, "the refused promotion changed nothing")
    patch(c, b, "disk", "r: b vram -> disk")
    patch(c, a, "vram", "r: a memory -> vram")
    reply_a2 = turn(c, a, second_q, 32, "r-a2")
    T.check_eq(c.call("GET", "/stats").json["sessions"]["resident_sessions"], [a], "a is the one resident again")
    # the reference: the same conversation in a session that never moved
    patch(c, a, "disk", "r: a vram -> disk")
    ref = c.put_session(8192).json["id"]
    reply_ref1 = turn(c, ref, first_q, 32, "r-ref1")
    reply_ref2 = turn(c, ref, second_q, 32, "r-ref2")
    T.check_eq(said(reply_a1), said(reply_ref1), "turn 1: the same reply in every session")
    T.check_eq(said(reply_a2), said(reply_ref2), "turn 2: bit-identical after the move through memory")
    T.check_eq(c.get(a).json["etag"], c.get(ref).json["etag"], "the same conversation, the same etag")
    # growth of the only resident: the old context is freed before the new one is created
    g = c.resize(ref, 12288)
    T.check_eq((g.status, g.json["context_tokens"], g.json["tier"]), (200, 12288, "vram"), "the only resident grows: " + g.describe())
    turn(c, ref, third_q, 32, "r-ref3")
    T.check_eq(c.call("GET", "/stats").json["sessions"]["resident_sessions"], [ref], "still one resident after the growth")
    # a replacement session: delete the old one, create a new one
    T.check_eq(c.call("DELETE", "/sessions/" + ref).status, 204, "the old session is deleted")
    T.check_eq(c.call("GET", "/stats").json["sessions"]["residents"], 0, "no resident")
    fresh = c.put_session(8192).json["id"]
    turn(c, fresh, first_q, 32, "r-new1")
    T.check_eq(c.call("GET", "/stats").json["sessions"]["resident_sessions"], [fresh], "the replacement is the one resident")
    out["resident"] = {"sessions": [a, b, ref, fresh], "texts_a": [said(reply_a1), said(reply_a2)], "texts_ref": [said(reply_ref1), said(reply_ref2)],
                       "log": [line for line in log_after(server, log_start).splitlines() if "context" in line or "vram" in line][:60]}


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
        reply = turn(c, sid, T.user("Complete this sentence in five words: The capital of France is"), 12, "smoke")
        print("    reply: %r" % said(reply))
        T.check(said(reply).strip() != "", "the reply is not empty")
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

    if what == "ab":
        tag = os.environ.get("KV_AB_TAG", "ab")
        c, server = start("ab-" + tag)
        out["ubatch"] = os.environ.get("KV_UBATCH", "64")
        stage_ab(c, server, int(os.environ.get("KV_AB_CHARS", "6000")), tag, int(os.environ.get("KV_AB_TURN1", "32")),
                 int(os.environ.get("KV_AB_TURN2", "64")))
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
    if what == "ephemeral":
        tag = os.environ.get("KV_AB_TAG", "ephemeral")
        c, server = start("ephemeral-" + tag)
        stage_ephemeral(c, server, int(os.environ.get("KV_AB_CHARS", "6000")), tag)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
    if what == "rollback":
        tag = os.environ.get("KV_AB_TAG", "rollback")
        c, server = start("rollback-" + tag)
        stage_rollback(c, server, int(os.environ.get("KV_AB_CHARS", "6000")), tag)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
    if what == "prefix":
        tag = os.environ.get("KV_AB_TAG", "prefix")
        c, server = start("prefix-" + tag)
        stage_prefix(c, server, int(os.environ.get("KV_PREFIX_TOOLS", "40")), tag)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
    if what == "prefixbench":
        tag = os.environ.get("KV_AB_TAG", "prefixbench")
        c, server = start("prefixbench-" + tag)
        stage_prefixbench(c, server, tag)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
    if what == "channels":
        tag = os.environ.get("KV_CHANNELS_TAG", "channels")
        c, server = start("channels-" + tag)
        stage_channels(c, tag)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
    if what == "resident":
        c, server = start("resident", "--max-resident", "1", "--max-active", "1", "--empty-session-ttl-seconds", "60")
        stage_resident(c, server, out)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")
    if what == "speed":
        tag = os.environ.get("KV_SPEED_TAG", "speed")
        c, server = start("speed-" + tag)
        stage_speed(c, server, tag)
        T.check_eq(server.stop(), 0, "exit code after SIGTERM")

    out["turns"] = records
    out["transitions"] = transitions
    out["logits"] = logit_rows
    out["ab"] = ab
    out["sweep"] = sweep
    out["checks"] = T.checks
    out["failures"] = list(T.failures)
    # one file per configuration: ab, speed and channels carry their tag
    tagged = {"ab": os.environ.get("KV_AB_TAG", "ab"), "ephemeral": os.environ.get("KV_AB_TAG", "ephemeral"), "rollback": os.environ.get("KV_AB_TAG", "rollback"), "prefix": os.environ.get("KV_AB_TAG", "prefix"), "prefixbench": os.environ.get("KV_AB_TAG", "prefixbench"), "speed": os.environ.get("KV_SPEED_TAG", "speed"),
              "channels": os.environ.get("KV_CHANNELS_TAG", "channels")}
    path = os.path.join(RESULTS, "stage2-%s%s%s.json" % (what, "-" + tagged[what] if what in tagged else "", "-fake" if FAKE else ""))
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
