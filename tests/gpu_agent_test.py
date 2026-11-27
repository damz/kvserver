#!/usr/bin/env python3
"""What an agent client needs, on the real model: the streamed continuation, tool calls, stop strings,
cancellation, the manual lifecycle, and the throughput of several sessions at once.

    tests/run-gpu.sh agent           correctness: stream, thinking, tools (several, parallel, nested JSON, the turn
                                     after the results), stop, seed, cancellation, not_resident / context_full
    tests/run-gpu.sh bench-<depth>-<mode>
                                     throughput of 1, 2 and 4 sessions at once at a depth of about 4,000 or 16,000 tokens

Stage `bench`, per server configuration (KV_SERVER_FLAGS, KV_BENCH_TAG):
  fill     four sessions get a prompt of KV_BENCH_DEPTH tokens, one after the other: prompt processing alone
  decode   1, 2 and 4 of them generate KV_BENCH_TOKENS tokens at once: time to the first token, tokens per second
           of each stream and in total
  agentic  1, 2 and 4 of them take a turn "tool result of about KV_BENCH_TOOL tokens, then a reply": the prompt of
           one session is processed while the others generate

Results: results/raw/kv-server/agent-<stage>-<tag>.json. KV_FAKE=1 runs the script against the fake engine.
"""
import http.client
import json
import os
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import api_test as T  # noqa: E402

check, check_eq = T.check, T.check_eq
OPT = "/home/damz/Optimize"
FAKE = os.environ.get("KV_FAKE") == "1"
T.BIN = os.environ.get("KV_SERVER_BIN", os.path.join(os.path.dirname(HERE), "bin", "kv-server"))
MODEL = os.environ.get("KV_MODEL", OPT + "/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf")
PORT = int(os.environ.get("KV_TEST_PORT", "18620"))
DATA = os.environ.get("KV_TEST_DATA", "/tmp/damz-kvserver/gpu-agent" if FAKE else "/mnt/nvme/optimize/kv-server-data/stage2")
RESULTS = os.environ.get("KV_RESULTS", "/tmp/damz-kvserver/results" if FAKE else OPT + "/results/raw/kv-server")
TEXT = open(os.environ.get("KV_TEXT", OPT + "/bench/ppl-text.txt"), encoding="utf-8").read()
FLAGS = os.environ.get("KV_SERVER_FLAGS", "").split()
TAG = os.environ.get("KV_BENCH_TAG", "default")
DEPTH = int(os.environ.get("KV_BENCH_DEPTH", "4096"))
TOKENS = int(os.environ.get("KV_BENCH_TOKENS", "96"))
TOOL = int(os.environ.get("KV_BENCH_TOOL", "2000"))
CONTEXT = int(os.environ.get("KV_BENCH_CONTEXT", "8192"))
T.DATA_PARENT = DATA

TOOLS = [
    {"name": "get_weather", "description": "Get the current weather of a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
    {"name": "get_time", "description": "Get the current local time of a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
    {"name": "create_event", "description": "Create a calendar event.",
     "parameters": {"type": "object", "required": ["title", "when", "attendees"], "properties": {
         "title": {"type": "string"},
         "when": {"type": "object", "required": ["date", "start"], "properties": {"date": {"type": "string"}, "start": {"type": "string"},
                                                                                 "duration_minutes": {"type": "integer"}}},
         "attendees": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "optional": {"type": "boolean"}}}}}}},
]


def server():
    flags = list(FLAGS)
    if not FAKE:
        flags = ["--model", MODEL] + flags
    else:
        flags += ["--fake-vram-mib", "1000000"]
    flags += T.legacy_limits(flags)
    s = T.Server("agent", PORT, *flags, engine="fake" if FAKE else "llama").start()
    c = T.Client(s.port)
    c.server = s
    return s, c


def timed_stream(c, sid, messages, etag, max_tokens, **extra):
    """A streamed continuation with client-side times. Returns a dict: the events, what they add up to, the
    time to the first event of the reply (ttft_ms) and the tokens per second from there to the end."""
    body = {"messages": messages, "max_tokens": max_tokens, "stream": True, "etag": etag}
    body.update(extra)
    data = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", c.port, timeout=1800)
    t0 = time.time()
    first = None
    events = []
    try:
        conn.putrequest("POST", "/sessions/%s/continuation" % sid)
        for name, value in (("Content-Type", "application/json"), ("Content-Length", str(len(data)))):
            conn.putheader(name, value)
        conn.endheaders(data)
        r = conn.getresponse()
        if r.status != 200:
            raise SystemExit("request failed: %d %s" % (r.status, r.read().decode("utf-8")[:400]))
        name = None
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
                if first is None and name in ("delta", "tool_call"):
                    first = time.time()
                if name in ("done", "error"):
                    break
    finally:
        conn.close()
    end = time.time()
    content, thinking, calls, done = T.assemble(events)
    if done is None:
        raise SystemExit("the stream ended without done: %r" % (events[-1],))
    generated = done["usage"]["generation_tokens"]
    first = first or end
    return {"events": events, "content": content, "thinking": thinking, "calls": calls, "done": done, "t0": t0, "first": first, "end": end,
            "ttft_ms": round((first - t0) * 1000, 1), "stream_tok_s": round((generated - 1) / max(end - first, 1e-3), 1) if generated > 1 else 0.0}


def free(c, *ids):
    """The sessions a section is done with are deleted: nothing is evicted for the next section."""
    for sid in ids:
        c.call("DELETE", "/sessions/" + sid)


# ---- correctness ------------------------------------------------------------------------------------------------------
def stage_agent():
    s, c = server()
    out = {"flags": FLAGS}
    try:
        print("agent: a streamed turn against the same turn without stream")
        a, b = c.put_session().json["id"], c.put_session().json["id"]
        ask = [{"role": "system", "content": "You are a concise assistant."}, T.user("What is the capital of France? Answer in one word.")]
        plain = c.cont(a, ask, T.EMPTY_ETAG, 256)
        check_eq(plain.status, 200, "status " + plain.describe())
        m = plain.json["message"]
        st = timed_stream(c, b, ask, T.EMPTY_ETAG, 256)
        print("    answer %r, thinking %d chars; stream: first token after %.0f ms, %.1f tok/s" %
              (m["content"], len(m.get("reasoning_content", "")), st["ttft_ms"], st["stream_tok_s"]))
        check("Paris" in m["content"], "the answer names Paris")
        check("<|" not in m["content"] and "<|" not in m.get("reasoning_content", ""), "no marker of the model in the reply")
        check_eq(st["done"]["message"], m, "the stream ends with the message of the plain turn (greedy)")
        check_eq((st["content"], st["thinking"]), (m["content"], m.get("reasoning_content", "")), "the deltas add up to the answer and to the thinking")
        check_eq(st["done"]["etag"], plain.json["etag"], "the same etag")
        kinds = "".join("t" if "reasoning_content" in d else "c" for name, d in st["events"] if name == "delta")
        check(kinds.lstrip("t").count("t") == 0 and "t" in kinds and "c" in kinds, "thinking deltas first, then answer deltas")
        out["stream"] = {"message": m, "ttft_ms": st["ttft_ms"], "stream_tok_s": st["stream_tok_s"], "usage": st["done"]["usage"],
                         "timings_ms": st["done"]["diagnostics"]["timings_ms"]}
        second = timed_stream(c, b, [T.user("And of Italy? One word.")], st["done"]["etag"], 256)
        check("Rome" in second["content"], "the second turn names Rome: %r" % second["content"])
        check_eq(second["events"][0][1]["cached_tokens"], c.get(a).json["kv_tokens"], "start reports the tokens reused from the KV state")
        free(c, a, b)

        print("agent: tools; several calls; the turn after the results")
        tsid = c.put_session().json["id"]
        tool_ask = [T.user("What is the weather in Paris and what time is it there right now? Use the tools.")]
        t1 = timed_stream(c, tsid, tool_ask, T.EMPTY_ETAG, 400, tools=TOOLS)
        d1 = t1["done"]
        print("    stop_reason %s; calls %s; thinking %d chars" %
              (d1["diagnostics"]["stop_reason"], [(x["name"], x["arguments"]) for x in t1["calls"]], len(t1["thinking"])))
        check_eq(d1["diagnostics"]["stop_reason"], "tool_calls", "the model ends its turn with tool calls")
        check_eq((d1["diagnostics"]["malformed_tool_calls"], d1["diagnostics"]["unparsed"]), ([], False), "nothing malformed")
        stored = d1["message"].get("tool_calls", [])
        names = sorted(x["function"]["name"] for x in stored)
        check(names in (["get_time", "get_weather"], ["get_weather"], ["get_time"]), "the calls name the tools: %s" % names)
        check(len(stored) == 2, "two calls in one turn (parallel tool calls): %d" % len(stored))
        for i, x in enumerate(t1["calls"]):
            check_eq((x["id"], x["name"], x["arguments"]), (stored[i]["id"], stored[i]["function"]["name"], stored[i]["function"]["arguments"]),
                     "call %d: the events add up to the stored call" % i)
            check("Paris" in json.loads(x["arguments"]).get("city", ""), "call %d: the city is the argument" % i)
            check(x["done"] and x["done"]["valid"], "call %d: tool_call_done, valid" % i)
        order = [name for name, _ in t1["events"] if name.startswith("tool_call")]
        check(order[:2] == ["tool_call", "tool_call_delta"] and order[-1] == "tool_call_done", "tool_call, tool_call_delta ..., tool_call_done: %s" % order[:6])
        check_eq(d1["etag"], T.etag_of(tool_ask + [d1["message"]]), "the etag covers the calls")
        before = c.get(tsid).json
        results = [{"role": "tool", "tool_call_id": x["id"], "content": "18 degrees Celsius, light rain" if x["function"]["name"] == "get_weather" else "14:35"}
                   for x in stored]
        t2 = timed_stream(c, tsid, results, d1["etag"], 400, tools=TOOLS)
        d2 = t2["done"]
        new_tokens = d2["usage"]["prompt_tokens"] - d2["usage"]["cached_tokens"]
        print("    after the results: %r; %d of %d prompt tokens reused, %d new, first token after %.0f ms" %
              (t2["content"][:160], d2["usage"]["cached_tokens"], d2["usage"]["prompt_tokens"], new_tokens, t2["ttft_ms"]))
        check_eq((d2["usage"]["cached_tokens"], d2["diagnostics"]["prefix_mismatch"]), (before["kv_tokens"], False),
                 "the tool results are processed on top of the KV state: everything before them is reused")
        check(new_tokens < 80, "only the results are new prompt tokens (%d)" % new_tokens)
        check(d2["diagnostics"]["stop_reason"] == "stop" and "18" in t2["content"] and "14:35" in t2["content"], "the final answer uses both results")
        check_eq(d2["etag"], T.etag_of(tool_ask + [d1["message"]] + results + [d2["message"]]), "the etag covers the results")
        replay = c.put_session().json["id"]
        r3 = c.cont(replay, tool_ask + [d1["message"]] + results, T.EMPTY_ETAG, 400, tools=TOOLS)
        check_eq(r3.json["etag"], T.etag_of(tool_ask + [d1["message"]] + results + [r3.json["message"]]), "a replayed history with calls and results is accepted and hashed")
        out["tools"] = {"calls": stored, "ttft_ms": t1["ttft_ms"], "answer": t2["content"], "result_turn": {
            "prompt_tokens": d2["usage"]["prompt_tokens"], "cached_tokens": d2["usage"]["cached_tokens"], "new_tokens": new_tokens,
            "ttft_ms": t2["ttft_ms"], "timings_ms": d2["diagnostics"]["timings_ms"]}, "replay_answer": r3.json["message"]["content"]}

        free(c, tsid, replay)
        print("agent: nested JSON arguments; tool_choice")
        nsid = c.put_session().json["id"]
        n1 = c.cont(nsid, [T.user("Create a calendar event titled Review on 2026-12-01 at 10:00 for 45 minutes with Ana and, optionally, Ben.")],
                    T.EMPTY_ETAG, 500, tools=TOOLS)
        calls = n1.json["message"].get("tool_calls", [])
        print("    %s" % json.dumps(calls)[:400])
        if check(len(calls) == 1 and calls[0]["function"]["name"] == "create_event", "the model calls create_event"):
            args = json.loads(calls[0]["function"]["arguments"])
            check(isinstance(args.get("when"), dict) and args["when"].get("date") == "2026-12-01", "a nested object: when.date")
            check(isinstance(args.get("attendees"), list) and len(args["attendees"]) == 2 and all(isinstance(x, dict) for x in args["attendees"]),
                  "an array of objects: attendees")
            out["nested"] = args
        rsid = c.put_session().json["id"]
        req = c.cont(rsid, [T.user("Hello there. I am in Paris.")], T.EMPTY_ETAG, 800, tools=TOOLS, tool_choice="required")
        print("    required: stop_reason %s, %d tokens, message %s" %
              (req.json["diagnostics"]["stop_reason"], req.json["usage"]["generation_tokens"], json.dumps(req.json["message"])[:500]))
        check(len(req.json["message"].get("tool_calls", [])) >= 1, "tool_choice required: a call although the message asks for none")
        out["required"] = {"message": req.json["message"], "stop_reason": req.json["diagnostics"]["stop_reason"]}
        osid = c.put_session().json["id"]
        non = c.cont(osid, [T.user("What is the weather in Paris? Use the tool.")], T.EMPTY_ETAG, 300, tools=TOOLS, tool_choice="none")
        check("tool_calls" not in non.json["message"], "tool_choice none: no call")

        free(c, nsid, rsid, osid)
        print("agent: a stop string, a seed")
        ssid = c.put_session().json["id"]
        sr = c.cont(ssid, [T.user("Count from one to ten in words, separated by commas.")], T.EMPTY_ETAG, 400, stop=["five"])
        sc = sr.json["message"]["content"]
        print("    %r (stop_reason %s)" % (sc, sr.json["diagnostics"]["stop_reason"]))
        check("five" not in sc and "four" in sc and sr.json["diagnostics"]["stop_reason"] == "stop", "the answer ends before the stop string")
        seeded = []
        for seed in (7, 7, 8):
            sid = c.put_session().json["id"]
            seeded.append(c.cont(sid, [T.user("Write one sentence about the sea.")], T.EMPTY_ETAG, 160, temperature=0.9, top_p=0.95, top_k=50,
                                 min_p=0.02, seed=seed, frequency_penalty=0.2, presence_penalty=0.2).json["message"]["content"])
            free(c, sid)
        check(seeded[0] == seeded[1] and seeded[0] != seeded[2], "the same seed gives the same reply, another seed another one")
        out["sampling"] = {"stop": sc, "seed7": seeded[0], "seed8": seeded[2]}

        free(c, ssid)
        print("agent: closing the connection cancels; the session stays consistent")
        csid = c.put_session().json["id"]
        first = c.cont(csid, [T.user("Hello.")], T.EMPTY_ETAG, 64)
        status, _, ev = T.stream(c, csid, [T.user("Write a long essay about rivers.")], first.json["etag"], 3000, close_after=12)
        T.wait_idle(c, timeout=30)
        g = c.get(csid).json
        check_eq((g["tier"], g["busy"], g["n_messages"]), ("vram", False, 4), "in vram, free, with the partial reply")
        check(g["etag"] == T.etag_of(g["messages"]) and g["etag"] != first.json["etag"], "the etag covers the partial reply")
        check(g["usage"]["generation_tokens"] < 1500, "generation stopped early (%d tokens)" % g["usage"]["generation_tokens"])
        nxt = c.cont(csid, [T.user("In one word: what was that about?")], g["etag"], 200)
        check_eq((nxt.status, nxt.json["diagnostics"]["cached_tokens"]), (200, g["kv_tokens"]), "the next turn continues from the state, cached")
        out["cancel"] = {"generated": g["usage"]["generation_tokens"], "next": nxt.json["message"]["content"]}

        print("agent: the lifecycle is manual")
        c.patch(csid, "memory")
        T.is_error(c.cont(csid, [T.user("x")], c.get(csid).json["etag"], 8), 409, "not_resident")
        check_eq(c.patch(csid, "vram").json["tier"], "vram", "PATCH vram")
        small = c.put_session(1024).json["id"]
        e = T.is_error(c.cont(small, [T.user(TEXT[:6000])], T.EMPTY_ETAG, 64), 409, "context_full")
        needed = int(e["details"][0]["message"])
        check_eq(c.resize(small, max(needed, 2048)).status, 200, "PATCH context_tokens %d" % max(needed, 2048))
        check_eq(c.cont(small, [T.user(TEXT[:6000])], T.EMPTY_ETAG, 64).status, 200, "then the turn fits")
        out["stats"] = T.stats(c)
        print("    stats: %s" % json.dumps({k: out["stats"][k] for k in ("state_source", "tokens", "throughput")}))
        check_eq(s.stop(), 0, "exit code")
    finally:
        s.close()
    return out


# ---- throughput -------------------------------------------------------------------------------------------------------
def passage(i, chars):
    start = (i * 2500) % max(1, len(TEXT) - chars)
    return TEXT[start:start + chars]


def stage_bench():
    s, c = server()
    chars_per_token = 1.0 if FAKE else 3.7
    out = {"tag": TAG, "flags": FLAGS, "depth": DEPTH, "tokens": TOKENS, "tool": TOOL, "context": CONTEXT, "fill": [], "decode": [], "agentic": []}
    sessions = [c.put_session(CONTEXT).json["id"] for _ in range(4)]
    etags = [T.EMPTY_ETAG] * 4
    try:
        print("bench %s: fill four sessions to about %d tokens" % (TAG, DEPTH))
        for i, sid in enumerate(sessions):
            st = timed_stream(c, sid, [T.user(passage(i, int(DEPTH * chars_per_token)) + "\n\nSummarize the text above in one sentence.")], etags[i], 24)
            etags[i] = st["done"]["etag"]
            tm = st["done"]["diagnostics"]["timings_ms"]
            row = {"session": i, "prompt_tokens": st["done"]["usage"]["prompt_tokens"], "prefill_ms": round(tm["prefill"] - tm["seat"], 1),
                   "prefill_tok_s": round(st["done"]["usage"]["prompt_tokens"] / max(tm["prefill"] - tm["seat"], 1e-3) * 1000, 1)}
            out["fill"].append(row)
            print("    session %d: %d prompt tokens in %.0f ms: %.0f tok/s" % (i, row["prompt_tokens"], row["prefill_ms"], row["prefill_tok_s"]))

        def turn(i, text, results, max_tokens):
            st = timed_stream(c, sessions[i], [T.user(text)], etags[i], max_tokens)
            etags[i] = st["done"]["etag"]
            done = st["done"]
            tm = done["diagnostics"]["timings_ms"]
            results[i] = {"session": i, "state_source": done["diagnostics"]["state_source"], "prompt_tokens": done["usage"]["prompt_tokens"],
                          "cached_tokens": done["usage"]["cached_tokens"], "generation_tokens": done["usage"]["generation_tokens"],
                          "seat_ms": tm["seat"], "prefill_ms": tm["prefill"], "generate_ms": tm["generate"], "ttft_ms": st["ttft_ms"],
                          "stream_tok_s": st["stream_tok_s"], "t0": st["t0"], "first": st["first"], "end": st["end"],
                          "stop_reason": done["diagnostics"]["stop_reason"]}

        def together(n, text_of, max_tokens):
            results = {}
            threads = [threading.Thread(target=turn, args=(i, text_of(i), results, max_tokens)) for i in range(n)]
            for t in threads:
                t.start()
                time.sleep(0.02)
            for t in threads:
                t.join()
            return [results[i] for i in range(n)]

        for n in (1, 2, 4):
            rows = together(n, lambda i: "Continue with more detail about the text, at length.", TOKENS)
            per_stream = [r["generation_tokens"] / max(r["generate_ms"] - r["prefill_ms"], 1e-3) * 1000 for r in rows]
            window = max(r["end"] for r in rows) - min(r["first"] for r in rows)
            total = sum(r["generation_tokens"] for r in rows)
            entry = {"streams": n, "per_stream_tok_s": [round(x, 1) for x in per_stream], "mean_per_stream_tok_s": round(sum(per_stream) / n, 1),
                     "aggregate_tok_s": round(total / max(window, 1e-3), 1), "ttft_ms": [r["ttft_ms"] for r in rows],
                     "seat_ms": [r["seat_ms"] for r in rows], "tokens": total, "rows": rows}
            out["decode"].append(entry)
            check(all(r["cached_tokens"] > 0 for r in rows), "decode %d: every turn continued from its state" % n)
            print("    decode, %d at once: per stream %s tok/s, total %.1f tok/s (%d tokens); first token after %s ms" %
                  (n, entry["per_stream_tok_s"], entry["aggregate_tok_s"], total, entry["ttft_ms"]))

        for n in (1, 2, 4):
            rows = together(n, lambda i: "Tool result:\n" + passage(i + 7, int(TOOL * chars_per_token)) + "\n\nWhat does this add? Answer at length.", TOKENS)
            new_tokens = [r["prompt_tokens"] - r["cached_tokens"] for r in rows]
            wall = max(r["end"] for r in rows) - min(r["t0"] for r in rows)
            total_out = sum(r["generation_tokens"] for r in rows)
            entry = {"streams": n, "new_prompt_tokens": new_tokens,
                     "prefill_tok_s": [round(nt / max(r["prefill_ms"] - r["seat_ms"], 1e-3) * 1000, 1) for nt, r in zip(new_tokens, rows)],
                     "decode_tok_s": [round(r["generation_tokens"] / max(r["generate_ms"] - r["prefill_ms"], 1e-3) * 1000, 1) for r in rows],
                     "ttft_ms": [r["ttft_ms"] for r in rows], "turn_s": [round(r["end"] - r["t0"], 2) for r in rows], "wall_s": round(wall, 2),
                     "aggregate_out_tok_s": round(total_out / max(wall, 1e-3), 1),
                     "aggregate_in_tok_s": round(sum(new_tokens) / max(wall, 1e-3), 1), "rows": rows}
            out["agentic"].append(entry)
            print("    agentic, %d at once: %s new prompt tokens; prefill %s tok/s; decode %s tok/s; first token after %s ms; turn %s s; "
                  "total %.1f out + %.0f in tok/s" % (n, new_tokens, entry["prefill_tok_s"], entry["decode_tok_s"], entry["ttft_ms"], entry["turn_s"],
                                                     entry["aggregate_out_tok_s"], entry["aggregate_in_tok_s"]))
        out["stats"] = T.stats(c)
        check_eq(s.stop(), 0, "exit code")
    finally:
        s.close()
    return out


def stage_overhead():
    """What a turn costs at the start, by depth: one session is filled to KV_OVERHEAD_DEPTHS (comma separated token
    counts, ascending) in pieces of 8,192 tokens. At each depth three committed turns of a short question and one
    ephemeral turn: the seat (what the turn spends before it processes its prompt: the snapshot and its load, or the
    full state round trip), the time to the first token, and the whole turn. Run it with the flags of the
    configuration that is measured (--canonical-state on is the default) and a KV_BENCH_TAG."""
    depths = [int(x) for x in os.environ.get("KV_OVERHEAD_DEPTHS", "4096,20480,102400").split(",")]
    s, c = server()
    chars_per_token = 1.0 if FAKE else 3.7
    out = {"tag": TAG, "flags": FLAGS, "model": MODEL, "depths": []}
    sid = c.put_session(depths[-1] + 8192).json["id"]
    try:
        i = 0
        for depth in depths:
            t_fill = time.time()
            while c.get(sid).json["n_tokens"] < depth:
                have = c.get(sid).json["n_tokens"]
                piece = int(min(8192, depth - have + 16))
                r = c.cont(sid, [T.user(passage(i, int(piece * chars_per_token)) + "\n\nReply with one word.")], c.get(sid).json["etag"], 1)
                check_eq(r.status, 200, "fill %d: %s" % (i, r.describe()[:200]))
                if r.status != 200:
                    raise SystemExit(1)
                i += 1
            fill_s = round(time.time() - t_fill, 1)
            row = {"depth": c.get(sid).json["n_tokens"], "fill_s": fill_s, "turns": [], "ephemeral": []}
            for k in range(3):
                sess = c.get(sid).json
                t0 = time.time()
                r = c.cont(sid, [T.user("In one sentence: what is this text about? (%d)" % k)], sess["etag"], 16)
                ms = (time.time() - t0) * 1000
                check_eq(r.status, 200, "turn %d at %d: %s" % (k, depth, r.describe()[:200]))
                tm = r.json["diagnostics"]["timings_ms"]
                row["turns"].append({"wall_ms": round(ms, 1), "seat_ms": tm["seat"], "snapshot_ms": tm.get("snapshot"), "first_token_ms": tm["prefill"],
                                     "state_source": r.json["diagnostics"]["state_source"], "kv_tokens": r.json["kv_tokens"]})
            for k in range(2):
                sess = c.get(sid).json
                t0 = time.time()
                r = c.cont(sid, [T.user("Summarize the text above in one sentence.")], sess["etag"], 16, commit=False)
                ms = (time.time() - t0) * 1000
                check_eq(r.status, 200, "ephemeral at %d: %s" % (depth, r.describe()[:200]))
                tm = r.json["diagnostics"]["timings_ms"]
                row["ephemeral"].append({"wall_ms": round(ms, 1), "seat_ms": tm["seat"], "snapshot_ms": tm.get("snapshot"), "first_token_ms": tm["prefill"]})
            sess = c.get(sid).json
            # PUT messages back to the end of the previous turn
            t0 = time.time()
            r = c.call("PUT", "/sessions/%s/messages" % sid, {"etag": sess["etag"], "messages": sess["messages"][:-2]})
            row["put_back_one_turn_ms"] = round((time.time() - t0) * 1000, 1)
            row["put_back_kv_tokens"] = r.json.get("kv_tokens")
            row["checkpoints"] = [k["kv_tokens"] for k in c.get(sid).json["checkpoints"]]
            out["depths"].append(row)
            print("depth %d (fill %.0f s): committed turns seat %s ms, first token %s ms, wall %s ms; ephemeral seat %s ms, wall %s ms; PUT back one turn %.0f ms (kv_tokens %s)" % (
                row["depth"], fill_s, [t["seat_ms"] for t in row["turns"]], [t["first_token_ms"] for t in row["turns"]], [t["wall_ms"] for t in row["turns"]],
                [t["seat_ms"] for t in row["ephemeral"]], [t["wall_ms"] for t in row["ephemeral"]], row["put_back_one_turn_ms"], row["put_back_kv_tokens"]))
        out["stats"] = T.stats(c)
        free(c, sid)   # the shutdown would write the state of 100,000 tokens to disk
        check_eq(s.stop(), 0, "exit code")
    finally:
        s.close()
    return out


# ---- thinking, PUT messages, fork ---------------------------------------------------------------------------------------
def put_messages(c, sid, messages, **extra):
    t0 = time.time()
    r = c.call("PUT", "/sessions/%s/messages" % sid, dict({"etag": c.get(sid).json["etag"], "messages": messages}, **extra))
    return r, (time.time() - t0) * 1000


def stage_edit():
    """Run with --fused-visit off: the comparisons are exact only then."""
    s, c = server()
    out = {"flags": FLAGS}
    system = {"role": "system", "content": "You are a concise assistant. Answer in one or two sentences."}
    questions = ["Name the largest planet of the solar system.", "And the smallest one?", "Which of the two has more moons?"]
    try:
        print("edit: thinking effort and budget")
        ask = [T.user("What is 17 times 23? Think it through, then give the number.")]
        rows = {}
        for label, extra in (("default", {}), ("effort none", {"thinking": {"effort": "none"}}), ("effort low", {"thinking": {"effort": "low"}}),
                             ("budget 0", {"thinking": {"budget_tokens": 0}}), ("budget 24", {"thinking": {"budget_tokens": 24}}),
                             ("effort none, budget 0", {"thinking": {"effort": "none", "budget_tokens": 0}})):
            sid = c.put_session().json["id"]
            r = c.cont(sid, ask, T.EMPTY_ETAG, 600, **extra)
            check_eq(r.status, 200, "thinking %s: %s" % (label, r.describe()))
            u, m = r.json["usage"], r.json["message"]
            rows[label] = {"reasoning_tokens": u["reasoning_tokens"], "generation_tokens": u["generation_tokens"], "content": m["content"],
                           "reasoning": m.get("reasoning_content", "")[:200], "stop_reason": r.json["diagnostics"]["stop_reason"]}
            print("    %-22s reasoning %4d of %4d tokens; %s; answer %r" % (label, u["reasoning_tokens"], u["generation_tokens"],
                                                                         r.json["diagnostics"]["stop_reason"], m["content"][:80]))
            free(c, sid)
        check_eq(rows["budget 0"]["reasoning_tokens"], 0, "budget 0: no thinking tokens")
        check(rows["budget 0"]["content"].strip() != "", "budget 0: there is an answer")
        check(rows["budget 24"]["reasoning_tokens"] <= 24, "budget 24: at most 24 thinking tokens (%d)" % rows["budget 24"]["reasoning_tokens"])
        check(rows["budget 24"]["content"].strip() != "", "budget 24: there is an answer after the thinking was closed")
        check(rows["default"]["reasoning_tokens"] > 24, "without a limit the model thinks longer than that (%d)" % rows["default"]["reasoning_tokens"])
        check_eq(rows["effort none, budget 0"]["reasoning_tokens"], 0, "effort none with budget 0: no thinking tokens")
        out["thinking"] = rows

        print("edit: PUT messages drops the last turn; the same turn again gives the same reply")
        def conversation(n_turns):
            sid = c.put_session().json["id"]
            replies = []
            etag = T.EMPTY_ETAG
            for i in range(n_turns):
                r = c.cont(sid, ([system] if i == 0 else []) + [T.user(questions[i])], etag, 64)
                check_eq(r.status, 200, "turn %d: %s" % (i + 1, r.describe()))
                etag = r.json["etag"]
                replies.append(r.json)
            return sid, replies
        a, a_replies = conversation(3)
        a_full = c.get(a).json
        two = a_full["messages"][:5]
        r, ms = put_messages(c, a, two)
        check_eq((r.status, r.json["etag"]), (200, T.etag_of(two)), "PUT messages: " + r.describe())
        check_eq(r.json["kv_tokens"], a_replies[1]["kv_tokens"], "the state is the checkpoint of the start of the third turn")
        again = c.cont(a, [T.user(questions[2])], r.json["etag"], 64)
        check_eq(again.json["message"], a_replies[2]["message"], "after the rewrite the third turn gives the reply it gave before")
        check_eq(again.json["usage"]["cached_tokens"], a_replies[1]["kv_tokens"], "served from the checkpoint")
        b, b_replies = conversation(3)
        check_eq([x["message"] for x in b_replies], [x["message"] for x in a_replies], "a new session with the same turns gives the same three replies")
        check_eq(again.json["etag"], b_replies[2]["etag"], "and the same etag")
        out["rewrite"] = {"put_ms": round(ms, 1), "kv_tokens": r.json["kv_tokens"], "n_tokens": r.json["n_tokens"], "reply": again.json["message"]["content"][:200]}

        print("edit: the same conversation stored by PUT messages in a new session (replies as text)")
        d = c.put_session().json["id"]
        r, _ = put_messages(c, d, two)
        replay = c.cont(d, [T.user(questions[2])], r.json["etag"], 64)
        same = replay.json["message"] == a_replies[2]["message"]
        print("    the reply of the replayed session is %s the reply of the session that generated its history" % ("the same as" if same else "NOT the same as"))
        out["replay"] = {"same_reply": same, "n_tokens": r.json["n_tokens"], "tokens_of_the_generating_session": a_replies[1]["kv_tokens"] + 1,
                         "reply": replay.json["message"]["content"][:200]}

        print("edit: compaction keeps the state of the system message")
        compacted = [system, T.user("Summary of the conversation so far: the largest planet is Jupiter, the smallest is Mercury. Which is closer to the sun?")]
        marks = c.get(b).json["checkpoints"]
        r, ms = put_messages(c, b, compacted)
        check_eq((r.status, r.json["kv_tokens"]), (200, marks[0]["kv_tokens"]), "the state after the system message is kept: " + r.describe()[:200])
        reply = c.cont(b, [], r.json["etag"], 64)
        e = c.put_session().json["id"]
        fresh = c.cont(e, compacted, T.EMPTY_ETAG, 64)
        check_eq(reply.json["message"], fresh.json["message"], "the reply after the compaction is the one of a new session with the compacted messages")
        out["compaction"] = {"put_ms": round(ms, 1), "kv_tokens": r.json["kv_tokens"], "n_tokens": r.json["n_tokens"], "checkpoints": marks,
                             "reply": reply.json["message"]["content"][:200]}

        print("edit: a fork takes a side request; the parent is untouched")
        p = c.get(a).json
        t0 = time.time()
        f = c.call("POST", "/sessions/%s/fork" % a, {"etag": p["etag"]})
        fork_ms = (time.time() - t0) * 1000
        check_eq(f.status, 201, "fork: " + f.describe()[:200])
        side = c.cont(f.json["id"], [T.user("Summarize this conversation in one sentence.")], f.json["etag"], 96)
        check_eq(side.json["usage"]["cached_tokens"], p["kv_tokens"], "the side request is served from the copied state")
        check_eq(c.get(a).json, p, "the parent is exactly what it was")
        free(c, f.json["id"])
        main_turn = c.cont(a, [T.user("Summarize this conversation in one sentence.")], p["etag"], 96)
        check_eq(main_turn.json["message"], side.json["message"], "the parent gives the reply that its fork gave to the same message")
        out["fork"] = {"fork_ms": round(fork_ms, 1), "kv_tokens": p["kv_tokens"], "side_reply": side.json["message"]["content"][:200]}

        print("edit: an ephemeral turn; the next turn against a session that never had it (A/B)")
        x, x_replies = conversation(2)
        before = c.get(x).json
        eph = c.cont(x, [T.user("Summarize this conversation in one sentence.")], before["etag"], 96, commit=False)
        check_eq((eph.status, eph.json["committed"], eph.json["etag"]), (200, False, before["etag"]), "ephemeral turn: " + eph.describe()[:200])
        after = c.get(x).json
        check_eq({k: after[k] for k in after if k != "checkpoints"}, {k: before[k] for k in before if k != "checkpoints"}, "the session is what it was before")
        third = c.cont(x, [T.user(questions[2])], before["etag"], 64)
        check_eq(third.json["message"], a_replies[2]["message"], "its next turn gives the reply of a session that never had the ephemeral turn")
        check_eq(third.json["etag"], a_replies[2]["etag"], "and the same etag")
        y, _ = conversation(2)
        normal = c.cont(y, [T.user("Summarize this conversation in one sentence.")], c.get(y).json["etag"], 96)
        check_eq(eph.json["message"], normal.json["message"], "the ephemeral reply is the reply a committed turn gives")
        out["ephemeral"] = {"timings_ms": eph.json["diagnostics"]["timings_ms"], "reply": eph.json["message"]["content"][:200]}
        check_eq(s.stop(), 0, "exit code")
    finally:
        s.close()
    return out


def stage_editcost():
    """What PUT messages and fork cost at a depth of KV_BENCH_DEPTH tokens (KV_BENCH_TAG names the run)."""
    s, c = server()
    chars = int(DEPTH * 3.7)
    out = {"tag": TAG, "flags": FLAGS, "depth": DEPTH}
    try:
        sid = c.put_session(CONTEXT).json["id"]
        t0 = time.time()
        first = c.cont(sid, [T.user(passage(0, chars) + "\n\nIn one sentence: what is this passage about?")], T.EMPTY_ETAG, 32)
        check_eq(first.status, 200, "fill: " + first.describe()[:300])
        fill_s = time.time() - t0
        s1 = c.get(sid).json
        second = c.cont(sid, [T.user("Give it a title.")], first.json["etag"], 32)
        s2 = c.get(sid).json
        out.update({"prompt_tokens": first.json["usage"]["prompt_tokens"], "fill_s": round(fill_s, 2), "turn2_timings_ms": second.json["diagnostics"]["timings_ms"],
                    "checkpoints": s2["checkpoints"], "stats_memory": T.stats(c)["memory"]})
        print("editcost %s: %d prompt tokens filled in %.1f s; checkpoints %s" % (TAG, out["prompt_tokens"], fill_s, json.dumps(s2["checkpoints"])))

        # the last turn is dropped
        r, ms = put_messages(c, sid, s1["messages"])
        check_eq(r.status, 200, "PUT messages: " + r.describe()[:300])
        again = timed_stream(c, sid, [T.user("Give it a title.")], r.json["etag"], 32)
        out["truncate"] = {"put_ms": round(ms, 1), "kv_tokens": r.json["kv_tokens"], "n_tokens": r.json["n_tokens"],
                           "next_turn_ttft_ms": again["ttft_ms"], "next_turn_usage": again["done"]["usage"], "next_turn_timings_ms": again["done"]["diagnostics"]["timings_ms"],
                           "same_reply": again["done"]["message"] == second.json["message"]}
        print("    PUT messages (last turn dropped): %.0f ms; kv_tokens %d of %d; next turn: first token after %.0f ms, %d of %d prompt tokens cached; same reply: %s" % (
            ms, r.json["kv_tokens"], r.json["n_tokens"], again["ttft_ms"], again["done"]["usage"]["cached_tokens"], again["done"]["usage"]["prompt_tokens"],
            out["truncate"]["same_reply"]))

        # a fork
        p = c.get(sid).json
        before = T.stats(c)["memory"]
        t0 = time.time()
        f = c.call("POST", "/sessions/%s/fork" % sid, {"etag": p["etag"]})
        fork_ms = (time.time() - t0) * 1000
        if f.status == 201:
            after = T.stats(c)["memory"]
            side = timed_stream(c, f.json["id"], [T.user("Summarize it in one sentence.")], f.json["etag"], 32)
            out["fork"] = {"fork_ms": round(fork_ms, 1), "vram_free_before": before["vram_free_bytes"], "vram_free_after": after["vram_free_bytes"],
                           "vram_contexts_before": before["vram_contexts_bytes"], "vram_contexts_after": after["vram_contexts_bytes"],
                           "side_ttft_ms": side["ttft_ms"], "side_cached": side["done"]["usage"]["cached_tokens"]}
            check_eq(c.get(sid).json, p, "the parent is untouched")
            print("    fork: %.0f ms; VRAM of the contexts %d -> %d MiB (free on the fullest GPU %d -> %d MiB); side request: first token after %.0f ms" % (
                fork_ms, before["vram_contexts_bytes"] >> 20, after["vram_contexts_bytes"] >> 20, before["vram_free_bytes"] >> 20,
                after["vram_free_bytes"] >> 20, side["ttft_ms"]))
            free(c, f.json["id"])
        else:
            out["fork"] = {"fork_ms": round(fork_ms, 1), "status": f.status, "error": f.json["error"]["code"]}
            print("    fork: refused with %d %s after %.0f ms" % (f.status, f.json["error"]["code"], fork_ms))
        check_eq(s.stop(), 0, "exit code")
    finally:
        s.close()
    return out


def stage_long():
    """Long contexts. KV_LONG_PART=sizes: which capacities fit, and what growth costs. KV_LONG_PART=deep: a session of
    KV_BENCH_DEPTH tokens in a context of KV_BENCH_CONTEXT: turn, ephemeral turn, PUT messages, parking."""
    s, c = server()
    part = os.environ.get("KV_LONG_PART", "sizes")
    c.timeout = 3600   # a prompt of 150,000 tokens takes five minutes
    out = {"tag": TAG, "flags": FLAGS, "part": part, "model": MODEL}

    def timed(method, path, body=None):
        t0 = time.time()
        r = c.call(method, path, body)
        return r, round((time.time() - t0) * 1000, 1)

    def memory():
        return T.stats(c)["memory"]
    try:
        if part == "sizes":
            out["capacity"] = []
            base = memory()
            for n in (65536, 100000, 150000, 200000, 250000, 275000, 300000, 350000, 400000):
                sid = c.put_session(n).json["id"]
                r, ms = timed("POST", "/sessions/%s/continuation" % sid, {"etag": T.EMPTY_ETAG, "messages": [T.user("Say hello.")], "max_tokens": 8})
                m = memory()
                row = {"context_tokens": n, "status": r.status, "code": r.json.get("error", {}).get("code"), "first_turn_ms": ms,
                       "vram_contexts_mib": m["vram_contexts_bytes"] >> 20, "vram_free_mib": m["vram_free_bytes"] >> 20}
                out["capacity"].append(row)
                print("    context %7d: %s; the context takes %d MiB on the fuller GPU, %d MiB free there afterwards; first turn %.0f ms" % (
                    n, r.status if r.status == 200 else "%d %s" % (r.status, row["code"]), row["vram_contexts_mib"], row["vram_free_mib"], ms))
                free(c, sid)
            out["free_mib_without_contexts"] = base["vram_free_bytes"] >> 20
            print("long: growth of a live session that holds about 4,000 tokens")
            out["growth"] = []
            sid = c.put_session(65536).json["id"]
            r = c.cont(sid, [T.user(passage(0, 15000) + "\n\nIn one sentence: what is this about?")], T.EMPTY_ETAG, 16)
            check_eq(r.status, 200, "the session to grow: " + r.describe()[:200])
            current = 65536
            for n in (100000, 150000, 200000, 300000, 400000):
                before = memory()
                g, ms = timed("PATCH", "/sessions/" + sid, {"context_tokens": n})
                row = {"to": n, "live_status": g.status, "live_code": (g.json.get("error") or {}).get("code") if g.status != 200 else None, "live_ms": ms,
                       "free_before_mib": before["vram_free_bytes"] >> 20}
                if g.status != 200:
                    # the documented way: park, resize the record, bring back
                    p1, ms1 = timed("PATCH", "/sessions/" + sid, {"tier": "memory"})
                    p2, ms2 = timed("PATCH", "/sessions/" + sid, {"context_tokens": n})
                    p3, ms3 = timed("PATCH", "/sessions/" + sid, {"tier": "vram"})
                    row.update({"parked_ms": [ms1, ms2, ms3], "parked_status": [p1.status, p2.status, p3.status],
                                "parked_code": (p3.json.get("error") or {}).get("code") if p3.status != 200 else None})
                    if p3.status != 200:
                        c.call("PATCH", "/sessions/" + sid, {"context_tokens": current})
                        c.call("PATCH", "/sessions/" + sid, {"tier": "vram"})
                row["free_after_mib"] = memory()["vram_free_bytes"] >> 20
                current = c.get(sid).json["context_tokens"]
                row["context_tokens_now"] = current
                out["growth"].append(row)
                print("    to %7d: live %s in %.0f ms%s; free on the fuller GPU %d -> %d MiB" % (
                    n, g.status if g.status == 200 else "%d %s" % (g.status, row["live_code"]), ms,
                    "" if g.status == 200 else "; parked: memory %.0f ms, resize %.0f ms, vram %s in %.0f ms" % (
                        row["parked_ms"][0], row["parked_ms"][1], row["parked_status"][2] if row["parked_status"][2] == 200 else row["parked_code"], row["parked_ms"][2]),
                    row["free_before_mib"], row["free_after_mib"]))
                check(c.get(sid).json["tier"] == "vram", "the session is in vram after the step to %d" % n)
            nxt = c.cont(sid, [T.user("Give it a title.")], c.get(sid).json["etag"], 16)
            check_eq((nxt.status, nxt.json["diagnostics"]["prefix_mismatch"]), (200, False), "the grown session continues")
        else:
            chars = int(DEPTH * 3.7)
            text = (TEXT * (chars // len(TEXT) + 1))[:chars]
            body = {"etag": T.EMPTY_ETAG, "messages": [T.user(text + "\n\nIn one sentence: what is this text about?")], "max_tokens": 32}
            out["request_bytes"] = len(json.dumps(body))
            sid = c.put_session(CONTEXT).json["id"]
            first, ms = timed("POST", "/sessions/%s/continuation" % sid, body)
            check_eq(first.status, 200, "fill: " + first.describe()[:300])
            n = first.json["usage"]["prompt_tokens"]
            out.update({"prompt_tokens": n, "fill_ms": ms, "fill_tok_s": round(n / (first.json["diagnostics"]["timings_ms"]["prefill"] / 1000), 1),
                        "bytes_per_token": round(out["request_bytes"] / n, 2), "memory_after_fill": memory()})
            print("long %s: %d prompt tokens in a request of %d bytes (%.2f bytes per token); filled in %.1f s (%.0f tok/s); context %d MiB" % (
                TAG, n, out["request_bytes"], out["bytes_per_token"], ms / 1000, out["fill_tok_s"], out["memory_after_fill"]["vram_contexts_bytes"] >> 20))
            s1 = c.get(sid).json
            second, ms = timed("POST", "/sessions/%s/continuation" % sid, {"etag": s1["etag"], "messages": [T.user("Give it a title.")], "max_tokens": 32})
            out["turn"] = {"ms": ms, "timings_ms": second.json["diagnostics"]["timings_ms"], "checkpoints": c.get(sid).json["checkpoints"]}
            print("    a turn of 32 tokens: %.2f s (the round trip of the state: %.0f ms); checkpoints %s" % (
                ms / 1000, second.json["diagnostics"]["timings_ms"]["seat"], json.dumps(out["turn"]["checkpoints"])))
            s2 = c.get(sid).json
            eph, ms = timed("POST", "/sessions/%s/continuation" % sid, {"etag": s2["etag"], "messages": [T.user("Summarize the text in two sentences.")],
                                                                        "max_tokens": 64, "commit": False})
            after = c.get(sid).json
            check_eq((eph.status, eph.json.get("committed"), eph.json.get("etag")), (200, False, s2["etag"]), "ephemeral turn: " + eph.describe()[:200])
            check_eq({k: after[k] for k in after if k != "checkpoints"}, {k: s2[k] for k in s2 if k != "checkpoints"}, "the session is what it was")
            out["ephemeral"] = {"ms": ms, "timings_ms": eph.json["diagnostics"]["timings_ms"], "generated": eph.json["usage"]["generation_tokens"]}
            print("    an ephemeral turn of %d tokens: %.2f s in all; first token after %.0f ms; so the roll back took about %.0f ms" % (
                eph.json["usage"]["generation_tokens"], ms / 1000, eph.json["diagnostics"]["timings_ms"]["prefill"], ms - eph.json["diagnostics"]["timings_ms"]["total"]))
            # exactness at this depth: the second turn again, after the ephemeral turn, from the checkpoint of its start
            r, ms = timed("PUT", "/sessions/%s/messages" % sid, {"etag": s2["etag"], "messages": s1["messages"]})
            check_eq(r.status, 200, "PUT messages: " + r.describe()[:200])
            again = c.cont(sid, [T.user("Give it a title.")], r.json["etag"], 32)
            check_eq(again.json["message"], second.json["message"], "after the ephemeral turn and the rewrite the second turn gives its reply again")
            out["rewrite"] = {"put_ms": ms, "kv_tokens": r.json["kv_tokens"], "n_tokens": r.json["n_tokens"], "next_timings_ms": again.json["diagnostics"]["timings_ms"]}
            print("    PUT messages (last turn dropped): %.0f ms; kv_tokens %d of %d" % (ms, r.json["kv_tokens"], r.json["n_tokens"]))
            p1, ms1 = timed("PATCH", "/sessions/" + sid, {"tier": "memory"})
            state = p1.json.get("state") or {}
            p2, ms2 = timed("PATCH", "/sessions/" + sid, {"tier": "disk"})
            p3, ms3 = timed("PATCH", "/sessions/" + sid, {"tier": "vram"})
            out["park"] = {"memory_ms": ms1, "disk_ms": ms2, "vram_ms": ms3, "state_bytes": state.get("bytes"), "status": [p1.status, p2.status, p3.status]}
            print("    state %d MiB; to memory %.1f s, to disk %.1f s, back to vram %.1f s" % ((state.get("bytes") or 0) >> 20, ms1 / 1000, ms2 / 1000, ms3 / 1000))
            last = c.cont(sid, [T.user("One more word about it.")], c.get(sid).json["etag"], 16)
            check_eq((last.status, last.json["diagnostics"]["prefix_mismatch"]), (200, False), "the session continues after the move")
            out["stats"] = T.stats(c)
        # the shutdown writes every state that is not on disk: about 20 s for a state of 5 GiB
        check_eq(s.signal(signal.SIGTERM, 300), 0, "exit code")
    finally:
        s.close()
    return out


DEEP_CAPACITIES = tuple(int(n) for n in os.environ.get("KV_DEEP_CAPACITIES", "100000,200000,300000,400000").split(","))


def stage_deep():
    """One session that grows to KV_DEEP_TARGET tokens over several GPU jobs. Each job starts the server on the data
    the job before left (its shutdown wrote the session to disk), brings the session to vram, and adds pieces of
    KV_DEEP_PIECE tokens as user messages for at most KV_DEEP_BUDGET_S seconds. When a piece does not fit, the
    context grows to the next of DEEP_CAPACITIES: live, or parked in memory when the two contexts do not fit. Once
    the target is reached the job measures a turn, an ephemeral turn twice, and the committed turn of the same
    question at that depth. Results: agent-deep-<KV_BENCH_TAG>-<n>.json, one file per job."""
    target = int(os.environ.get("KV_DEEP_TARGET", "300000"))
    piece_tokens = int(os.environ.get("KV_DEEP_PIECE", "20000"))
    budget_s = float(os.environ.get("KV_DEEP_BUDGET_S", "300"))
    chars_per_token = 1.0 if FAKE else 3.7
    data = os.path.join(DATA, "deep")
    id_file = os.path.join(DATA, "deep-session.txt")
    resumed = os.path.exists(id_file)
    flags = list(FLAGS) + (["--fake-vram-mib", "1000000"] if FAKE else ["--model", MODEL])
    flags += T.legacy_limits(flags)
    s = T.Server("deep", PORT, *flags, data=data, fresh=not resumed, engine="fake" if FAKE else "llama").start()
    c = T.Client(s.port)
    c.timeout = 3600
    t_start = time.time()
    out = {"tag": TAG, "flags": FLAGS, "model": MODEL, "target": target, "piece_tokens": piece_tokens, "steps": [], "growth": []}

    def timed(method, path, body=None):
        t0 = time.time()
        r = c.call(method, path, body)
        return r, round((time.time() - t0) * 1000, 1)

    def free_mib():
        return T.stats(c)["memory"]["vram_free_bytes"] >> 20

    def micro_batches():
        lines = open(s.log, encoding="utf-8", errors="replace").read().splitlines()
        return [line.split(": ", 1)[1] for line in lines if " micro-batch " in line and "n_ctx" in line]

    def grow(sid, capacity):
        row = {"to": capacity, "free_before_mib": free_mib()}
        g, ms = timed("PATCH", "/sessions/" + sid, {"context_tokens": capacity})
        row.update({"live_status": g.status, "live_ms": ms})
        if g.status != 200:
            row["live_code"] = (g.json.get("error") or {}).get("code")
            p1, ms1 = timed("PATCH", "/sessions/" + sid, {"tier": "memory"})
            p2, ms2 = timed("PATCH", "/sessions/" + sid, {"context_tokens": capacity})
            p3, ms3 = timed("PATCH", "/sessions/" + sid, {"tier": "vram"})
            row.update({"parked_ms": [ms1, ms2, ms3], "parked_status": [p1.status, p2.status, p3.status],
                        "parked_code": (p3.json.get("error") or {}).get("code") if p3.status != 200 else None})
        row["free_after_mib"] = free_mib()
        row["context_tokens_now"] = c.get(sid).json["context_tokens"]
        out["growth"].append(row)
        print("    grow to %d: live %s in %.0f ms%s; free on the fuller GPU %d -> %d MiB" % (
            capacity, g.status, ms, "" if g.status == 200 else "; parked: memory %.0f ms, resize %.0f ms, vram %s in %.0f ms" % (
                row["parked_ms"][0], row["parked_ms"][1], row["parked_status"][2] if row["parked_status"][2] == 200 else row["parked_code"],
                row["parked_ms"][2]), row["free_before_mib"], row["free_after_mib"]))
        return row["context_tokens_now"] == capacity and c.get(sid).json["tier"] == "vram"

    try:
        if resumed:
            sid = open(id_file).read().strip()
            p, ms = timed("PATCH", "/sessions/" + sid, {"tier": "vram"})
            check_eq(p.status, 200, "the session comes back to vram from disk: " + p.describe()[:200])
            out["resume"] = {"ms": ms, "status": p.status, "kv_tokens": p.json.get("kv_tokens")}
            print("deep: resumed at %s tokens, disk -> vram in %.1f s" % (p.json.get("kv_tokens"), ms / 1000))
        else:
            sid = c.put_session(DEEP_CAPACITIES[0]).json["id"]
            with open(id_file, "w") as f:
                f.write(sid)
            print("deep: new session in a context of %d tokens" % DEEP_CAPACITIES[0])
        i = len(c.get(sid).json["messages"])
        last_piece_s = 0.0
        # a piece starts only when it ends inside the budget: the job also needs the shutdown, which writes the state
        while time.time() - t_start + last_piece_s < budget_s:
            sess = c.get(sid).json
            if sess["n_tokens"] >= target:
                break
            piece = int(min(piece_tokens, target - sess["n_tokens"] + 64))
            need = sess["n_tokens"] + piece + 256
            if need > sess["context_tokens"]:
                larger = [n for n in DEEP_CAPACITIES if n >= need]
                if not larger or not grow(sid, larger[0]):
                    print("    the context does not grow to %s: the fill stops at %d tokens" % (larger[:1], sess["n_tokens"]))
                    out["stopped_at"] = sess["n_tokens"]
                    break
            text = passage(i, int(piece * chars_per_token))
            r, ms = timed("POST", "/sessions/%s/continuation" % sid,
                          {"etag": c.get(sid).json["etag"], "messages": [T.user(text + "\n\nReply with one word.")], "max_tokens": 1})
            check_eq(r.status, 200, "piece %d: %s" % (i, r.describe()[:200]))
            if r.status != 200:
                break
            t = r.json["diagnostics"]["timings_ms"]
            fed = r.json["usage"]["prompt_tokens"] - r.json["usage"]["cached_tokens"]
            row = {"piece": i, "tokens_after": c.get(sid).json["n_tokens"], "fed": fed, "ms": ms, "prefill_ms": t["prefill"], "seat_ms": t["seat"],
                   "tok_s": round(fed / (t["prefill"] / 1000.0), 1) if t["prefill"] > 0 else None, "context_tokens": r.json["context_tokens"]}
            out["steps"].append(row)
            last_piece_s = ms / 1000.0
            print("    piece %d: %d tokens fed at %s tok/s (seat %.0f ms); %d tokens in a context of %d" % (
                i, fed, row["tok_s"], t["seat"], row["tokens_after"], row["context_tokens"]))
            i += 1
        sess = c.get(sid).json
        out["final"] = {k: sess[k] for k in ("n_tokens", "kv_tokens", "context_tokens", "tier", "checkpoints")}
        if sess["n_tokens"] >= target and os.environ.get("KV_DEEP_MEASURE", "1") == "1" and time.time() - t_start < budget_s + 60:
            print("deep: at %d tokens in a context of %d" % (sess["n_tokens"], sess["context_tokens"]))
            q = [T.user("In two sentences: what is the text above about?")]
            e1, ms1 = timed("POST", "/sessions/%s/continuation" % sid, {"etag": sess["etag"], "messages": q, "max_tokens": 48, "commit": False})
            check_eq((e1.status, e1.json.get("committed"), e1.json.get("etag")), (200, False, sess["etag"]), "ephemeral turn: " + e1.describe()[:200])
            check_eq(c.get(sid).json, sess, "the session is exactly what it was after the ephemeral turn")
            e2, ms2 = timed("POST", "/sessions/%s/continuation" % sid, {"etag": sess["etag"], "messages": q, "max_tokens": 48, "commit": False})
            check_eq(e2.json.get("message"), e1.json.get("message"), "the second ephemeral turn gives the reply of the first")
            n, ms3 = timed("POST", "/sessions/%s/continuation" % sid, {"etag": sess["etag"], "messages": q, "max_tokens": 48})
            check_eq(n.status, 200, "the committed turn: " + n.describe()[:200])
            check_eq(n.json.get("message"), e1.json.get("message"), "the committed turn gives the reply of the ephemeral turns")
            out["at_depth"] = {"ephemeral_ms": [ms1, ms2], "committed_ms": ms3, "ephemeral_timings_ms": e1.json["diagnostics"]["timings_ms"],
                               "committed_timings_ms": n.json["diagnostics"]["timings_ms"], "reply": e1.json["message"]["content"][:200],
                               "checkpoints": c.get(sid).json["checkpoints"], "stats": T.stats(c)}
            print("    ephemeral turns of 48 tokens: %.1f s and %.1f s; the committed turn %.1f s; seat %.0f ms, first token %.0f ms" % (
                ms1 / 1000, ms2 / 1000, ms3 / 1000, e1.json["diagnostics"]["timings_ms"]["seat"], e1.json["diagnostics"]["timings_ms"]["prefill"]))
            print("    reply: %r" % e1.json["message"]["content"][:160])
        out["micro_batches"] = micro_batches()
        for line in out["micro_batches"]:
            print("    " + line)
        t0 = time.time()
        # the shutdown writes the state to disk: about 20 s for 5 GiB
        check_eq(s.signal(signal.SIGTERM, 600), 0, "exit code")
        out["shutdown_ms"] = round((time.time() - t0) * 1000, 1)
        print("    shutdown (the state to disk) %.1f s" % (out["shutdown_ms"] / 1000))
    finally:
        s.close()
    out["job"] = len([f for f in os.listdir(RESULTS) if f.startswith("agent-deep-%s-" % TAG)]) + 1
    TAG_FILE[0] = "%s-%d" % (TAG, out["job"])
    return out


TAG_FILE = [None]


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "agent"
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(T.DATA_PARENT, exist_ok=True)
    result = {"agent": stage_agent, "bench": stage_bench, "edit": stage_edit, "editcost": stage_editcost, "long": stage_long,
              "deep": stage_deep, "overhead": stage_overhead}[stage]()
    name = "agent-%s-%s%s.json" % (stage, TAG_FILE[0] or TAG, "-fake" if FAKE else "")
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("%d checks, %d failed; results in %s" % (T.checks, len(T.failures), os.path.join(RESULTS, name)))
    for f in T.failures:
        print("  - " + f[:300])
    return 1 if T.failures else 0


if __name__ == "__main__":
    import atexit
    import subprocess
    atexit.register(lambda: subprocess.run(["pkill", "-P", str(os.getpid()), "-x", "kv-server"]))
    sys.exit(main())
