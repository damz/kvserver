#!/usr/bin/env python3
"""End-to-end test of the kv-server HTTP API, against the fake engine (no model, no GPU).

Stdlib only (http.client, json, hashlib). The server is started as a child process, with the flags each
scenario needs, on its own data directory and port. Every check records a failure and goes on; the exit
code is 0 only when everything passed.

    KV_SERVER_BIN=bin-asan/kv-server python3 tests/api_test.py [scenario ...]
"""
import atexit
import hashlib
import re
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get("KV_SERVER_BIN", os.path.join(ROOT, "bin", "kv-server"))
PORT = int(os.environ.get("KV_TEST_PORT", "18490"))
DATA_PARENT = os.environ.get("KV_TEST_DATA", "/tmp/damz-kvserver/api-test")
EMPTY_ETAG = hashlib.sha256(b"kvstore-etag-v1").hexdigest()

failures = []
checks = 0


def check(condition, what):
    global checks
    checks += 1
    if not condition:
        failures.append(what)
        print("    FAIL " + what)
    return bool(condition)


def check_eq(actual, expected, what):
    return check(actual == expected, "%s: got %r, expected %r" % (what, actual, expected))


# ---- the etag definition, written independently of the server -------------------------------------------------------
def canonical(message):
    """Sorted keys, no whitespace, UTF-8 kept raw. Agrees with nlohmann for strings and integers."""
    return json.dumps(message, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def etag_of(messages, start=None):
    """"kvstore-etag-v1" || for each message: u64_be(len(canonical(m))) || canonical(m)"""
    h = start or hashlib.sha256(b"kvstore-etag-v1")
    for m in messages:
        c = canonical(m)
        h.update(len(c).to_bytes(8, "big"))
        h.update(c)
    return h.hexdigest()


def user(text, **extra):
    m = {"role": "user", "content": text}
    m.update(extra)
    return m


# ---- client ----------------------------------------------------------------------------------------------------
class Response:
    def __init__(self, status, body, headers):
        self.status = status
        self.headers = headers
        self.text = body.decode("utf-8", "replace")
        self.json = json.loads(self.text) if self.text else None

    def header(self, name):
        return [v for k, v in self.headers if k.lower() == name.lower()]

    def error(self):
        return self.json["error"] if self.json and "error" in self.json else None

    def describe(self):
        return "%d %s" % (self.status, self.text[:160])


class Client:
    def __init__(self, port):
        self.port = port

    def call(self, method, path, body=None, headers=None, raw=None, json_type=True):
        """body: object (sent as JSON); raw: bytes sent as they are (declared as JSON unless json_type
        is False). headers: list of (name, value); a field may appear more than once."""
        data = raw
        hdrs = list(headers or [])
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.append(("Content-Type", "application/json"))
        if data is not None and raw is not None and json_type:
            hdrs.append(("Content-Type", "application/json"))
        if data is not None:
            # putrequest()/endheaders() do not frame the body themselves, request() would
            hdrs.append(("Content-Length", str(len(data))))
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            # header by header: a field may appear more than once (two If-Match lines are one list)
            conn.putrequest(method, path)
            for name, value in hdrs:
                conn.putheader(name, value)
            conn.endheaders(data)
            r = conn.getresponse()
            return Response(r.status, r.read(), r.getheaders())
        finally:
            conn.close()

    def put_session(self, context_tokens=None):
        return self.call("PUT", "/sessions", {} if context_tokens is None else {"context_tokens": context_tokens})

    def get(self, sid):
        return self.call("GET", "/sessions/" + sid)

    def patch(self, sid, tier):
        return self.call("PATCH", "/sessions/" + sid, {"tier": tier})

    def cont(self, sid, messages, etag, max_tokens=8, **extra):
        body = {"messages": messages, "max_tokens": max_tokens}
        body.update(extra)
        if etag is not None:
            body["etag"] = etag
        return self.call("POST", "/sessions/%s/continuation" % sid, body)

    def turn(self, sid, text, max_tokens=8):
        return self.cont(sid, [user(text)], self.get(sid).json["etag"], max_tokens)


# ---- the server as a child process ---------------------------------------------------------------------------------
class Server:
    def __init__(self, name, port, *flags, data=None, fresh=True, engine="fake"):
        """data: the data directory (default <DATA_PARENT>/<name>). fresh: wipe it before the first start.
        engine: fake (no model) or llama (the real one; starting then takes as long as the model load)."""
        self.name = name
        self.port = port
        self.flags = list(flags)
        self.data = data or os.path.join(DATA_PARENT, name)
        self.proc = None
        self.first_start = fresh
        self.engine = engine
        self.log = os.path.join(DATA_PARENT, name + ".log")

    def command(self):
        return [BIN, "--engine", self.engine, "--data", self.data, "--host", "127.0.0.1", "--port", str(self.port)] + self.flags

    def start_refused(self, message):
        """Starts the process where it must refuse to run: exit code 1, `message` in the log."""
        self.log_file = open(self.log, "ab")
        self.proc = subprocess.Popen(self.command(), stdout=self.log_file, stderr=self.log_file)
        code = self.proc.wait(timeout=30)
        self.log_file.close()
        check_eq(code, 1, "exit code of a server that must not run")
        check(message in open(self.log, encoding="utf-8", errors="replace").read(), "the log says: " + message)

    def start(self):
        """Starts the process. The data directory is wiped once, by the first start only: a restart
        (after stop() or crash()) must find what the previous process left behind."""
        if self.first_start:
            shutil.rmtree(self.data, ignore_errors=True)
            self.first_start = False
        os.makedirs(self.data, exist_ok=True)
        self.log_file = open(self.log, "ab")
        self.proc = subprocess.Popen(self.command(), stdout=self.log_file, stderr=self.log_file)
        deadline = time.time() + (600 if self.engine == "llama" else 30)   # the model load takes a while
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit("%s: server exited with %d; see %s" % (self.name, self.proc.returncode, self.log))
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.5).close()
                return self
            except OSError:
                time.sleep(0.02)
        raise SystemExit("%s: server did not listen; see %s" % (self.name, self.log))

    def signal(self, sig, timeout=30):
        self.proc.send_signal(sig)
        return self.proc.wait(timeout)

    def stop(self):
        """Graceful (SIGTERM). Returns the exit code."""
        return self.signal(signal.SIGTERM)

    def crash(self):
        """SIGKILL: everything that was not on disk is lost."""
        self.proc.kill()
        self.proc.wait()
        self.log_file.close()

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.log_file.close()

    def file(self, *parts):
        return os.path.join(self.data, "sessions", *parts)


def session_dir(server, sid):
    return server.file(sid)


def files_of(server, sid):
    return sorted(os.listdir(session_dir(server, sid)))


def is_error(resp, status, code):
    ok = check_eq(resp.status, status, "%s (wanted %s); response %s" % ("status", code, resp.describe())) \
        & check(resp.error() is not None, "body is an error object; response " + resp.describe())
    if ok:
        e = resp.error()
        check_eq(e["code"], code, "error code")
        check(isinstance(e["message"], str) and e["message"], "error message is a non-empty string")
        check(isinstance(e["details"], list), "error details is a list")
        check(all(isinstance(d, dict) for d in e["details"]), "error details are objects")
        check_eq(resp.header("Content-Type"), ["application/json"], "error Content-Type")
    return resp.error() if resp.error() else {}


# ---- scenarios -----------------------------------------------------------------------------------------------------
def scenario_restart(s):
    """SIGTERM / SIGINT park every live state and exit 0. SIGKILL loses what was not on disk, never a record."""
    a = s.put_session().json["id"]
    b = s.put_session().json["id"]
    replies = {a: [s.turn(a, "a%d" % i).json["message"] for i in range(2)], b: [s.turn(b, "b%d" % i).json["message"] for i in range(2)]}
    s.patch(b, "memory")
    before = {x: s.get(x).json for x in (a, b)}
    check_eq(s.server.stop(), 0, "exit code after SIGTERM")
    for x in (a, b):
        check(sorted(os.listdir(session_dir(s.server, x))) == ["meta.json", "state.bin"], "the live state was parked on disk")
    s.server.start()
    for x in (a, b):
        g = s.get(x)
        check_eq(g.json["tier"], "disk", "after a restart the session is on disk")
        check_eq(g.json["etag"], before[x]["etag"], "the etag survives the restart")
        check_eq(g.json["messages"], before[x]["messages"], "the messages survive the restart")
    r = s.turn(a, "a2")
    check_eq(r.json["diagnostics"]["state_source"], "moved", "the parked state is loaded")
    history = [user("b0"), replies[b][0], user("b1"), replies[b][1]]
    for i, text in enumerate(("b2", "b3")):   # a2 and a3 for the other session keep the same length
        history += [user(text), s.turn(b, text).json["message"]]
    check_eq(s.get(b).json["etag"], etag_of(history), "the chain continues across the restart")
    check_eq(s.server.signal(signal.SIGINT), 0, "exit code after SIGINT")

    # a crash: no shutdown runs
    s.server.start()
    c = s.put_session().json["id"]
    d = s.put_session().json["id"]
    rc = s.turn(c, "c0").json
    rd = s.turn(d, "d0").json
    s.patch(c, "memory")                                     # c is only in RAM, d only in vRAM
    before_c, before_d = s.get(c).json, s.get(d).json
    s.server.crash()
    s.server.start()
    check_eq(s.get(c).json["tier"], "none", "a state that was only in RAM is lost after a crash")
    check_eq(s.get(d).json["tier"], "none", "a state that was only in vRAM is lost after a crash")
    for x, before in ((c, before_c), (d, before_d)):
        g = s.get(x)
        check_eq(g.json["etag"], before["etag"], "the etag survives the crash")
        check_eq(g.json["messages"], before["messages"], "the record survives the crash")
    r = s.turn(c, "c1")
    check_eq(r.json["diagnostics"]["state_source"], "reprefilled", "the lost state is rebuilt from the stored tokens")
    check_eq(r.json["etag"], etag_of([user("c0"), rc["message"], user("c1"), r.json["message"]]), "the chain continues after the crash")
    r = s.turn(d, "d1")
    check_eq(r.json["etag"], etag_of([user("d0"), rd["message"], user("d1"), r.json["message"]]), "... for the vRAM session too")
    # what was parked on disk before the crash is still there
    s.patch(a, "disk")
    s.server.crash()
    s.server.start()
    check_eq(s.get(a).json["tier"], "disk", "a state on disk survives a crash")
    check_eq(s.turn(a, "a3").json["diagnostics"]["state_source"], "moved", "... and is used")


def scenario_openapi(c):
    """The document describes the server: every field of a real response is in its schema and the other
    way round, with the right type, enum, pattern and bounds. Only what the server actually answers is
    checked; request schemas are exercised by the 422 cases of the other scenarios."""
    print("openapi: the document describes what the server answers")
    doc = json.load(open(os.path.join(ROOT, "openapi.json"), encoding="utf-8"))
    check_eq(doc["openapi"], "3.1.0", "the document is OpenAPI 3.1")
    schemas = doc["components"]["schemas"]

    def type_ok(value, schema):
        if "$ref" in schema:
            return type_ok(value, schemas[schema["$ref"].split("/")[-1]])
        if "oneOf" in schema:
            return any(type_ok(value, part) for part in schema["oneOf"])
        if "const" in schema:
            return value == schema["const"]
        if "enum" in schema:
            return value in schema["enum"]
        kind = schema.get("type")
        ok = {"string": lambda v: isinstance(v, str), "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": lambda v: isinstance(v, bool),
              "null": lambda v: v is None, "array": lambda v: isinstance(v, list), "object": lambda v: isinstance(v, dict)}[kind](value)
        if ok and isinstance(value, str) and "pattern" in schema:
            ok = re.fullmatch(schema["pattern"], value) is not None
        if ok and isinstance(value, (int, float)) and not isinstance(value, bool):
            ok = ("minimum" not in schema or value >= schema["minimum"]) and ("maximum" not in schema or value <= schema["maximum"]) \
                 and ("exclusiveMinimum" not in schema or value > schema["exclusiveMinimum"])
        return ok

    def matches(value, schema, what, depth=0):
        if "$ref" in schema:
            matches(value, schemas[schema["$ref"].split("/")[-1]], what, depth)
            return
        if "oneOf" in schema:
            check(any(type_ok(value, part) for part in schema["oneOf"]), what + ": matches one of the alternatives")
            return
        if isinstance(value, dict):
            if schema.get("additionalProperties") is False:
                # no field beyond the documented ones; optional members (a reply's reasoning_content) may be absent
                check(set(value.keys()) <= set(schema.get("properties", {}).keys()), what + ": only documented fields: %s" % sorted(value.keys()))
            check(set(schema.get("required", [])) <= set(value.keys()), what + ": all required fields are present")
            if depth < 4:
                for key, sub_schema in schema.get("properties", {}).items():
                    if key in value:
                        matches(value[key], sub_schema, what + "." + key, depth + 1)
        elif isinstance(value, list):
            check(type_ok(value, schema), what + ": is an array")
            if value and depth < 4 and "items" in schema:
                matches(value[0], schema["items"], what + "[0]", depth + 1)
        else:
            check(type_ok(value, schema), "%s: %r agrees with the schema %s" % (what, value if not isinstance(value, str) else value[:40], json.dumps(schema)[:90]))

    sid = c.put_session(2048).json["id"]
    matches(c.get(sid).json, schemas["Session"], "session")
    listing = c.call("GET", "/sessions").json
    matches(listing, schemas["SessionList"], "list")
    matches(listing["sessions"][0], schemas["SessionSummary"], "summary")
    r = c.cont(sid, [user("openapi")], c.get(sid).json["etag"], 6)
    matches(r.json, schemas["ContinuationResponse"], "continuation")
    matches(r.json["diagnostics"]["timings_ms"], schemas["Timings"], "timings")
    matches(c.patch(sid, "disk").json, schemas["Session"], "session on disk")
    is_error(c.get(sid[:-1] + "0"), 404, "session_not_found")
    is_error(c.call("PATCH", "/sessions/" + sid, {"tier": "gpu"}), 422, "validation_failed")
    error = c.call("PATCH", "/sessions/" + sid, {"tier": "gpu"}).json
    matches(error, schemas["Error"], "error")
    matches(error["error"]["details"][0], schemas["ErrorDetail"], "error detail")
    # the routes and their documented status codes
    check_eq(sorted(doc["paths"].keys()), ["/sessions", "/sessions/{id}", "/sessions/{id}/continuation"], "the paths")
    check_eq(sorted(doc["paths"]["/sessions/{id}/continuation"]["post"]["responses"].keys()), ["200", "default"], "continuation responses")


def scenario_channels(c):
    """A server with --fake-channels on: the reply comes with its thinking in reasoning_content, and the
    etag covers the message exactly as it is stored."""
    print("channels: the reply and its thinking")
    sid = c.put_session().json["id"]
    first = user("What is two plus two?")
    r = c.cont(sid, [first], EMPTY_ETAG, 40)
    check_eq(r.status, 200, "a turn on a server that reports thinking")
    message = r.json["message"]
    check_eq(sorted(message.keys()), ["content", "reasoning_content", "role"], "the reply has role, content and reasoning_content")
    check(message["content"] and message["reasoning_content"] and message["content"] != message["reasoning_content"],
          "the answer and the thinking are both there and differ")
    check_eq(r.json["etag"], etag_of([first, message]), "the etag covers the message as it is stored")
    check_eq(c.get(sid).json["messages"], [first, message], "GET returns it as it was stored")
    second = user("Times ten?")
    r2 = c.cont(sid, [second], r.json["etag"], 40)
    check_eq(r2.status, 200, "the next turn continues from the state")
    check_eq(r2.json["diagnostics"]["state_source"], "reused", "... which is reused")
    check_eq(r2.json["etag"], etag_of([first, message, second, r2.json["message"]]), "the chain goes on")
    r3 = c.cont(sid, [user("One word only.")], r2.json["etag"], 6)
    check_eq(sorted(r3.json["message"].keys()), ["content", "role"], "a reply without thinking has no reasoning_content member")
    # a client may send an assistant message with its reasoning
    thought = {"role": "assistant", "content": "Four.", "reasoning_content": "Two and two make four."}
    other = c.put_session().json["id"]
    r4 = c.cont(other, [thought, user("Times ten?")], EMPTY_ETAG, 40)
    check_eq(c.get(other).json["messages"][0], thought, "stored as it was sent")
    check_eq(r4.json["etag"], etag_of([thought, user("Times ten?"), r4.json["message"]]), "and hashed as it was sent")
    # the member is a string, on assistant messages
    for body, field, code in [
        ({"messages": [{"role": "assistant", "content": "x", "reasoning_content": 5}]}, "messages[0].reasoning_content", "type"),
        ({"messages": [{"role": "user", "content": "x", "reasoning_content": "why"}]}, "messages[0].reasoning_content", "role_field"),
    ]:
        r5 = c.call("POST", "/sessions/%s/continuation" % other, dict(body, etag=r4.json["etag"]))
        e = is_error(r5, 422, "validation_failed")
        check((field, code) in [(d.get("field"), d.get("code")) for d in e.get("details", [])], "422 detail %s/%s" % (field, code))
    # the document describes it
    doc = json.load(open(os.path.join(ROOT, "openapi.json"), encoding="utf-8"))
    check("reasoning_content" in doc["components"]["schemas"]["Message"]["properties"], "openapi: Message has reasoning_content")
    check("reasoning_content" in doc["components"]["schemas"]["ContinuationResponse"]["properties"]["message"]["properties"],
          "openapi: the reply has reasoning_content")


def scenario_canonical(c, plain, moves_off):
    """The default: every turn continues from a restored state. The record is the one of a server with
    plain contexts (`plain`); what differs is that no turn depends on where the session's state was before."""
    print("canonical state (the default): every turn continues from a restored state")
    sid = c.put_session().json["id"]
    other = plain.put_session().json["id"]
    first = user("What is two plus two?", tag=1)
    r = c.cont(sid, [first], EMPTY_ETAG, 40)
    check_eq(r.status, 200, "the first turn")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "a new session has no state to restore")
    etag = r.json["etag"]
    held = c.get(sid).json["kv_tokens"]
    history = [first, r.json["message"]]
    plain.cont(other, [first], EMPTY_ETAG, 40)
    # turn 2: the session is live in vram, and still its state is restored before the turn
    second = user("Times ten?")
    r2 = c.cont(sid, [second], etag, 40)
    check_eq(r2.status, 200, "the second turn")
    d = r2.json["diagnostics"]
    check_eq(d["state_source"], "moved", "the state was restored for this turn")
    check_eq((d["grown"], d["grow_by_copy"], d["prefix_mismatch"]), (False, False, False), "nothing else happened")
    check_eq(d["cached_tokens"], held, "everything the context held after the first turn was restored and cached")
    history += [second, r2.json["message"]]
    etag = r2.json["etag"]
    r3 = c.cont(sid, [user("Minus one?")], etag, 40)
    check_eq(r3.status, 200, "the third turn")
    check_eq(r3.json["diagnostics"]["state_source"], "moved", "... and for this one")
    history += [user("Minus one?"), r3.json["message"]]
    check_eq(c.get(sid).json["messages"], history, "the messages are stored as always")
    check_eq(c.get(sid).json["etag"], etag_of(history), "and the etag is the one of the messages")
    check_eq(c.get(sid).json["tier"], "vram", "the session is live")
    check_eq(c.get(sid).json["state"], None, "with no parked copy")
    # the same conversation on a server with plain contexts gives the same record
    plain.cont(other, [second], plain.get(other).json["etag"], 40)
    plain.cont(other, [user("Minus one?")], plain.get(other).json["etag"], 40)
    check_eq(c.get(sid).json["messages"], plain.get(other).json["messages"], "same messages as with plain contexts")
    check_eq(c.get(sid).json["etag"], plain.get(other).json["etag"], "same etag as with plain contexts")
    # parking by hand still works, and the next turn restores twice over (harmless)
    check_eq(c.patch(sid, "memory").json["tier"], "memory", "parked by hand")
    r5 = c.cont(sid, [user("Plus five?")], c.get(sid).json["etag"], 40)
    check_eq(r5.status, 200, "a turn after parking")
    check_eq(r5.json["diagnostics"]["state_source"], "moved", "from the parked state")
    check_eq(c.get(sid).json["tier"], "vram", "live again")
    # growth: the state goes through memory into the larger context
    growing = c.put_session(1024).json["id"]
    c.cont(growing, [user("Hello.")], EMPTY_ETAG, 16)
    big = c.cont(growing, [user("x" * 900)], c.get(growing).json["etag"], 256)
    check_eq(big.status, 200, "a request that needs more context")
    check_eq((big.json["context_tokens"], big.json["diagnostics"]["grown"], big.json["diagnostics"]["grow_by_copy"],
              big.json["diagnostics"]["state_source"]), (2048, True, True, "moved"), "grown, with the state restored into the larger context")
    # with moves off there is nothing to restore and the option has no effect
    off = moves_off
    sid6 = off.put_session().json["id"]
    off.cont(sid6, [user("one")], EMPTY_ETAG, 8)
    r6 = off.cont(sid6, [user("two")], off.get(sid6).json["etag"], 8)
    check_eq(r6.json["diagnostics"]["state_source"], "reused", "with --state-moves off a live session keeps its context")


def scenario_single_instance():
    """Two servers on one data directory would corrupt each other's records; the port must be exclusive too."""
    print("single instance: a second server is refused")
    first = Server("single", PORT + 61).start()
    servers_ref.append(first)
    a = c_of(first)
    a.put_session()
    Server("single", PORT + 62, fresh=False).start_refused("another kv-server already uses the directory")   # same directory
    Server("single-other", PORT + 61).start_refused("the port is in use")                                        # same port
    # the first server is untouched by both attempts
    check_eq(a.call("GET", "/sessions").status, 200, "the first server still serves")
    check_eq(len(a.call("GET", "/sessions").json["sessions"]), 1, "its sessions are intact")


def scenario_basic(c):
    print("basic: create, get, list, delete")
    r = c.put_session()
    check_eq(r.status, 201, "PUT /sessions")
    s = r.json
    sid = s["id"]
    check(len(sid) == 32 and all(ch in "0123456789abcdef" for ch in sid), "id is 32 lowercase hex digits")
    check_eq(s["etag"], EMPTY_ETAG, "etag of the empty history")
    check_eq(r.header("ETag"), ['"%s"' % EMPTY_ETAG], "ETag response header, quoted")
    check_eq(r.header("Location"), ["/sessions/" + sid], "Location header")
    check_eq(r.header("Content-Type"), ["application/json"], "Content-Type")
    check_eq({k: s[k] for k in ("tier", "n_messages", "n_tokens", "context_tokens", "messages", "state")},
             {"tier": "vram", "n_messages": 0, "n_tokens": 0, "context_tokens": 8192, "messages": [], "state": None}, "new session")
    check_eq(s["usage"], {"prompt_tokens": 0, "generation_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "requests": 0}, "usage")
    check_eq(sorted(s.keys()), ["context_tokens", "created_at", "etag", "id", "kv_tokens", "messages", "n_messages", "n_tokens",
                                "state", "tier", "updated_at", "usage"], "session resource members")
    check_eq(c.call("PUT", "/sessions").status, 201, "PUT without a body")
    small = c.put_session(1024)
    check_eq(small.json["context_tokens"], 1024, "PUT with context_tokens")
    check_eq(c.call("PUT", "/sessions", raw=b"   \n").status, 201, "PUT with a whitespace body")
    check_eq(c.get(sid).json, s, "GET returns the created resource")

    r = c.call("GET", "/sessions")
    check_eq(r.status, 200, "GET /sessions")
    listed = r.json["sessions"]
    check_eq(len(listed), 4, "four sessions")
    by_id = {x["id"]: x for x in listed}
    check(sorted(by_id[sid].keys()) == ["context_tokens", "etag", "id", "n_messages", "n_tokens", "tier", "updated_at"],
          "summary members")
    check_eq(by_id[sid]["etag"], EMPTY_ETAG, "summary etag")

    e = is_error(c.get("0" * 32), 404, "session_not_found")
    check("0" * 32 in e.get("message", ""), "404 message names the id")
    is_error(c.get("not-an-id"), 400, "invalid_session_id")
    is_error(c.get("A" * 32), 400, "invalid_session_id")   # uppercase is not accepted
    is_error(c.call("GET", "/nope"), 404, "not_found")
    r = c.call("POST", "/sessions", {"context_tokens": 1024})
    is_error(r, 405, "method_not_allowed")
    check_eq(r.header("Allow"), ["GET, PUT"], "Allow header")
    is_error(c.call("PUT", "/sessions/" + sid, {}), 405, "method_not_allowed")
    is_error(c.call("GET", "/sessions/%s/continuation" % sid), 405, "method_not_allowed")
    is_error(c.call("DELETE", "/sessions"), 405, "method_not_allowed")


def scenario_chain(c, tag):
    """Three turns; returns (sid, history, texts) so that other servers can replay the same conversation."""
    print(tag + ": continuation chain against the Python etag")
    sid = c.put_session().json["id"]
    history = []
    texts = ["What is the capital of France?",
             "And of é Japan?  \"quoted\" \\ backslash\n\ttab",
             "Thanks!"]
    results = []
    kv_before = 0
    for i, text in enumerate(texts):
        message = user(text, trace_id="req-%d" % i, meta={"seq": i, "tags": ["a", "b"], "ok": True, "none": None})   # unknown fields
        etag_before = etag_of(history)
        r = c.cont(sid, [message], etag_before, max_tokens=12)
        if not check_eq(r.status, 200, "continuation %d" % i):
            print(json.dumps(r.json, indent=1)[:600])
            break
        check_eq(r.header("ETag"), ['"%s"' % r.json["etag"]], "ETag header of the response")
        history += [message, r.json["message"]]
        check_eq(r.json["etag"], etag_of(history), "etag after turn %d equals the Python definition" % i)
        check_eq(r.json["message"]["role"], "assistant", "assistant message")
        check(isinstance(r.json["message"]["content"], str) and r.json["message"]["content"], "non-empty text")
        gen = r.json["usage"]["generation_tokens"]
        check(1 <= gen <= 12, "generated at most max_tokens tokens, at least one")
        check_eq(r.json["usage"]["prompt_tokens"] + gen, r.json["usage"]["total_tokens"], "total_tokens")
        d = r.json["diagnostics"]
        check_eq(d["state_source"], "reused", "state_source")
        check_eq(d["cached_tokens"], kv_before, "cached_tokens: what the context held before the turn")
        check_eq(d["grown"], False, "grown")
        check_eq(d["prefix_mismatch"], False, "prefix_mismatch")
        check_eq(d["evicted"], [], "evicted")
        check_eq(r.json["context_tokens"], 8192, "context_tokens")
        g = c.get(sid)
        check_eq(g.json["messages"], history, "GET shows the messages exactly as sent, plus the replies")
        check_eq(g.json["etag"], r.json["etag"], "GET etag")
        check_eq(g.json["tier"], "vram", "tier")
        check_eq(g.json["n_messages"], 2 * (i + 1), "n_messages")
        check_eq(g.json["usage"]["requests"], i + 1, "requests counted")
        check_eq(g.header("ETag"), ['"%s"' % g.json["etag"]], "GET ETag header")
        kv_before = g.json["kv_tokens"]
        # the state covers the token stream, except the last sampled token when the turn ended at max_tokens
        check(0 < kv_before <= g.json["n_tokens"], "the KV state covers the token stream (the pending token excepted)")
        results.append(r.json)
    return sid, history, texts, results


def scenario_preconditions(c):
    print("preconditions: 428, 412, If-Match")
    sid = c.put_session().json["id"]
    before = c.get(sid).json
    r = c.call("POST", "/sessions/%s/continuation" % sid, {"messages": [user("x")]})
    is_error(r, 428, "precondition_required")
    check_eq(c.get(sid).json, before, "428 changed nothing")
    r = c.call("POST", "/sessions/%s/continuation" % sid, {"messages": [user("x")]}, headers=[("If-Match", "")])
    is_error(r, 412, "precondition_failed")   # present and empty: a condition that is false
    check_eq(c.get(sid).json, before, "empty If-Match changed nothing")

    wrong = "0" * 64
    for what, body, headers in [
        ("wrong etag in the body", {"etag": wrong, "messages": [user("x")]}, None),
        ("an etag of the wrong length", {"etag": "abc", "messages": [user("x")]}, None),
        ("a weak If-Match tag", {"messages": [user("x")]}, [("If-Match", 'W/"%s"' % EMPTY_ETAG)]),
        ("a wrong strong If-Match tag", {"messages": [user("x")]}, [("If-Match", '"%s"' % wrong)]),
        ("an uppercase tag", {"messages": [user("x")]}, [("If-Match", '"%s"' % EMPTY_ETAG.upper())]),
        ("body and header that disagree", {"etag": wrong, "messages": [user("x")]}, [("If-Match", '"%s"' % EMPTY_ETAG)]),
    ]:
        r = c.call("POST", "/sessions/%s/continuation" % sid, body, headers=headers)
        is_error(r, 412, "precondition_failed")
        check_eq(c.get(sid).json, before, "412 (%s) changed nothing" % what)

    r = c.call("POST", "/sessions/%s/continuation" % sid, {"messages": [user("hello")]}, headers=[("If-Match", '"%s"' % EMPTY_ETAG)])
    check_eq(r.status, 200, "If-Match alone")
    etag1 = r.json["etag"]
    r = c.call("POST", "/sessions/%s/continuation" % sid, {"messages": [user("again")]}, headers=[("If-Match", "*")])
    check_eq(r.status, 200, "If-Match: *")
    etag2 = r.json["etag"]
    r = c.call("POST", "/sessions/%s/continuation" % sid, {"etag": etag2, "messages": [user("both")]},
               headers=[("If-Match", '"%s"' % etag2)])
    check_eq(r.status, 200, "body and header that agree")
    # several field lines are one list
    r = c.call("POST", "/sessions/%s/continuation" % sid, {"messages": [user("list")]},
               headers=[("If-Match", '"%s"' % wrong), ("If-Match", '"%s", W/"x"' % r.json["etag"])])
    check_eq(r.status, 200, "If-Match split over two field lines")
    etag_now = r.json["etag"]
    r = c.call("POST", "/sessions/%s/continuation" % sid, {"etag": etag_now, "messages": [user("stale")]},
               headers=[("If-Match", '"%s"' % etag1)])
    is_error(r, 412, "precondition_failed")   # an older etag of the same session
    check_eq(c.get(sid).json["etag"], etag_now, "the session was not modified")
    check_eq(c.get(sid).json["n_messages"], 8, "four turns happened")


def scenario_bad_requests(c):
    print("bad requests: 400, 415, 422, 413")
    sid = c.put_session().json["id"]
    path = "/sessions/%s/continuation" % sid
    good = {"etag": EMPTY_ETAG, "messages": [user("x")]}

    def want(resp, status, code, details=None):
        e = is_error(resp, status, code)
        if details is not None:
            got = sorted((d.get("field"), d.get("code")) for d in e.get("details", []))
            check_eq(got, sorted(details), "details of " + code)

    # malformed requests and bodies
    want(c.call("POST", path, raw=b'{"etag": "x", "messages": [}'), 400, "invalid_json", [("", "parse_error")])
    want(c.call("POST", path, raw=b'{"etag": "\xff\xfe", "messages": []}'), 400, "invalid_utf8")
    want(c.call("POST", path, raw=b'\xef\xbb\xbf{"etag": 1}'), 422, "validation_failed")   # the library accepts a UTF-8 byte-order mark
    want(c.call("POST", path, raw=b'{"etag": "a", "etag": "b", "messages": []}'), 400, "duplicate_key", [("/etag", "duplicate_key")])
    want(c.call("POST", path, raw=b'{"messages": [{"role": "user", "role": "assistant"}]}'), 400, "duplicate_key",
         [("/messages/0/role", "duplicate_key")])
    want(c.call("POST", path, raw=b'{"messages": [[1, 2], [1, 3, 3]]}'), 422, "validation_failed")   # equal array elements are not duplicates
    want(c.call("POST", path, raw=b''), 400, "invalid_json")
    want(c.call("POST", path, good, headers=[("Content-Type", "text/plain")]), 415, "unsupported_media_type")
    want(c.call("POST", path, raw=b"{}", json_type=False), 415, "unsupported_media_type")   # no Content-Type at all
    want(c.call("POST", path, raw=b"{}", json_type=False,
                headers=[("Content-Type", "application/x-www-form-urlencoded")]), 415, "unsupported_media_type")
    for bad in ('not-a-tag', '*, "%s"' % EMPTY_ETAG, '"%s", *' % EMPTY_ETAG):   # "*" replaces the list, it is not a member
        want(c.call("POST", path, good, headers=[("If-Match", bad)]), 400, "invalid_if_match")
    want(c.call("POST", path, good, headers=[("If-Match", '"unterminated')]), 400, "invalid_if_match")
    want(c.call("PATCH", "/sessions/" + sid, raw=b"[]"), 422, "validation_failed", [("", "type")])   # valid JSON, wrong shape
    want(c.call("PATCH", "/sessions/" + sid, raw=b""), 400, "invalid_json")               # no body at all
    want(c.call("PATCH", "/sessions/" + sid, raw=b" \n\t"), 400, "invalid_json")          # whitespace only is no body
    # accepted media types, on sessions of their own (these requests succeed and would change the session)
    r = c.call("PUT", "/sessions", {"context_tokens": 1024}, headers=[("Content-Type", "application/json; charset=utf-8")])
    check_eq(r.status, 201, "parameters on the media type are fine")
    typed = c.put_session().json["id"]
    r = c.call("POST", "/sessions/%s/continuation" % typed, {"etag": EMPTY_ETAG, "messages": [user("typed")], "max_tokens": 4},
               headers=[("Content-Type", "application/vnd.api+json; profile=x")])
    check_eq(r.status, 200, "+json types are fine")
    r = c.call("PUT", "/sessions", raw=b"{}", headers=[("Content-Type", "APPLICATION/JSON")])
    check_eq(r.status, 201, "the media type is case-insensitive")

    # validation: the request is refused as a whole, with one detail per problem
    cases = [
        ({}, "messages", "required"),
        ({"messages": []}, "messages", "empty"),
        ({"messages": "hello"}, "messages", "type"),
        ({"messages": [42]}, "messages[0]", "type"),
        ({"messages": [{"content": "x"}]}, "messages[0].role", "required"),
        ({"messages": [{"role": "robot", "content": "x"}]}, "messages[0].role", "enum"),
        ({"messages": [{"role": "user"}]}, "messages[0].content", "required"),
        ({"messages": [{"role": "user", "content": None}]}, "messages[0].content", "null_content"),
        ({"messages": [{"role": "user", "content": 5}]}, "messages[0].content", "type"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "messages[0].content[0].type", "part_type"),
        ({"messages": [{"role": "user", "content": [{"type": "text"}]}]}, "messages[0].content[0].text", "required"),
        ({"messages": [{"role": "user", "content": [{"type": 1, "text": "a"}]}]}, "messages[0].content[0].type", "type"),
        ({"messages": [{"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f"}}]}]},
         "messages[0].tool_calls[0].function.arguments", "required"),
        ({"messages": [{"role": "user", "content": "x", "tool_call_id": "c"}]}, "messages[0].tool_call_id", "role_field"),
        (dict(good, max_tokens=0), "max_tokens", "range"),
        (dict(good, max_tokens=2.5), "max_tokens", "type"),
        (dict(good, max_tokens="8"), "max_tokens", "type"),
        (dict(good, temperature=-1), "temperature", "range"),
        (dict(good, top_p=0), "top_p", "range"),
        (dict(good, top_k=0), "top_k", "range"),
        (dict(good, seed=-1), "seed", "range"),
        (dict(good, stream=True), "stream", "unknown_field"),
        (dict(good, etag=5), "etag", "type"),
    ]
    for body, field, code in cases:
        r = c.call("POST", path, body)
        e = is_error(r, 422, "validation_failed")
        check((field, code) in [(d.get("field"), d.get("code")) for d in e.get("details", [])], "422 detail %s/%s for %s" % (field, code, json.dumps(body)[:70]))
        check(all(set(d.keys()) == {"field", "code", "message"} for d in e.get("details", [])), "each detail has field, code, message")
    # all problems of one body are listed, top to bottom
    r = c.call("POST", path, {"messages": [{"content": 5}, {"role": "x"}], "max_tokens": 0, "temperature": 9, "extra": 1})
    got = [(d["field"], d["code"]) for d in r.json["error"]["details"]]
    check_eq(got, [("extra", "unknown_field"), ("messages[0].role", "required"), ("messages[0].content", "type"), ("messages[1].role", "enum"),
                   ("messages[1].content", "required"), ("max_tokens", "range"), ("temperature", "range")], "every problem, in document order")
    for body, field, code in [({}, "tier", "required"), ({"tier": "none"}, "tier", "enum"), ({"tier": 1}, "tier", "type"),
                              ({"tier": "disk", "x": 1}, "x", "unknown_field")]:
        r = c.call("PATCH", "/sessions/" + sid, body)
        e = is_error(r, 422, "validation_failed")
        check((field, code) in [(d.get("field"), d.get("code")) for d in e.get("details", [])], "PATCH 422 detail %s/%s" % (field, code))
    for body, field, code in [({"context_tokens": 1023}, "context_tokens", "range"), ({"context_tokens": 65537}, "context_tokens", "range"),
                              ({"context_tokens": 1024.0}, "context_tokens", "type"), ({"context_tokens": "1024"}, "context_tokens", "type"),
                              ({"context_tokens": 2048, "n": 1}, "n", "unknown_field"), ([], "", "type")]:
        r = c.call("PUT", "/sessions", body)
        e = is_error(r, 422, "validation_failed")
        check((field, code) in [(d.get("field"), d.get("code")) for d in e.get("details", [])], "PUT 422 detail %s/%s" % (field, code))
    # validation comes before the precondition and before any side effect
    check_eq(c.get(sid).json["n_messages"], 0, "no failed request modified the session")
    check_eq(c.get(sid).json["etag"], EMPTY_ETAG, "etag unchanged")
    check_eq(c.call("GET", "/sessions").status, 200, "the server is still serving")

    # bodies over the limit
    big = dict(good, messages=[user("x" * (5 << 20))])
    want(c.call("POST", path, big), 413, "payload_too_large")

    # a valid request with everything the API accepts in a message
    r = c.call("POST", path, {"etag": EMPTY_ETAG, "max_tokens": 4, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 7, "messages": [
        {"role": "system", "content": "Be terse.", "name": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": 1}"}, "index": 0}]},
        {"role": "tool", "content": "42", "tool_call_id": "call_1"},
        {"role": "user", "content": "thanks"}]})
    check_eq(r.status, 200, "a request with every accepted message shape")
    check_eq(c.get(sid).json["n_messages"], 6, "five messages and the reply")


def scenario_tiers(c):
    print("tiers: PATCH through every tier, continuation from every tier")
    sid = c.put_session().json["id"]
    t1 = c.turn(sid, "one")
    t2 = c.turn(sid, "two")
    etag = c.get(sid).json["etag"]
    check_eq(etag, etag_of([user("one"), t1.json["message"], user("two"), t2.json["message"]]), "etag before parking")
    record_keys = ("etag", "messages", "n_messages", "n_tokens", "context_tokens", "usage", "created_at")
    record = {k: c.get(sid).json[k] for k in record_keys}

    def same_record(what):
        g = c.get(sid).json
        check_eq({k: g[k] for k in record_keys}, record, "tiers never touch the record (%s)" % what)

    r = c.patch(sid, "memory")
    check_eq(r.status, 200, "PATCH memory")
    check_eq(r.json["tier"], "memory", "tier memory")
    check(r.json["state"]["bytes"] > 0 and len(r.json["state"]["sha256"]) == 64, "state describes the serialized bytes")
    check_eq(c.patch(sid, "memory").json, r.json, "PATCH to the current tier is a no-op")
    same_record("memory")

    r = c.patch(sid, "disk")
    check_eq(r.json["tier"], "disk", "tier disk")
    same_record("disk")
    check_eq(files_of(c.server, sid), ["meta.json", "state.bin"], "state.bin next to meta.json")
    blob = open(c.server.file(sid, "state.bin"), "rb").read()
    check_eq(r.json["state"], {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}, "state matches state.bin")
    meta = json.load(open(c.server.file(sid, "meta.json")))
    check_eq(sorted(meta.keys()), ["context_tokens", "created_at", "engine", "etag", "hash_state", "held_tokens", "id", "messages",
                                   "state", "tier", "tokens", "updated_at", "usage", "version"], "meta.json members")
    check_eq(meta["tier"], "disk", "meta.json tier")
    check_eq(meta["etag"], etag, "meta.json etag")
    check_eq(meta["messages"], record["messages"], "meta.json keeps the messages as received")
    check_eq(meta["version"], 1, "schema version")
    import base64
    hash_state = base64.b64decode(meta["hash_state"])
    check_eq(len(hash_state), 112, "hash_state: 112 bytes, base64")
    # CPython cannot import a SHA-256 state, so the resume itself is proven by the C++ tests
    # (etag_state_resume); here it shows in the etags: the server continues from this state after the
    # restart below, and every etag still equals the Python recomputation from the messages.

    r = c.patch(sid, "vram")
    check_eq(r.json["tier"], "vram", "tier vram")
    same_record("vram")
    r = c.turn(sid, "three")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "a session in vram reuses its state")
    check_eq(r.json["etag"], etag_of(record["messages"] + [user("three"), r.json["message"]]), "the chain goes on")
    check_eq(files_of(c.server, sid), ["meta.json"], "the disk copy of the previous turn is gone")
    check_eq(c.get(sid).json["state"], None, "no serialized copy while the session is live")
    sid2, history2 = sid, record["messages"] + [user("three"), r.json["message"]]

    # continuation from every tier: one call per turn, the session promotes itself
    for tier, expected in (("memory", "moved"), ("disk", "moved"), ("none", "reprefilled")):
        r = c.patch(sid2, "disk" if tier == "none" else tier)
        if tier == "none":
            c.server.stop()
            blob = bytearray(open(c.server.file(sid2, "state.bin"), "rb").read())
            blob[len(blob) // 2] ^= 0xFF                       # damaged while the server is down
            open(c.server.file(sid2, "state.bin"), "wb").write(blob)
            c.server.start()
            g = c.get(sid2)
            check_eq(g.json["tier"], "none", "a damaged state.bin means tier none")
            check_eq(g.json["state"], None, "no state")
            check_eq(g.json["messages"], history2, "the record is intact")
            check_eq(files_of(c.server, sid2), ["meta.json"], "the damaged file is removed")
        else:
            check_eq(r.json["tier"], tier, "tier " + tier)
        before = c.get(sid2).json
        r = c.turn(sid2, "from-" + tier)
        check_eq(r.status, 200, "continuation from %s" % tier)
        check_eq(r.json["diagnostics"]["state_source"], expected, "state_source from %s" % tier)
        check_eq(r.json["diagnostics"]["cached_tokens"], 0 if tier == "none" else before["kv_tokens"], "cached_tokens from %s" % tier)
        g = c.get(sid2)
        check_eq(g.json["tier"], "vram", "promoted to vram by the continuation")
        history2 += [user("from-" + tier), r.json["message"]]
        check_eq(g.json["etag"], etag_of(history2), "etag after the turn from %s" % tier)
        check_eq(g.json["messages"], history2, "messages after the turn from %s" % tier)

    # a session without tokens has nothing to park
    fresh = c.put_session().json["id"]
    for tier in ("disk", "memory", "vram"):
        check_eq(c.patch(fresh, tier).json["tier"], "vram", "an empty session stays vram (PATCH %s)" % tier)
    check_eq(files_of(c.server, fresh), ["meta.json"], "no state.bin for an empty session")
    check_eq(c.turn(fresh, "hello").json["diagnostics"]["cached_tokens"], 0, "first turn caches nothing")
    # 409: the state is gone
    check_eq(c.patch(sid2, "disk").status, 200, "park")
    return history2


def scenario_state_lost_409(c):
    print("409 state_lost: a state.bin that no longer matches its record")
    sid = c.put_session().json["id"]
    c.turn(sid, "one")
    c.patch(sid, "disk")
    state_path = c.server.file(sid, "state.bin")
    blob = bytearray(open(state_path, "rb").read())
    blob[10] ^= 0x01                                         # the file changes under the running server
    open(state_path, "wb").write(blob)
    r = c.patch(sid, "memory")
    is_error(r, 409, "state_lost")
    check_eq(c.get(sid).json["tier"], "none", "the state was dropped")
    check_eq(c.get(sid).json["n_messages"], 2, "the record is intact")
    r = c.patch(sid, "vram")
    check_eq(r.json["tier"], "vram", "PATCH from none rebuilds the state")
    r = c.turn(sid, "two")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "then it is reused")


def scenario_growth(c):
    print("growth: 1024 -> 2048 by copy; overflow beyond the maximum")
    sid = c.put_session(1024).json["id"]
    r = c.turn(sid, "short", 16)
    check_eq(r.json["context_tokens"], 1024, "still 1024")
    check_eq(r.json["diagnostics"]["grown"], False, "not grown")
    etag = r.json["etag"]
    g = c.get(sid)
    kv, n = g.json["kv_tokens"], g.json["n_tokens"]
    r = c.cont(sid, [user("x" * 900)], etag, 512)
    check_eq(r.status, 200, "a request that needs more context")
    d = r.json["diagnostics"]
    check_eq(r.json["context_tokens"], 2048, "the context doubled")
    check_eq(c.get(sid).json["context_tokens"], 2048, "the session's capacity doubled")
    check_eq((d["grown"], d["grow_by_copy"], d["state_source"]), (True, True, "moved"), "grown by copying the state")
    check_eq(d["cached_tokens"], kv, "the copied state is used")
    r2 = c.turn(sid, "after growth")
    check_eq(r2.json["diagnostics"]["state_source"], "reused", "the grown context is reused")
    # one more doubling: 2048 do not hold 5000 + 512 tokens either
    r3 = c.cont(sid, [user("x" * 5000)], r2.json["etag"], 512)
    check_eq(r3.status, 200, "second growth")
    check_eq((r3.json["context_tokens"], r3.json["diagnostics"]["grown"]), (8192, True), "2048 -> 8192")
    check_eq(r3.json["diagnostics"]["state_source"], "moved", "grown by copy again")
    check_eq(c.get(sid).json["context_tokens"], 8192, "the session's capacity")
    return r.json["message"], r2.json["message"]


def scenario_eviction(c):
    print("eviction: the least recently used session makes room")
    a, b, third, d = (c.put_session().json["id"] for _ in range(4))
    ca, cb = c.turn(a, "a"), c.turn(b, "b")
    c.turn(third, "c")
    check_eq([c.get(x).json["tier"] for x in (a, b, third)], ["vram"] * 3, "three sessions are live: the emulated VRAM is full")
    r = c.turn(d, "d")
    check_eq(r.status, 200, "the fourth session fits after an eviction")
    check_eq(r.json["diagnostics"]["evicted"], [a], "the least recently used session was demoted")
    check_eq(c.get(a).json["tier"], "memory", "a is in memory")
    check_eq(c.get(b).json["tier"], "vram", "b is untouched")
    check_eq([c.get(x).json["tier"] for x in (b, third, d)], ["vram"] * 3, "again three live sessions")
    r2 = c.turn(a, "a2")
    check_eq(r2.json["diagnostics"]["evicted"], [b], "b makes room for a: the least recently used of b, c, d")
    check_eq(r2.json["diagnostics"]["state_source"], "moved", "a was restored from memory")
    check_eq(r2.json["etag"], etag_of([user("a"), ca.json["message"], user("a2"), r2.json["message"]]), "etag of a")
    r3 = c.turn(b, "b2")
    check_eq(r3.json["etag"], etag_of([user("b"), cb.json["message"], user("b2"), r3.json["message"]]), "etag of b")
    return r.json["message"]


def scenario_moves_off(c):
    print("state-moves off: parked states are never trusted")
    sid = c.put_session().json["id"]
    t1 = c.turn(sid, "one")
    c.patch(sid, "memory")
    r = c.turn(sid, "two")
    check_eq(r.json["diagnostics"]["state_source"], "reprefilled", "from memory: re-prefilled")
    check_eq(r.json["diagnostics"]["cached_tokens"], 0, "nothing cached")
    c.patch(sid, "disk")
    r = c.turn(sid, "three")
    check_eq(r.json["diagnostics"]["state_source"], "reprefilled", "from disk: re-prefilled")
    check_eq(files_of(c.server, sid), ["meta.json"], "no state.bin of an earlier turn is left")
    r = c.turn(sid, "four")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "in vram the state is reused")
    return [t1.json["message"]]


def scenario_corrupt_states(c):
    print("invalid parked states are discarded")
    sid = c.put_session().json["id"]
    c.turn(sid, "one")
    s = c.patch(sid, "memory")
    check(s.json["state"], "the state is parked")
    r = c.patch(sid, "vram")
    check_eq(r.json["tier"], "vram", "promoted")
    check_eq(r.json["state"], None, "the copy that failed validation is dropped")
    r = c.turn(sid, "two")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "the rebuilt state is reused")
    c.patch(sid, "memory")
    r = c.turn(sid, "three")
    check_eq(r.json["diagnostics"]["state_source"], "reprefilled", "a continuation from memory re-prefills")


def scenario_concurrent_reads(c):
    print("concurrent reads during a continuation")
    sid = c.put_session().json["id"]
    etag = c.turn(sid, "warm").json["etag"]
    results = []
    lock = threading.Lock()

    def reader():
        cl = Client(c.port)
        for _ in range(25):
            g = cl.get(sid)
            l = cl.call("GET", "/sessions")
            with lock:
                results.append((g.status, l.status, g.json["etag"] if g.json else None))

    threads = [threading.Thread(target=reader) for _ in range(8)]
    for t in threads:
        t.start()
    r = c.turn(sid, "turn", 512)
    for t in threads:
        t.join()
    check_eq(r.status, 200, "the continuation succeeded")
    check(all(x[0] == 200 and x[1] == 200 for x in results), "every read succeeded while the session was modified")
    seen = set(x[2] for x in results)
    check(seen <= {etag, r.json["etag"]}, "every read saw the state before or after the turn: %s" % sorted(seen))
    check(len(results) == 200, "all reads returned")


def scenario_delete(c, replay):
    print("delete: everything on disk goes, the same history gives the same etags")
    sid = c.put_session().json["id"]
    c.turn(sid, "one")
    c.turn(sid, "two")
    check(sorted(os.listdir(session_dir(c.server, sid))) == ["meta.json"], "the session has files on disk")
    r = c.call("DELETE", "/sessions/" + sid)
    check_eq(r.status, 204, "DELETE")
    check_eq(r.text, "", "204 has no body")
    is_error(c.get(sid), 404, "session_not_found")
    is_error(c.call("DELETE", "/sessions/" + sid), 404, "session_not_found")
    is_error(c.cont(sid, [user("x")], EMPTY_ETAG), 404, "session_not_found")
    check(not os.path.exists(session_dir(c.server, sid)), "the directory is removed")
    check(all(x["id"] != sid for x in c.call("GET", "/sessions").json["sessions"]), "the session is not listed any more")
    check(any(os.path.isdir(os.path.join(c.server.data, "sessions", x)) for x in os.listdir(os.path.join(c.server.data, "sessions"))),
          "the other sessions still have their directories (only the deleted one is removed)")

    # delete, put again, send the same messages: the etag chain is reproduced (it does not depend on the id)
    texts = replay["texts"]
    chain = replay["chain"]
    new = c.put_session().json["id"]
    check(new != sid, "a new id")
    history = []
    for i, text in enumerate(texts):
        r = c.cont(new, [replay["history"][2 * i]], chain[i]["before"] if "before" in chain[i] else etag_of(history), 12)
        check_eq(r.status, 200, "replayed turn %d" % i)
        history += [replay["history"][2 * i], r.json["message"]]
        check_eq(r.json["etag"], chain[i]["etag"], "replayed etag %d" % i)
        check_eq(r.json["message"], chain[i]["message"], "replayed reply %d (the engine is deterministic)")
    check_eq(c.get(new).json["etag"], replay["chain"][-1]["etag"], "the whole chain is reproduced")


servers_ref = []   # every Server started by a scenario, so that report() can close them


def c_of(server):
    return Client(server.port)


def main():
    scenarios = sys.argv[1:]
    os.makedirs(DATA_PARENT, exist_ok=True)
    servers = servers_ref
    index = [0]

    def start(name, *flags):
        index[0] += 1
        # the scenarios written for plain contexts: a session in vram keeps its context
        extra = [] if any("canonical-state" in f for f in flags) else ["--canonical-state", "off"]
        s = Server(name, PORT + index[0], *extra, *flags).start()
        servers.append(s)
        return ServerClient(s)

    class ServerClient(Client):
        def __init__(self, server):
            super().__init__(server.port)
            self.server = server

    def wants(name):
        return not scenarios or any(name in x for x in scenarios)

    if wants("basic") or wants("chain") or wants("precondition") or wants("bad") or wants("tiers") or wants("growth") \
            or wants("eviction") or wants("concurrent") or wants("delete") or wants("state_lost"):
        c = start("main")
        if wants("basic"):
            scenario_basic(c)
        replay = None
        if wants("chain") or wants("delete"):
            sid, history, texts, results = scenario_chain(c, "chain")
            replay = {"history": history, "texts": texts, "chain": [{"etag": r["etag"], "message": r["message"]} for r in results]}
            replay["chain"][0]["before"] = EMPTY_ETAG
            for i in range(1, len(replay["chain"])):
                replay["chain"][i]["before"] = replay["chain"][i - 1]["etag"]
        if wants("precondition"):
            scenario_preconditions(c)
        if wants("bad"):
            scenario_bad_requests(c)
        if wants("state_lost"):
            scenario_state_lost_409(c)
        if wants("openapi"):
            scenario_openapi(c)
        if wants("tiers"):
            scenario_tiers(c)
        if wants("growth"):
            scenario_growth(c)
        if wants("eviction"):
            # three contexts of 8192 tokens fit in 4096 MiB: make the sessions used above release theirs first
            for s in c.call("GET", "/sessions").json["sessions"]:
                c.patch(s["id"], "disk")
            scenario_eviction(c)
        if wants("concurrent"):
            for s in c.call("GET", "/sessions").json["sessions"]:
                c.patch(s["id"], "disk")
            scenario_concurrent_reads(c)
        if wants("delete"):
            scenario_delete(c, replay)

    if wants("single"):
        scenario_single_instance()
    if wants("channels"):
        scenario_channels(start("channels", "--fake-channels", "on"))
    if wants("canonical"):
        scenario_canonical(start("canonical", "--canonical-state", "on"), start("canonical-plain", "--canonical-state", "off"),
                           start("canonical-movesoff", "--state-moves", "off"))
    if wants("restart"):
        scenario_restart(start("restart"))
    if wants("never"):
        s = start("never", "--evict", "never")
        a, b, d = (s.put_session().json["id"] for _ in range(3))
        s.turn(a, "a")
        s.turn(b, "b")
        third = s.put_session().json["id"]
        s.turn(third, "c")
        before = {x: s.get(x).json for x in (a, b, third, d)}
        r = s.turn(d, "d")
        is_error(r, 409, "vram_full")
        for x in (a, b, third, d):
            check_eq(s.get(x).json, before[x], "vram_full changed nothing (%s)" % x)
        s.patch(a, "memory")
        check_eq(s.turn(d, "d").status, 200, "parking a session by hand makes room")
    if wants("moves"):
        scenario_moves_off(start("moves", "--state-moves", "off"))
    if wants("corrupt"):
        scenario_corrupt_states(start("corrupt", "--fake-corrupt-states", "on"))
    if wants("overflow"):
        s = start("overflow", "--max-context-tokens", "2048")
        sid = s.put_session(1024).json["id"]
        s.turn(sid, "short", 16)
        r = s.cont(sid, [user("x" * 900)], s.get(sid).json["etag"], 512)
        check_eq(r.json["context_tokens"], 2048, "growth up to the maximum")
        before = s.get(sid).json
        r = s.cont(sid, [user("x" * 5000)], before["etag"], 512)
        is_error(r, 409, "context_overflow")
        check_eq(s.get(sid).json, before, "overflow changed nothing")
        r = s.call("PUT", "/sessions", {"context_tokens": 4096})
        is_error(r, 422, "validation_failed")

    return report(servers)


def report(servers):
    for s in servers:
        s.close()
    print("%d checks, %d failed" % (checks, len(failures)))
    for f in failures[:25]:
        print("  - " + f[:230])
    return 1 if failures else 0
    for f in failures[:20]:
        print("  - " + f)
    return 1 if failures else 0


if __name__ == "__main__":
    # Whatever happens (a crashing scenario included), the servers this test started must not outlive it.
    # They are children of this process: -P selects exactly those, -x matches the name exactly.
    atexit.register(lambda: subprocess.run(["pkill", "-P", str(os.getpid()), "-x", "kv-server"]))
    sys.exit(main())
