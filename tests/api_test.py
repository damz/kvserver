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
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=getattr(self, "timeout", 120))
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

    def resize(self, sid, context_tokens):
        return self.call("PATCH", "/sessions/" + sid, {"context_tokens": context_tokens})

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


def legacy_limits(flags):
    """The scenarios written before --max-resident assume any number of live sessions, four turns at once
    and no sweep of empty sessions. The server's defaults are 1, 1 and 60 s: a scenario gets the old limits
    for each of these flags that it does not set itself."""
    out = []
    for flag, value in (("--max-resident", "0"), ("--max-active", "4"), ("--empty-session-ttl-seconds", "0")):
        if flag not in flags:
            out += [flag, value]
    return out


def session_dir(server, sid):
    return server.file(sid)


def files_of(server, sid):
    return sorted(os.listdir(session_dir(server, sid)))


# the refusals that another client's call, or time, can lift
RETRYABLE = ("vram_full", "memory_full", "disk_full", "session_busy", "queue_full", "overloaded", "shutting_down")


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
        if code in RETRYABLE:
            check(resp.header("Retry-After") and int(resp.header("Retry-After")[0]) > 0, code + " has Retry-After")
    return resp.error() if resp.error() else {}


# ---- scenarios -----------------------------------------------------------------------------------------------------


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
    is_error(c.get(sid[:-1] + ("1" if sid.endswith("0") else "0")), 404, "session_not_found")
    is_error(c.call("PATCH", "/sessions/" + sid, {"tier": "gpu"}), 422, "validation_failed")
    error = c.call("PATCH", "/sessions/" + sid, {"tier": "gpu"}).json
    matches(error, schemas["Error"], "error")
    matches(error["error"]["details"][0], schemas["ErrorDetail"], "error detail")
    # the routes and their documented status codes
    check_eq(sorted(doc["paths"].keys()), ["/health", "/prefix-cache", "/prefix-cache/{id}", "/sessions", "/sessions/{id}", "/sessions/{id}/continuation", "/sessions/{id}/fork", "/sessions/{id}/messages", "/stats"],
             "the paths")
    matches(c.call("GET", "/stats").json, schemas["Stats"], "stats")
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
    check_eq(r.json["usage"]["reasoning_tokens"], len(message["reasoning_content"]), "usage.reasoning_tokens counts the thinking")
    check_eq(c.get(sid).json["usage"]["reasoning_tokens"], len(message["reasoning_content"]), "and so does the usage of the session")
    # thinking: a budget of tokens for one turn, and the effort of the prompt
    def fresh(**extra):
        return c.cont(c.put_session().json["id"], [first], EMPTY_ETAG, 40, **extra)
    limited = fresh(thinking={"budget_tokens": 3})
    check_eq((limited.json["usage"]["reasoning_tokens"], limited.json["message"]["reasoning_content"], limited.json["message"]["content"]),
             (3, message["reasoning_content"][:3], message["content"]), "thinking.budget_tokens: the thinking stops at the budget, the answer follows")
    none = fresh(thinking={"budget_tokens": 0})
    check_eq((none.json["usage"]["reasoning_tokens"], sorted(none.json["message"].keys())), (0, ["content", "role"]), "budget 0: no thinking")
    quiet = fresh(thinking={"effort": "none"})
    check_eq((quiet.status, quiet.json["usage"]["reasoning_tokens"]), (200, 0), "thinking.effort none: no thinking")
    e = is_error(fresh(thinking={"effort": "loud"}), 422, "validation_failed")
    check_eq([(d["field"], d["code"]) for d in e["details"]], [("thinking.effort", "enum")], "an unknown effort is refused")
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
    check_eq(s["usage"], {"prompt_tokens": 0, "generation_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "requests": 0}, "usage")
    check_eq(sorted(s.keys()), ["busy", "checkpoints", "context_tokens", "created_at", "etag", "history", "id", "kv_tokens", "last_stop_reason", "messages",
                                "n_messages", "n_tokens", "state", "tier", "updated_at", "usage"], "session resource members")
    check_eq([(e["event"], e["from"], e["to"]) for e in s["history"]], [("created", "none", "vram")], "the history begins with the creation")
    # the shape of the list, and of the times
    listing = c.call("GET", "/sessions")
    check_eq((listing.status, sorted(listing.json.keys())), (200, ["max_resident", "residents", "sessions"]),
             "GET /sessions is an object with the members sessions, max_resident and residents")
    mine = [x for x in listing.json["sessions"] if x["id"] == sid]
    check_eq(len(mine), 1, "the new session is listed once")
    check_eq(sorted(mine[0].keys()), ["busy", "context_tokens", "etag", "id", "kv_tokens", "n_messages", "n_tokens", "tier", "updated_at"],
             "members of a session in the list")
    check_eq({k: mine[0][k] for k in mine[0]}, {k: s[k] for k in mine[0]}, "they have the values of the session itself")
    stamp = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
    check(stamp.match(s["updated_at"]) and stamp.match(s["created_at"]) and stamp.match(s["history"][0]["at"]),
          "times are RFC 3339 in UTC with milliseconds: %s" % s["updated_at"])
    check_eq(s["updated_at"], s["created_at"], "a new session was updated when it was created")
    time.sleep(0.01)
    c.cont(sid, [user("the clock")], EMPTY_ETAG, 4)
    later = c.get(sid).json
    check(later["updated_at"] > s["updated_at"] and later["created_at"] == s["created_at"], "a turn moves updated_at, not created_at")
    check_eq(c.call("DELETE", "/sessions/" + sid).status, 204, "(the session of this check is deleted)")
    r = c.put_session()
    s = r.json
    sid = s["id"]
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
    check(sorted(by_id[sid].keys()) == ["busy", "context_tokens", "etag", "id", "kv_tokens", "n_messages", "n_tokens", "tier", "updated_at"],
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
        check_eq(d["prefix_mismatch"], False, "prefix_mismatch")
        check_eq((r.json["tier"], r.json["kv_tokens"] > 0, r.json["usage"]["cached_tokens"]), ("vram", True, kv_before), "tier, kv_tokens, usage.cached_tokens")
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
        (dict(good, stream="yes"), "stream", "type"),
        (dict(good, grammar="root ::= x"), "grammar", "unknown_field"),
        (dict(good, stop=["a", ""]), "stop[1]", "empty"),
        (dict(good, min_p=2), "min_p", "range"),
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

    # a body of 5 MiB is read (the limit is 64 MiB): the answer is about its content
    big = dict(good, messages=[user("x" * (5 << 20))])
    want(c.call("POST", path, big), 409, "context_full")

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


def scenario_restart(s):
    """SIGTERM / SIGINT write every live state to disk and exit 0. SIGKILL loses what was not on disk, never a record.
    Nothing comes back to vram by itself after a start."""
    print("restart: the shutdown write, a crash, and what a start leaves alone")
    a = s.put_session().json["id"]
    b = s.put_session().json["id"]
    replies = {a: [s.turn(a, "a%d" % i).json["message"] for i in range(2)], b: [s.turn(b, "b%d" % i).json["message"] for i in range(2)]}
    s.patch(b, "memory")
    before = {x: s.get(x).json for x in (a, b)}
    check_eq(s.server.stop(), 0, "exit code after SIGTERM")
    for x in (a, b):
        check(sorted(os.listdir(session_dir(s.server, x))) == ["meta.json", "state.bin"], "the live state was written to disk")
    s.server.start()
    for x in (a, b):
        g = s.get(x)
        check_eq(g.json["tier"], "disk", "after a restart the session is on disk")
        check_eq(g.json["etag"], before[x]["etag"], "the etag survives the restart")
        check_eq(g.json["messages"], before[x]["messages"], "the messages survive the restart")
    check_eq(events(s, a)[-1], "shutdown:vram>disk", "the shutdown write is in the history")
    check_eq(events(s, b)[-1], "shutdown:memory>disk", "... for the session that was in memory too")
    is_error(s.turn(a, "a2"), 409, "not_resident")
    check_eq(s.patch(a, "vram").json["tier"], "vram", "the client brings the state back")
    r = s.turn(a, "a2")
    check_eq(r.json["diagnostics"]["cached_tokens"], before[a]["kv_tokens"], "the state from disk is used")
    s.patch(b, "vram")
    history = [user("b0"), replies[b][0], user("b1"), replies[b][1]]
    for i, text in enumerate(("b2", "b3")):
        history += [user(text), s.turn(b, text).json["message"]]
    check_eq(s.get(b).json["etag"], etag_of(history), "the chain continues across the restart")
    check_eq(s.server.signal(signal.SIGINT), 0, "exit code after SIGINT")

    # a crash: no shutdown runs
    s.server.start()
    c = s.put_session().json["id"]
    d = s.put_session().json["id"]
    rc = s.turn(c, "c0").json
    s.turn(d, "d0")
    s.patch(c, "memory")                                     # c is only in RAM, d only in vRAM
    before_c, before_d = s.get(c).json, s.get(d).json
    s.server.crash()
    s.server.start()
    check_eq(s.get(c).json["tier"], "none", "a state that was only in RAM is lost after a crash")
    check_eq(s.get(d).json["tier"], "none", "a state that was only in vRAM is lost after a crash")
    check_eq((events(s, c)[-1], events(s, d)[-1]), ("startup:memory>none", "startup:vram>none"), "the loss is in the history")
    for x, before in ((c, before_c), (d, before_d)):
        g = s.get(x)
        check_eq(g.json["etag"], before["etag"], "the etag survives the crash")
        check_eq(g.json["messages"], before["messages"], "the record survives the crash")
    is_error(s.turn(c, "c1"), 409, "not_resident")
    check_eq(s.patch(c, "vram").json["history"][-1]["detail"], "rebuilt from the tokens", "PATCH vram rebuilds a lost state from the stored tokens")
    r = s.turn(c, "c1")
    check_eq(r.json["etag"], etag_of([user("c0"), rc["message"], user("c1"), r.json["message"]]), "the chain continues after the crash")
    # what was on disk before the crash is still there
    s.patch(a, "disk")
    s.server.crash()
    s.server.start()
    check_eq(s.get(a).json["tier"], "disk", "a state on disk survives a crash")
    check_eq(s.patch(a, "vram").json["history"][-1]["detail"], "state loaded", "... and is loaded on request")


def events(c, sid):
    return ["%s:%s>%s" % (e["event"], e["from"], e["to"]) for e in c.get(sid).json["history"]]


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
    check_eq((d["prefix_mismatch"], r2.json["tier"]), (False, "vram"), "nothing else happened: the tier is unchanged")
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
    check_eq(events(c, sid), ["created:none>vram"], "the round trip is not a transition")
    # the same conversation on a server with plain contexts gives the same record
    plain.cont(other, [second], plain.get(other).json["etag"], 40)
    plain.cont(other, [user("Minus one?")], plain.get(other).json["etag"], 40)
    check_eq(c.get(sid).json["messages"], plain.get(other).json["messages"], "same messages as with plain contexts")
    check_eq(c.get(sid).json["etag"], plain.get(other).json["etag"], "same etag as with plain contexts")
    # with moves off there is nothing to restore and the option has no effect
    off = moves_off
    sid6 = off.put_session().json["id"]
    off.cont(sid6, [user("one")], EMPTY_ETAG, 8)
    r6 = off.cont(sid6, [user("two")], off.get(sid6).json["etag"], 8)
    check_eq(r6.json["diagnostics"]["state_source"], "reused", "with --state-moves off a live session keeps its context")


def scenario_tiers(c):
    print("tiers: PATCH through every tier; a continuation never moves a state")
    sid = c.put_session().json["id"]
    t1 = c.turn(sid, "one")
    t2 = c.turn(sid, "two")
    etag = c.get(sid).json["etag"]
    check_eq(etag, etag_of([user("one"), t1.json["message"], user("two"), t2.json["message"]]), "etag before parking")
    record_keys = ("etag", "messages", "n_messages", "n_tokens", "kv_tokens", "context_tokens", "usage", "created_at")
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
    check_eq(sorted(meta.keys()), ["context_tokens", "created_at", "engine", "etag", "hash_state", "held_tokens", "history", "id", "last_stop_reason",
                                   "messages", "options", "prompt_key", "snapshots", "state", "tier", "tokens", "turn_ends", "updated_at", "usage", "version"], "meta.json members")
    check_eq(meta["tier"], "disk", "meta.json tier")
    check_eq(meta["etag"], etag, "meta.json etag")
    check_eq(meta["messages"], record["messages"], "meta.json keeps the messages as received")
    check_eq(meta["version"], 1, "schema version")
    import base64
    hash_state = base64.b64decode(meta["hash_state"])
    check_eq(len(hash_state), 112, "hash_state: 112 bytes, base64")

    # a continuation never moves a state: refused from every tier but vram, with nothing changed
    for tier in ("disk", "memory"):
        c.patch(sid, tier)
        before = c.get(sid).json
        r = c.turn(sid, "refused")
        e = is_error(r, 409, "not_resident")
        check_eq([(d["field"], d["code"]) for d in e.get("details", [])], [("tier", tier)], "409 not_resident names the tier " + tier)
        check_eq(c.get(sid).json, before, "not_resident changed nothing (%s)" % tier)

    r = c.patch(sid, "vram")
    check_eq(r.json["tier"], "vram", "tier vram")
    same_record("vram")
    check_eq(events(c, sid), ["created:none>vram", "moved:vram>memory", "moved:memory>disk", "moved:disk>memory", "moved:memory>vram"],
             "every transition is in the history")
    last = c.get(sid).json["history"][-1]
    check_eq(sorted(last.keys()), ["at", "context_tokens", "detail", "event", "from", "kv_tokens", "to"], "members of a history entry")
    check_eq((last["detail"], last["kv_tokens"], last["context_tokens"]), ("state loaded", record["kv_tokens"], 8192), "the entry says what was moved")
    listed = [x for x in c.call("GET", "/sessions").json["sessions"] if x["id"] == sid][0]
    check_eq((listed["tier"], listed["kv_tokens"], listed["context_tokens"]), ("vram", record["kv_tokens"], 8192), "GET /sessions shows tier, kv_tokens, context_tokens")
    r = c.turn(sid, "three")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "a session in vram reuses its state")
    check_eq(r.json["diagnostics"]["cached_tokens"], record["kv_tokens"], "the state that came back is used")
    check_eq((r.json["tier"], r.json["context_tokens"], r.json["kv_tokens"]), ("vram", 8192, c.get(sid).json["kv_tokens"]),
             "the response reports tier, context_tokens and kv_tokens")
    check_eq(r.json["etag"], etag_of(record["messages"] + [user("three"), r.json["message"]]), "the chain goes on")
    check_eq(files_of(c.server, sid), ["meta.json"], "the disk copy of the previous turn is gone")
    check_eq(c.get(sid).json["state"], None, "no serialized copy while the session is live")
    history2 = record["messages"] + [user("three"), r.json["message"]]

    # a damaged state file: tier none; the client asks for the rebuild
    c.patch(sid, "disk")
    c.server.stop()
    blob = bytearray(open(c.server.file(sid, "state.bin"), "rb").read())
    blob[len(blob) // 2] ^= 0xFF                       # damaged while the server is down
    open(c.server.file(sid, "state.bin"), "wb").write(blob)
    c.server.start()
    g = c.get(sid)
    check_eq(g.json["tier"], "none", "a damaged state.bin means tier none")
    check_eq(g.json["state"], None, "no state")
    check_eq(g.json["messages"], history2, "the record is intact")
    check_eq(files_of(c.server, sid), ["meta.json"], "the damaged file is removed")
    check_eq(events(c, sid)[-1], "startup:disk>none", "the loss is in the history")
    is_error(c.turn(sid, "refused"), 409, "not_resident")
    check_eq(c.patch(sid, "vram").json["history"][-1]["detail"], "rebuilt from the tokens", "PATCH vram rebuilds from the tokens")
    r = c.turn(sid, "from-none")
    check_eq((r.status, r.json["diagnostics"]["cached_tokens"]), (200, g.json["kv_tokens"]), "then the turn continues, cached")
    history2 += [user("from-none"), r.json["message"]]
    check_eq(c.get(sid).json["etag"], etag_of(history2), "etag after the rebuild")

    # a session without tokens has nothing to park
    fresh = c.put_session().json["id"]
    for tier in ("disk", "memory", "vram"):
        check_eq(c.patch(fresh, tier).json["tier"], "vram", "an empty session stays vram (PATCH %s)" % tier)
    check_eq(files_of(c.server, fresh), ["meta.json"], "no state.bin for an empty session")
    check_eq(c.turn(fresh, "hello").json["diagnostics"]["cached_tokens"], 0, "first turn caches nothing")
    return history2


def scenario_capacity(c):
    print("capacity: a context never grows by itself; PATCH context_tokens")
    sid = c.put_session(1024).json["id"]
    r = c.turn(sid, "short", 16)
    check_eq(r.json["context_tokens"], 1024, "1024")
    before = c.get(sid).json
    r = c.cont(sid, [user("x" * 900)], before["etag"], 512)
    e = is_error(r, 409, "context_full")
    detail = e.get("details", [{}])[0]
    check_eq((detail.get("field"), detail.get("code")), ("context_tokens", "needed_tokens"), "409 context_full says how many tokens are needed")
    needed = int(detail.get("message", "0"))
    check(1024 < needed < 2048 and str(needed) in e["message"], "the number is in the detail and in the message (%d)" % needed)
    check_eq(c.get(sid).json, before, "context_full changed nothing")
    r = c.resize(sid, needed)
    check_eq((r.status, r.json["context_tokens"], r.json["tier"], r.json["kv_tokens"]), (200, needed, "vram", before["kv_tokens"]),
             "PATCH context_tokens: the capacity changes, the tier and the state do not")
    check_eq(events(c, sid)[-1], "resized:vram>vram", "the resize is in the history")
    r = c.cont(sid, [user("x" * 900)], before["etag"], 512)
    check_eq((r.status, r.json["context_tokens"], r.json["diagnostics"]["cached_tokens"]), (200, needed, before["kv_tokens"]),
             "the request fits now, and the copied state is used")
    is_error(c.resize(sid, 1024), 409, "context_too_small")
    is_error(c.call("PATCH", "/sessions/" + sid, {"context_tokens": 100}), 422, "validation_failed")
    r = c.call("PATCH", "/sessions/" + sid, {"context_tokens": 8192, "tier": "memory"})
    check_eq((r.json["context_tokens"], r.json["tier"]), (8192, "memory"), "a capacity and a tier in one request")
    check_eq(c.resize(sid, 4096).json["tier"], "memory", "a parked session only changes its record")
    return None


def scenario_vram_full(c):
    print("vram: nothing is evicted; the client chooses what to park")
    a, b, third, d = (c.put_session().json["id"] for _ in range(4))
    ca = c.turn(a, "a")
    c.turn(b, "b")
    c.turn(third, "c")
    check_eq([c.get(x).json["tier"] for x in (a, b, third)], ["vram"] * 3, "three sessions are live: the emulated VRAM is full")
    before = {x: c.get(x).json for x in (a, b, third, d)}
    r = c.turn(d, "d")
    e = is_error(r, 409, "vram_full")
    for x in (a, b, third, d):
        check_eq(c.get(x).json, before[x], "vram_full changed nothing (%s)" % x)
    check_eq(c.patch(a, "memory").json["tier"], "memory", "the client parks a")
    check_eq(c.turn(d, "d").status, 200, "now d fits")
    parked = c.get(a).json
    is_error(c.patch(a, "vram"), 409, "vram_full")
    check_eq(c.get(a).json, parked, "a refused PATCH vram changed nothing")
    c.patch(b, "disk")
    check_eq(c.patch(a, "vram").json["tier"], "vram", "after b was parked, a comes back")
    r2 = c.turn(a, "a2")
    check_eq(r2.json["etag"], etag_of([user("a"), ca.json["message"], user("a2"), r2.json["message"]]), "etag of a")
    st = c.call("GET", "/stats").json
    check_eq(st["sessions"]["by_tier"], {"vram": 3, "memory": 0, "disk": 1, "none": 0}, "GET /stats: sessions per tier")
    check(st["memory"]["vram_contexts_bytes"] > 0 and st["memory"]["disk_states_bytes"] > 0, "GET /stats: memory in use")


RESIDENT_FIELDS = ["busy", "context_tokens", "id", "idle_seconds", "kv_tokens", "tier"]


def residents_of(c):
    return c.call("GET", "/stats").json["sessions"]["resident_sessions"]


def scenario_resident(c, c2):
    print("resident: --max-resident bounds the sessions that hold a context in VRAM")
    a, b = (c.put_session().json["id"] for _ in range(2))
    ra = c.turn(a, "a")
    check_eq(ra.status, 200, "the first session is served")
    st = c.call("GET", "/stats").json
    check_eq((st["sessions"]["max_resident"], st["sessions"]["residents"], st["sessions"]["resident_sessions"], st["limits"]["max_resident"]),
             (1, 1, [a], 1), "GET /stats: one resident")
    listing = c.call("GET", "/sessions").json
    check_eq((listing["max_resident"], listing["residents"]), (1, 1), "GET /sessions: the limit and the count")
    before = {x: c.get(x).json for x in (a, b)}
    # a create allocates nothing, so it is allowed while a session is resident; the first turn is refused
    check_eq(c.put_session().status, 201, "a create is allowed while a session is resident")
    e = is_error(c.turn(b, "b"), 409, "vram_full")
    check_eq(len(e["details"]), 1, "the refusal lists one resident")
    d = e["details"][0]
    check_eq(sorted(d.keys()), RESIDENT_FIELDS, "the fields of a resident")
    check_eq((d["id"], d["tier"], d["kv_tokens"], d["context_tokens"], d["busy"]), (a, "vram", before[a]["kv_tokens"], 8192, False), "the resident")
    check(isinstance(d["idle_seconds"], (int, float)) and d["idle_seconds"] >= 0, "idle_seconds is a number")
    for x in (a, b):
        check_eq(c.get(x).json, before[x], "vram_full changed nothing (%s)" % x)
    # promotion and fork in vram are refused the same way; a fork to memory takes no slot
    check_eq(c.patch(a, "memory").json["tier"], "memory", "the client parks a")
    check_eq(c.turn(b, "b").status, 200, "b has the slot")
    parked = c.get(a).json
    e = is_error(c.patch(a, "vram"), 409, "vram_full")
    check_eq([x["id"] for x in e["details"]], [b], "the promotion of a second session lists b")
    check_eq(c.get(a).json, parked, "a refused promotion changed nothing")
    etag_b = c.get(b).json["etag"]
    is_error(c.call("POST", "/sessions/%s/fork" % b, {"etag": etag_b}), 409, "vram_full")
    r = c.call("POST", "/sessions/%s/fork" % b, {"etag": etag_b, "tier": "memory"})
    check_eq((r.status, r.json["tier"]), (201, "memory"), "a parked fork is allowed")
    # an ephemeral turn on a parked session needs residency first
    is_error(c.cont(a, [user("side")], parked["etag"], 8, commit=False), 409, "not_resident")
    check_eq(c.cont(b, [user("side")], etag_b, 8, commit=False).status, 200, "an ephemeral turn on the resident session is served")
    # park b, bring a back: the moved state continues where it stopped
    check_eq(c.patch(b, "disk").json["tier"], "disk", "b is parked")
    check_eq(c.patch(a, "vram").json["tier"], "vram", "a is promoted")
    r2 = c.turn(a, "a2")
    check_eq((r2.status, r2.json["usage"]["cached_tokens"]), (200, parked["kv_tokens"]), "a continues from its moved state")
    check_eq(r2.json["etag"], etag_of([user("a"), ra.json["message"], user("a2"), r2.json["message"]]), "etag of a")
    check_eq(residents_of(c), [a], "one resident")
    # growth of the only resident, and a replacement session
    check_eq(c.resize(a, 16384).json["context_tokens"], 16384, "the only resident grows")
    check_eq(residents_of(c), [a], "still one resident")
    check_eq(c.call("DELETE", "/sessions/" + a).status, 204, "the old session is deleted")
    check_eq(residents_of(c), [], "no resident")
    n = c.put_session(16384).json["id"]
    check_eq(c.turn(n, "replacement").status, 200, "the replacement session is served")
    check_eq(residents_of(c), [n], "the replacement is the resident")

    # two slots
    x, y, z = (c2.put_session().json["id"] for _ in range(3))
    c2.turn(x, "x")
    c2.turn(y, "y")
    e = is_error(c2.turn(z, "z"), 409, "vram_full")
    check_eq(sorted(d["id"] for d in e["details"]), sorted([x, y]), "two residents are listed")
    c2.patch(x, "memory")
    check_eq(c2.turn(z, "z").status, 200, "a slot is free after a park")
    check_eq(c2.call("GET", "/stats").json["sessions"]["residents"], 2, "two residents")


def scenario_empty_sessions(c):
    print("empty sessions: a session with no messages and no state is deleted after the ttl")
    idle = c.put_session().json["id"]
    used = c.put_session().json["id"]
    c.turn(used, "hello")
    time.sleep(0.5)
    check_eq(c.get(idle).status, 200, "a session younger than the minimum age is left alone")
    deadline = time.time() + 20
    while time.time() < deadline and c.get(idle).status == 200:
        time.sleep(0.2)
    is_error(c.get(idle), 404, "session_not_found")
    check_eq(c.get(used).status, 200, "a session with a conversation is kept")
    # an emptied session that still holds a context frees its slot
    emptied = c.put_session().json["id"]
    c.turn(emptied, "x")
    r = c.call("PUT", "/sessions/%s/messages" % emptied, {"etag": c.get(emptied).json["etag"], "messages": []})
    check_eq(r.status, 200, "PUT messages empties the session: " + r.describe())
    deadline = time.time() + 20
    while time.time() < deadline and c.get(emptied).status == 200:
        time.sleep(0.2)
    is_error(c.get(emptied), 404, "session_not_found")
    check(emptied not in residents_of(c), "the emptied session no longer holds a context")


def scenario_moves_off(c):
    print("state-moves off: parked states are never trusted")
    sid = c.put_session().json["id"]
    t1 = c.turn(sid, "one")
    c.patch(sid, "memory")
    check_eq(c.patch(sid, "vram").json["history"][-1]["detail"], "rebuilt from the tokens", "from memory: rebuilt")
    r = c.turn(sid, "two")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "then the context is reused")
    c.patch(sid, "disk")
    check_eq(c.patch(sid, "vram").json["history"][-1]["detail"], "rebuilt from the tokens", "from disk: rebuilt")
    r = c.turn(sid, "three")
    check_eq(files_of(c.server, sid), ["meta.json"], "no state.bin of an earlier turn is left")
    return [t1.json["message"]]


def scenario_corrupt_states(c):
    print("invalid parked states are discarded")
    sid = c.put_session().json["id"]
    c.turn(sid, "one")
    s = c.patch(sid, "memory")
    check(s.json["state"], "the state is parked")
    r = c.patch(sid, "vram")
    check_eq(r.json["tier"], "vram", "in vram")
    check_eq(r.json["state"], None, "the copy that failed validation is dropped")
    check_eq(r.json["history"][-1]["detail"], "rebuilt from the tokens", "and the state was rebuilt")
    r = c.turn(sid, "two")
    check_eq(r.json["diagnostics"]["state_source"], "reused", "the rebuilt state is reused")


# ---- streaming, tool calls, stop strings, several turns at once ---------------------------------------------------------
def stream(c, sid, messages, etag, max_tokens=24, close_after=None, headers=None, **extra):
    """A streamed continuation. Returns (status, headers, events): each event is (name, data)."""
    body = {"messages": messages, "max_tokens": max_tokens, "stream": True, "etag": etag}
    body.update(extra)
    data = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", c.port, timeout=300)
    out = []
    try:
        conn.putrequest("POST", "/sessions/%s/continuation" % sid)
        for name, value in list(headers or []) + [("Content-Type", "application/json"), ("Content-Length", str(len(data)))]:
            conn.putheader(name, value)
        conn.endheaders(data)
        r = conn.getresponse()
        if r.status != 200:
            return r.status, r.getheaders(), [("http_error", json.loads(r.read().decode("utf-8")))]
        name = None
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                out.append((name, json.loads(line[6:])))
                if name in ("done", "error") or (close_after is not None and len(out) >= close_after):
                    break
        return r.status, r.getheaders(), out
    finally:
        conn.close()


def assemble(events_):
    """What a client builds from the events: (content, thinking, tool calls, the body of `done`)."""
    content, thinking, calls, done = "", "", {}, None
    for name, data in events_:
        if name == "delta":
            content += data.get("content", "")
            thinking += data.get("reasoning_content", "")
        elif name == "tool_call":
            calls[data["index"]] = {"id": data["id"], "name": data["name"], "arguments": "", "done": None}
        elif name == "tool_call_delta":
            calls[data["index"]]["arguments"] += data["arguments"]
        elif name == "tool_call_done":
            calls[data["index"]]["done"] = data
        elif name == "done":
            done = data
    return content, thinking, [calls[i] for i in sorted(calls)], done


def stats(c):
    return c.call("GET", "/stats").json


def wait_idle(c, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = stats(c)
        if s["turns"]["active"] == 0 and s["turns"]["queued"] == 0:
            return s
        time.sleep(0.05)
    check(False, "the server did not become idle")
    return stats(c)


def scenario_stream(c, channels):
    print("stream: the continuation as server-sent events%s" % (" (with thinking)" if channels else ""))
    a, b = c.put_session().json["id"], c.put_session().json["id"]
    msg = [user("tell me a story")]
    plain = c.cont(a, msg, EMPTY_ETAG, 64)
    status, headers, ev = stream(c, b, msg, EMPTY_ETAG, 64, headers=[("X-Request-Id", "req-stream-1")])
    check_eq(status, 200, "status")
    check(any(k.lower() == "content-type" and v.startswith("text/event-stream") for k, v in headers), "text/event-stream")
    check(any(k.lower() == "x-request-id" and v == "req-stream-1" for k, v in headers), "X-Request-Id is echoed")
    check_eq(ev[0][0], "start", "the first event is start")
    check_eq(sorted(ev[0][1].keys()), ["cached_tokens", "context_tokens", "prompt_tokens", "session", "state_source", "tier"], "members of start")
    check_eq((ev[0][1]["session"], ev[0][1]["tier"], ev[0][1]["cached_tokens"]), (b, "vram", 0), "start names the session and its tier")
    check_eq(ev[-1][0], "done", "the last event is done")
    check(all(name == "delta" for name, _ in ev[1:-1]), "deltas in between")
    content, thinking, calls, done = assemble(ev)
    check_eq(done["message"], plain.json["message"], "done carries the message of the same request without stream")
    check_eq((content, thinking), (done["message"]["content"], done["message"].get("reasoning_content", "")), "the deltas add up to the message")
    check_eq(sorted(done.keys()), sorted(plain.json.keys()), "done is the body of the plain response")
    check_eq((done["etag"], done["usage"]), (plain.json["etag"], plain.json["usage"]), "the same etag and usage")
    check_eq(done["usage"]["cached_tokens"], 0, "usage reports the tokens reused from the KV state")
    check_eq((done["diagnostics"]["state_source"], done["diagnostics"]["stop_reason"]),
             (plain.json["diagnostics"]["state_source"], plain.json["diagnostics"]["stop_reason"]), "state_source and the finish reason")
    check_eq(c.get(b).json["etag"], done["etag"], "the session has the etag of the done event")
    if channels:
        check(thinking and content, "thinking and an answer")
        kinds = "".join("t" if "reasoning_content" in d else "c" for name, d in ev if name == "delta")
        check_eq(kinds.lstrip("t").count("t"), 0, "all thinking deltas come before the answer")
        check(all(len(d) == 1 for name, d in ev if name == "delta"), "a delta is thinking or answer, never both")
    # the second turn: the etag precondition holds for streams too
    status, _, ev2 = stream(c, b, [user("go on")], EMPTY_ETAG)
    check_eq((status, ev2[0][0], ev2[0][1]["error"]["code"]), (412, "http_error", "precondition_failed"), "a stale etag is a 412 before any event")
    status, _, ev2 = stream(c, b, [user("go on")], done["etag"])
    check_eq((status, ev2[0][1]["cached_tokens"]), (200, c.get(a).json["kv_tokens"]), "start reports the tokens reused from the KV state")
    check_eq(ev2[-1][1]["usage"]["cached_tokens"], ev2[0][1]["cached_tokens"], "and so does the usage of done")
    # refusals are ordinary error responses, not streams
    c.patch(b, "memory")
    status, _, ev3 = stream(c, b, [user("more")], c.get(b).json["etag"])
    check_eq((status, ev3[0][1]["error"]["code"]), (409, "not_resident"), "not_resident on a stream")


def scenario_tools(c):
    print("tools: calls in the reply, as events of a stream, and the turn after the result")
    tools = [{"name": "get_weather", "description": "weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
             {"name": "add", "parameters": {"type": "object"}}]
    sid = c.put_session().json["id"]
    ask = user('CALL get_weather {"city": "Paris", "when": {"day": 1, "parts": ["am", "pm"]}}')
    r = c.cont(sid, [ask], EMPTY_ETAG, 200, tools=tools)
    check_eq(r.status, 200, "status " + r.describe())
    check_eq(r.json["diagnostics"]["stop_reason"], "tool_calls", "stop_reason tool_calls")
    check_eq((r.json["diagnostics"]["malformed_tool_calls"], r.json["diagnostics"]["unparsed"]), ([], False), "nothing malformed")
    m = r.json["message"]
    check_eq(sorted(m.keys()), ["content", "role", "tool_calls"], "the reply has tool_calls")
    call = m["tool_calls"][0]
    check_eq((call["type"], call["function"]["name"]), ("function", "get_weather"), "the call names the tool")
    check_eq(json.loads(call["function"]["arguments"]), {"city": "Paris", "when": {"day": 1, "parts": ["am", "pm"]}}, "nested JSON arguments")
    check(call["id"].startswith("call_"), "the call has an id")
    check_eq(r.json["etag"], etag_of([ask, m]), "the etag covers the call: canonical JSON of the stored message")
    check_eq(c.get(sid).json["messages"][-1], m, "GET returns the call as it was returned")
    kv = c.get(sid).json["kv_tokens"]
    result = {"role": "tool", "tool_call_id": call["id"], "content": "18 degrees, sunny"}
    r2 = c.cont(sid, [result], r.json["etag"], 40, tools=tools)
    check_eq(r2.status, 200, "the turn after the tool result")
    check_eq((r2.json["diagnostics"]["cached_tokens"], r2.json["diagnostics"]["prefix_mismatch"]), (kv, False), "only the result is processed: the call is cached")
    check(r2.json["usage"]["prompt_tokens"] - kv < 60, "few new prompt tokens")
    check("tool_calls" not in r2.json["message"], "an ordinary answer follows")
    check_eq(r2.json["etag"], etag_of([ask, m, result, r2.json["message"]]), "the etag covers the result")
    # the history round-trips exactly: the same messages in a new session give the same etag
    replay = c.put_session().json["id"]
    r3 = c.cont(replay, [ask, m, result], EMPTY_ETAG, 40, tools=tools)
    check_eq((r3.json["etag"], r3.json["message"]), (r2.json["etag"], r2.json["message"]), "a replayed history gives the same etag and reply")

    # as a stream: the id and the name first, then fragments of the arguments, then the completed call
    other = c.put_session().json["id"]
    status, _, ev = stream(c, other, [user('SAY checking CALL get_weather {"city": "Paris"} ; CALL add {"x": 1, "y": [2, 3]}')], EMPTY_ETAG, 300, tools=tools)
    content, _, calls, done = assemble(ev)
    check_eq(status, 200, "stream status")
    check_eq(content, "checking", "the text before the calls")
    check_eq([x["name"] for x in calls], ["get_weather", "add"], "two calls, in order")
    names = [name for name, _ in ev]
    check(names.index("tool_call") < names.index("tool_call_delta") < names.index("tool_call_done"), "tool_call, then tool_call_delta, then tool_call_done")
    for i, x in enumerate(calls):
        stored = done["message"]["tool_calls"][i]
        check_eq((x["id"], x["name"], x["arguments"]), (stored["id"], stored["function"]["name"], stored["function"]["arguments"]),
                 "call %d: the fragments add up to the stored call" % i)
        check_eq((x["done"]["valid"], x["done"]["arguments"], x["done"]["id"]), (True, stored["function"]["arguments"], stored["id"]),
                 "call %d: tool_call_done carries the whole call" % i)
    first_done = [i for i, (name, d) in enumerate(ev) if name == "tool_call_done" and d["index"] == 0][0]
    second_done = [i for i, (name, d) in enumerate(ev) if name == "tool_call_done" and d["index"] == 1][0]
    check(first_done < second_done, "the first call is completed before the second")
    check_eq(done["diagnostics"]["stop_reason"], "tool_calls", "stream: stop_reason tool_calls")
    # both results, then the answer
    results = [{"role": "tool", "tool_call_id": x["id"], "content": "result %d" % i} for i, x in enumerate(calls)]
    r4 = c.cont(other, results, done["etag"], 40, tools=tools)
    check_eq(r4.status, 200, "the turn after two results")
    check(r4.json["diagnostics"]["cached_tokens"] > 0 and not r4.json["diagnostics"]["prefix_mismatch"], "both calls are cached")

    # a malformed call is reported and dropped from the message; the session goes on
    bad = c.put_session().json["id"]
    status, _, ev = stream(c, bad, [user("BADCALL get_weather")], EMPTY_ETAG, 200, tools=tools)
    _, _, calls, done = assemble(ev)
    check_eq(len(calls), 1, "the malformed call is in the stream")
    check_eq(calls[0]["done"]["valid"], False, "tool_call_done says it is not valid")
    check_eq(done["diagnostics"]["malformed_tool_calls"], [0], "diagnostics.malformed_tool_calls names it")
    check("tool_calls" not in done["message"], "a malformed call is not part of the stored message")
    check_eq(done["diagnostics"]["dropped_tool_calls"][0]["arguments"], calls[0]["arguments"], "dropped_tool_calls keeps the arguments as the model wrote them")
    again = c.cont(bad, [user("try again")], done["etag"], 200, tools=tools)
    check_eq(again.status, 200, "the session still answers after a cut call")
    # tool_choice and parallel_tool_calls
    one = c.put_session().json["id"]
    r5 = c.cont(one, [user('CALL add {"x": 1} ; CALL add {"x": 2}')], EMPTY_ETAG, 200, tools=tools, parallel_tool_calls=False)
    check_eq(len(r5.json["message"]["tool_calls"]), 1, "parallel_tool_calls false: one call")
    none = c.put_session().json["id"]
    r6 = c.cont(none, [user('CALL add {"x": 1}')], EMPTY_ETAG, 40, tools=tools, tool_choice="none")
    check("tool_calls" not in r6.json["message"], "tool_choice none: no call")
    # other tools on a later turn: everything is processed again, and the response says so
    r7 = c.cont(sid, [user("and now")], r2.json["etag"], 20, tools=[{"name": "other"}])
    check_eq((r7.json["diagnostics"]["prefix_mismatch"], r7.json["diagnostics"]["state_source"], r7.json["diagnostics"]["cached_tokens"], r7.json["tier"]),
             (True, "reprefilled", 0, "vram"), "changed tools: prefix_mismatch, nothing cached, still in vram")
    for body, field, code in (({"tools": [{"description": "x"}]}, "tools[0].name", "required"), ({"tools": "x"}, "tools", "type"),
                              ({"tool_choice": "required"}, "tool_choice", "no_tools"),
                              ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools[0].type", "unknown_field")):
        e = is_error(c.call("POST", "/sessions/%s/continuation" % sid, dict(body, etag=r7.json["etag"], messages=[user("x")])), 422, "validation_failed")
        check((field, code) in [(d["field"], d["code"]) for d in e.get("details", [])], "422 detail %s/%s" % (field, code))


def scenario_stop(c):
    print("stop strings and sampling parameters")
    a, b, d = (c.put_session().json["id"] for _ in range(3))
    msg = [user("count some words")]
    full = c.cont(a, msg, EMPTY_ETAG, 96).json["message"]["content"]
    words = full.split(" ")
    check(len(words) >= 6, "a reply of several words")
    stop_word = words[3]
    expected = full[:full.index(stop_word)]
    r = c.cont(b, msg, EMPTY_ETAG, 96, stop=[stop_word, "zzzz"])
    check_eq((r.json["message"]["content"], r.json["diagnostics"]["stop_reason"]), (expected, "stop"), "the answer ends before the stop string")
    check(r.json["usage"]["generation_tokens"] < len(full), "generation stopped early")
    status, _, ev = stream(c, d, msg, EMPTY_ETAG, 96, stop=[stop_word])
    content, _, _, done = assemble(ev)
    check_eq((content, done["message"]["content"], done["diagnostics"]["stop_reason"]), (expected, expected, "stop"),
             "stream: the same, and no part of the stop string is sent")
    r2 = c.turn(b, "go on")
    check_eq(r2.json["diagnostics"]["cached_tokens"], c.get(d).json["kv_tokens"], "the turn after a stop continues from the state")
    e = c.put_session().json["id"]
    r3 = c.cont(e, msg, EMPTY_ETAG, 96, temperature=0.8, top_p=0.9, top_k=50, min_p=0.05, seed=11, frequency_penalty=0.5, presence_penalty=0.5)
    check_eq(r3.status, 200, "every sampling parameter is accepted")
    check(r3.json["message"]["content"] != full, "another seed and temperature give another reply")


def scenario_cancel(c, canonical):
    print("cancel: closing the connection stops the generation%s" % ("" if canonical else " (plain contexts)"))
    before = stats(c)
    # on this server an evaluation takes 2 ms: a reply arrives in pieces
    tsid = c.put_session().json["id"]
    _, _, ev = stream(c, tsid, [user('SAY hello there CALL add {"x": 1, "y": [2, 3], "z": {"deep": true}}')], EMPTY_ETAG, 300, tools=[{"name": "add"}])
    check(len([1 for name, d in ev if name == "delta" and "content" in d]) > 1, "the answer comes in several deltas")
    check(len([1 for name, d in ev if name == "tool_call_delta"]) > 1, "the arguments of a call come in several fragments")
    check_eq(json.loads(assemble(ev)[2][0]["arguments"]), {"x": 1, "y": [2, 3], "z": {"deep": True}}, "and add up to the arguments")
    sid = c.put_session(16384).json["id"]
    first = c.turn(sid, "first")
    status, _, ev = stream(c, sid, [user("write a very long text")], first.json["etag"], 4000, close_after=5)
    check_eq(status, 200, "the stream started")
    st = wait_idle(c)
    check_eq(st["turns"]["cancelled"], before["turns"]["cancelled"] + 1, "one turn was cancelled")
    s = c.get(sid).json
    check_eq((s["busy"], s["tier"], s["n_messages"]), (False, "vram", 4), "the session is free, still in vram, and holds the partial reply")
    check(0 < s["usage"]["generation_tokens"] - first.json["usage"]["generation_tokens"] < 2000, "generation stopped early")
    check(s["etag"] != first.json["etag"] and s["etag"] == etag_of(s["messages"]), "the etag moved on: it covers the partial reply")
    check_eq(s["kv_tokens"] + 1, s["n_tokens"], "the record matches the tokens that were generated")
    seen = "".join(d.get("content", "") for name, d in ev if name == "delta")
    check(s["messages"][-1]["content"].startswith(seen), "the stored reply begins with what the client received")
    r = c.turn(sid, "continue")
    check_eq((r.status, r.json["diagnostics"]["cached_tokens"]), (200, s["kv_tokens"]), "the next turn continues after the partial reply, cached")

    # without stream: the request is abandoned by closing the socket
    etag = c.get(sid).json["etag"]
    body = json.dumps({"etag": etag, "messages": [user("another long text")], "max_tokens": 4000}).encode("utf-8")
    sock = socket.create_connection(("127.0.0.1", c.port))
    sock.sendall(b"POST /sessions/" + sid.encode() + b"/continuation HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " +
                 str(len(body)).encode() + b"\r\n\r\n" + body)
    time.sleep(0.5)
    sock.close()
    st = wait_idle(c)
    check_eq(st["turns"]["cancelled"], before["turns"]["cancelled"] + 2, "the plain request was cancelled too")
    check(c.get(sid).json["etag"] != etag and c.get(sid).json["n_messages"] == 8, "and committed what it had generated")

    # cancelled while the prompt is processed: no reply, the record is untouched
    s = c.get(sid).json
    status, _, ev = stream(c, sid, [user("p" * 9000)], s["etag"], 8, close_after=1)
    check_eq((status, ev[0][0]), (200, "start"), "the stream started and was closed after its first event")
    st = wait_idle(c)
    after = c.get(sid).json
    check_eq((after["etag"], after["n_messages"], after["busy"]), (s["etag"], 8, False), "the record is untouched")
    if canonical:
        check_eq(after["checkpoints"][-1]["kv_tokens"], s["kv_tokens"], "the state the turn serialized at its start stays as a checkpoint")
        after["checkpoints"] = s["checkpoints"]
        check_eq(after, s, "the session is exactly as before: the state of the start of the turn was loaded back")
        check_eq(c.turn(sid, "short").json["diagnostics"]["cached_tokens"], s["kv_tokens"], "and the next turn is cached")
    else:
        check_eq((after["tier"], events(c, sid)[-1]), ("none", "state_lost:vram>none"), "without --canonical-state the state is lost, and the history says so")
        is_error(c.turn(sid, "short"), 409, "not_resident")
        check_eq(c.patch(sid, "vram").json["tier"], "vram", "the client rebuilds it")
        check_eq(stats(c)["states_lost"], 1, "GET /stats counts the loss")

    # DELETE .../continuation cancels the turn; the answer is the session with the etag of the partial reply
    live = c.put_session().json["id"]
    is_error(c.call("DELETE", "/sessions/%s/continuation" % live), 409, "not_generating")
    check_eq(c.get(live).json["last_stop_reason"], None, "a session without a reply has no last_stop_reason")
    result = {}
    t = threading.Thread(target=lambda: result.update(r=stream(c, live, [user("long once more")], EMPTY_ETAG, 4000)))
    t.start()
    deadline = time.time() + 10
    while time.time() < deadline and stats(c)["turns"]["active"] == 0:
        time.sleep(0.02)
    time.sleep(0.1)   # an evaluation takes 2 ms here: some tokens exist by now
    r = c.call("DELETE", "/sessions/%s/continuation" % live)
    t.join(20)
    check_eq(r.status, 200, "DELETE continuation: " + r.describe())
    s = r.json
    check_eq((s["busy"], s["last_stop_reason"], s["n_messages"]), (False, "cancelled", 2), "the session is free and holds the partial reply")
    check_eq((s["etag"], r.header("ETag")), (etag_of(s["messages"]), ['"%s"' % s["etag"]]), "its etag covers the partial reply")
    _, _, _, done = assemble(result["r"][2])
    check(done is not None and (done["etag"], done["diagnostics"]["stop_reason"]) == (s["etag"], "cancelled"),
          "the open stream ended with a done event that carries the same etag")
    check_eq(c.get(live).json["etag"], s["etag"], "a client that saw no end event reads the etag with GET")
    r = c.cont(live, [user("go on")], s["etag"], 8)
    check_eq((r.status, r.json["diagnostics"]["cached_tokens"]), (200, s["kv_tokens"]), "a continuation from that etag is served from the cache")
    check_eq(c.get(live).json["last_stop_reason"], r.json["diagnostics"]["stop_reason"], "last_stop_reason follows the last reply")

    # DELETE cancels a generation in progress; PATCH is refused meanwhile
    doomed = c.put_session().json["id"]
    result = {}
    t = threading.Thread(target=lambda: result.update(r=stream(c, doomed, [user("long again")], EMPTY_ETAG, 4000)))
    t.start()
    deadline = time.time() + 10
    while time.time() < deadline and stats(c)["turns"]["active"] == 0:
        time.sleep(0.02)
    is_error(c.patch(doomed, "disk"), 409, "session_busy")
    check_eq(c.get(doomed).json["busy"], True, "GET shows busy")
    check_eq(c.call("DELETE", "/sessions/" + doomed).status, 204, "DELETE on a busy session")
    t.join(30)
    check(not t.is_alive(), "the stream of the deleted session ended")
    check_eq(c.get(doomed).status, 404, "the session is gone")
    wait_idle(c)


def scenario_concurrent_turns(c):
    print("concurrent turns: four sessions at once, each as if it were alone")
    def message(i):
        return [user("conversation %d: " % i + "long prompt " * 60)]
    ids = [c.put_session().json["id"] for _ in range(8)]
    alone = [c.cont(ids[i], message(i), EMPTY_ETAG, 48).json["message"] for i in range(4)]
    out = [None] * 4

    def run(i):
        _, _, ev = stream(c, ids[4 + i], message(i), EMPTY_ETAG, 48)
        out[i] = assemble(ev)[3]["message"]
    before = stats(c)["throughput"]["evaluations"]
    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    peak = 0
    while any(t.is_alive() for t in threads):
        peak = max(peak, stats(c)["turns"]["active"])
        time.sleep(0.01)
    for t in threads:
        t.join()
    check_eq(out, alone, "every reply equals the reply of the same conversation alone")
    check(peak >= 2, "several turns were active at once (peak %d)" % peak)
    st = wait_idle(c)
    check(st["throughput"]["evaluations"] > before, "evaluations are counted")
    check_eq(st["sessions"]["busy"], 0, "no session is busy afterwards")


def scenario_snapshots(c):
    print("snapshots: every turn start, pinning, rollback by PUT messages, park, restart")
    sid = c.put_session().json["id"]
    c.turn(sid, "one")
    kv = [c.get(sid).json["kv_tokens"]]
    pinned = c.cont(sid, [user("two")], c.get(sid).json["etag"], 8, checkpoint=True)
    check_eq(pinned.status, 200, "a turn with checkpoint: true: " + pinned.describe())
    kv.append(c.get(sid).json["kv_tokens"])
    for i in range(4):
        c.turn(sid, "later %d" % i)
        kv.append(c.get(sid).json["kv_tokens"])
    s = c.get(sid).json
    check_eq([(k["kv_tokens"], k["pinned"]) for k in s["checkpoints"]], [(kv[0], True)] + [(k, False) for k in kv[-3:-1]],
             "the pinned snapshot and the two newest turn starts are kept")
    check(all(k["bytes"] > 4096 and k["stored"] == "ram" for k in s["checkpoints"]), "a snapshot is in RAM and has its size")
    check(stats(c)["memory"]["checkpoints_bytes"] >= 3 * 4096, "GET /stats counts them")
    is_error(c.cont(sid, [user("x")], s["etag"], 8, checkpoint="yes"), 422, "validation_failed")
    # an ephemeral turn adds none and drops none
    side = c.cont(sid, [user("summarize")], s["etag"], 8, commit=False)
    check_eq(side.status, 200, "ephemeral turn")
    after = c.get(sid).json
    check_eq(after["checkpoints"], s["checkpoints"], "an ephemeral turn leaves the snapshots as they were")
    # PUT messages to the pinned boundary: exact
    r = c.call("PUT", "/sessions/%s/messages" % sid, {"etag": s["etag"], "messages": s["messages"][:2]})
    check_eq((r.status, r.json["kv_tokens"]), (200, kv[0]), "PUT messages goes back to the pinned boundary")
    check_eq([k["kv_tokens"] for k in r.json["checkpoints"]], [kv[0]], "the snapshots after it are gone")
    # park and restart: the snapshots go with the session
    c.turn(sid, "again")
    c.turn(sid, "and again")
    s = c.get(sid).json
    c.patch(sid, "disk")
    check(all(k["stored"] == "ram+disk" for k in c.get(sid).json["checkpoints"]), "on disk the snapshots are written too")
    check_eq(c.server.stop(), 0, "exit code after SIGTERM")
    c.server.start()
    g = c.get(sid).json
    check_eq([(k["kv_tokens"], k["pinned"]) for k in g["checkpoints"]], [(k["kv_tokens"], k["pinned"]) for k in s["checkpoints"]],
             "the snapshots are back after a restart")
    check(all(k["stored"] == "disk" for k in g["checkpoints"]), "on disk only, until a rollback needs one")
    c.patch(sid, "vram")
    r = c.call("PUT", "/sessions/%s/messages" % sid, {"etag": g["etag"], "messages": g["messages"][:2]})
    check_eq((r.status, r.json["kv_tokens"]), (200, kv[0]), "PUT messages after the restart goes back to the pinned boundary from its file")


def scenario_rewrite(c):
    print("PUT messages: the conversation is replaced, the state of the common prefix is kept")
    def put(sid, messages, etag=None, **extra):
        body = dict({"etag": c.get(sid).json["etag"] if etag is None else etag, "messages": messages}, **extra)
        return c.call("PUT", "/sessions/%s/messages" % sid, body)
    system = {"role": "system", "content": "You are a careful assistant. " + "s" * 200}
    sid = c.put_session().json["id"]
    c.cont(sid, [system, user("first question")], EMPTY_ETAG, 8)
    s1 = c.get(sid).json
    two = c.turn(sid, "second question")
    s2 = c.get(sid).json
    check_eq([k["kv_tokens"] for k in s2["checkpoints"]], [len(system["content"]) + 4, s1["kv_tokens"]],
             "checkpoints: after the system message, and at the start of the second turn")

    # the replay after a cancelled or unwanted turn: the conversation without its last turn
    r = put(sid, s1["messages"])
    check_eq(r.status, 200, "PUT messages: " + r.describe())
    check_eq((r.json["etag"], r.header("ETag"), r.json["messages"]), (s1["etag"], ['"%s"' % s1["etag"]], s1["messages"]), "etag and messages of the shorter conversation")
    check_eq((r.json["kv_tokens"], r.json["n_tokens"], r.json["tier"], r.json["last_stop_reason"]), (s1["kv_tokens"], s1["n_tokens"], "vram", None),
             "the state is the checkpoint of that point: nothing is left to process")
    check_eq(events(c, sid)[-1], "rewritten:vram>vram", "the history says so")
    again = c.turn(sid, "second question")
    check_eq((again.json["message"], again.json["etag"], again.json["diagnostics"]["cached_tokens"], again.json["diagnostics"]["prefix_mismatch"]),
             (two.json["message"], two.json["etag"], s1["kv_tokens"], False), "the same turn again: the same reply, cached")

    # the same, with the new user message in the stored conversation and a continuation without messages
    r = put(sid, s1["messages"] + [user("another question")])
    check_eq((r.status, r.json["n_messages"], r.json["kv_tokens"]), (200, 4, s1["kv_tokens"]), "a conversation that ends with a user message is stored")
    check(r.json["n_tokens"] > r.json["kv_tokens"], "its last message is not processed yet: n_tokens is ahead of kv_tokens")
    answered = c.cont(sid, [], r.json["etag"], 8)
    fresh = c.put_session().json["id"]
    c.cont(fresh, [system, user("first question")], EMPTY_ETAG, 8)
    expected = c.turn(fresh, "another question")
    check_eq((answered.status, answered.json["message"], answered.json["etag"]), (200, expected.json["message"], expected.json["etag"]),
             "a continuation without messages answers it, as a session that got there turn by turn")
    check_eq(answered.json["usage"]["cached_tokens"], s1["kv_tokens"], "what PUT left to process is in the usage of that turn")
    is_error(c.cont(sid, [], answered.json["etag"], 8), 409, "nothing_to_answer")

    # compaction: the system message survives
    compacted = [system, user("Summary so far: two questions.")]
    r = put(sid, compacted)
    check_eq((r.status, r.json["etag"], r.json["kv_tokens"]), (200, etag_of(compacted), s2["checkpoints"][0]["kv_tokens"]), "compaction keeps the state of the system message")
    reply = c.cont(sid, [], r.json["etag"], 8)
    other = c.put_session().json["id"]
    check_eq(reply.json["message"], c.cont(other, compacted, EMPTY_ETAG, 8).json["message"], "and the reply is the one of a new session with these messages")

    # a system message changed near its end: no checkpoint inside the common prefix
    edited = [dict(system, content=system["content"] + " Be brief.")] + c.get(sid).json["messages"][1:]
    r = put(sid, edited)
    check_eq((r.status, r.json["kv_tokens"], r.json["checkpoints"]), (200, 0, []), "a change inside the first message: nothing of the state is kept")
    nxt = c.turn(sid, "next")
    check_eq((nxt.json["usage"]["cached_tokens"], nxt.json["diagnostics"]["prefix_mismatch"]), (0, False), "the next turn processes the conversation, without a mismatch")

    # another tool list with the same messages
    msgs = c.get(sid).json["messages"]
    r = put(sid, msgs, tools=[{"name": "alpha"}])
    check_eq((r.status, r.json["etag"], r.json["kv_tokens"]), (200, etag_of(msgs), 0), "other tools, same messages: the session stays, the state does not (the tools open the prompt)")
    t = c.cont(sid, [user("with the tool")], r.json["etag"], 8, tools=[{"name": "alpha"}])
    check_eq((t.json["diagnostics"]["prefix_mismatch"], t.json["usage"]["cached_tokens"]), (False, 0), "a turn with those tools continues the stored tokens")
    r = put(sid, c.get(sid).json["messages"])
    check_eq(r.json["kv_tokens"], c.get(sid).json["kv_tokens"], "without options in the body the tools of the session are used: nothing changes")

    # refusals
    before = c.get(sid).json
    is_error(put(sid, [user("x")], etag=EMPTY_ETAG), 412, "precondition_failed")
    is_error(c.call("PUT", "/sessions/%s/messages" % sid, {"messages": []}), 428, "precondition_required")
    r = c.call("PUT", "/sessions/%s/messages" % sid, {"messages": [user("x")]}, headers=[("If-Match", '"%s"' % before["etag"])])
    check_eq((r.status, r.json["n_messages"]), (200, 1), "If-Match carries the precondition as well")
    sid2 = c.put_session(1024).json["id"]
    e = is_error(put(sid2, [user("y" * 3000)]), 409, "context_full")
    check(int(e["details"][0]["message"]) > 3000, "context_full gives the tokens needed")
    c.turn(sid2, "short")
    c.patch(sid2, "memory")
    is_error(put(sid2, []), 409, "not_resident")
    for body, field, code in (({"etag": "x"}, "messages", "required"), ({"messages": {}}, "messages", "type"),
                              ({"messages": [], "max_tokens": 5}, "max_tokens", "unknown_field"),
                              ({"messages": [], "thinking": {"budget_tokens": 5}}, "thinking.budget_tokens", "not_applicable"),
                              ({"messages": [{"role": "robot", "content": "x"}]}, "messages[0].role", "enum")):
        e = is_error(c.call("PUT", "/sessions/%s/messages" % sid, body), 422, "validation_failed")
        check((field, code) in [(d["field"], d["code"]) for d in e.get("details", [])], "422 detail %s/%s" % (field, code))
    r = c.call("POST", "/sessions/%s/messages" % sid, {})
    is_error(r, 405, "method_not_allowed")
    check_eq(r.header("Allow"), ["PUT"], "Allow of the messages route")

    print("ephemeral turn: commit false")
    eid = c.put_session().json["id"]
    c.cont(eid, [system, user("first question")], EMPTY_ETAG, 8)
    c.turn(eid, "second question")
    before = c.get(eid).json
    side = c.cont(eid, [user("summarize the conversation")], before["etag"], 24, commit=False)
    check_eq((side.status, side.json["committed"], side.json["etag"], side.header("ETag")), (200, False, before["etag"], ['"%s"' % before["etag"]]),
             "the reply of an ephemeral turn comes with the etag the session had and still has")
    check(side.json["message"]["content"] and side.json["usage"]["cached_tokens"] == before["kv_tokens"], "it is answered from the state of the session")
    after = c.get(eid).json
    check_eq({k: after[k] for k in after if k != "checkpoints"}, {k: before[k] for k in before if k != "checkpoints"},
             "the session is what it was: messages, etag, tokens, kv_tokens, usage, updated_at")
    _, _, ev = stream(c, eid, [user("summarize the conversation")], before["etag"], 24, commit=False)
    _, _, _, done = assemble(ev)
    check_eq((done["committed"], done["etag"], done["message"]), (False, before["etag"], side.json["message"]),
             "streamed: the same reply, committed false, the same etag")
    nxt = c.turn(eid, "third question")
    ref = c.put_session().json["id"]
    c.cont(ref, [system, user("first question")], EMPTY_ETAG, 8)
    c.turn(ref, "second question")
    expected = c.turn(ref, "third question")
    check_eq((nxt.json["message"], nxt.json["etag"], nxt.json["usage"]["cached_tokens"]), (expected.json["message"], expected.json["etag"], before["kv_tokens"]),
             "the next turn is the one of a session that never had the ephemeral turns")
    check_eq(nxt.json["committed"], True, "a normal turn says committed true")
    e = is_error(c.cont(eid, [user("x")], nxt.json["etag"], 8, commit="no"), 422, "validation_failed")
    check_eq([(d["field"], d["code"]) for d in e["details"]], [("commit", "type")], "commit must be a boolean")

    print("fork: a second session with a copy of the state")
    parent = c.put_session().json["id"]
    c.cont(parent, [system, user("first question")], EMPTY_ETAG, 8)
    c.turn(parent, "second question")
    p = c.get(parent).json
    r = c.call("POST", "/sessions/%s/fork" % parent, {"etag": p["etag"]})
    check_eq(r.status, 201, "fork: " + r.describe())
    child = r.json
    check_eq((r.header("Location"), r.header("ETag")), (["/sessions/" + child["id"]], ['"%s"' % p["etag"]]), "Location and ETag of the fork")
    check(child["id"] != parent, "the fork has an id of its own")
    check_eq([child[k] for k in ("etag", "messages", "n_tokens", "kv_tokens", "context_tokens", "tier")],
             [p[k] for k in ("etag", "messages", "n_tokens", "kv_tokens", "context_tokens", "tier")], "the same conversation and the same state")
    check_eq((child["usage"]["requests"], child["checkpoints"], [e["event"] for e in child["history"]]), (0, [], ["forked"]), "its own usage, no checkpoints, its own history")
    side = c.turn(child["id"], "summarize the conversation")
    check_eq((side.status, side.json["usage"]["cached_tokens"]), (200, p["kv_tokens"]), "a side request on the fork is served from the copied state")
    check_eq(c.get(parent).json, p, "the parent is untouched by the fork and by its turn")
    check_eq(c.call("DELETE", "/sessions/" + child["id"]).status, 204, "the fork is deleted")
    main = c.turn(parent, "summarize the conversation")
    check_eq((main.json["message"], main.json["usage"]["cached_tokens"]), (side.json["message"], p["kv_tokens"]), "the parent goes on from its own state and gives the same reply")
    r = c.call("POST", "/sessions/%s/fork" % parent, {"etag": c.get(parent).json["etag"], "context_tokens": 16384})
    check_eq((r.status, r.json["context_tokens"]), (201, 16384), "a fork with another capacity")
    is_error(c.call("POST", "/sessions/%s/fork" % parent, {"etag": EMPTY_ETAG}), 412, "precondition_failed")
    is_error(c.call("POST", "/sessions/%s/fork" % parent), 428, "precondition_required")
    is_error(c.call("POST", "/sessions/%s/fork" % sid2, {"etag": c.get(sid2).json["etag"]}), 409, "not_resident")
    is_error(c.call("POST", "/sessions/%s/fork" % parent, {"etag": "x", "tier": "gpu"}), 422, "validation_failed")
    is_error(c.call("GET", "/sessions/%s/fork" % parent), 405, "method_not_allowed")
    check(stats(c)["memory"]["checkpoints_bytes"] > 0, "GET /stats shows the RAM of the checkpoints")


def scenario_fork_tiers(c):
    print("fork: a parked copy in memory or on disk, no VRAM")
    parent = c.put_session().json["id"]
    c.cont(parent, [{"role": "system", "content": "You are a careful assistant."}, user("first question")], EMPTY_ETAG, 8)
    c.turn(parent, "second question")
    p = c.get(parent).json
    for tier in ("memory", "disk"):
        r = c.call("POST", "/sessions/%s/fork" % parent, {"etag": p["etag"], "tier": tier})
        check_eq(r.status, 201, "fork to %s: %s" % (tier, r.describe()))
        child = r.json
        check_eq((child["tier"], child["etag"], child["kv_tokens"]), (tier, p["etag"], p["kv_tokens"]), "the %s copy has the conversation and the state" % tier)
        check_eq(child["state"], c.get(parent).json["state"] or child["state"], "its state is described")
        check_eq(c.get(parent).json["etag"], p["etag"], "the parent is untouched")
        back = c.patch(child["id"], "vram")
        check_eq((back.status, back.json["tier"]), (200, "vram"), "the %s copy comes back to vram" % tier)
        side = c.turn(child["id"], "summarize")
        check_eq((side.status, side.json["usage"]["cached_tokens"]), (200, p["kv_tokens"]), "a turn on the %s copy is served from the copied state" % tier)
    # a copy of a parked parent
    c.patch(parent, "disk")
    r = c.call("POST", "/sessions/%s/fork" % parent, {"etag": p["etag"], "tier": "memory"})
    check_eq((r.status, r.json["tier"]), (201, "memory"), "a parked parent is copied from its parked state")
    check_eq(c.get(parent).json["tier"], "disk", "the parent stays where it was")
    r = c.call("POST", "/sessions/%s/fork" % parent, {"etag": p["etag"]})
    is_error(r, 409, "not_resident")


def scenario_prefix_cache(c):
    print("prefix cache: a new session starts from the stored prefix; partial matches go back to a rung; the endpoints")
    tools = [{"name": "tool_number_%d" % i, "description": "d", "parameters": {"type": "object"}} for i in range(30)]
    fewer = tools[:15] + tools[16:]
    def first(tools_, system_text, question):
        sid = c.put_session(16384).json["id"]
        return c.cont(sid, [{"role": "system", "content": system_text}, user(question)], EMPTY_ETAG, 8, tools=tools_)
    a = first(tools, "You are agent one.", "hello")
    check_eq((a.status, a.json["diagnostics"]["prefix_cache"]["hit"]), (200, False), "the first session finds nothing: " + a.describe()[:200])
    created = a.json["diagnostics"]["prefix_cache"]["created"]
    check(created is not None and len(created) == 64, "it stored its prefix")
    b = first(tools, "You are another agent, with other words.", "something else")
    pc = b.json["diagnostics"]["prefix_cache"]
    check_eq((pc["hit"], pc["kind"], pc["entry"]), (True, "whole", created), "the second session starts from it")
    check_eq(b.json["usage"]["cached_tokens"], pc["tokens"], "cached_tokens is the prefix")
    same = first(tools, "You are agent one.", "hello")
    check_eq((same.json["message"], same.json["etag"]), (a.json["message"], a.json["etag"]), "the same conversation gives the same reply and etag from the cache")
    part = first(fewer, "You are agent one.", "hello")
    pp = part.json["diagnostics"]["prefix_cache"]
    check_eq((pp["hit"], pp["kind"]), (True, "rung"), "the tools without one tool start from a rung")
    check(0 < pp["tokens"] < pc["tokens"] and pp["tokens"] % 32 == 0, "the rung is a multiple of the spacing below the shared part")
    listing = c.call("GET", "/prefix-cache")
    check_eq(listing.status, 200, "GET /prefix-cache")
    check_eq(len(listing.json["entries"]), 2, "two entries")
    check(listing.json["entries"][0]["rungs"], "the entries have rungs")
    st = stats(c)["prefix_cache"]
    check_eq((st["hits"], st["partial_hits"], st["created"]), (2, 1, 2), "GET /stats counts hits, partial hits and entries")
    check_eq(c.call("DELETE", "/prefix-cache/" + created).status, 204, "DELETE an entry")
    is_error(c.call("DELETE", "/prefix-cache/" + created), 404, "prefix_not_found")
    is_error(c.call("PUT", "/prefix-cache"), 405, "method_not_allowed")
    r = c.call("DELETE", "/prefix-cache")
    check_eq((r.status, r.json["removed"]), (200, 1), "DELETE empties the cache")
    check_eq(c.call("GET", "/prefix-cache").json["entries"], [], "empty")


def scenario_queue(c):
    print("queue: one active turn, one waiting, the third is refused with 429")
    a, b, d = (c.put_session(2048).json["id"] for _ in range(3))
    results = {}

    def run(name, sid, priority):
        results[name] = stream(c, sid, [user("long text " + name)], EMPTY_ETAG, 400, headers=[("X-Priority", priority)])
    ta = threading.Thread(target=run, args=("a", a, "normal"))
    ta.start()
    deadline = time.time() + 10
    while time.time() < deadline and stats(c)["turns"]["active"] < 1:
        time.sleep(0.02)
    tb = threading.Thread(target=run, args=("b", b, "high"))
    tb.start()
    while time.time() < deadline and stats(c)["turns"]["queued"] < 1:
        time.sleep(0.02)
    check_eq((stats(c)["turns"]["active"], stats(c)["turns"]["queued"]), (1, 1), "one active, one waiting")
    r = c.cont(d, [user("too many")], EMPTY_ETAG, 8)
    is_error(r, 429, "queue_full")
    check(r.header("Retry-After") and int(r.header("Retry-After")[0]) > 0, "429 has Retry-After")
    is_error(c.call("POST", "/sessions/%s/continuation" % d, {"etag": EMPTY_ETAG, "messages": [user("x")]}, headers=[("X-Priority", "urgent")]),
             400, "invalid_priority")
    ta.join(60)
    tb.join(60)
    check(results["a"][2][-1][0] == "done" and results["b"][2][-1][0] == "done", "both streams completed, one after the other")
    check_eq(stats(c)["turns"]["queue_rejections"], 1, "the rejection is counted")
    check_eq(c.get(d).json["n_messages"], 0, "the refused request changed nothing")
    st = stats(c)
    check_eq(sorted(st.keys()), ["limits", "memory", "model", "prefix_cache", "sessions", "state_source", "states_lost", "throughput", "tokens", "turns"], "members of GET /stats")
    check_eq((st["limits"]["max_active"], st["limits"]["max_queue"]), (1, 1), "GET /stats shows the limits")
    check_eq(c.call("GET", "/health").json, {"status": "ok"}, "GET /health")


def scenario_shutdown(server, c):
    print("shutdown: a turn in flight is cut after the grace period, its state goes to disk")
    sid = c.put_session().json["id"]
    result = {}
    t = threading.Thread(target=lambda: result.update(r=stream(c, sid, [user("endless")], EMPTY_ETAG, 4000)))
    t.start()
    deadline = time.time() + 10
    while time.time() < deadline and stats(c)["turns"]["active"] == 0:
        time.sleep(0.02)
    t0 = time.time()
    code = server.signal(signal.SIGTERM, timeout=30)
    took = time.time() - t0
    t.join(10)
    check_eq(code, 0, "exit code 0")
    check(0.5 < took < 10, "the server waited for the grace period and no longer (%.1f s)" % took)
    ev = result.get("r", (0, [], []))[2]
    _, _, _, done = assemble(ev)
    check(done is not None and done["diagnostics"]["stop_reason"] == "cancelled", "the stream ended with a done event: stop_reason cancelled")
    server.start()
    s = c.get(sid).json
    check_eq((s["tier"], s["n_messages"], s["etag"]), ("disk", 2, done["etag"] if done else None), "after the restart the session is on disk with its partial reply")
    check_eq(events(c, sid)[-1], "shutdown:vram>disk", "the shutdown write is in the history")
    check_eq(server.stop(), 0, "second stop")


def main():
    scenarios = sys.argv[1:]
    os.makedirs(DATA_PARENT, exist_ok=True)
    servers = servers_ref
    index = [0]
    roomy = ["--fake-vram-mib", "1000000"]   # the scenarios that are not about VRAM never fill it

    def start(name, *flags):
        index[0] += 1
        # the scenarios written for plain contexts: a session in vram keeps its context
        extra = [] if any("canonical-state" in f for f in flags) else ["--canonical-state", "off", "--checkpoints", "0"]
        extra += legacy_limits(flags)
        s = Server(name, PORT + index[0], *extra, *flags).start()
        servers.append(s)
        return ServerClient(s)

    class ServerClient(Client):
        def __init__(self, server):
            super().__init__(server.port)
            self.server = server

    def wants(name):
        return not scenarios or any(name in x for x in scenarios)

    if wants("basic") or wants("chain") or wants("precondition") or wants("bad") or wants("tiers") or wants("capacity") \
            or wants("concurrent") or wants("delete") or wants("state_lost") or wants("openapi") or wants("tools") or wants("stop"):
        c = start("main", *roomy)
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
        if wants("capacity"):
            scenario_capacity(c)
        if wants("tools"):
            scenario_tools(c)
        if wants("stop"):
            scenario_stop(c)
        if wants("stream"):
            scenario_stream(c, False)
        if wants("concurrent"):
            scenario_concurrent_reads(c)
        if wants("delete"):
            scenario_delete(c, replay)

    if wants("single"):
        scenario_single_instance()
    if wants("channels"):
        ch = start("channels", "--fake-channels", "on", *roomy)
        scenario_channels(ch)
        scenario_stream(ch, True)
    if wants("canonical"):
        scenario_canonical(start("canonical", "--canonical-state", "on", *roomy), start("canonical-plain", "--canonical-state", "off", *roomy),
                           start("canonical-movesoff", "--state-moves", "off", *roomy))
    if wants("restart"):
        scenario_restart(start("restart"))
    if wants("vram"):
        scenario_vram_full(start("vram"))
    if wants("resident"):
        scenario_resident(start("resident1", "--max-resident", "1"), start("resident2", "--max-resident", "2"))
    if wants("empty"):
        scenario_empty_sessions(start("empty", "--empty-session-ttl-seconds", "1", "--empty-session-min-age-ms", "700"))
    if wants("moves"):
        scenario_moves_off(start("moves", "--state-moves", "off"))
    if wants("corrupt"):
        scenario_corrupt_states(start("corrupt", "--fake-corrupt-states", "on"))
    if wants("cancel"):
        scenario_cancel(start("cancel", "--fake-step-us", "2000", "--canonical-state", "on", *roomy), True)
        scenario_cancel(start("cancel-plain", "--fake-step-us", "2000", *roomy), False)
    if wants("snapshots"):
        scenario_snapshots(start("snapshots", "--canonical-state", "on", "--checkpoints", "2", "--fake-snapshot-kib", "4", *roomy))
    if wants("rewrite") or wants("fork"):
        scenario_rewrite(start("rewrite", "--canonical-state", "on", *roomy))
    if wants("fork") or wants("prefix"):
        scenario_fork_tiers(start("forktiers", "--canonical-state", "on", *roomy))
    if wants("prefix"):
        scenario_prefix_cache(start("prefix", "--canonical-state", "on", "--prefix-cache-mb", "64", "--prefix-min-tokens", "16", "--prefix-rung", "32", *roomy))
    if wants("turns"):
        scenario_concurrent_turns(start("turns", "--fake-step-us", "1000", "--prefill-chunk", "32", *roomy))
    if wants("queue"):
        scenario_queue(start("queue", "--fake-step-us", "2000", "--max-active", "1", "--max-queue", "1"))
    if wants("budget"):
        s = start("budget", "--memory-budget-mb", "1", "--disk-budget-mb", "1", *roomy)
        print("budgets: a state that does not fit is refused, nothing is demoted to make room")
        ids = [s.put_session(65536).json["id"] for _ in range(5)]
        for i, sid in enumerate(ids):
            s.turn(sid, chr(97 + i) * 60000, 8)
        for sid in ids[:4]:
            check_eq(s.patch(sid, "memory").json["tier"], "memory", "four states of 240 KB fit into 1 MiB of RAM")
        before = s.get(ids[4]).json
        is_error(s.patch(ids[4], "memory"), 409, "memory_full")
        check_eq((s.get(ids[4]).json, [s.get(x).json["tier"] for x in ids[:4]]), (before, ["memory"] * 4), "memory_full changed nothing")
        for sid in ids[:4]:
            check_eq(s.patch(sid, "disk").json["tier"], "disk", "four states fit into 1 MiB of disk")
        is_error(s.patch(ids[4], "disk"), 409, "disk_full")
        check_eq(s.get(ids[4]).json, before, "disk_full changed nothing")
        check_eq(s.patch(ids[4], "memory").json["tier"], "memory", "RAM has room again")
    if wants("body"):
        print("body limit: --max-body-mb")
        s = start("body", "--max-body-mb", "1", *roomy)
        sid = s.put_session().json["id"]
        r = s.cont(sid, [user("x" * (2 << 20))], EMPTY_ETAG, 8)
        is_error(r, 413, "payload_too_large")
        check_eq(s.cont(sid, [user("x" * 1000)], EMPTY_ETAG, 8).status, 200, "a body under the limit is served")
    if wants("shutdown"):
        sd = start("shutdown", "--fake-step-us", "2000", "--shutdown-grace", "1")
        scenario_shutdown(sd.server, sd)
    if wants("overflow"):
        s = start("overflow", "--max-context-tokens", "2048")
        sid = s.put_session(1024).json["id"]
        s.turn(sid, "short", 16)
        is_error(s.call("PATCH", "/sessions/" + sid, {"context_tokens": 4096}), 422, "validation_failed")
        check_eq(s.resize(sid, 2048).json["context_tokens"], 2048, "growth up to the maximum")
        before = s.get(sid).json
        r = s.cont(sid, [user("x" * 5000)], before["etag"], 512)
        is_error(r, 409, "context_full")
        check_eq(s.get(sid).json, before, "context_full changed nothing")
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
