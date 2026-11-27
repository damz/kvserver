#include "http.h"

#include <httplib.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <functional>
#include <optional>
#include <set>

namespace kv {

namespace {

constexpr char kJsonType[] = "application/json";

// Routes. An id is any single path segment here; its shape is checked by the handler, so a malformed
// id gets a precise error instead of a bare 404.
constexpr char kCollection[] = R"(^/sessions$)";
constexpr char kItem[] = R"(^/sessions/([^/]+)$)";
constexpr char kContinuation[] = R"(^/sessions/([^/]+)/continuation$)";
constexpr char kMessages[] = R"(^/sessions/([^/]+)/messages$)";
constexpr char kFork[] = R"(^/sessions/([^/]+)/fork$)";

constexpr char kStats[] = R"(^/stats$)";
constexpr char kPrefixCache[] = R"(^/prefix-cache$)";
constexpr char kPrefixEntry[] = R"(^/prefix-cache/([0-9a-f]{64})$)";
constexpr char kHealth[] = R"(^/health$)";
constexpr size_t kHttpThreads = 64;

constexpr char kCollectionMethods[] = "GET, PUT";
constexpr char kItemMethods[] = "GET, DELETE, PATCH";
constexpr char kContinuationMethods[] = "POST, DELETE";

using Request = httplib::Request;
using Response = httplib::Response;

void send_json(Response & res, int status, const Json & body, const std::string & etag) {
    res.status = status;
    res.set_header("Content-Type", kJsonType);
    if (!etag.empty()) {
        res.set_header("ETag", quote_etag(etag));
    }
    res.set_content(body.dump(), kJsonType);
}

void send_error(Response & res, const ApiError & error) {
    if (error.retry_after() > 0) {
        res.set_header("Retry-After", std::to_string(error.retry_after()));
    }
    send_json(res, error.status(), error.to_json(), "");
}

// The library keeps the last of two identical member names without complaint. For a server whose
// etags cover "the message exactly as received" that is not good enough: two different bodies would
// hash the same. The parser callback sees every member name as it is read; this notes where one repeats.
class DuplicateKeys {
public:
    bool operator()(int depth, Json::parse_event_t event, Json & parsed) {
        const size_t level = size_t(depth);
        // a container starts at its own nesting level (0 = the root)
        if (event == Json::parse_event_t::object_start || event == Json::parse_event_t::array_start) {
            resize(level + 1);
            if (level > 0) {
                const size_t parent = level - 1;
                path_[level] = array_[parent] ? path_[parent] + "/" + std::to_string(next_[parent]++) : path_[parent] + member_[parent];
            }
            array_[level] = event == Json::parse_event_t::array_start;
            next_[level] = 0;
            if (event == Json::parse_event_t::object_start) {
                seen_[level].clear();
            }
        } else if (event == Json::parse_event_t::key) {
            const size_t owner = level - 1;   // a key is reported one level above the object that owns it
            const std::string & key = parsed.get_ref<const std::string &>();
            member_[owner] = "/" + key;
            if (!seen_[owner].insert(key).second && !duplicate_) {
                duplicate_ = path_[owner] + member_[owner];
            }
        }
        return true;   // keep everything: the check only observes
    }

    const std::optional<std::string> & duplicate() const { return duplicate_; }

private:
    void resize(size_t n) {
        if (path_.size() < n) {
            path_.resize(n);
            member_.resize(n);
            array_.resize(n);
            seen_.resize(n);
            next_.resize(n);
        }
    }
    std::vector<std::string> path_;   // path of the container at each level
    std::vector<std::string> member_;   // path of the member of the container at each level that is being read
    std::vector<bool> array_;        // is the container at each level an array
    std::vector<std::set<std::string>> seen_;   // member names of the object at each level
    std::vector<size_t> next_;       // next element index of the array at each level
    std::optional<std::string> duplicate_;
};

// parse error -> 400. The library's lexer already rejects ill-formed UTF-8 inside strings; the
// explicit check before parsing covers the whole body, whitespace included.
Json parse_json_strict(std::string_view body) {
    if (!utf8_valid(body)) {
        throw ApiError(400, "invalid_utf8", "the request body is not valid UTF-8");
    }
    DuplicateKeys check;
    Json parsed;
    try {
        parsed = Json::parse(body.begin(), body.end(), std::ref(check));
    } catch (const Json::parse_error & e) {
        throw ApiError(400, "invalid_json", "the request body is not valid JSON", {Issue{"", "parse_error", e.what()}});
    }
    if (check.duplicate()) {
        throw ApiError(400, "duplicate_key", "an object in the request body names a member more than once",
                       {Issue{*check.duplicate(), "duplicate_key", "this member appears more than once"}});
    }
    return parsed;
}

// 415 unless the body is declared as JSON. `allow_empty`: a missing body means {}.
Json read_json_body(const Request & req, bool allow_empty) {
    // a body of nothing but whitespace is no body (the body of PUT /sessions is optional)
    const bool blank = std::all_of(req.body.begin(), req.body.end(),
                                   [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; });
    const std::string content_type = req.get_header_value("Content-Type");
    if (!content_type.empty()) {
        const std::optional<MediaType> media = parse_media_type(content_type);
        if (!media) {
            throw ApiError(415, "unsupported_media_type", "the Content-Type header is not a valid media type");
        }
        if (!is_json_media_type(*media)) {
            throw ApiError(415, "unsupported_media_type",
                           "send JSON with Content-Type application/json, not " + media->type + "/" + media->subtype);
        }
    } else if (!blank) {
        throw ApiError(415, "unsupported_media_type", "send JSON with Content-Type application/json (the request has no Content-Type)");
    }
    if (blank) {
        if (!allow_empty) {
            throw ApiError(400, "invalid_json", "the request has no body; a JSON object is required");
        }
        return Json::object();
    }
    return parse_json_strict(req.body);
}

// nullopt: no If-Match field. All field lines of the request are combined (the field is a list).
std::optional<std::vector<ETag>> read_if_match(const Request & req) {
    std::optional<std::vector<ETag>> tags;
    const auto range = req.headers.equal_range("If-Match");
    for (auto it = range.first; it != range.second; ++it) {
        const std::optional<std::vector<ETag>> parsed = parse_if_match(it->second);
        if (!parsed) {
            throw ApiError(400, "invalid_if_match", "the If-Match header does not follow its grammar (RFC 9110 section 13.1.1)");
        }
        if (!tags) {
            tags.emplace();
        }
        tags->insert(tags->end(), parsed->begin(), parsed->end());
    }
    return tags;
}

std::string session_id(const Request & req) {
    const std::string id = req.matches[1].str();
    if (!is_session_id(id)) {
        throw ApiError(400, "invalid_session_id", "a session id is 32 lowercase hexadecimal digits");
    }
    return id;
}

// body -> typed request. Nothing of the request reaches the service before validation has passed.
// The request type is whatever `validate(body, limits, validator)` returns.
template <typename Validate>
auto parse_request(const httplib::Request & req, bool allow_empty, const Limits & limits, Validate validate)
    -> decltype(validate(Json(), limits, std::declval<Validator &>())) {
    const Json body = read_json_body(req, allow_empty);
    Validator v;
    auto request = validate(body, limits, v);
    if (v.failed()) {
        throw ApiError(422, "validation_failed", "the request body is not valid; see details", v.take_issues());
    }
    return request;
}

std::string member(const Json & object, const char * key) { return object.at(key).get<std::string>(); }

// ---- handlers ---------------------------------------------------------------------------------

void put_sessions(Service & service, const Request & req, Response & res) {
    const CreateSessionRequest request = parse_request(
        req, true, service.limits(), [](const Json & body, const Limits & limits, Validator & v) { return validate_create_session(body, limits, v); });
    const Json session = service.create_session(request);
    res.set_header("Location", "/sessions/" + member(session, "id"));
    send_json(res, 201, session, member(session, "etag"));
}

void get_sessions(Service & service, const Request &, Response & res) { send_json(res, 200, service.list_sessions(), ""); }

void get_session(Service & service, const Request & req, Response & res) {
    const std::string id = session_id(req);
    const Json session = service.get_session(id);
    send_json(res, 200, session, member(session, "etag"));
}

void delete_session(Service & service, const Request & req, Response & res) {
    service.delete_session(session_id(req));
    res.status = 204;
}

void delete_continuation(Service & service, const Request & req, Response & res) {
    const Json session = service.cancel_turns(session_id(req));
    send_json(res, 200, session, member(session, "etag"));
}

void put_messages(Service & service, const Request & req, Response & res) {
    const std::string id = session_id(req);
    const std::optional<std::vector<ETag>> if_match = read_if_match(req);
    const ReplaceMessagesRequest request = parse_request(
        req, false, service.limits(), [](const Json & body, const Limits & limits, Validator & v) { return validate_replace_messages(body, limits, v); });
    const Json session = service.replace_messages(id, request, if_match);
    send_json(res, 200, session, member(session, "etag"));
}

void post_fork(Service & service, const Request & req, Response & res) {
    const std::string id = session_id(req);
    const std::optional<std::vector<ETag>> if_match = read_if_match(req);
    const ForkRequest request =
        parse_request(req, true, service.limits(), [](const Json & body, const Limits & limits, Validator & v) { return validate_fork(body, limits, v); });
    const Json session = service.fork(id, request, if_match);
    res.set_header("Location", "/sessions/" + member(session, "id"));
    send_json(res, 201, session, member(session, "etag"));
}

void patch_session(Service & service, const Request & req, Response & res) {
    const std::string id = session_id(req);
    const PatchSessionRequest request = parse_request(
        req, false, service.limits(), [](const Json & body, const Limits & limits, Validator & v) { return validate_patch_session(body, limits, v); });
    const Json session = service.patch_session(id, request);
    send_json(res, 200, session, member(session, "etag"));
}

void get_stats(Service & service, const Request &, Response & res) { send_json(res, 200, service.stats(), ""); }

void get_prefix_cache(Service & service, const Request &, Response & res) { send_json(res, 200, service.prefix_cache_status(), ""); }

void delete_prefix_cache(Service & service, const Request &, Response & res) {
    send_json(res, 200, Json{{"removed", service.prefix_cache_clear()}}, "");
}

void delete_prefix_entry(Service & service, const Request & req, Response & res) {
    service.prefix_cache_remove(req.matches[1].str());
    res.status = 204;
}

void get_health(Service &, const Request &, Response & res) { send_json(res, 200, Json{{"status", "ok"}}, ""); }

// The id of a request: the client's X-Request-Id when it is a plain token, else a new one. It is
// echoed in the response and written in every log line of the request.
std::string request_id_of(const Request & req) {
    const std::string given = req.get_header_value("X-Request-Id");
    const bool usable = !given.empty() && given.size() <= 64 && std::all_of(given.begin(), given.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '-' || c == '_' || c == '.';
    });
    return usable ? given : random_id();
}

// ---- the continuation as a stream of server-sent events ---------------------------------------------
//
//   event: start            the turn passed its preconditions and has its context
//   event: delta            {"reasoning_content": "..."} or {"content": "..."}: text the model wrote
//   event: tool_call        {"index", "id", "name"}: the model began a call
//   event: tool_call_delta  {"index", "arguments": "..."}: the next fragment of its JSON arguments
//   event: tool_call_done   {"index", "id", "name", "arguments", "valid"}: the call is complete; `valid` is
//                           false when the arguments are not a JSON object
//   event: done             the body of the response without stream: etag, message, usage, diagnostics
//   event: error            an error object; the stream ends
//
// Nothing that was sent is taken back: text that could be the beginning of a stop string is held until
// it is decided, and a UTF-8 character is never cut.
class EventStream {
public:
    explicit EventStream(TurnPtr turn) : turn_(std::move(turn)) {}

    std::string first() const {
        const Turn::Start & start = turn_->start();
        return event("start", Json{{"session", start.session},
                                    {"state_source", start.state_source},
                                    {"prompt_tokens", start.prompt_tokens},
                                    {"cached_tokens", start.cached_tokens},
                                    {"tier", "vram"},
                                    {"context_tokens", start.context_tokens}});
    }

    // The events for what was sampled since the last call. `over`: the turn has ended.
    std::string next(const std::vector<Token> & fresh, bool over) {
        tokens_.insert(tokens_.end(), fresh.begin(), fresh.end());
        std::string out;
        if (!over) {
            if (fresh.empty() || !turn_->parser()) {
                return out;
            }
            ParsedReply reply = turn_->parser()->parse(tokens_, true);
            // a stop string that is complete is cut here already: the turn ends with the next round
            const std::vector<std::string> & stop = turn_->request().gen.stop;
            if (!cut_at_stop(reply.content, stop)) {
                reply.content.resize(safe_length(reply.content, stop));
            }
            emit(reply, false, out);
            return out;
        }
        Json result;
        try {
            result = turn_->result();
        } catch (const ApiError & e) {
            return event("error", e.to_json());
        } catch (const std::exception &) {
            return event("error", ApiError(500, "internal_error", "an internal error occurred; its details are in the server log").to_json());
        }
        // the committed message is the authority for what the stream still owes
        const Json & message = result.at("message");
        ParsedReply reply;
        reply.content = message.at("content").get<std::string>();
        reply.reasoning = message.value("reasoning_content", std::string());
        if (message.contains("tool_calls")) {
            for (const Json & call : message.at("tool_calls")) {
                reply.tool_calls.push_back(ToolCall{call.at("id").get<std::string>(), "function",
                                                    {call.at("function").at("name").get<std::string>(), call.at("function").at("arguments").get<std::string>()}});
            }
        }
        // the calls that were cut inside their arguments are not in the message: the stream still closes
        // them, as invalid, at the place where they were announced
        for (const Json & call : result.at("diagnostics").value("dropped_tool_calls", Json::array())) {
            const size_t index = std::min(call.at("index").get<size_t>(), reply.tool_calls.size());
            reply.tool_calls.insert(reply.tool_calls.begin() + std::ptrdiff_t(index),
                                    ToolCall{call.at("id").get<std::string>(), "function",
                                             {call.at("name").get<std::string>(), call.at("arguments").get<std::string>()}});
        }
        emit(reply, true, out);
        out += event("done", result);
        return out;
    }

private:
    static std::string event(const char * name, const Json & data) { return std::string("event: ") + name + "\ndata: " + data.dump() + "\n\n"; }

    // what `text` adds to what was sent; nothing when it does not extend it
    static std::string added(const std::string & text, const std::string & sent) {
        if (text.size() <= sent.size() || text.compare(0, sent.size(), sent) != 0) {
            return {};
        }
        std::string more = text.substr(sent.size());
        // never cut a UTF-8 character: its remaining bytes come with the next token
        size_t lead = more.size();
        while (lead > 0 && more.size() - lead < 3 && (static_cast<unsigned char>(more[lead - 1]) & 0xC0) == 0x80) {
            lead--;
        }
        if (lead > 0) {
            const unsigned char c = static_cast<unsigned char>(more[lead - 1]);
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (more.size() - (lead - 1) < need) {
                more.resize(lead - 1);
            }
        }
        return more;
    }

    struct Call {
        bool announced = false;
        bool done = false;
        std::string sent;   // the arguments sent so far
    };

    void emit(const ParsedReply & reply, bool final, std::string & out) {
        const std::string reasoning = added(reply.reasoning, reasoning_sent_);
        if (!reasoning.empty()) {
            reasoning_sent_ += reasoning;
            out += event("delta", Json{{"reasoning_content", reasoning}});
        }
        const std::string content = added(reply.content, content_sent_);
        if (!content.empty()) {
            content_sent_ += content;
            out += event("delta", Json{{"content", content}});
        }
        if (calls_.size() < reply.tool_calls.size()) {
            calls_.resize(reply.tool_calls.size());
        }
        for (size_t i = 0; i < reply.tool_calls.size(); i++) {
            const ToolCall & call = reply.tool_calls[i];
            Call & state = calls_[i];
            // a call is complete when the next one began, or the turn ended
            const bool complete = final || i + 1 < reply.tool_calls.size();
            // its name is complete once its arguments began
            if (!state.announced && (complete || !call.function.arguments.empty())) {
                state.announced = true;
                out += event("tool_call", Json{{"index", i}, {"id", turn_->tool_call_id(i)}, {"name", call.function.name}});
            }
            if (state.announced && !state.done) {
                const std::string fragment = added(call.function.arguments, state.sent);
                if (!fragment.empty()) {
                    state.sent += fragment;
                    out += event("tool_call_delta", Json{{"index", i}, {"arguments", fragment}});
                }
                if (complete) {
                    state.done = true;
                    out += event("tool_call_done", Json{{"index", i},
                                                         {"id", turn_->tool_call_id(i)},
                                                         {"name", call.function.name},
                                                         {"arguments", call.function.arguments},
                                                         {"valid", Json::parse(call.function.arguments, nullptr, false).is_object()}});
                }
            }
        }
    }

    TurnPtr turn_;
    std::vector<Token> tokens_;
    std::string reasoning_sent_, content_sent_;
    std::vector<Call> calls_;
};

void post_continuation(Service & service, const Request & req, Response & res) {
    const std::string id = session_id(req);
    const std::optional<std::vector<ETag>> if_match = read_if_match(req);
    ContinuationRequest request = parse_request(
        req, false, service.limits(),
        [](const Json & body, const Limits & limits, Validator & v) { return validate_continuation(body, limits, v); });

    TurnRequest turn_request;
    turn_request.request_id = res.get_header_value("X-Request-Id");
    turn_request.session = id;
    turn_request.etag = request.etag;
    turn_request.if_match = if_match;
    turn_request.messages = std::move(request.messages);
    turn_request.gen = request.gen;
    turn_request.options = std::move(request.options);
    turn_request.commit = request.commit;
    turn_request.pin = request.pin;
    const std::string priority = req.get_header_value("X-Priority");
    if (!priority.empty() && !priority_from(priority, turn_request.priority)) {
        throw ApiError(400, "invalid_priority", "X-Priority must be one of: low, normal, high");
    }

    const TurnPtr turn = service.submit(std::move(turn_request));
    // Until the turn has its context, a failure is an ordinary error response (404, 409, 412, 428, ...).
    turn->wait_started();

    if (request.stream) {
        auto stream = std::make_shared<EventStream>(turn);
        auto have = std::make_shared<size_t>(0);
        auto opened = std::make_shared<bool>(false);
        res.status = 200;
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider(
            "text/event-stream",
            [turn, stream, have, opened](size_t, httplib::DataSink & sink) {
                if (!*opened) {
                    *opened = true;
                    const std::string first = stream->first();
                    if (!sink.write(first.data(), first.size())) {
                        turn->cancel();
                        return false;
                    }
                }
                std::vector<Token> fresh;
                const bool over = turn->wait_tokens(*have, std::chrono::milliseconds(250), fresh);
                *have += fresh.size();
                const std::string events = stream->next(fresh, over);
                if (!sink.is_writable() || (!events.empty() && !sink.write(events.data(), events.size()))) {
                    turn->cancel();   // the client is gone: the generation stops
                    return false;
                }
                if (over) {
                    sink.done();
                }
                return true;
            },
            [turn](bool) { turn->cancel(); });   // after the end of the turn this changes nothing
        return;
    }

    std::vector<Token> ignored;
    while (!turn->wait_tokens(SIZE_MAX, std::chrono::milliseconds(250), ignored)) {
        if (req.is_connection_closed && req.is_connection_closed()) {
            turn->cancel();   // the client is gone: the generation stops
        }
    }
    const Json result = turn->result();   // throws the error of a turn that failed
    send_json(res, 200, result, member(result, "etag"));
}

// Every handler runs inside this wrapper, so no exception leaves it.
template <typename Handler>
httplib::Server::Handler guarded(Service & service, Handler handler) {
    return [&service, handler](const Request & req, Response & res) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::string request_id = request_id_of(req);
        res.set_header("Cache-Control", "no-store");
        res.set_header("X-Request-Id", request_id);
        const auto done = [&] {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            log_line("request id=" + request_id + " method=" + req.method + " path=" + req.path + " status=" + std::to_string(res.status) +
                     " ms=" + std::to_string(int64_t(ms)));
        };
        try {
            handler(service, req, res);
            done();
            return;
        } catch (const ApiError & e) {
            send_error(res, e);
            done();
            return;
        } catch (const std::exception & e) {
            log_line("internal error in " + req.method + " " + req.path + ": " + e.what());
            send_error(res, ApiError(500, "internal_error", "an internal error occurred; its details are in the server log"));
        } catch (...) {
            log_line("internal error (non-standard exception) in " + req.method + " " + req.path);
            send_error(res, ApiError(500, "internal_error", "an internal error occurred; its details are in the server log"));
        }
    };
}

httplib::Server::Handler method_not_allowed(const char * allow) {
    return [allow](const Request &, Response & res) {
        res.status = 405;
        res.set_header("Allow", allow);
    };
}

// Answers that the framework produces on its own (unknown route, oversized payload, unreadable
// request) get the same error shape as the ones the handlers build.
httplib::Server::HandlerResponse fill_framework_error(const Request &, Response & res) {
    if (!res.body.empty()) {
        return httplib::Server::HandlerResponse::Handled;   // a handler already answered
    }
    std::string code = "http_error";
    std::string message = "the HTTP request could not be served (status " + std::to_string(res.status) + ")";
    switch (res.status) {
        case 400: code = "bad_request"; message = "the HTTP request is malformed"; break;
        case 404: code = "not_found"; message = "there is no such route"; break;
        case 405: code = "method_not_allowed"; message = "the route exists, but not for this method (see the Allow header)"; break;
        case 408: code = "request_timeout"; message = "the request was not received in time"; break;
        case 413: code = "payload_too_large"; message = "the request body exceeds the limit"; break;
        case 431: code = "headers_too_large"; message = "the request headers exceed the limit"; break;
        case 500: code = "internal_error"; message = "an internal error occurred; its details are in the server log"; break;
        default: break;
    }
    res.set_header("Content-Type", kJsonType);
    res.set_content(ApiError(res.status, code, message).to_json().dump(), kJsonType);
    return httplib::Server::HandlerResponse::Handled;
}

void on_uncaught(const Request & req, Response & res, std::exception_ptr ep) {
    std::string what = "a non-standard exception";
    if (ep) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & e) {
            what = e.what();
        } catch (...) {
        }
    }
    log_line("uncaught exception in " + req.method + " " + req.path + ": " + what);
    res.status = 500;
    res.set_header("Content-Type", kJsonType);
    res.set_content(ApiError(500, "internal_error", "an internal error occurred; its details are in the server log").to_json().dump(),
                    kJsonType);
}

}   // namespace

struct HttpServer::Impl {
    httplib::Server server;
    std::string host;
    int port = 0;
};

HttpServer::HttpServer(Service & service, const HttpConfig & config) : impl_(std::make_unique<Impl>()) {
    impl_->host = config.host;
    impl_->port = config.port;
    httplib::Server & svr = impl_->server;
    // The library's default socket options include SO_REUSEPORT, which would let a second server listen
    // on the same port silently, with the connections split between the two. For a server that keeps
    // state that must not happen: with SO_REUSEADDR alone the second instance fails to bind.
    svr.set_socket_options([](auto sock) { httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1); });
    svr.set_payload_max_length(config.max_body_bytes);
    svr.set_keep_alive_max_count(1000);
    svr.set_read_timeout(60, 0);        // reading one request
    svr.set_write_timeout(120, 0);      // writing one response

    svr.Put(kCollection, guarded(service, put_sessions));
    svr.Get(kCollection, guarded(service, get_sessions));
    svr.Get(kItem, guarded(service, get_session));
    svr.Delete(kItem, guarded(service, delete_session));
    svr.Patch(kItem, guarded(service, patch_session));
    svr.Post(kContinuation, guarded(service, post_continuation));
    svr.Delete(kContinuation, guarded(service, delete_continuation));
    svr.Put(kMessages, guarded(service, put_messages));
    svr.Post(kFork, guarded(service, post_fork));
    for (const char * route : {kMessages, kFork}) {
        const char * allow = route == kMessages ? "PUT" : "POST";
        svr.Get(route, method_not_allowed(allow));
        svr.Delete(route, method_not_allowed(allow));
        svr.Patch(route, method_not_allowed(allow));
        if (route == kMessages) {
            svr.Post(route, method_not_allowed(allow));
        } else {
            svr.Put(route, method_not_allowed(allow));
        }
    }
    svr.Get(kStats, guarded(service, get_stats));
    svr.Get(kPrefixCache, guarded(service, get_prefix_cache));
    svr.Delete(kPrefixCache, guarded(service, delete_prefix_cache));
    svr.Delete(kPrefixEntry, guarded(service, delete_prefix_entry));
    svr.Put(kPrefixCache, method_not_allowed("GET, DELETE"));
    svr.Post(kPrefixCache, method_not_allowed("GET, DELETE"));
    svr.Patch(kPrefixCache, method_not_allowed("GET, DELETE"));
    svr.Get(kHealth, guarded(service, get_health));
    svr.Post(kStats, method_not_allowed("GET"));
    // a stream holds its thread for as long as it lasts
    svr.new_task_queue = [] { return new httplib::ThreadPool(kHttpThreads); };

    // A known path with another method is 405, with the methods that exist.
    svr.Post(kCollection, method_not_allowed(kCollectionMethods));
    svr.Patch(kCollection, method_not_allowed(kCollectionMethods));
    svr.Delete(kCollection, method_not_allowed(kCollectionMethods));
    svr.Put(kItem, method_not_allowed(kItemMethods));
    svr.Post(kItem, method_not_allowed(kItemMethods));
    svr.Get(kContinuation, method_not_allowed(kContinuationMethods));
    svr.Put(kContinuation, method_not_allowed(kContinuationMethods));
    svr.Patch(kContinuation, method_not_allowed(kContinuationMethods));

    svr.set_error_handler(fill_framework_error);
    svr.set_exception_handler(on_uncaught);
}

HttpServer::~HttpServer() = default;

bool HttpServer::run() {
    httplib::Server & svr = impl_->server;
    // bind first: when the port is taken, say so and return instead of starting to serve
    if (!svr.bind_to_port(impl_->host, impl_->port)) {
        log_line("cannot listen on " + impl_->host + ":" + std::to_string(impl_->port) + ": the port is in use");
        return false;
    }
    log_line("listening on http://" + impl_->host + ":" + std::to_string(impl_->port));
    return svr.listen_after_bind();
}

void HttpServer::stop() { impl_->server.stop(); }

}   // namespace kv
