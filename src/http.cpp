#include "http.h"

#include <httplib.h>

#include <algorithm>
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

constexpr char kCollectionMethods[] = "GET, PUT";
constexpr char kItemMethods[] = "GET, DELETE, PATCH";
constexpr char kContinuationMethods[] = "POST";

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

bool is_session_id(const std::string & id) {
    if (id.size() != 32) {
        return false;
    }
    for (const char c : id) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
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

void patch_session(Service & service, const Request & req, Response & res) {
    const std::string id = session_id(req);
    const PatchSessionRequest request = parse_request(
        req, false, service.limits(), [](const Json & body, const Limits &, Validator & v) { return validate_patch_session(body, v); });
    const Json session = service.patch_session(id, request.target);
    send_json(res, 200, session, member(session, "etag"));
}

void post_continuation(Service & service, const Request & req, Response & res) {
    const std::string id = session_id(req);
    const std::optional<std::vector<ETag>> if_match = read_if_match(req);
    const ContinuationRequest request = parse_request(
        req, false, service.limits(),
        [](const Json & body, const Limits & limits, Validator & v) { return validate_continuation(body, limits, v); });
    const Json result = service.continuation(id, request, if_match);
    send_json(res, 200, result, member(result, "etag"));
}

// Every handler runs inside this wrapper, so no exception leaves it.
template <typename Handler>
httplib::Server::Handler guarded(Service & service, Handler handler) {
    return [&service, handler](const Request & req, Response & res) {
        res.set_header("Cache-Control", "no-store");
        try {
            handler(service, req, res);
        } catch (const ApiError & e) {
            send_error(res, e);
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

    // A known path with another method is 405, with the methods that exist.
    svr.Post(kCollection, method_not_allowed(kCollectionMethods));
    svr.Patch(kCollection, method_not_allowed(kCollectionMethods));
    svr.Delete(kCollection, method_not_allowed(kCollectionMethods));
    svr.Put(kItem, method_not_allowed(kItemMethods));
    svr.Post(kItem, method_not_allowed(kItemMethods));
    svr.Get(kContinuation, method_not_allowed(kContinuationMethods));
    svr.Put(kContinuation, method_not_allowed(kContinuationMethods));
    svr.Patch(kContinuation, method_not_allowed(kContinuationMethods));
    svr.Delete(kContinuation, method_not_allowed(kContinuationMethods));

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
