// http.h - the HTTP layer (cpp-httplib): routes, body and header reading, status mapping.
//
// Every handler runs inside one wrapper: an ApiError becomes its status and JSON body, any other
// exception is logged and answered as 500. No exception leaves a handler. Handlers only call
// Service; the engine is never touched from here.
#pragma once

#include <memory>
#include <string>

#include "service.h"

namespace kv {

struct HttpConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    size_t max_body_bytes = size_t(64) << 20;   // larger bodies are answered with 413 (--max-body-mb)
};

class HttpServer {
public:
    HttpServer(Service & service, const HttpConfig & config);
    ~HttpServer();
    HttpServer(const HttpServer &) = delete;
    HttpServer & operator=(const HttpServer &) = delete;

    // Serves until stop() is called from another thread. False when the port could not be bound.
    bool run();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}   // namespace kv
