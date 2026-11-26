// main.cpp - command line, wiring, signals.
//
//   kv-server [--engine fake|llama] [--model FILE] [--data DIR] [--host H] [--port N]
//             [--state-moves on|off] [--evict lru|never] [--canonical-state on|off] [--max-context-tokens N] [--threads N]
//             [--fake-vram-mb N] [--fake-corrupt-states on|off]
//
// Shutdown on SIGINT / SIGTERM: stop accepting requests, let the requests in flight finish, park
// every live state on disk, exit 0.

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>
#include <thread>

#include "engine.h"
#include "fake_engine.h"
#include "http.h"
#include "llama_engine.h"
#include "service.h"
#include "store.h"

namespace {

using namespace kv;

volatile std::sig_atomic_t g_signal = 0;

extern "C" void on_signal(int sig) { g_signal = sig; }

struct Options {
    std::string engine = "llama";
    std::string model;
    fs::path data = "/mnt/nvme/optimize/kv-server-data";
    std::string host = "127.0.0.1";
    int port = 8080;
    bool state_moves = true;
    EvictPolicy evict = EvictPolicy::lru;
    bool canonical_state = true;
    uint32_t max_context_tokens = 65536;
    int threads = 16;
    int ubatch = 64;
    std::string debug_logits;
    bool debug_feed = false;
    bool verify_state = false;
    int fake_vram_mib = 4096;
    bool fake_corrupt_states = false;
    bool fake_channels = false;
};

void usage(std::ostream & out) {
    out << "kv-server: sessions with an explicit KV cache tier and hash-checked continuations\n"
           "\n"
           "  --engine fake|llama        fake: no model, no GPU (tests). llama: the real engine (default)\n"
           "  --model FILE               GGUF model, required with --engine llama\n"
           "  --data DIR                 sessions live in DIR/sessions/<id>/ (default /mnt/nvme/optimize/kv-server-data)\n"
           "  --host H  --port N         listen address (default 127.0.0.1:8080)\n"
           "  --state-moves on|off       off: never trust a moved state, always prefill again (default on)\n"
           "  --evict lru|never          never: fail with 409 vram_full instead of demoting sessions (default lru)\n"
           "  --canonical-state on|off    on (default): every turn continues from a restored state, so the reply\n"
           "                             does not depend on where the state was parked; one state copy per turn.\n"
           "                             off: a live session keeps its context; above 1024 tokens a session that\n"
           "                             was parked in memory or on disk then continues slightly differently\n"
           "  --max-context-tokens N     a session never grows beyond this (default 65536)\n"
           "  --threads N                CPU threads of the model, 1..16 (default 16)\n"
           "  --ubatch N                 micro-batch of the model, 8..2048 (default 64): small = far less VRAM per\n"
           "                             context and more sessions, large = faster prompt processing\n"
           "  --debug-feed on|off        test hook: one log line per evaluation (tokens, positions, state size)\n"
           "  --debug-verify-state on|off test hook: every loaded state is read back and compared with what was set\n"
           "  --fake-vram-mb N           emulated VRAM of the fake engine (default 4096)\n"
           "  --fake-corrupt-states on|off\n"
           "  --fake-channels on|off       fake engine: the first half of every reply is reported as thinking\n"
           "                             fake engine: saved states fail validation (test hook, default off)\n";
}

int64_t parse_int(const std::string & text, const std::string & name, int64_t lo, int64_t hi) {
    size_t used = 0;
    long long value = 0;
    try {
        value = std::stoll(text, &used);
    } catch (const std::exception &) {
        throw std::runtime_error(name + ": \"" + text + "\" is not an integer");
    }
    if (used != text.size() || value < lo || value > hi) {
        throw std::runtime_error(name + ": must be between " + std::to_string(lo) + " and " + std::to_string(hi) + ", got \"" + text + "\"");
    }
    return value;
}

bool parse_switch(const std::string & text, const std::string & name) {
    if (text == "on") return true;
    if (text == "off") return false;
    throw std::runtime_error(name + ": expected on or off, got \"" + text + "\"");
}

Options parse_options(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        std::string inline_value;
        bool has_inline = false;
        const size_t eq = arg.find('=');
        if (eq != std::string::npos) {
            inline_value = arg.substr(eq + 1);
            arg = arg.substr(0, eq);
            has_inline = true;
        }
        const auto value = [&]() -> std::string {
            if (has_inline) return inline_value;
            if (i + 1 >= argc) throw std::runtime_error(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--help") {
            usage(std::cout);
            std::exit(0);
        } else if (arg == "--engine") {
            o.engine = value();
        } else if (arg == "--model") {
            o.model = value();
        } else if (arg == "--data") {
            o.data = value();
        } else if (arg == "--host") {
            o.host = value();
        } else if (arg == "--port") {
            o.port = int(parse_int(value(), arg, 1, 65535));
        } else if (arg == "--state-moves") {
            o.state_moves = parse_switch(value(), arg);
        } else if (arg == "--evict") {
            const std::string v = value();
            if (v == "lru") o.evict = EvictPolicy::lru;
            else if (v == "never") o.evict = EvictPolicy::never;
            else throw std::runtime_error(arg + ": expected lru or never, got \"" + v + "\"");
        } else if (arg == "--canonical-state") {
            o.canonical_state = parse_switch(value(), arg);
        } else if (arg == "--max-context-tokens") {
            o.max_context_tokens = uint32_t(parse_int(value(), arg, 1024, 1 << 24));
        } else if (arg == "--threads") {
            o.threads = int(parse_int(value(), arg, 1, 16));
        } else if (arg == "--ubatch") {
            o.ubatch = int(parse_int(value(), arg, 8, 2048));
        } else if (arg == "--debug-logits") {
            o.debug_logits = value();
        } else if (arg == "--debug-feed") {
            o.debug_feed = parse_switch(value(), arg);
        } else if (arg == "--debug-verify-state") {
            o.verify_state = parse_switch(value(), arg);
        } else if (arg == "--fake-vram-mib") {
            o.fake_vram_mib = int(parse_int(value(), arg, 1, 1 << 20));
        } else if (arg == "--fake-corrupt-states") {
            o.fake_corrupt_states = parse_switch(value(), arg);
        } else if (arg == "--fake-channels") {
            o.fake_channels = parse_switch(value(), arg);
        } else {
            throw std::runtime_error("unknown option \"" + arg + "\"");
        }
    }
    return o;
}

std::unique_ptr<Engine> make_engine(const Options & o) {
    if (o.engine == "fake") {
        FakeEngineConfig cfg;
        cfg.vram_bytes = size_t(o.fake_vram_mib) << 20;
        cfg.max_context_tokens = o.max_context_tokens;
        cfg.corrupt_states = o.fake_corrupt_states;
        cfg.debug_feed = o.debug_feed;
        cfg.verify_state = o.verify_state;
        cfg.channels = o.fake_channels;
        return std::make_unique<FakeEngine>(cfg);
    }
    if (o.engine != "llama") {
        throw std::runtime_error("--engine must be fake or llama, got \"" + o.engine + "\"");
    }
    if (o.model.empty()) {
        throw std::runtime_error("--model is required with --engine llama");
    }
    LlamaEngineConfig cfg;
    cfg.model_path = o.model;
    cfg.threads = o.threads;
    cfg.n_ubatch = uint32_t(o.ubatch);
    cfg.max_context_tokens = o.max_context_tokens;
    cfg.debug_logits_dir = o.debug_logits;
    cfg.debug_feed = o.debug_feed;
    cfg.verify_state = o.verify_state;
    return make_llama_engine(cfg);
}

int run(const Options & o) {
    make_directories(o.data / "sessions");
    // One server per data directory: a second one would corrupt the records of the first.
    const DirLock lock(o.data);
    std::unique_ptr<Engine> engine = make_engine(o);

    Store store(o.data / "sessions");
    ServiceConfig cfg;
    cfg.state_moves = o.state_moves;
    cfg.evict = o.evict;
    cfg.canonical_state = o.canonical_state;
    cfg.limits.max_context_tokens = std::min(o.max_context_tokens, engine->max_context_tokens());
    Service service(*engine, store, cfg);
    service.open();

    HttpConfig http_config;
    http_config.host = o.host;
    http_config.port = o.port;
    HttpServer http(service, http_config);

    // The watcher thread turns a signal into http.stop(). It also ends when run() has returned
    // (a failed bind must not leave it waiting for a signal that never comes). The handlers are
    // installed after the watcher exists, so a signal can never arrive before it is watched.
    std::atomic<bool> serving_done{false};
    std::thread watcher([&] {
        while (g_signal == 0 && !serving_done.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (g_signal != 0) {
            log_line("received signal " + std::to_string(g_signal) + ": stopping (requests in flight finish first)");
            http.stop();
        }
    });
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    log_line("engine " + engine->tag() + ", " + std::to_string(service.session_count()) + " session(s) loaded, state moves " +
             (cfg.state_moves ? "on" : "off") + ", eviction " + (cfg.evict == EvictPolicy::lru ? "lru" : "never") +
             ", max context " + std::to_string(cfg.limits.max_context_tokens) + " tokens");
    const bool served = http.run();
    serving_done = true;
    watcher.join();
    service.shutdown();
    log_line("stopped");
    return served || g_signal != 0 ? 0 : 1;   // a failed bind is an error, a signal is not
}

}   // namespace

int main(int argc, char ** argv) {
    Options o;
    try {
        o = parse_options(argc, argv);
    } catch (const std::exception & e) {
        std::cerr << "kv-server: " << e.what() << "\n\n";
        usage(std::cerr);
        return 2;
    }
    try {
        std::signal(SIGPIPE, SIG_IGN);   // a client that disconnects must not kill the server
        return run(o);
    } catch (const std::exception & e) {
        log_line("fatal: " + std::string(e.what()));
        return 1;
    }
}
