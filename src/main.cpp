// main.cpp - command line, wiring, signals.
//
//   kv-server [--engine fake|llama] [--model FILE] [--data DIR] [--host H] [--port N]
//             [--state-moves on|off] [--canonical-state on|off] [--max-context-tokens N] [--threads N]
//             [--fake-vram-mb N] [--fake-corrupt-states on|off]
//
// Shutdown on SIGINT / SIGTERM: stop accepting requests, let the requests in flight finish, park
// every live state on disk, exit 0.

#include <sstream>
#include <vector>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <thread>

#include <unistd.h>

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
    int fake_step_us = 0;
    int max_active = 1;
    int max_resident = 1;
    int empty_session_ttl_s = 60;
    int empty_session_min_age_ms = 5000;
    int max_queue = 64;
    int queue_timeout_s = 120;
    int prefill_chunk = 0;
    int64_t memory_budget_mib = 0;
    int64_t disk_budget_mib = 0;
    int shutdown_grace_s = 10;
    bool batching = false;
    int slots = 4;
    uint32_t slot_context_tokens = 16384;
    bool kv_unified = false;
    int vram_reserve_mib = 512;
    int max_body_mib = 64;
    fs::path pid_file;
    int checkpoints = 8;
    bool snapshot_device = true;
    int fake_snapshot_kib = 0;
    int64_t checkpoint_budget_mib = 16384;
    int checkpoint_interval = 0;
    int checkpoint_session_share = 50;
    std::string kv_type = "f16";
    std::vector<float> tensor_split;
    int64_t prefix_cache_mib = 0;
    int64_t prefix_cache_disk_mib = 0;
    int prefix_rung = 0;
    int prefix_min_tokens = 4096;
    bool prefix_lookup = true;
    bool fused_visit = true;
    std::optional<bool> canonical_given;
    std::optional<int> checkpoints_given;
};

void usage(std::ostream & out) {
    out << "kv-server: sessions with an explicit KV cache tier and hash-checked continuations\n"
           "\n"
           "  --engine fake|llama        fake: no model, no GPU (tests). llama: the real engine (default)\n"
           "  --model FILE               GGUF model, required with --engine llama\n"
           "  --data DIR                 sessions live in DIR/sessions/<id>/ (default /mnt/nvme/optimize/kv-server-data)\n"
           "  --host H  --port N         listen address (default 127.0.0.1:8080)\n"
           "  --state-moves on|off       off: never trust a moved state, always prefill again (default on)\n"
           "  --canonical-state on|off    on (default): every turn continues from a restored state, so the reply\n"
           "                             does not depend on where the state was parked; one state copy per turn.\n"
           "                             off: a live session keeps its context; above 1024 tokens a session that\n"
           "                             was parked in memory or on disk then continues slightly differently\n"
           "  --max-context-tokens N     a session never grows beyond this (default 65536)\n"
           "  --threads N                CPU threads of the model, 1..16 (default 16)\n"
           "  --kv-type f16|q8_0         type of the K and V caches (default f16); with q8_0 the fused visits are not used\n"
           "  --tensor-split A,B         share of the layers per GPU (default 0.235,0.765)\n"
           "  --ubatch N                 micro-batch of the model, 8..2048 (default 64): small = far less VRAM per\n"
           "                             context and more sessions, large = faster prompt processing. The ceiling: a\n"
           "                             context larger than 11,184,810 / N tokens (174,762 for 64) gets about\n"
           "                             2^26 / (6 x its capacity), a multiple of 8\n"
           "  --max-active N             turns that are evaluated at once, 1..64 (default 1); the others wait. With\n"
           "                             --batching off more than 1 is time slicing, not more throughput\n"
           "  --max-resident N           sessions that hold a context in VRAM at once (default 1; 0: no limit). A call that\n"
           "                             would make one more resident is refused with 409 vram_full and lists the residents\n"
           "  --empty-session-ttl-seconds N  delete a session with no messages and no state that nothing touched for N\n"
           "                             seconds (default 60; 0: never). A safety net for clients that leak sessions\n"
           "  --empty-session-min-age-ms N  an untouched session younger than this is never deleted (default 5000)\n"
           "  --checkpoints N            snapshots (164 MiB each) of the last N turn starts kept in host RAM per session\n"
           "                             (default 8; 0: none are kept), plus the compaction point, the pinned ones, and older\n"
           "                             turn starts thinned to one per power-of-two distance from the head\n"
           "  --snapshot-device on|off   also keep the newest snapshot of a context on the GPU (default on): 2 ms to take and\n"
           "                             to load instead of 100 and 37 ms\n"
           "  --checkpoint-budget-mb N   RAM for the snapshots of all sessions (default 16384); the least valuable go first\n"
           "  --checkpoint-session-share P  percent of that budget one session may hold (default 50)\n"
           "  --checkpoint-interval N    also take a checkpoint every N tokens while a prompt is processed (default 0: no)\n"
           "  --prefix-cache-mb N        host RAM for the states of shared prompt prefixes (default 0: no prefix cache). A new\n"
           "                             session whose prompt begins with a stored prefix (the declaration of the tools) loads\n"
           "                             its state and processes only the rest. One state is 164 MiB + 32 KiB per token\n"
           "  --prefix-cache-disk-mb N   disk for the same states (default 0: none); counted in the disk tier's total\n"
           "  --prefix-rung N            also keep a snapshot every N tokens of the prefix (default 0: none): a prompt that\n"
           "                             shares only the first part of a stored prefix goes back to the nearest rung\n"
           "  --prefix-min-tokens N      a prefix shorter than this is not stored (default 4096)\n"
           "  --prefix-lookup on|off     test hook: off stores prefixes and never uses them\n"
           "  --pid-file PATH            the process id is written there when the server is ready to listen, and removed at the end\n"
           "  --max-body-mb N            largest request body (default 64); beyond: 413 payload_too_large\n"
           "  --max-queue N              turns that may wait (default 64); beyond: 429 queue_full\n"
           "  --queue-timeout S          a turn that waited this long fails with 503 overloaded (default 120)\n"
           "  --prefill-chunk N          prompt tokens per evaluation while other turns wait (default 0: the micro-batch)\n"
           "  --memory-budget-mb N       serialized states in RAM (default 0: no limit); beyond: PATCH memory answers 409 memory_full\n"
           "  --disk-budget-mb N         state files (default 0: no limit); beyond: PATCH disk answers 409 disk_full\n"
           "  --shutdown-grace S         turns in flight get this long after SIGINT / SIGTERM (default 10)\n"
           "  --batching on|off          on: one context with one sequence per live session, all active turns in one\n"
           "                             evaluation (higher total throughput; a reply then depends on what shares the\n"
           "                             batch). off (default): one context per session, evaluated in turn\n"
           "  --slots N                  with --batching on: sessions that are live at once (default 4)\n"
           "  --slot-context-tokens N    with --batching on: the largest context_tokens of a session (default 16384)\n"
           "  --fused-visit on|off       off: the kernels of the fused layer visit are not used. Slower decoding (13 to 16 %),\n"
           "                             and the same tokens give the same logits whatever memory the context got (default on)\n"
           "  --vram-reserve-mb N        VRAM that stays free on every GPU when a context is created (default 512); a context\n"
           "                             that would leave less is refused with 409 vram_full\n"
           "  --kv-unified on|off        with --batching on: one pool of KV cells for all sessions (default off: one stream each)\n"
           "  --fake-step-us N           fake engine: every evaluation takes this long (test hook)\n"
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
        } else if (arg == "--canonical-state") {
            o.canonical_state = parse_switch(value(), arg);
            o.canonical_given = o.canonical_state;
        } else if (arg == "--max-active") {
            o.max_active = int(parse_int(value(), arg, 1, 64));
        } else if (arg == "--max-resident") {
            o.max_resident = int(parse_int(value(), arg, 0, 1024));
        } else if (arg == "--empty-session-ttl-seconds") {
            o.empty_session_ttl_s = int(parse_int(value(), arg, 0, 31536000));
        } else if (arg == "--empty-session-min-age-ms") {
            o.empty_session_min_age_ms = int(parse_int(value(), arg, 0, 86400000));
        } else if (arg == "--max-queue") {
            o.max_queue = int(parse_int(value(), arg, 0, 100000));
        } else if (arg == "--queue-timeout") {
            o.queue_timeout_s = int(parse_int(value(), arg, 1, 86400));
        } else if (arg == "--prefill-chunk") {
            o.prefill_chunk = int(parse_int(value(), arg, 0, 8192));
        } else if (arg == "--memory-budget-mb") {
            o.memory_budget_mib = parse_int(value(), arg, 0, int64_t(1) << 30);
        } else if (arg == "--disk-budget-mb") {
            o.disk_budget_mib = parse_int(value(), arg, 0, int64_t(1) << 30);
        } else if (arg == "--shutdown-grace") {
            o.shutdown_grace_s = int(parse_int(value(), arg, 0, 3600));
        } else if (arg == "--batching") {
            o.batching = parse_switch(value(), arg);
        } else if (arg == "--slots") {
            o.slots = int(parse_int(value(), arg, 1, 64));
        } else if (arg == "--checkpoints") {
            o.checkpoints = int(parse_int(value(), arg, 0, 64));
            o.checkpoints_given = o.checkpoints;
        } else if (arg == "--snapshot-device") {
            o.snapshot_device = parse_switch(value(), arg);
        } else if (arg == "--fake-snapshot-kib") {
            o.fake_snapshot_kib = int(parse_int(value(), arg, 0, 1 << 20));
        } else if (arg == "--checkpoint-budget-mb") {
            o.checkpoint_budget_mib = parse_int(value(), arg, 0, int64_t(1) << 30);
        } else if (arg == "--checkpoint-session-share") {
            o.checkpoint_session_share = int(parse_int(value(), arg, 1, 100));
        } else if (arg == "--checkpoint-interval") {
            o.checkpoint_interval = int(parse_int(value(), arg, 0, 1 << 20));
        } else if (arg == "--prefix-cache-mb") {
            o.prefix_cache_mib = parse_int(value(), arg, 0, int64_t(1) << 30);
        } else if (arg == "--prefix-cache-disk-mb") {
            o.prefix_cache_disk_mib = parse_int(value(), arg, 0, int64_t(1) << 30);
        } else if (arg == "--prefix-rung") {
            o.prefix_rung = int(parse_int(value(), arg, 0, 1 << 24));
        } else if (arg == "--prefix-min-tokens") {
            o.prefix_min_tokens = int(parse_int(value(), arg, 1, 1 << 24));
        } else if (arg == "--prefix-lookup") {
            o.prefix_lookup = parse_switch(value(), arg);
        } else if (arg == "--pid-file") {
            o.pid_file = value();
        } else if (arg == "--kv-type") {
            o.kv_type = value();
            if (o.kv_type != "f16" && o.kv_type != "q8_0") {
                throw std::runtime_error("--kv-type must be f16 or q8_0, got \"" + o.kv_type + "\"");
            }
        } else if (arg == "--tensor-split") {
            std::stringstream parts(value());
            std::string part;
            o.tensor_split.clear();
            while (std::getline(parts, part, ',')) {
                o.tensor_split.push_back(std::stof(part));
            }
        } else if (arg == "--max-body-mb") {
            o.max_body_mib = int(parse_int(value(), arg, 1, 4096));
        } else if (arg == "--fused-visit") {
            o.fused_visit = parse_switch(value(), arg);
        } else if (arg == "--vram-reserve-mb") {
            o.vram_reserve_mib = int(parse_int(value(), arg, 0, 1 << 20));
        } else if (arg == "--kv-unified") {
            o.kv_unified = parse_switch(value(), arg);
        } else if (arg == "--slot-context-tokens") {
            o.slot_context_tokens = uint32_t(parse_int(value(), arg, 1024, 1 << 24));
        } else if (arg == "--fake-step-us") {
            o.fake_step_us = int(parse_int(value(), arg, 0, 10000000));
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
        cfg.step_us = uint32_t(o.fake_step_us);
        cfg.snapshot_pad_bytes = size_t(o.fake_snapshot_kib) << 10;
        cfg.snapshot_device = o.snapshot_device;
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
    cfg.kv_type = o.kv_type;
    if (!o.tensor_split.empty()) {
        cfg.tensor_split = o.tensor_split;
    }
    cfg.max_context_tokens = o.max_context_tokens;
    cfg.debug_logits_dir = o.debug_logits;
    cfg.debug_feed = o.debug_feed;
    cfg.verify_state = o.verify_state;
    cfg.snapshot_device = o.snapshot_device;
    cfg.batching = o.batching;
    cfg.slots = uint32_t(o.slots);
    cfg.slot_context_tokens = o.slot_context_tokens;
    cfg.kv_unified = o.kv_unified;
    cfg.vram_reserve_bytes = size_t(o.vram_reserve_mib) << 20;
    if (!o.fused_visit) {
        // The CUDA backend reads the list of the fusions to leave out from the environment, at its first evaluation.
        const char * set = std::getenv("GGML_CUDA_FUSION_DISABLE");
        const std::string list = set && *set ? std::string(set) + ",visit" : "visit";
        setenv("GGML_CUDA_FUSION_DISABLE", list.c_str(), 1);
    }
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
    // In one batch a reply depends on what shares the batch, whatever the state came from: the round
    // trip of the state per turn buys nothing there, unless it is asked for.
    cfg.canonical_state = o.batching ? o.canonical_given.value_or(false) : o.canonical_state;
    cfg.limits.max_context_tokens = std::min(o.max_context_tokens, engine->max_context_tokens());
    cfg.max_active = size_t(o.max_active);
    cfg.max_resident = size_t(o.max_resident);
    cfg.empty_session_ttl_s = double(o.empty_session_ttl_s);
    cfg.empty_session_min_age_s = double(o.empty_session_min_age_ms) / 1000.0;
    cfg.max_queue = size_t(o.max_queue);
    cfg.queue_timeout_s = double(o.queue_timeout_s);
    cfg.prefill_chunk = uint32_t(o.prefill_chunk);
    cfg.memory_budget = uint64_t(o.memory_budget_mib) << 20;
    cfg.disk_budget = uint64_t(o.disk_budget_mib) << 20;
    cfg.shutdown_grace_s = double(o.shutdown_grace_s);
    // snapshots of a sequence of the shared context (--batching on) have not been verified on the model: off unless asked for
    cfg.checkpoints_per_session = size_t(o.batching ? o.checkpoints_given.value_or(0) : o.checkpoints);
    cfg.checkpoint_budget = uint64_t(o.checkpoint_budget_mib) << 20;
    cfg.checkpoint_interval = uint32_t(o.checkpoint_interval);
    cfg.checkpoint_session_share = uint32_t(o.checkpoint_session_share);
    if (!o.batching) {   // the states of a sequence of the shared context are not verified
        cfg.prefix_cache.dir = o.data / "prefix";
        cfg.prefix_cache.ram_budget = uint64_t(o.prefix_cache_mib) << 20;
        cfg.prefix_cache.disk_budget = uint64_t(o.prefix_cache_disk_mib) << 20;
        cfg.prefix_cache.rung = uint32_t(o.prefix_rung);
        cfg.prefix_cache.min_tokens = uint32_t(o.prefix_min_tokens);
        cfg.prefix_cache.lookup = o.prefix_lookup;
    }
    Service service(*engine, store, cfg);
    service.open();

    HttpConfig http_config;
    http_config.host = o.host;
    http_config.port = o.port;
    http_config.max_body_bytes = size_t(o.max_body_mib) << 20;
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
            log_line("received signal " + std::to_string(g_signal) + ": stopping (new turns are refused, turns in flight get " +
                     std::to_string(o.shutdown_grace_s) + " s)");
            service.begin_shutdown();
            // The HTTP library ends every stream when it stops: the turns in flight end first. After the
            // grace period the service cuts them, and they end with what they have.
            const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(o.shutdown_grace_s + 30);
            while (service.turns_in_flight() > 0 && std::chrono::steady_clock::now() < give_up) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));   // the last events of the streams leave
            http.stop();
        }
    });
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    log_line("engine " + engine->tag() + ", " + std::to_string(service.session_count()) + " session(s) loaded, state moves " +
             (cfg.state_moves ? "on" : "off") + ", canonical state " + (cfg.canonical_state ? "on" : "off") + ", max active " + std::to_string(cfg.max_active) +
             ", max resident " + std::to_string(cfg.max_resident) + ", empty session ttl " + std::to_string(o.empty_session_ttl_s) + " s, max context " + std::to_string(cfg.limits.max_context_tokens) + " tokens");
    if (!o.pid_file.empty()) {
        const std::string pid = std::to_string(getpid()) + "\n";
        write_file_atomic(o.pid_file, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(pid.data()), pid.size()));
    }
    const bool served = http.run();
    serving_done = true;
    if (!o.pid_file.empty()) {
        remove_file_if_exists(o.pid_file);
    }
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
