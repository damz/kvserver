// sched_bench.cpp - library-level throughput of the three ways to decode several sessions at once:
//
//   rr       one context per session, one thread, one token of each session in turn
//   threads  one context per session, one thread per session
//   batch    one context with one sequence per session, one evaluation per step for all of them
//
//   kv-sched-bench --model FILE --mode rr|threads|batch --streams N --depth D [--tokens T] [--ubatch U]
//                  [--text FILE]
//
// Every stream is prefilled with D tokens of the text (stream i starts at token i * 997), then decodes
// T tokens greedily. One JSON object on stdout: prefill and decode rates and the first tokens of every
// stream, so that two modes can be compared for token identity.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "llama.h"

namespace {

struct Options {
    std::string model;
    std::string mode = "rr";
    std::string text = "/home/damz/Optimize/bench/ppl-text.txt";
    int streams = 1;
    int depth = 4096;
    int tokens = 64;
    int ubatch = 64;
    int batch = 2048;
    int swa_full = 0;   // 1: the sliding-window cache keeps every token (the library default)
    int kv_unified = 0;
    int threads = 16;
    int random = 0;     // 1: random tokens and no read of the logits, as llama-bench does
    int fa = -1;        // flash attention: -1 auto, 0 off, 1 on
    int warm = 0;       // before the streams: a context of the same size holds this many other tokens, decodes 16, and is freed
    int ctx = 0;        // tokens of context per stream (0: depth + tokens + 1024, rounded up to 256)
    int stagger = 0;    // stream i holds depth - i * stagger tokens
    int seqs = 0;       // mode batch: sequences of the shared context (0: one per stream); the others stay empty
    int extra_at = -1;  // mode rr: after this many decode steps another context is created (and never used)
};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

[[noreturn]] void die(const std::string & why) {
    std::fprintf(stderr, "kv-sched-bench: %s\n", why.c_str());
    std::exit(1);
}

Options parse(int argc, char ** argv) {
    Options o;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const std::string v = argv[i + 1];
        if (k == "--model") o.model = v;
        else if (k == "--mode") o.mode = v;
        else if (k == "--text") o.text = v;
        else if (k == "--streams") o.streams = std::stoi(v);
        else if (k == "--depth") o.depth = std::stoi(v);
        else if (k == "--tokens") o.tokens = std::stoi(v);
        else if (k == "--ubatch") o.ubatch = std::stoi(v);
        else if (k == "--batch") o.batch = std::stoi(v);
        else if (k == "--swa-full") o.swa_full = std::stoi(v);
        else if (k == "--kv-unified") o.kv_unified = std::stoi(v);
        else if (k == "--threads") o.threads = std::stoi(v);
        else if (k == "--random") o.random = std::stoi(v);
        else if (k == "--fa") o.fa = std::stoi(v);
        else if (k == "--extra-at") o.extra_at = std::stoi(v);
        else if (k == "--stagger") o.stagger = std::stoi(v);
        else if (k == "--ctx") o.ctx = std::stoi(v);
        else if (k == "--warm") o.warm = std::stoi(v);
        else if (k == "--seqs") o.seqs = std::stoi(v);
        else die("unknown option " + k);
    }
    if (o.model.empty() || (o.mode != "rr" && o.mode != "threads" && o.mode != "batch") || o.streams < 1) {
        die("usage: --model FILE --mode rr|threads|batch --streams N --depth D [--tokens T] [--ubatch U]");
    }
    return o;
}

struct Stream {
    llama_context * ctx = nullptr;   // shared by every stream in mode batch
    llama_batch_ext * batch = nullptr;
    llama_seq_id seq = 0;
    std::vector<llama_token> prompt;
    std::vector<llama_token> out;
    llama_pos pos = 0;
    llama_token last = 0;
    std::vector<double> sums;   // per decode step: a weighted sum of the logits, to compare two runs
};

llama_token argmax(const float * logits, int32_t n_vocab) {
    return llama_token(std::max_element(logits, logits + n_vocab) - logits);
}

void add(llama_batch_ext * batch, llama_seq_id seq, llama_token token, llama_pos pos, bool logits, int32_t * idx_out = nullptr) {
    const int32_t idx = llama_batch_ext_add_token(batch, seq, token);
    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) || !llama_batch_ext_set_output_logits(batch, idx, logits)) {
        die("cannot build the batch");
    }
    if (idx_out) {
        *idx_out = idx;
    }
}

void process(llama_context * ctx, llama_batch_ext * batch) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        die("llama_process failed");
    }
}

// the prompt of one stream, in chunks of n_batch; the logits of its last token are kept
void prefill(Stream & s, int n_batch, int32_t n_vocab) {
    const size_t n = s.prompt.size();
    for (size_t i = 0; i < n;) {
        const size_t k = std::min(n - i, size_t(n_batch));
        llama_batch_ext_clear(s.batch);
        for (size_t j = 0; j < k; j++) {
            add(s.batch, s.seq, s.prompt[i + j], llama_pos(i + j), i + j + 1 == n);
        }
        process(s.ctx, s.batch);
        i += k;
    }
    s.pos = llama_pos(n);
    s.last = argmax(llama_get_logits_ith(s.ctx, -1), n_vocab);
    s.out.push_back(s.last);
}

void step_alone(Stream & s, int32_t n_vocab, bool random) {
    llama_batch_ext_clear(s.batch);
    add(s.batch, s.seq, s.last, s.pos, true);
    process(s.ctx, s.batch);
    s.pos += 1;
    if (random) {
        llama_synchronize(s.ctx);
        s.last = llama_token(std::rand() % n_vocab);
    } else {
        const float * logits = llama_get_logits_ith(s.ctx, -1);
        double sum = 0.0;
        for (int32_t i = 0; i < n_vocab; i++) {
            sum += double(logits[i]) * double(i % 7 + 1);
        }
        s.sums.push_back(sum);
        s.last = argmax(logits, n_vocab);
    }
    s.out.push_back(s.last);
}

}   // namespace

int main(int argc, char ** argv) {
    const Options o = parse(argc, argv);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    std::vector<float> split(llama_max_devices(), 0.0f);
    split[0] = 0.235f;
    split[1] = 0.765f;
    mp.tensor_split = split.data();
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!model) {
        die("the model could not be loaded");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::ifstream in(o.text);
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    std::vector<llama_token> all(text.size() + 8);
    const int32_t n_all = llama_tokenize(vocab, text.data(), int32_t(text.size()), all.data(), int32_t(all.size()), true, false);
    if (n_all < o.depth + 997 * o.streams) {
        die("the text is too short for this depth");
    }
    all.resize(size_t(n_all));

    const bool shared = o.mode == "batch";
    const uint32_t per_stream = o.ctx > 0 ? uint32_t(o.ctx) : uint32_t((o.depth + o.tokens + 1024 + 255) / 256 * 256);
    const auto make = [&](uint32_t n_ctx, uint32_t n_seq) {
        llama_context_params p = llama_context_default_params();
        p.n_ctx = n_ctx;
        p.n_batch = uint32_t(std::max(o.batch, o.ubatch));
        p.n_ubatch = uint32_t(o.ubatch);
        p.n_seq_max = n_seq;
        p.n_threads = o.threads;
        p.n_threads_batch = o.threads;
        p.flash_attn_type = llama_flash_attn_type(o.fa);
        p.type_k = GGML_TYPE_F16;
        p.type_v = GGML_TYPE_F16;
        p.offload_kqv = true;
        p.swa_full = o.swa_full != 0;
        p.kv_unified = o.kv_unified != 0;
        p.no_perf = false;
        llama_context * ctx = llama_init_from_model(model, p);
        if (!ctx) {
            die("the context could not be created");
        }
        return ctx;
    };

    if (o.warm > 0) {
        // the memory of this context is free again when the streams are created: they can get it, with its contents
        Stream w;
        w.ctx = make(per_stream, 1);
        w.batch = llama_batch_ext_init(w.ctx);
        w.prompt.assign(all.begin() + 2991, all.begin() + 2991 + o.warm);
        prefill(w, std::max(o.batch, o.ubatch), n_vocab);
        for (int k = 0; k < 16; k++) {
            step_alone(w, n_vocab, false);
        }
        llama_synchronize(w.ctx);
        llama_batch_ext_free(w.batch);
        llama_free(w.ctx);
    }

    std::vector<Stream> streams(size_t(o.streams));
    const uint32_t n_seq = uint32_t(std::max(o.seqs, o.streams));
    llama_context * common = shared ? make(per_stream * n_seq, n_seq) : nullptr;
    llama_batch_ext * common_batch = shared ? llama_batch_ext_init(common) : nullptr;
    for (int i = 0; i < o.streams; i++) {
        Stream & s = streams[size_t(i)];
        s.ctx = shared ? common : make(per_stream, 1);
        s.batch = shared ? common_batch : llama_batch_ext_init(s.ctx);
        s.seq = shared ? i : 0;
        s.prompt.assign(all.begin() + 997 * i, all.begin() + 997 * i + o.depth - i * o.stagger);
    }

    // prefill, one stream after the other
    const double t0 = now();
    for (Stream & s : streams) {
        prefill(s, std::max(o.batch, o.ubatch), n_vocab);
        llama_synchronize(s.ctx);
    }
    const double t_prefill = now() - t0;

    // decode
    const int steps = o.tokens - 1;
    const double t1 = now();
    llama_context * extra = nullptr;
    double t_extra = 0.0;
    if (o.mode == "rr") {
        for (int k = 0; k < steps; k++) {
            if (k == o.extra_at) {
                extra = make(per_stream, 1);
                t_extra = now() - t1;
            }
            for (Stream & s : streams) {
                step_alone(s, n_vocab, o.random != 0);
            }
        }
    } else if (o.mode == "threads") {
        std::vector<std::thread> workers;
        for (Stream & s : streams) {
            workers.emplace_back([&s, steps, n_vocab] {
                for (int k = 0; k < steps; k++) {
                    step_alone(s, n_vocab, false);
                }
            });
        }
        for (std::thread & w : workers) {
            w.join();
        }
    } else {
        std::vector<int32_t> idx(streams.size());
        for (int k = 0; k < steps; k++) {
            llama_batch_ext_clear(common_batch);
            for (size_t i = 0; i < streams.size(); i++) {
                add(common_batch, streams[i].seq, streams[i].last, streams[i].pos, true, &idx[i]);
            }
            process(common, common_batch);
            for (size_t i = 0; i < streams.size(); i++) {
                Stream & s = streams[i];
                s.pos += 1;
                s.last = argmax(llama_get_logits_ith(common, idx[i]), n_vocab);
                s.out.push_back(s.last);
            }
        }
    }
    const double t_decode = now() - t1;

    const double aggregate = double(steps) * o.streams / t_decode;
    std::printf("{\"mode\":\"%s\",\"streams\":%d,\"depth\":%d,\"tokens\":%d,\"ubatch\":%d,\"swa_full\":%d,\"kv_unified\":%d,\"threads\":%d,\"random\":%d,\"fa\":%d,\"n_ctx_per_stream\":%u,"
                "\"prefill_tok_s\":%.1f,\"decode_aggregate_tok_s\":%.2f,\"decode_per_stream_tok_s\":%.2f,\"first_tokens\":[",
                o.mode.c_str(), o.streams, o.depth, o.tokens, o.ubatch, o.swa_full, o.kv_unified, o.threads, o.random, o.fa, per_stream, double(o.depth) * o.streams / t_prefill,
                aggregate, aggregate / o.streams);
    for (size_t i = 0; i < streams.size(); i++) {
        std::printf("%s[", i ? "," : "");
        for (size_t j = 0; j < streams[i].out.size() && j < 32; j++) {
            std::printf("%s%d", j ? "," : "", streams[i].out[j]);
        }
        std::printf("]");
    }
    std::printf("],\"extra_at\":%d,\"seconds_before_extra\":%.3f,\"logit_sums\":[", o.extra_at, t_extra);
    for (size_t j = 0; j < streams[0].sums.size(); j++) {
        std::printf("%s%.6f", j ? "," : "", streams[0].sums[j]);
    }
    std::printf("],\"graphs_reused\":%d}\n", llama_perf_context(streams[0].ctx).n_reused);
    if (extra) {
        llama_free(extra);
    }
    std::fflush(stdout);

    for (Stream & s : streams) {
        if (!shared) {
            llama_batch_ext_free(s.batch);
            llama_free(s.ctx);
        }
    }
    if (shared) {
        llama_batch_ext_free(common_batch);
        llama_free(common);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
