// test_framework.h - a minimal test harness: no dependencies, one binary, one line per test.
// A test is a function registered with KV_TEST; it stops at its first failed check.
#pragma once

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <unistd.h>

#include "etag.h"   // Json, Sha256State
#include "util.h"

namespace kvtest {

struct CheckFailure : std::exception {};

inline int & checks() { static int n = 0; return n; }
inline int & failed_tests() { static int n = 0; return n; }
inline std::string & current() { static thread_local std::string name; return name; }

[[noreturn]] inline void fail(const char * file, int line, const std::string & what) {
    std::cout << "    FAIL " << current() << " (" << file << ":" << line << "): " << what << "\n";
    throw CheckFailure();
}

// Text for messages (never used for JSON on the server side; this file is test code only). The
// declarations come first so that each definition sees every overload.
template <typename T> std::string str(const T & value);
template <typename T> std::string str(const std::vector<T> & value);
template <typename A, typename B> std::string str(const std::pair<A, B> & value);
template <typename T> std::string str(const std::optional<T> & value);

template <typename T> std::string str(const T & value) { return std::to_string(value); }
inline std::string str(const std::string & value) { return "\"" + value + "\""; }
inline std::string str(std::string_view value) { return "\"" + std::string(value) + "\""; }
inline std::string str(const char * value) { return value ? "\"" + std::string(value) + "\"" : "null"; }
inline std::string str(bool value) { return value ? "true" : "false"; }
inline std::string str(const kv::Json & value) { return value.dump(); }
inline std::string str(const kv::Sha256State & value) { return kv::to_hex(kv::serialize_sha256_state(value)); }
template <typename T> std::string str(const std::vector<T> & value) {
    std::string out = "[";
    for (size_t i = 0; i < value.size(); i++) {
        out += (i ? ", " : "") + str(value[i]);
    }
    return out + "]";
}
template <typename T> std::string str(const std::optional<T> & value) { return value ? str(*value) : std::string("nullopt"); }
template <typename A, typename B> std::string str(const std::pair<A, B> & value) { return "(" + str(value.first) + ", " + str(value.second) + ")"; }

inline void check(bool ok, const char * what, const char * file, int line) {
    ++checks();
    if (!ok) {
        fail(file, line, what);
    }
}

// equality for KV_CHECK_EQ: integers of different signedness compare by value (2 and 2u), all else with ==
template <typename A, typename B> bool equal(const A & a, const B & b) {
    if constexpr (std::is_integral_v<A> && std::is_integral_v<B>) {
        return std::cmp_equal(+a, +b);   // unary + turns bool and char into int
    } else {
        return a == b;
    }
}

template <typename A, typename B> void check_eq(const A & a, const B & b, const char * what, const char * file, int line) {
    ++checks();
    if (!equal(a, b)) {
        fail(file, line, std::string(what) + ": left " + str(a) + ", right " + str(b));
    }
}

struct Test {
    const char * name;
    std::function<void()> run;
};

inline std::vector<Test> & tests() { static std::vector<Test> all; return all; }
inline int register_test(const char * name, std::function<void()> run) {
    tests().push_back(Test{name, std::move(run)});
    return 0;
}

// A directory under /tmp that removes itself.
struct TempDir {
    std::string path;
    explicit TempDir(const std::string & tag) {
        static int counter = 0;
        path = "/tmp/damz-kvserver-tests/" + std::to_string(::getpid()) + "-" + std::to_string(++counter) + "-" + tag;
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    kv::fs::path operator/(std::string_view name) const { return kv::fs::path(path) / name; }
};

// Deterministic pseudo-random numbers for test inputs.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545F4914F6CDD1Dull;
    }
    size_t below(size_t n) { return n ? size_t(next() % n) : 0; }
};

// A random JSON value: objects, arrays, strings (ASCII, control characters, non-ASCII), integers, booleans, null.
inline kv::Json random_json(Rng & rng, int depth) {
    switch (int(rng.below(depth > 0 ? 7 : 5))) {
        case 0: return nullptr;
        case 1: return rng.below(2) != 0;
        case 2: return int64_t(rng.next() % 100000) - 50000;
        default: break;
    }
    if (depth > 0 && rng.below(3) == 0) {
        kv::Json out = kv::Json::array();
        const size_t n = rng.below(4);
        for (size_t i = 0; i < n; i++) {
            out.push_back(random_json(rng, depth - 1));
        }
        return out;
    }
    std::string text;
    const size_t n = rng.below(12);
    for (size_t i = 0; i < n; i++) {
        static const std::string pieces[] = {"a", "Z", "\"", "\\", "\n", "\t", "\x01", "\x7f", "\xc3\xa9", "\xe2\x82\xac", "\xf0\x9f\x98\x80", " ", "/", ",", "{"};
        text += pieces[rng.below(12)];
    }
    return text;
}

// A random message-shaped JSON object with random extra members.
inline kv::Json random_message(Rng & rng) {
    static const char * roles[] = {"system", "user", "assistant"};
    kv::Json m = kv::Json::object();
    m["role"] = roles[rng.below(3)];
    m["content"] = random_json(rng, 0);
    const size_t extra = rng.below(4);
    for (size_t i = 0; i < extra; i++) {
        std::string key = "x_";
        key += char('a' + int(rng.below(26)));
        m[key] = random_json(rng, 2);
    }
    return m;
}

}   // namespace kvtest

#define KV_CHECK(condition) ::kvtest::check(bool(condition), #condition, __FILE__, __LINE__)
#define KV_CHECK_EQ(a, b) ::kvtest::check_eq((a), (b), #a " == " #b, __FILE__, __LINE__)

#define KV_TEST(name)                                        \
    static void name();                                      \
    [[maybe_unused]] static const int name##_registered = ::kvtest::register_test(#name, name); \
    static void name()
