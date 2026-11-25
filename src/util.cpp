#include "util.h"

#include <openssl/evp.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <tuple>
#include <stdexcept>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace kv {

namespace {

constexpr std::array<uint32_t, 8> kInitial = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

constexpr std::array<uint32_t, 64> kRound = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void put_u64(std::array<uint8_t, kSha256StateBytes> & out, size_t at, uint64_t v) {
    for (size_t i = 0; i < 8; i++) {
        out[at + i] = uint8_t(v >> (56 - 8 * i));
    }
}

uint64_t get_u64(const std::array<uint8_t, kSha256StateBytes> & in, size_t at) {
    uint64_t v = 0;
    for (size_t i = 0; i < 8; i++) {
        v = (v << 8) | in[at + i];
    }
    return v;
}

std::string describe(const std::string & what, const fs::path & path) {
    return what + " \"" + path.string() + "\": " + std::strerror(errno);
}

// A file descriptor that closes itself.
class Fd {
public:
    explicit Fd(int fd) : fd_(fd) {}
    ~Fd() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    Fd(const Fd &) = delete;
    Fd & operator=(const Fd &) = delete;
    int get() const { return fd_; }
private:
    int fd_;
};

// OpenSSL digest in RAII form (the EVP context is heap-allocated by the library).
class EvpDigest {
public:
    EvpDigest() : ctx_(EVP_MD_CTX_new()) {
        if (!ctx_ || EVP_DigestInit_ex(ctx_.get(), EVP_sha256(), nullptr) != 1) {
            throw std::runtime_error("sha256: cannot initialise OpenSSL EVP");
        }
    }
    void update(const void * data, size_t len) {
        if (len && EVP_DigestUpdate(ctx_.get(), data, len) != 1) {
            throw std::runtime_error("sha256: OpenSSL update failed");
        }
    }
    Digest finish() {
        Digest d{};
        unsigned int n = 0;
        if (EVP_DigestFinal_ex(ctx_.get(), d.data(), &n) != 1 || n != d.size()) {
            throw std::runtime_error("sha256: OpenSSL final failed");
        }
        return d;
    }
private:
    struct Free {
        void operator()(EVP_MD_CTX * c) const { EVP_MD_CTX_free(c); }
    };
    std::unique_ptr<EVP_MD_CTX, Free> ctx_;
};

}   // namespace

// ---- SHA-256 ---------------------------------------------------------------------------------

Sha256::Sha256() {
    std::copy(kInitial.begin(), kInitial.end(), st_.h.begin());
}

Sha256::Sha256(const Sha256State & state) : st_(state) {}

void Sha256::transform(const uint8_t * p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st_.h[0], b = st_.h[1], c = st_.h[2], d = st_.h[3];
    uint32_t e = st_.h[4], f = st_.h[5], g = st_.h[6], h = st_.h[7];
    for (int i = 0; i < 64; i++) {
        const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + s1 + ch + kRound[size_t(i)] + w[size_t(i)];
        const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    st_.h[0] += a;
    st_.h[1] += b;
    st_.h[2] += c;
    st_.h[3] += d;
    st_.h[4] += e;
    st_.h[5] += f;
    st_.h[6] += g;
    st_.h[7] += h;
}

void Sha256::update(std::span<const uint8_t> data) {
    const uint8_t * p = data.data();
    size_t n = data.size();
    st_.total += n;
    if (st_.block_len > 0) {
        const size_t take = std::min(n, size_t(64 - st_.block_len));
        if (take > 0) {   // an empty span may have a null data pointer: memcpy must not see it
            std::memcpy(st_.block.data() + st_.block_len, p, take);
        }
        st_.block_len = uint8_t(st_.block_len + take);
        p += take;
        n -= take;
        if (st_.block_len == 64) {
            transform(st_.block.data());
            st_.block_len = 0;
        }
    }
    while (n >= 64) {
        transform(p);
        p += 64;
        n -= 64;
    }
    if (n > 0) {
        std::memcpy(st_.block.data(), p, n);
        st_.block_len = uint8_t(n);
    }
}

void Sha256::update(std::string_view text) {
    update(std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(text.data()), text.size()));
}

Digest Sha256::digest() const {
    Sha256 fin(*this);
    // padding: 0x80, zeros up to byte 56 of the block, then the bit length as a 64-bit big-endian integer.
    // The count is taken modulo 64 in the mathematical sense: for block_len in 56..63 the 0x80 ends up
    // in a block of its own, (C++ % of a negative number would not do that).
    static constexpr std::array<uint8_t, 64> zeros{};
    const uint8_t one = 0x80;
    fin.update(std::span<const uint8_t>(&one, 1));
    fin.update(std::span<const uint8_t>(zeros).first((55 + 64 - size_t(st_.block_len)) % 64));
    std::array<uint8_t, 8> len{};
    const uint64_t bits = st_.total * 8;
    for (size_t i = 0; i < 8; i++) {
        len[i] = uint8_t(bits >> (56 - 8 * i));
    }
    fin.update(len);
    Digest d{};
    for (size_t i = 0; i < 8; i++) {
        for (size_t b = 0; b < 4; b++) {
            d[4 * i + b] = uint8_t(fin.st_.h[i] >> (24 - 8 * b));
        }
    }
    return d;
}

std::array<uint8_t, kSha256StateBytes> serialize_sha256_state(const Sha256State & state) {
    std::array<uint8_t, kSha256StateBytes> out{};
    for (size_t i = 0; i < 8; i++) {
        const uint32_t v = state.h[i];
        for (size_t b = 0; b < 4; b++) {
            out[4 * i + b] = uint8_t(v >> (24 - 8 * b));
        }
    }
    std::copy(state.block.begin(), state.block.end(), out.begin() + 32);
    out[96] = state.block_len;
    put_u64(out, 104, state.total);
    return out;
}

std::optional<Sha256State> deserialize_sha256_state(std::span<const uint8_t> bytes) {
    if (bytes.size() != kSha256StateBytes) {
        return std::nullopt;
    }
    std::array<uint8_t, kSha256StateBytes> in{};
    std::copy(bytes.begin(), bytes.end(), in.begin());
    if (in[96] > 63) {
        return std::nullopt;
    }
    for (size_t i = 97; i < 104; i++) {
        if (in[i] != 0) {
            return std::nullopt;
        }
    }
    Sha256State st;
    for (size_t i = 0; i < 8; i++) {
        st.h[i] = (uint32_t(in[4 * i]) << 24) | (uint32_t(in[4 * i + 1]) << 16) | (uint32_t(in[4 * i + 2]) << 8) | uint32_t(in[4 * i + 3]);
    }
    std::copy(in.begin() + 32, in.begin() + 96, st.block.begin());
    st.block_len = in[96];
    st.total = get_u64(in, 104);
    return st;
}

Digest sha256(std::span<const uint8_t> data) {
    EvpDigest d;
    d.update(data.data(), data.size());
    return d.finish();
}

std::optional<Digest> sha256_file(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return std::nullopt;
    }
    try {
        EvpDigest d;
        std::vector<char> buf(1 << 20);
        while (in.read(buf.data(), buf.size()) || in.gcount() > 0) {
            d.update(buf.data(), size_t(in.gcount()));
        }
        if (in.bad()) {
            return std::nullopt;
        }
        return d.finish();
    } catch (const std::runtime_error &) {
        return std::nullopt;
    }
}

std::string to_hex(std::span<const uint8_t> bytes) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const uint8_t b : bytes) {
        out += digits[b >> 4];
        out += digits[b & 15];
    }
    return out;
}

// ---- encodings -------------------------------------------------------------------------------

std::string base64_encode(std::span<const uint8_t> bytes) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    size_t i = 0;
    while (i + 3 <= bytes.size()) {
        const uint32_t v = (uint32_t(bytes[i]) << 16) | (uint32_t(bytes[i + 1]) << 8) | bytes[i + 2];
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += alphabet[(v >> 6) & 63];
        out += alphabet[v & 63];
        i += 3;
    }
    const size_t rest = bytes.size() - i;
    if (rest == 1) {
        const uint32_t v = uint32_t(bytes[i]) << 16;
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += "==";
    } else if (rest == 2) {
        const uint32_t v = (uint32_t(bytes[i]) << 16) | (uint32_t(bytes[i + 1]) << 8);
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += alphabet[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

std::optional<std::vector<uint8_t>> base64_decode(std::string_view text) {
    auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    if (text.size() % 4 != 0) {
        return std::nullopt;
    }
    // the data part ends at the first padding character
    const size_t pad = text.find('=');
    const size_t data_len = pad == std::string_view::npos ? text.size() : pad;
    if (data_len % 4 == 1) {
        return std::nullopt;
    }
    const size_t expected_pad = (4 - data_len % 4) % 4;
    if (text.size() != data_len + expected_pad) {
        return std::nullopt;   // padding must fill the rest of the last group
    }
    for (size_t i = data_len; i < text.size(); i++) {
        if (text[i] != '=') {
            return std::nullopt;
        }
    }
    std::vector<uint8_t> out;
    out.reserve(text.size() / 4 * 3);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < data_len; i++) {
        const int v = value(text[i]);
        if (v < 0) {
            return std::nullopt;
        }
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits == 24) {
            out.push_back(uint8_t(acc >> 16));
            out.push_back(uint8_t(acc >> 8));
            out.push_back(uint8_t(acc));
            acc = 0;
            bits = 0;
        }
    }
    if (bits == 12) {
        if (acc & 0xF) {
            return std::nullopt;   // non-zero trailing bits
        }
        out.push_back(uint8_t(acc >> 4));
    } else if (bits == 18) {
        if (acc & 0x3) {
            return std::nullopt;
        }
        out.push_back(uint8_t(acc >> 10));
        out.push_back(uint8_t(acc >> 2));
    }
    return out;
}

bool utf8_valid(std::string_view text) {
    const auto * p = reinterpret_cast<const unsigned char *>(text.data());
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = p[i];
        if (c < 0x80) {
            i += 1;
            continue;
        }
        int len;
        uint32_t cp;
        if (c >= 0xC2 && c <= 0xDF) {
            len = 2;
            cp = c & 0x1F;
        } else if (c >= 0xE0 && c <= 0xEF) {
            len = 3;
            cp = c & 0x0F;
        } else if (c >= 0xF0 && c <= 0xF4) {
            len = 4;
            cp = c & 0x07;
        } else {
            return false;   // continuation byte, overlong lead (C0, C1) or out of range (F5..FF)
        }
        if (i + size_t(len) > text.size()) {
            return false;
        }
        for (int k = 1; k < len; k++) {
            const unsigned char cc = p[i + size_t(k)];
            if ((cc & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        const bool overlong = (len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000);
        const bool surrogate = cp >= 0xD800 && cp <= 0xDFFF;
        if (overlong || surrogate || cp > 0x10FFFF) {
            return false;
        }
        i += size_t(len);
    }
    return true;
}

// FNV-1a over the (token, position) pairs of an evaluation, for the evaluation log
uint64_t feed_digest(const int32_t * tokens, size_t n, int64_t pos0) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        for (const uint64_t v : {uint64_t(uint32_t(tokens[i])), uint64_t(int64_t(pos0 + int64_t(i)))}) {
            h = (h ^ (v & 0xFF)) * 1099511628211ull;
            h = (h ^ ((v >> 8) & 0xFF)) * 1099511628211ull;
            h = (h ^ ((v >> 16) & 0xFF)) * 1099511628211ull;
            h = (h ^ ((v >> 24) & 0xFF)) * 1099511628211ull;
            h = (h ^ ((v >> 32) & 0xFF)) * 1099511628211ull;
        }
    }
    return h;
}

// "token@position" for every token when there are few, otherwise the first eight, the last four and the digest
std::string feed_list(const int32_t * tokens, size_t n, int64_t pos0) {
    std::string out;
    const auto one = [&](size_t i) { out += (out.empty() ? "" : " ") + std::to_string(tokens[i]) + "@" + std::to_string(pos0 + int64_t(i)); };
    if (n <= 64) {
        for (size_t i = 0; i < n; i++) {
            one(i);
        }
        return out;
    }
    for (size_t i = 0; i < 8; i++) {
        one(i);
    }
    out += " ...";
    for (size_t i = n - 4; i < n; i++) {
        one(i);
    }
    return out + " digest=" + std::to_string(feed_digest(tokens, n, pos0));
}

// ---- time and ids ----------------------------------------------------------------------------

std::string now_rfc3339() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t t = system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_r(&t, &tm);
    const auto two = [](int v) {
        std::string s = std::to_string(v);
        if (s.size() < 2) {
            s.insert(0, 2 - s.size(), '0');
        }
        return s;
    };
    const auto three = [](int v) {
        std::string s = std::to_string(v);
        if (s.size() < 3) {
            s.insert(0, 3 - s.size(), '0');
        }
        return s;
    };
    return std::to_string(tm.tm_year + 1900) + "-" + two(tm.tm_mon + 1) + "-" + two(tm.tm_mday) + "T" + two(tm.tm_hour) + ":" +
           two(tm.tm_min) + ":" + two(tm.tm_sec) + "." + three(int(ms.count())) + "Z";
}

std::string random_id() {
    std::array<uint8_t, 16> bytes{};
    size_t got = 0;
    while (got < bytes.size()) {
        const ssize_t n = ::getrandom(bytes.data() + got, bytes.size() - got, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("getrandom: ") + std::strerror(errno));
        }
        got += size_t(n);
    }
    return to_hex(bytes);
}

void log_line(const std::string & line) {
    static std::mutex mutex;
    const std::string full = now_rfc3339() + " " + line + "\n";
    const std::scoped_lock lk(mutex);
    std::ignore = ::write(STDERR_FILENO, full.data(), full.size());
}

// ---- files -----------------------------------------------------------------------------------

namespace {

void write_all(int fd, std::span<const uint8_t> data, const fs::path & path) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(describe("cannot write", path));
        }
        off += size_t(n);
    }
}

}   // namespace

void write_file_atomic(const fs::path & path, std::span<const uint8_t> data) {
    const fs::path dir = path.parent_path();
    const fs::path tmp = dir / (path.filename().string() + ".tmp." + std::to_string(::getpid()));
    Fd out(::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0644));
    if (out.get() < 0) {
        throw std::runtime_error(describe("cannot create", tmp));
    }
    try {
        write_all(out.get(), data, tmp);
        if (::fsync(out.get()) != 0) {
            throw std::runtime_error(describe("cannot fsync", tmp));
        }
    } catch (...) {
        ::unlink(tmp.c_str());
        throw;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        const std::string msg = describe("cannot rename", path);
        ::unlink(tmp.c_str());
        throw std::runtime_error(msg);
    }
    fsync_dir(dir);
}

void fsync_dir(const fs::path & dir) {
    Fd d(::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (d.get() >= 0) {
        ::fsync(d.get());
    }
}

std::vector<uint8_t> read_file(const fs::path & path) {
    Fd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.get() < 0) {
        throw std::runtime_error(describe("cannot open", path));
    }
    struct stat st {};
    if (::fstat(fd.get(), &st) != 0) {
        throw std::runtime_error(describe("cannot stat", path));
    }
    std::vector<uint8_t> buf(size_t(st.st_size));
    size_t off = 0;
    while (off < buf.size()) {
        const ssize_t n = ::read(fd.get(), buf.data() + off, buf.size() - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(describe("cannot read", path));
        }
        if (n == 0) {
            break;   // the file shrank while it was read: return what is there
        }
        off += size_t(n);
    }
    buf.resize(off);
    return buf;
}

bool file_exists(const fs::path & path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

uint64_t file_bytes(const fs::path & path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) ? uint64_t(st.st_size) : 0;
}

void remove_file_if_exists(const fs::path & path) {
    if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
        throw std::runtime_error(describe("cannot remove", path));
    }
}

void make_directories(const fs::path & path) {
    std::error_code ec;
    fs::create_directories(path, ec);
    if (ec && !fs::is_directory(path)) {
        throw std::runtime_error("cannot create directory \"" + path.string() + "\": " + ec.message());
    }
}

DirLock::DirLock(const fs::path & dir) {
    const fs::path path = dir / ".lock";
    fd_ = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_CREAT, 0644);
    if (fd_ < 0) {
        throw std::runtime_error(describe("cannot open the lock file", path));
    }
    if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
        const std::string message = errno == EWOULDBLOCK ? "another kv-server already uses the directory \"" + dir.string() + "\""
                                                          : describe("cannot lock", path);
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error(message);
    }
}

DirLock::~DirLock() {
    if (fd_ >= 0) {
        ::flock(fd_, LOCK_UN);
        ::close(fd_);
    }
}

void remove_tree(const fs::path & path) {
    std::error_code ec;
    fs::remove_all(path, ec);
    if (ec) {
        throw std::runtime_error("cannot remove directory \"" + path.string() + "\": " + ec.message());
    }
}

}   // namespace kv
