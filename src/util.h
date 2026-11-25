// util.h - hashing, encodings, time, ids and durable file access. No JSON here.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kv {

namespace fs = std::filesystem;

// ---- SHA-256 with a copyable, serializable state (FIPS 180-4) -------------------------------
// Used wherever the hash has to be interrupted and resumed (the etag stream). For large one-shot
// inputs (state files) use sha256()/sha256_file(), which go through OpenSSL.

struct Sha256State {
    std::array<uint32_t, 8> h{};     // hash words
    std::array<uint8_t, 64> block{}; // partial block, the first `block_len` bytes are valid
    uint64_t total = 0;              // bytes hashed so far
    uint8_t block_len = 0;           // 0..63
    friend bool operator==(const Sha256State &, const Sha256State &) = default;
};

using Digest = std::array<uint8_t, 32>;

class Sha256 {
public:
    Sha256();
    explicit Sha256(const Sha256State & state);   // continues from a serialized state
    void update(std::span<const uint8_t> data);
    void update(std::string_view text);
    const Sha256State & state() const { return st_; }
    Digest digest() const;                         // finalises a COPY; the stream stays usable
private:
    void transform(const uint8_t * block);
    Sha256State st_;
};

// Fixed 112-byte layout, all integers big-endian:
//   [0,32)   h[0..7] as u32      [32,96)  block   [96]  block_len   [97,104)  zero
//   [104,112) total as u64
constexpr size_t kSha256StateBytes = 112;

std::array<uint8_t, kSha256StateBytes> serialize_sha256_state(const Sha256State & state);
// nullopt when the bytes are not a well-formed state (reserved bytes set, block_len > 63)
std::optional<Sha256State> deserialize_sha256_state(std::span<const uint8_t> bytes);

Digest sha256(std::span<const uint8_t> data);                  // throws std::runtime_error on an OpenSSL failure
std::optional<Digest> sha256_file(const fs::path & path);      // nullopt when the file cannot be read
std::string to_hex(std::span<const uint8_t> bytes);            // lowercase

// ---- encodings -------------------------------------------------------------------------------

std::string base64_encode(std::span<const uint8_t> bytes);                       // RFC 4648, with padding
std::optional<std::vector<uint8_t>> base64_decode(std::string_view text);        // nullopt when malformed
bool utf8_valid(std::string_view text);   // RFC 3629: no surrogates, no overlongs, no code point above U+10FFFF

// ---- evaluation log (test hooks of the engines) ----------------------------------------------------------------
// FNV-1a over the (token, position) pairs of an evaluation.
uint64_t feed_digest(const int32_t * tokens, size_t n, int64_t pos0);
// "token@position" for every token when there are few, otherwise the first eight, the last four and the digest.
std::string feed_list(const int32_t * tokens, size_t n, int64_t pos0);

// ---- time and ids ----------------------------------------------------------------------------

std::string now_rfc3339();   // UTC, milliseconds: 2026-11-25T09:12:33.123Z
std::string random_id();     // 128 random bits from the kernel, 32 lowercase hex digits
void log_line(const std::string & line);   // "<rfc3339 time> <line>" on stderr, one write per line

// ---- files -----------------------------------------------------------------------------------
// Every function throws std::runtime_error (with the path and errno text) when it fails.

// Durable replacement: writes <name>.tmp.<pid> next to `path`, fsyncs it, renames it over `path`
// and fsyncs the directory. A reader sees either the old or the new content, never a partial file.
void write_file_atomic(const fs::path & path, std::span<const uint8_t> data);
void fsync_dir(const fs::path & dir);             // makes renames and removals below `dir` durable
std::vector<uint8_t> read_file(const fs::path & path);
bool file_exists(const fs::path & path);
uint64_t file_bytes(const fs::path & path);      // 0 when missing
void remove_file_if_exists(const fs::path & path);
void make_directories(const fs::path & path);
void remove_tree(const fs::path & path);         // the directory and everything below it

// Advisory exclusive lock on a directory (<dir>/.lock), held for the lifetime of the object; the kernel
// releases it however the process ends. Throws std::runtime_error when another process holds it.
class DirLock {
public:
    explicit DirLock(const fs::path & dir);
    ~DirLock();
    DirLock(const DirLock &) = delete;
    DirLock & operator=(const DirLock &) = delete;
private:
    int fd_ = -1;
};

}   // namespace kv
