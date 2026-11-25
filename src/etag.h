// etag.h - canonical JSON and the progressive etag stream.
#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "util.h"

namespace kv {

using Json = nlohmann::json;

// Canonical JSON of a value (this is the only form that is ever hashed):
//   - built as nlohmann::ordered_json, i.e. object keys sorted by unsigned byte-wise lexicographic order
//   - compact dump: no whitespace, ensure_ascii = false (non-ASCII characters stay raw UTF-8),
//     the strict error handler (invalid UTF-8 throws type_error.316 instead of being replaced)
//   - escaping is nlohmann's: \" \\ \b \f \n \r \t, other control characters as \u00XX
//   - integers (int64 / uint64) as integers, other numbers in nlohmann's shortest round-trip form
std::string canonical_json(const Json & value);

// Progressive etag: SHA-256 over
//   "kvstore-etag-v1" || SUM_i ( u64_be(len(canonical(m_i))) || canonical(m_i) )
// The full streaming state (hash words, partial block and its length, total length) is kept, so a
// session never needs its old messages to extend the hash.
class EtagStream {
public:
    static constexpr std::string_view kDomain = "kvstore-etag-v1";

    EtagStream();                                  // the empty history
    explicit EtagStream(const Sha256State & state);   // continues a persisted state

    size_t append(const Json & message);           // one frame; returns the canonical length
    const Sha256State & state() const { return hash_.state(); }
    std::string etag() const { return to_hex(hash_.digest()); }   // finalisation of a copy

private:
    Sha256 hash_;
};

inline std::string empty_etag() { return EtagStream().etag(); }

// One-shot convenience for tests and for the integrity check at startup.
std::string etag_of(const std::vector<Json> & messages);

}   // namespace kv
