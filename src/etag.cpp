#include "etag.h"

namespace kv {

std::string canonical_json(const Json & value) {
    // json keeps its keys in std::map order, which for std::string is the unsigned byte-wise order that
    // ordered_map preserves on insertion; nested values are converted recursively.
    return nlohmann::ordered_json(value).dump();
}

EtagStream::EtagStream() {
    hash_.update(kDomain);
}

EtagStream::EtagStream(const Sha256State & state) : hash_(state) {}

size_t EtagStream::append(const Json & message) {
    const std::string frame = canonical_json(message);
    std::array<uint8_t, 8> len{};
    for (size_t i = 0; i < 8; i++) {
        len[i] = uint8_t(uint64_t(frame.size()) >> (56 - 8 * i));
    }
    hash_.update(std::span<const uint8_t>(len));
    hash_.update(frame);
    return frame.size();
}

std::string etag_of(const std::vector<Json> & messages) {
    EtagStream s;
    for (const Json & m : messages) {
        s.append(m);
    }
    return s.etag();
}

}   // namespace kv
