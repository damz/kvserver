// sha256_test.cpp - FIPS 180-4 vectors, the block boundaries, agreement with OpenSSL, and the
// serialized state.
#include "test_framework.h"

using namespace kv;
using namespace kvtest;

namespace {

std::vector<uint8_t> random_bytes(Rng & rng, size_t n) {
    std::vector<uint8_t> data(n);
    for (uint8_t & b : data) {
        b = uint8_t(rng.next());
    }
    return data;
}

// a fresh Sha256 fed in randomly sized chunks
std::string chunked_hex(const std::vector<uint8_t> & data, Rng & rng) {
    Sha256 h;
    size_t off = 0;
    while (off < data.size()) {
        const size_t n = std::min(data.size() - off, rng.below(200));
        h.update(std::span<const uint8_t>(data).subspan(off, n));
        off += n;
    }
    return to_hex(h.digest());
}

}   // namespace

KV_TEST(sha256_nist_vectors) {
    Sha256 empty;
    KV_CHECK_EQ(to_hex(empty.digest()), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    Sha256 abc;
    abc.update("abc");
    KV_CHECK_EQ(to_hex(abc.digest()), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    Sha256 two_blocks;
    two_blocks.update("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    KV_CHECK_EQ(to_hex(two_blocks.digest()), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // a million 'a', in irregular chunks
    Rng rng(1);
    KV_CHECK_EQ(chunked_hex(std::vector<uint8_t>(1000000, 'a'), rng), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

KV_TEST(sha256_boundaries_and_openssl) {
    Rng rng(7);
    // the documented boundary cases and their neighbourhoods
    for (const size_t n : {0, 1, 2, 31, 32, 33, 54, 55, 56, 57, 58, 63, 64, 65, 111, 112, 119, 120, 127, 128, 143, 144, 255, 256, 1000, 4096}) {
        const std::vector<uint8_t> data = random_bytes(rng, n);
        KV_CHECK_EQ(chunked_hex(data, rng), to_hex(sha256(data)));
    }
    // random lengths and random chunking against OpenSSL
    for (int i = 0; i < 200; i++) {
        const std::vector<uint8_t> data = random_bytes(rng, rng.below(5000));
        KV_CHECK_EQ(chunked_hex(data, rng), to_hex(sha256(data)));
    }
}

KV_TEST(sha256_state_roundtrip) {
    Rng rng(11);
    for (int i = 0; i < 200; i++) {
        Sha256 h;
        const std::vector<uint8_t> head = random_bytes(rng, rng.below(300));
        h.update(head);
        const auto serialized = serialize_sha256_state(h.state());
        KV_CHECK_EQ(serialized.size(), kSha256StateBytes);

        const auto restored = deserialize_sha256_state(serialized);
        KV_CHECK(restored.has_value());
        KV_CHECK(*restored == h.state());

        // both continue with the same tail and agree with each other and with OpenSSL
        const std::vector<uint8_t> tail = random_bytes(rng, rng.below(200));
        Sha256 a(h);
        Sha256 b(*restored);
        a.update(tail);
        b.update(tail);
        KV_CHECK(a.digest() == b.digest());
        std::vector<uint8_t> whole(head);
        whole.insert(whole.end(), tail.begin(), tail.end());
        KV_CHECK(a.digest() == sha256(whole));
    }
    // the layout is as documented: hash words big-endian, the partial block, its length, zero, the total
    Sha256 h;
    h.update("abc");
    const auto ser = serialize_sha256_state(h.state());
    KV_CHECK_EQ(ser[0], 0x6a);
    KV_CHECK_EQ(ser[3], 0x67);
    KV_CHECK_EQ(ser[28], 0x5b);
    KV_CHECK_EQ(ser[31], 0x19);   // h[7] = 5be0cd19, big-endian
    KV_CHECK_EQ(ser[32], 'a');
    KV_CHECK_EQ(ser[34], 'c');
    KV_CHECK_EQ(ser[96], 3);
    KV_CHECK_EQ(ser[111], 3);
    // malformed states are refused
    KV_CHECK(!deserialize_sha256_state(std::span<const uint8_t>(ser).first(100)));
    auto bad_len = ser;
    bad_len[96] = 64;
    KV_CHECK(!deserialize_sha256_state(bad_len));
    auto bad_reserved = ser;
    bad_reserved[99] = 1;
    KV_CHECK(!deserialize_sha256_state(bad_reserved));
}

KV_TEST(sha256_digest_does_not_advance) {
    Sha256 h;
    h.update("abc");
    const Digest first = h.digest();
    KV_CHECK(h.digest() == first);
    KV_CHECK_EQ(h.state().block_len, 3);
    KV_CHECK_EQ(h.state().total, 3);
    Sha256 copy(h);
    copy.update("def");
    KV_CHECK(h.digest() == first);   // the copy is independent
    KV_CHECK(copy.digest() != first);
}

KV_TEST(base64_roundtrip) {
    Rng rng(3);
    for (const size_t n : {0, 1, 2, 3, 4, 5, 111}) {
        const std::vector<uint8_t> data = random_bytes(rng, n);
        const std::string text = base64_encode(data);
        KV_CHECK_EQ(text.size() % 4, 0);
        const auto back = base64_decode(text);
        KV_CHECK(back.has_value() && *back == data);
    }
    KV_CHECK_EQ(base64_encode(std::vector<uint8_t>{'f'}), "Zg==");
    KV_CHECK_EQ(base64_encode(std::vector<uint8_t>{'f', 'o'}), "Zm8=");
    KV_CHECK_EQ(base64_encode(std::vector<uint8_t>{'f', 'o', 'o'}), "Zm9v");
    KV_CHECK(!base64_decode("Zg="));      // short padding
    KV_CHECK(!base64_decode("Zg"));       // not a multiple of four
    KV_CHECK(!base64_decode("Zh=="));     // non-zero trailing bits
    KV_CHECK(!base64_decode("Zm9v!"));    // foreign character
    KV_CHECK(!base64_decode("Z=== "));
}

KV_TEST(utf8_validation) {
    KV_CHECK(utf8_valid(""));
    KV_CHECK(utf8_valid("plain ascii, \t\n and \x7f"));
    KV_CHECK(utf8_valid("\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80 \xf4\x8f\xbf\xbf"));   // U+00E9, U+20AC, an emoji, U+10FFFF
    KV_CHECK(!utf8_valid("\xc3\xa9\x80"));       // a stray continuation byte
    KV_CHECK(!utf8_valid("\xc3"));               // truncated two-byte sequence
    KV_CHECK(!utf8_valid("\xe2\x82"));           // truncated three-byte sequence
    KV_CHECK(!utf8_valid("\xc0\x80"));           // overlong NUL
    KV_CHECK(!utf8_valid("\xc1\xbf"));           // overlong
    KV_CHECK(!utf8_valid("\xe0\x80\x80"));       // overlong
    KV_CHECK(!utf8_valid("\xf0\x9f"));           // truncated
    KV_CHECK(!utf8_valid("\xed\xa0\x80"));       // surrogate D800
    KV_CHECK(!utf8_valid("\xed\xbf\xbf"));       // surrogate DFFF
    KV_CHECK(!utf8_valid("\xf4\x90\x80\x80"));   // above U+10FFFF
    KV_CHECK(!utf8_valid("\xf5\x80\x80\x80"));   // leading byte F5
    KV_CHECK(!utf8_valid("\xff\xfe"));
    KV_CHECK(!utf8_valid("\xc3\x28"));           // bad continuation
}
