// etag_test.cpp - the etag construction: frame layout against an independently assembled stream,
// streaming against one-shot, the persisted hash state, and sensitivity to every kind of change.
#include "test_framework.h"

using namespace kv;
using namespace kvtest;

namespace {

std::vector<uint8_t> bytes_of(std::string_view text) { return std::vector<uint8_t>(text.begin(), text.end()); }

void append_u64_be(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 7; i >= 0; i--) {
        out.push_back(uint8_t(v >> (8 * i)));
    }
}

// The definition, written out once more with the one-shot OpenSSL hash:
// "kvstore-etag-v1" || for each message: u64_be(len) || canonical bytes
std::string reference_etag(const std::vector<Json> & messages) {
    std::vector<uint8_t> stream = bytes_of("kvstore-etag-v1");
    for (const Json & m : messages) {
        const std::vector<uint8_t> frame = bytes_of(canonical_json(m));
        append_u64_be(stream, frame.size());
        stream.insert(stream.end(), frame.begin(), frame.end());
    }
    return to_hex(sha256(stream));
}

}   // namespace

KV_TEST(etag_empty_history) {
    KV_CHECK_EQ(EtagStream().etag(), to_hex(sha256(bytes_of("kvstore-etag-v1"))));
    KV_CHECK_EQ(EtagStream().etag().size(), 64);
    KV_CHECK_EQ(empty_etag(), EtagStream().etag());
}

KV_TEST(etag_frame_layout) {
    const Json m = Json::parse(R"({"role":"user","content":"hi","extra":{"b":1,"a":[true,null,"é"]}})");
    // keys sorted, no whitespace, non-ASCII kept raw
    const std::string canonical = canonical_json(m);
    KV_CHECK_EQ(canonical, "{\"content\":\"hi\",\"extra\":{\"a\":[true,null,\"\xc3\xa9\"],\"b\":1},\"role\":\"user\"}");

    std::vector<uint8_t> stream = bytes_of("kvstore-etag-v1");
    const std::vector<uint8_t> frame = bytes_of(canonical);
    append_u64_be(stream, frame.size());
    stream.insert(stream.end(), frame.begin(), frame.end());

    EtagStream s;
    KV_CHECK_EQ(s.append(m), canonical.size());
    KV_CHECK_EQ(s.etag(), to_hex(sha256(stream)));
}

KV_TEST(etag_streaming_equals_oneshot) {
    Rng rng(2024);
    std::vector<Json> messages;
    EtagStream stream;
    for (int k = 1; k <= 1000; k++) {
        messages.push_back(random_message(rng));
        stream.append(messages.back());
        if (k <= 100 || k % 50 == 0) {
            KV_CHECK_EQ(stream.etag(), etag_of(messages));
            KV_CHECK_EQ(stream.etag(), reference_etag(messages));
        }
    }
    KV_CHECK_EQ(stream.etag(), reference_etag(messages));
    // every prefix has its own etag: the etag identifies the whole history
    KV_CHECK(stream.etag() != empty_etag());
}

KV_TEST(etag_state_resume) {
    // the same 1000 messages for every cut
    Rng rng(99);
    std::vector<Json> messages;
    for (int i = 0; i < 1000; i++) {
        messages.push_back(random_message(rng));
    }
    for (const int cut : {0, 1, 2, 7, 100, 999}) {
        EtagStream whole;
        for (const Json & m : messages) {
            whole.append(m);
        }
        EtagStream first;
        for (int i = 0; i < cut; i++) {
            first.append(messages[size_t(i)]);
        }
        // persist, restore, continue: the old messages are not needed any more
        const auto persisted = serialize_sha256_state(first.state());
        const auto restored = deserialize_sha256_state(persisted);
        KV_CHECK(restored.has_value());
        EtagStream rest(*restored);
        for (int i = cut; i < 1000; i++) {
            rest.append(messages[size_t(i)]);
        }
        KV_CHECK_EQ(rest.etag(), whole.etag());
        KV_CHECK_EQ(rest.state(), whole.state());
        // the state after the cut differs from the state at the end and from the empty one
        KV_CHECK(!(first.state() == whole.state()) || cut == 1000);
    }
    // two different histories never share a state
    EtagStream a, b;
    a.append(Json::parse(R"({"role":"user","content":"a"})"));
    b.append(Json::parse(R"({"role":"user","content":"b"})"));
    KV_CHECK(!(a.state() == b.state()));
    KV_CHECK(a.etag() != b.etag());
}

KV_TEST(etag_sensitivity) {
    const std::vector<Json> base = {Json::parse(R"({"role":"system","content":"You are terse."})"),
                                    Json::parse(R"({"role":"user","content":"Hello there","meta":{"note":"x","tags":[1,2,3]}})"),
                                    Json::parse(R"({"role":"assistant","content":"Hi."})")};
    const std::string reference = etag_of(base);
    const auto differs = [&](std::vector<Json> changed) { KV_CHECK(etag_of(changed) != reference); };

    // one character of the first message
    {
        auto v = base;
        v[0]["content"] = "You are terse!";
        differs(v);
    }
    // a byte inside an unknown field of an earlier message
    {
        auto v = base;
        v[1]["meta"]["tags"][1] = 4;
        differs(v);
    }
    // an unknown field added
    {
        auto v = base;
        v[2]["metadata"] = nullptr;
        differs(v);
    }
    // the order of the messages
    {
        auto v = base;
        std::swap(v[1], v[2]);
        differs(v);
    }
    // the last message removed, and separately one appended
    {
        auto v = base;
        v.pop_back();
        differs(v);
    }
    {
        auto v = base;
        v.push_back(Json::parse(R"({"role":"user","content":"more"})"));
        differs(v);
    }
    // a value's type: 1 is not 1.0, a string is not a number
    {
        const Json one = Json::parse(R"({"n":1})");
        const Json one_dot_zero = Json::parse(R"({"n":1.0})");
        const Json one_string = Json::parse(R"({"n":"1"})");
        KV_CHECK(etag_of({one}) != etag_of({one_dot_zero}));
        KV_CHECK(etag_of({one}) != etag_of({one_string}));
    }
    // only the value matters, not the order of members or the whitespace of the request
    {
        const Json a = Json::parse(R"({"role":"user",  "content":"x", "z":1,"a":2})");
        const Json b = Json::parse(R"({ "a":2,"z":1,"content":"x"
,"role":"user"})");
        KV_CHECK_EQ(etag_of({a}), etag_of({b}));
    }
}

KV_TEST(canonical_json_form) {
    // compact, keys sorted at every level
    KV_CHECK_EQ(canonical_json(Json::parse(R"({"b":1,"a":{"z":0,"y":0},"c":[1,2,3]})")), R"({"a":{"y":0,"z":0},"b":1,"c":[1,2,3]})");
    KV_CHECK_EQ(canonical_json(Json::parse(R"({"aa":1,"a":2,"A":3,"Z":4,"z":5,"":0})")), R"({"":0,"A":3,"Z":4,"a":2,"aa":1,"z":5})");
    // unsigned byte-wise order: U+007F (7F) precedes U+0080 (C2 80), U+00FF (C3 BF) precedes U+1000 (E1 80 80),
    // U+FFFF (EF BF BF) precedes U+10000 (F0 90 80 80). A signed char order would sort them differently.
    KV_CHECK_EQ(canonical_json(Json::parse("{\"\\u0080\":1,\"\\u007f\":2}")), "{\"\x7f\":2,\"\xc2\x80\":1}");
    KV_CHECK_EQ(canonical_json(Json::parse("{\"\\u1000\":1,\"\\u00ff\":2}")), "{\"\xc3\xbf\":2,\"\xe1\x80\x80\":1}");
    KV_CHECK_EQ(canonical_json(Json::parse("{\"\\ud800\\udc00\":1,\"\\uffff\":2}")), "{\"\xef\xbf\xbf\":2,\"\xf0\x90\x80\x80\":1}");
    // escaping: the short escapes, \u00XX for the other control characters, raw UTF-8 otherwise
    KV_CHECK_EQ(canonical_json(Json::parse(R"({"s":"a\"b\\c\n\t\r\b\f\u0001\u001f\u007fé€😀"})")),
                R"({"s":"a\"b\\c\n\t\r\b\f\u0001\u001f)" "\x7f" "é€😀\"}");   // U+007F itself is not escaped
    // NUL becomes \u0000, U+007F stays raw
    const std::string with_control = std::string("{\"s\":\"\\u0000") + char(0x7f) + "\"}";
    KV_CHECK_EQ(canonical_json(Json::parse(R"({"s":"\u0000\u007f"})")), with_control);
    // numbers: integers as such, 1e2 and 1.0 as 100.0 and 1.0
    KV_CHECK_EQ(canonical_json(Json::parse("[0,-1,1.5,-0.25,1e2,1.0,18446744073709551615]")),
                "[0,-1,1.5,-0.25,100.0,1.0,18446744073709551615]");
    // scalars at the root
    KV_CHECK_EQ(canonical_json(Json::parse("null")), "null");
    KV_CHECK_EQ(canonical_json(Json::parse("true")), "true");
    KV_CHECK_EQ(canonical_json(Json::parse("[ ]")), "[]");
    KV_CHECK_EQ(canonical_json(Json::parse("{ }")), "{}");

    // canonical text is a fixed point and carries the same value
    Rng rng(31);
    for (int i = 0; i < 500; i++) {
        const Json value = random_json(rng, 4);
        const std::string text = canonical_json(value);
        KV_CHECK_EQ(canonical_json(Json::parse(text)), text);
        KV_CHECK(Json::parse(text) == value);
    }
}
