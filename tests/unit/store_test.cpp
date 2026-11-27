// store_test.cpp - meta.json and state.bin: round trip, strict reading, atomic replacement, removal.
#include "test_framework.h"
#include "store.h"

using namespace kv;
using namespace kvtest;

namespace {

const std::string kId = "0123456789abcdef0123456789abcdef";

SessionData sample() {
    SessionData d;
    d.id = kId;
    d.created_at = "2026-11-25T09:00:00.000Z";
    d.updated_at = "2026-11-25T09:00:01.500Z";
    d.context_tokens = 2048;
    d.messages = {Json::parse(R"({"role":"user","content":"hi é","x":1})"), Json::parse(R"({"role":"assistant","content":"hello"})")};
    d.tokens = {301, 104, 105, 10, 304, 10, 302, 10};
    d.held = 6;   // the last sampled token and the end-of-turn marker are pending
    EtagStream hash;
    for (const Json & m : d.messages) {
        hash.append(m);
    }
    d.hash_state = hash.state();
    d.etag = hash.etag();
    d.usage = Usage{20, 7, 5, 3, 2};
    d.tier = Tier::memory;
    d.state = StateRef{1234, std::string(64, 'a')};
    d.engine = "fake-v1";
    return d;
}

std::vector<std::string> entries(const fs::path & dir) {
    std::vector<std::string> names;
    for (const auto & entry : fs::directory_iterator(dir)) {
        names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

void check_same(const SessionData & a, const SessionData & b) {
    KV_CHECK(a.id == b.id);
    KV_CHECK(a.created_at == b.created_at && a.updated_at == b.updated_at);
    KV_CHECK_EQ(a.context_tokens, b.context_tokens);
    KV_CHECK_EQ(a.messages, b.messages);
    KV_CHECK_EQ(a.tokens, b.tokens);
    KV_CHECK_EQ(a.held, b.held);
    KV_CHECK(a.hash_state == b.hash_state);
    KV_CHECK(a.etag == b.etag);
    KV_CHECK(a.usage.prompt_tokens == b.usage.prompt_tokens && a.usage.generation_tokens == b.usage.generation_tokens &&
             a.usage.cached_tokens == b.usage.cached_tokens && a.usage.reasoning_tokens == b.usage.reasoning_tokens &&
             a.usage.requests == b.usage.requests);
    KV_CHECK(a.tier == b.tier);
    KV_CHECK(a.state.has_value() == b.state.has_value());
    KV_CHECK(!a.state || (a.state->bytes == b.state->bytes && a.state->sha256 == b.state->sha256));
    KV_CHECK(a.engine == b.engine);
    KV_CHECK_EQ(a.snapshots.size(), b.snapshots.size());
    for (size_t i = 0; i < a.snapshots.size() && i < b.snapshots.size(); i++) {
        KV_CHECK_EQ(a.snapshots[i].to_json(), b.snapshots[i].to_json());
    }
}

}   // namespace

KV_TEST(store_meta_roundtrip) {
    kvtest::TempDir dir("store");
    const fs::path root = dir / "sessions";
    make_directories(root);
    Store store(root);

    store.create_session(kId);
    SessionData d = sample();
    d.snapshots.push_back(SnapshotRef{3, 4096, std::string(64, 'b'), true, false});
    d.snapshots.push_back(SnapshotRef{6, 4096, std::string(64, 'c'), false, true});
    store.write_meta(d);

    std::string why = "not read";
    const std::optional<SessionData> back = store.read_meta(kId, why);
    KV_CHECK(back.has_value());
    check_same(d, *back);
    KV_CHECK_EQ(why, std::string());

    // the file holds exactly the documented members
    const Json on_disk = Json::parse(read_file(root / kId / "meta.json"));
    std::vector<std::string> keys;
    for (auto it = on_disk.begin(); it != on_disk.end(); ++it) {
        keys.push_back(it.key());
    }
    KV_CHECK_EQ(keys, std::vector<std::string>({"context_tokens", "created_at", "engine", "etag", "hash_state", "held_tokens",
                                                "history", "id", "last_stop_reason", "messages", "options", "prompt_key", "snapshots", "state", "tier", "tokens", "turn_ends", "updated_at", "usage",
                                                "version"}));
    KV_CHECK_EQ(on_disk.at("version"), Json(1));
    KV_CHECK_EQ(on_disk.at("hash_state"), Json(base64_encode(serialize_sha256_state(d.hash_state))));
    KV_CHECK_EQ(on_disk.at("state"), Json::parse(R"({"bytes":1234,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"})"));
    KV_CHECK_EQ(on_disk.at("tokens"), Json::parse("[301,104,105,10,304,10,302,10]"));
    KV_CHECK_EQ(on_disk.at("tier"), Json("memory"));
    KV_CHECK_EQ(entries(root / kId), std::vector<std::string>({"meta.json"}));   // no temporary file is left behind

    // a session directory is created once
    bool refused = false;
    try {
        store.create_session(kId);
    } catch (const std::exception &) {
        refused = true;
    }
    KV_CHECK(refused);

    // a record without a serialized state
    const std::string other = "ffffffffffffffffffffffffffffffff";
    store.create_session(other);
    SessionData bare = sample();
    bare.id = other;
    bare.state.reset();
    bare.tier = Tier::none;
    store.write_meta(bare);
    const std::optional<SessionData> bare_back = store.read_meta(other, why);
    KV_CHECK(bare_back.has_value() && !bare_back->state.has_value());
    KV_CHECK_EQ(store.list_sessions(), std::vector<std::string>({kId, other}));
}

KV_TEST(store_rejects_untrusted_records) {
    kvtest::TempDir dir("store-bad");
    const fs::path root = dir / "sessions";
    make_directories(root);
    Store store(root);
    store.create_session(kId);
    const fs::path meta = root / kId / "meta.json";

    // writes `value` as meta.json, bypassing the store
    const auto write = [&](const Json & value) {
        const std::string text = value.dump();
        write_file_atomic(meta, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(text.data()), text.size()));
    };
    const auto reload = [&](const char * what) {
        std::string why;
        const auto back = store.read_meta(kId, why);
        if (back) {
            kvtest::fail(__FILE__, __LINE__, std::string("accepted a record with ") + what);
        }
        ++kvtest::checks();
        return why;
    };

    store.write_meta(sample());
    std::string why;
    KV_CHECK(store.read_meta(kId, why).has_value());

    Json j = sample().to_json();
    j["version"] = 2;
    write(j);
    KV_CHECK(reload("an unknown version").find("version") != std::string::npos);

    j = sample().to_json();
    j.erase("id");
    write(j);
    KV_CHECK_EQ(reload("a missing member"), std::string("id: is required"));

    j = sample().to_json();
    j["tokens"] = Json::parse("[1,\"a\"]");
    write(j);
    KV_CHECK_EQ(reload("a mistyped token"), std::string("tokens[1]: must be an integer"));

    j = sample().to_json();
    j["hash_state"] = "not base64!";
    write(j);
    KV_CHECK_EQ(reload("an undecodable hash state"), std::string("hash_state: is not a serialized SHA-256 state"));

    j = sample().to_json();
    j["hash_state"] = base64_encode(std::vector<uint8_t>(111, 0));
    write(j);
    KV_CHECK_EQ(reload("a hash state of the wrong length"), std::string("hash_state: is not a serialized SHA-256 state"));

    j = sample().to_json();
    j["state"] = Json::parse(R"({"bytes":-1,"sha256":"aa"})");
    write(j);
    KV_CHECK_EQ(reload("a negative state size"), std::string("state.bytes: must be between 0 and 9223372036854775807"));

    j = sample().to_json();
    j["state"] = 7;
    write(j);
    KV_CHECK_EQ(reload("a mistyped state"), std::string("state: must be null or an object"));

    j = sample().to_json();
    j["held_tokens"] = 9;   // more than there are tokens
    write(j);
    KV_CHECK_EQ(reload("a held count above the token count"), std::string("held_tokens: must be between 0 and 8"));

    j = sample().to_json();
    j["context_tokens"] = 2048.5;
    write(j);
    KV_CHECK_EQ(reload("a fractional context size"), std::string("context_tokens: must be an integer, not a fractional number"));

    j = sample().to_json();
    j["tier"] = "gpu";
    write(j);
    KV_CHECK_EQ(reload("an unknown tier"), std::string("tier: must be one of: none, disk, memory, vram"));

    j = sample().to_json();
    j.erase("usage");
    write(j);
    KV_CHECK_EQ(reload("a missing usage"), std::string("usage: is required"));

    // a valid state object must not hide an earlier problem
    j = sample().to_json();
    j["messages"] = Json::parse("[1]");
    write(j);
    KV_CHECK_EQ(reload("a message that is not an object"), std::string("messages[0]: must be an object"));

    j = sample().to_json();
    j.erase("messages");
    write(j);
    KV_CHECK_EQ(reload("missing messages"), std::string("messages: is required"));

    // not JSON at all, and no file
    write_file_atomic(meta, std::span<const uint8_t>(reinterpret_cast<const uint8_t *>("{\"truncated\":"), 13));
    KV_CHECK(reload("truncated JSON").find("parse error") != std::string::npos);
    remove_file_if_exists(meta);
    KV_CHECK(reload("no file").find("cannot open") != std::string::npos);
}

KV_TEST(store_state_file_and_removal) {
    kvtest::TempDir dir("store-state");
    const fs::path root = dir / "sessions";
    make_directories(root);
    Store store(root);
    store.create_session(kId);

    const std::vector<uint8_t> data = {1, 2, 3, 250, 251, 0, 0, 9};
    store.write_state(kId, data);
    const fs::path bin = root / kId / "state.bin";
    KV_CHECK_EQ(read_file(bin), data);
    KV_CHECK_EQ(store.read_state(kId), data);
    KV_CHECK(sha256_file(bin).has_value() && *sha256_file(bin) == sha256(data));
    KV_CHECK_EQ(file_bytes(bin), data.size());
    KV_CHECK_EQ(entries(root / kId), std::vector<std::string>({"state.bin"}));   // no temporary file (meta.json is not written in this test)

    // a second state replaces the first one completely
    store.write_state(kId, std::vector<uint8_t>{7});
    KV_CHECK_EQ(read_file(bin), std::vector<uint8_t>({7}));
    KV_CHECK_EQ(entries(root / kId), std::vector<std::string>({"state.bin"}));

    store.remove_state(kId);
    store.remove_state(kId);   // removing a file that is not there is fine
    KV_CHECK(!file_exists(bin));
    KV_CHECK_EQ(file_bytes(bin), 0);

    // reading the state of a session without one is an error; so is writing into a missing directory
    bool threw = false;
    try {
        store.read_state(kId);
    } catch (const std::exception &) {
        threw = true;
    }
    KV_CHECK(threw);
    threw = false;
    try {
        store.write_state("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", data);
    } catch (const std::exception &) {
        threw = true;
    }
    KV_CHECK(threw);

    store.write_state(kId, data);
    store.remove_session(kId);
    KV_CHECK(!file_exists(root / kId));
    KV_CHECK(std::filesystem::is_directory(root));   // only the session is removed
    KV_CHECK(store.list_sessions().empty());
}

KV_TEST(durable_write_replaces_whole_file) {
    kvtest::TempDir dir("write");
    const fs::path nested = dir / "a" / "b";
    const fs::path file = nested / "file.bin";
    make_directories(nested);
    write_file_atomic(file, std::vector<uint8_t>(1000, 'a'));
    write_file_atomic(file, std::vector<uint8_t>(10, 'b'));
    KV_CHECK_EQ(read_file(file), std::vector<uint8_t>(10, 'b'));   // nothing of the longer content survives
    KV_CHECK_EQ(entries(nested), std::vector<std::string>({"file.bin"}));
    fsync_dir(nested);
    write_file_atomic(file, std::vector<uint8_t>());
    KV_CHECK_EQ(read_file(file), std::vector<uint8_t>());
    bool threw = false;
    try {
        read_file(dir / "missing.bin");
    } catch (const std::exception &) {
        threw = true;
    }
    KV_CHECK(threw);
    KV_CHECK_EQ(random_id().size(), size_t(32));
    KV_CHECK(random_id() != random_id());
    KV_CHECK_EQ(now_rfc3339().size(), size_t(24));
}

KV_TEST(store_snapshot_files) {
    kvtest::TempDir dir("store-snapshots");
    const fs::path root = dir / "sessions";
    make_directories(root);
    Store store(root);
    store.create_session(kId);
    const std::vector<uint8_t> data = {1, 2, 3, 4};
    KV_CHECK_EQ(store.list_snapshots(kId).size(), size_t(0));
    store.write_snapshot(kId, 300, data);
    store.write_snapshot(kId, 12, data);
    KV_CHECK_EQ(store.list_snapshots(kId), std::vector<size_t>({12, 300}));
    KV_CHECK(store.read_snapshot(kId, 12) == data);
    store.remove_snapshot(kId, 12);
    KV_CHECK_EQ(store.list_snapshots(kId), std::vector<size_t>({300}));
    store.remove_snapshot(kId, 12);   // absent: no error
}
