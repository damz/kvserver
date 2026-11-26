// service_test.cpp - the service against the fake engine: tiers, preconditions, growth, eviction,
// restarts, lost or invalid states, and the etag chain, which is always compared with etag_of() over
// the stored messages.
#include "test_framework.h"
#include "fake_engine.h"
#include "service.h"

using namespace kv;
using namespace kvtest;

namespace {

Json parse(const char * text) { return Json::parse(text); }

Json user(const std::string & text) { return Json{{"role", "user"}, {"content", text}}; }

std::string text_of(const Json & value) { return value.get<std::string>(); }

Json by_id(const Json & list, const std::string & id) {
    for (const Json & summary : list.at("sessions")) {
        if (summary.at("id") == id) {
            return summary;
        }
    }
    kvtest::fail(__FILE__, __LINE__, "session " + id + " is not in the list");
}

std::span<const uint8_t> bytes_of(const std::string & text) {
    return std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(text.data()), text.size());
}

struct Fixture {
    kvtest::TempDir dir{"service"};
    FakeEngineConfig engine_config;
    std::unique_ptr<FakeEngine> engine;
    Store store;
    ServiceConfig config;
    std::unique_ptr<Service> service;

    explicit Fixture(size_t vram_mib = 4096, bool state_moves = true, EvictPolicy evict = EvictPolicy::lru,
                     uint32_t max_context = 65536, bool corrupt_states = false, bool channels = false, bool canonical = false)
        : store(dir / "sessions") {
        engine_config.vram_bytes = vram_mib << 20;
        engine_config.corrupt_states = corrupt_states;
        engine_config.channels = channels;
        config.canonical_state = canonical;
        engine_config.max_context_tokens = max_context;
        config.state_moves = state_moves;
        config.evict = evict;
        config.limits.max_context_tokens = max_context;
        start();
    }
    void start() {
        make_directories(dir / "sessions");
        engine = std::make_unique<FakeEngine>(engine_config);
        service = std::make_unique<Service>(*engine, store, config);
        service->open();
    }
    void stop() {
        service->shutdown();   // what SIGINT / SIGTERM does
        service.reset();
    }
    void restart() {
        stop();
        start();
    }

    fs::path session_file(const std::string & id, const char * name) const { return dir / "sessions" / id / name; }

    std::string put(uint32_t context_tokens = 8192) {
        CreateSessionRequest r;
        r.context_tokens = context_tokens;
        return text_of(service->create_session(r).at("id"));
    }
    Json get(const std::string & id) { return service->get_session(id); }
    Json list() { return service->list_sessions(); }
    Json patch(const std::string & id, Tier tier) { return service->patch_session(id, tier); }
    void del(const std::string & id) { service->delete_session(id); }

    static ContinuationRequest request(std::vector<Json> messages, const std::string & etag, int max_tokens = 8) {
        ContinuationRequest r;
        r.etag = etag;
        for (const Json & m : messages) {
            r.messages.push_back(message_view(m));
        }
        r.gen.max_tokens = max_tokens;
        return r;
    }
    Json cont(const std::string & id, std::vector<Json> messages, const std::string & etag, int max_tokens = 8) {
        return service->continuation(id, request(std::move(messages), etag, max_tokens), std::nullopt);
    }
    Json cont_header(const std::string & id, std::vector<Json> messages, const std::string & if_match, int max_tokens = 8) {
        const auto tags = parse_if_match(if_match);
        KV_CHECK(tags.has_value());
        ContinuationRequest r = request(std::move(messages), "", max_tokens);
        r.etag.reset();   // the precondition is carried by the header alone
        return service->continuation(id, r, tags);
    }
    Json turn(const std::string & id, const std::string & text, int max_tokens = 8) {
        return cont(id, {user(text)}, text_of(get(id).at("etag")), max_tokens);
    }
};

template <typename F>
ApiError expect_error(int status, const char * code, F && f) {
    try {
        f();
    } catch (const ApiError & e) {
        KV_CHECK_EQ(e.status(), status);
        KV_CHECK_EQ(e.code(), std::string(code));
        return e;
    }
    kvtest::fail(__FILE__, __LINE__, std::string("expected a ") + std::to_string(status) + " " + code + " error");
}

Json array_of(const std::vector<Json> & items) {
    Json out = Json::array();
    for (const Json & item : items) {
        out.push_back(item);
    }
    return out;
}

}   // namespace

KV_TEST(service_create_read_delete) {
    Fixture f;
    CreateSessionRequest request;
    const Json created = f.service->create_session(request);
    KV_CHECK_EQ(created.at("etag"), Json(empty_etag()));
    KV_CHECK_EQ(created.at("tier"), Json("vram"));
    KV_CHECK_EQ(created.at("n_messages"), Json(0));
    KV_CHECK_EQ(created.at("n_tokens"), Json(0));
    KV_CHECK_EQ(created.at("context_tokens"), Json(8192));
    KV_CHECK_EQ(created.at("messages"), Json::array());
    KV_CHECK_EQ(created.at("state"), Json(nullptr));
    KV_CHECK_EQ(created.at("usage"),
                parse(R"({"prompt_tokens":0,"generation_tokens":0,"total_tokens":0,"cached_tokens":0,"requests":0})"));
    KV_CHECK_EQ(created.at("created_at"), created.at("updated_at"));
    const std::string id = text_of(created.at("id"));
    KV_CHECK_EQ(id.size(), size_t(32));
    for (const char c : id) {
        KV_CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
    }
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));   // nothing is allocated before the first turn
    KV_CHECK_EQ(f.get(id), created);
    KV_CHECK(file_exists(f.session_file(id, "meta.json")));

    request.context_tokens = 1024;
    const std::string small = text_of(f.service->create_session(request).at("id"));
    KV_CHECK_EQ(f.get(small).at("context_tokens"), Json(1024));
    KV_CHECK(small != id);

    const Json list = f.list();
    KV_CHECK_EQ(list.at("sessions").size(), size_t(2));
    const Json expected_summary = Json{{"id", id}, {"etag", empty_etag()}, {"tier", "vram"}, {"n_messages", 0}, {"n_tokens", 0},
                                        {"context_tokens", 8192}, {"updated_at", created.at("updated_at")}};
    KV_CHECK_EQ(by_id(list, id), expected_summary);
    KV_CHECK(!by_id(list, small).contains("messages"));   // the list holds summaries only

    expect_error(404, "session_not_found", [&] { f.get("00000000000000000000000000000000"); });
    f.del(id);
    expect_error(404, "session_not_found", [&] { f.get(id); });
    expect_error(404, "session_not_found", [&] { f.del(id); });
    expect_error(404, "session_not_found", [&] { f.patch(id, Tier::disk); });
    expect_error(404, "session_not_found", [&] { f.turn(id, "x"); });
    KV_CHECK(!file_exists(f.dir / "sessions" / id));   // everything on disk is gone
    KV_CHECK_EQ(f.list().at("sessions").size(), size_t(1));
}

KV_TEST(service_continuation_chain) {
    Fixture f;
    const std::string id = f.put();
    std::vector<Json> history;
    std::string etag = empty_etag();
    int previous_tokens = 0;
    int cached_total = 0;
    for (int turn = 0; turn < 3; turn++) {
        const std::string text = "turn " + std::to_string(turn);
        const Json r = f.turn(id, text, 12);
        history.push_back(user(text));
        history.push_back(r.at("message"));
        KV_CHECK_EQ(r.at("etag"), Json(etag_of(history)));   // the etag is a function of the messages alone
        etag = text_of(r.at("etag"));
        KV_CHECK_EQ(r.at("message").at("role"), Json("assistant"));
        const int generated = r.at("usage").at("generation_tokens");
        KV_CHECK(generated >= 1 && generated <= 12);
        KV_CHECK_EQ(r.at("message").at("content").get<std::string>().empty(), false);
        KV_CHECK_EQ(r.at("usage").at("prompt_tokens").get<int>() + generated, r.at("usage").at("total_tokens").get<int>());
        KV_CHECK_EQ(r.at("context_tokens"), Json(8192));
        const Json d = r.at("diagnostics");
        KV_CHECK_EQ(d.at("state_source"), Json("reused"));
        KV_CHECK_EQ(d.at("cached_tokens"), Json(previous_tokens));   // everything before this turn was cached
        KV_CHECK_EQ(d.at("grown"), Json(false));
        KV_CHECK_EQ(d.at("prefix_mismatch"), Json(false));
        KV_CHECK_EQ(d.at("evicted"), Json::array());

        const Json s = f.get(id);
        KV_CHECK_EQ(s.at("tier"), Json("vram"));
        KV_CHECK_EQ(s.at("n_messages"), Json(history.size()));
        KV_CHECK_EQ(s.at("messages"), array_of(history));
        KV_CHECK_EQ(s.at("etag"), Json(etag));
        KV_CHECK_EQ(s.at("usage").at("requests"), Json(turn + 1));
        previous_tokens = s.at("kv_tokens");   // what the context held when the turn started
        cached_total += d.at("cached_tokens").get<int>();
    }
    KV_CHECK(previous_tokens > 0);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(f.get(id).at("usage").at("cached_tokens"), Json(cached_total));
}

KV_TEST(service_preconditions) {
    Fixture f;
    const std::string id = f.put();
    const Json before = f.get(id);

    ContinuationRequest no_etag = Fixture::request({user("x")}, "", 4);
    no_etag.etag.reset();
    expect_error(428, "precondition_required", [&] { f.service->continuation(id, no_etag, std::nullopt); });
    KV_CHECK_EQ(f.get(id), before);
    // an If-Match header that is present but empty is a precondition that fails, not a missing one
    expect_error(412, "precondition_failed", [&] { f.service->continuation(id, no_etag, std::vector<ETag>{}); });

    ContinuationRequest wrong = Fixture::request({user("x")}, "", 4);
    wrong.etag = std::string(64, '0');
    expect_error(412, "precondition_failed", [&] { f.service->continuation(id, wrong, std::nullopt); });
    KV_CHECK_EQ(f.get(id), before);
    // a weak tag is never a strong match
    expect_error(412, "precondition_failed", [&] { f.cont_header(id, {user("x")}, "W/\"" + empty_etag() + "\""); });
    KV_CHECK_EQ(f.get(id), before);

    // the header alone: a strong tag, then a star
    const Json via_header = f.cont_header(id, {user("x")}, "\"" + empty_etag() + "\"");
    const std::string etag1 = text_of(via_header.at("etag"));
    KV_CHECK(etag1 != empty_etag());
    const Json via_star = f.cont_header(id, {user("y")}, "*");
    const std::string etag2 = text_of(via_star.at("etag"));

    // body and header that disagree: at least one condition is false, so 412, whatever the other one says
    ContinuationRequest body_wrong = Fixture::request({user("z")}, std::string(64, '0'), 4);
    const std::vector<ETag> header_right = *parse_if_match("\"" + etag2 + "\"");
    expect_error(412, "precondition_failed", [&] { f.service->continuation(id, body_wrong, header_right); });
    expect_error(412, "precondition_failed", [&] { f.cont_header(id, {user("z")}, "\"" + etag1 + "\""); });   // an older etag
    KV_CHECK_EQ(f.get(id).at("etag"), Json(etag2));
    KV_CHECK_EQ(f.get(id).at("n_messages"), Json(4));

    // both, and they agree
    const Json both = f.service->continuation(id, Fixture::request({user("both")}, etag2, 4), parse_if_match("\"" + etag2 + "\""));
    const std::string etag3 = text_of(both.at("etag"));
    KV_CHECK_EQ(f.get(id).at("n_messages"), Json(6));

    // an older etag of the same session is refused as well: there is no repair path
    ContinuationRequest stale = Fixture::request({user("stale")}, etag2, 4);
    expect_error(412, "precondition_failed", [&] { f.service->continuation(id, stale, std::nullopt); });
    KV_CHECK_EQ(f.get(id).at("etag"), Json(etag3));
    KV_CHECK_EQ(f.get(id).at("n_messages"), Json(6));
}

KV_TEST(service_tiers_round_trip) {
    Fixture f;
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const std::string etag = text_of(f.get(id).at("etag"));
    const Json record = f.get(id);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));

    // vram -> memory
    Json s = f.patch(id, Tier::memory);
    KV_CHECK_EQ(s.at("tier"), Json("memory"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));
    KV_CHECK(s.at("state").at("bytes").get<uint64_t>() > 0);
    KV_CHECK_EQ(s.at("state").at("sha256").get<std::string>().size(), size_t(64));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    // PATCH to the current tier is a no-op
    KV_CHECK_EQ(f.patch(id, Tier::memory), s);

    // memory -> disk
    s = f.patch(id, Tier::disk);
    KV_CHECK_EQ(s.at("tier"), Json("disk"));
    const std::vector<uint8_t> blob = read_file(f.session_file(id, "state.bin"));
    KV_CHECK_EQ(blob.size(), s.at("state").at("bytes").get<uint64_t>());
    KV_CHECK_EQ(s.at("state").at("sha256"), Json(to_hex(sha256(blob))));
    const Json meta = Json::parse(read_file(f.session_file(id, "meta.json")));
    KV_CHECK_EQ(meta.at("tier"), Json("disk"));
    KV_CHECK_EQ(meta.at("state"), s.at("state"));
    KV_CHECK_EQ(meta.at("etag"), Json(etag));

    // disk -> memory -> vram
    s = f.patch(id, Tier::memory);
    KV_CHECK_EQ(s.at("tier"), Json("memory"));
    s = f.patch(id, Tier::vram);
    KV_CHECK_EQ(s.at("tier"), Json("vram"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));

    // tiers never touch the record
    const Json after = f.get(id);
    for (const char * key : {"etag", "messages", "n_messages", "n_tokens", "context_tokens", "usage", "created_at"}) {
        KV_CHECK_EQ(after.at(key), record.at(key));
    }
    // the context covers exactly what the record says: the token stream minus the last sampled token
    // when the turn ended at max_tokens (it is pending and is fed with the next turn)
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), size_t(after.at("kv_tokens").get<int>())));
    const int covered = after.at("kv_tokens").get<int>();
    KV_CHECK(covered > 0 && covered <= after.at("n_tokens").get<int>());

    // the disk copy outlives the promotion until the tokens change
    KV_CHECK(file_exists(f.session_file(id, "state.bin")));
    const Json r = f.turn(id, "three");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    KV_CHECK_EQ(f.get(id).at("state"), Json(nullptr));

    // A session without tokens has no state: every PATCH is a no-op and the tier stays vram.
    const std::string fresh = f.put();
    KV_CHECK_EQ(f.patch(fresh, Tier::disk).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.patch(fresh, Tier::memory).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.patch(fresh, Tier::vram).at("tier"), Json("vram"));
    KV_CHECK(!file_exists(f.session_file(fresh, "state.bin")));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    // ... and its first turn builds the context
    const Json first = f.turn(fresh, "hello");
    KV_CHECK_EQ(first.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(first.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(2));
}

KV_TEST(service_restart_keeps_sessions_and_etags) {
    Fixture f;
    const std::string a = f.put();
    f.turn(a, "a1");
    f.turn(a, "a2");
    const std::string b = f.put();
    f.turn(b, "b1");
    f.patch(b, Tier::disk);
    const std::vector<Json> sa = f.get(a).at("messages").get<std::vector<Json>>();
    const std::vector<Json> sb = f.get(b).at("messages").get<std::vector<Json>>();
    const std::string etag_a = text_of(f.get(a).at("etag"));
    const int a_tokens = f.get(a).at("kv_tokens");   // what the parked state covers: the cached tokens of the next turn

    f.restart();

    KV_CHECK_EQ(f.list().at("sessions").size(), size_t(2));
    KV_CHECK_EQ(f.get(a).at("tier"), Json("disk"));   // parked by the shutdown
    KV_CHECK_EQ(f.get(b).at("tier"), Json("disk"));
    KV_CHECK_EQ(f.get(a).at("messages"), array_of(sa));
    KV_CHECK_EQ(f.get(b).at("messages"), array_of(sb));
    KV_CHECK_EQ(f.get(a).at("etag"), Json(etag_a));
    KV_CHECK(file_exists(f.session_file(a, "state.bin")));

    // the chain continues from the parked state...
    const Json r = f.turn(a, "a3");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("moved"));
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), Json(a_tokens));
    // ... and is the chain of a session that never restarted
    const std::string c = f.put();
    f.turn(c, "a1");
    f.turn(c, "a2");
    f.turn(c, "a3");
    KV_CHECK_EQ(f.get(a).at("etag"), f.get(c).at("etag"));
    KV_CHECK_EQ(f.get(a).at("messages"), f.get(c).at("messages"));
    KV_CHECK_EQ(f.get(a).at("n_tokens"), f.get(c).at("n_tokens"));
}

KV_TEST(service_lost_state_is_rebuilt) {
    Fixture f;
    const std::string id = f.put();
    f.turn(id, "one");
    f.patch(id, Tier::disk);
    f.stop();
    const fs::path bin = f.session_file(id, "state.bin");
    std::vector<uint8_t> damaged = read_file(bin);
    damaged[damaged.size() / 2] ^= 0xFF;   // damaged while the server was down
    write_file_atomic(bin, damaged);
    f.start();

    const Json s = f.get(id);
    KV_CHECK_EQ(s.at("tier"), Json("none"));   // noticed at startup
    KV_CHECK_EQ(s.at("state"), Json(nullptr));
    KV_CHECK(s.at("n_tokens").get<int>() > 0);   // the record is intact
    KV_CHECK(!file_exists(bin));

    // the next turn rebuilds the state from the stored tokens
    const Json r = f.turn(id, "two");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reprefilled"));
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(f.get(id).at("tier"), Json("vram"));

    // A state.bin that no record describes (a turn was interrupted before it could be removed) is an orphan.
    const std::string other = f.put();
    f.turn(other, "x");
    f.patch(other, Tier::disk);
    f.stop();
    const fs::path meta_path = f.session_file(other, "meta.json");
    Json meta = Json::parse(read_file(meta_path));
    meta["state"] = nullptr;
    write_file_atomic(meta_path, bytes_of(meta.dump()));
    f.start();
    KV_CHECK(!file_exists(f.session_file(other, "state.bin")));
    KV_CHECK_EQ(f.get(other).at("tier"), Json("none"));
    KV_CHECK_EQ(f.get(other).at("messages").size(), size_t(2));
}

KV_TEST(service_state_moves_off) {
    Fixture f(4096, false);   // the conservative mode
    Fixture reference;        // the same turns with moves allowed
    const std::string id = f.put();
    const std::string ref = reference.put();

    f.turn(id, "one");
    f.patch(id, Tier::memory);
    Json r = f.turn(id, "two");   // promoted from memory
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reprefilled"));
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), Json(0));

    f.turn(id, "three");
    f.patch(id, Tier::disk);
    r = f.turn(id, "four");   // promoted from disk
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reprefilled"));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    // ... while the session is in vram nothing is moved and the state is reused
    r = f.turn(id, "five");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reused"));

    for (const char * text : {"one", "two", "three", "four", "five"}) {
        reference.turn(ref, text);
    }
    KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
    KV_CHECK_EQ(f.get(id).at("messages"), reference.get(ref).at("messages"));
}

KV_TEST(service_invalid_parked_state_is_discarded) {
    Fixture f(4096, true, EvictPolicy::lru, 65536, true);   // every saved state fails validation
    const std::string id = f.put();
    f.turn(id, "one");

    // an explicit promotion
    Json s = f.patch(id, Tier::memory);
    KV_CHECK_EQ(s.at("state").is_object(), true);
    s = f.patch(id, Tier::vram);
    KV_CHECK_EQ(s.at("tier"), Json("vram"));
    KV_CHECK_EQ(s.at("state"), Json(nullptr));   // the useless copy is gone
    KV_CHECK_EQ(f.engine->live_ids().size(), size_t(1));
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), size_t(f.get(id).at("kv_tokens").get<int>())));

    // a continuation from memory
    f.turn(id, "two");
    f.patch(id, Tier::memory);
    Json r = f.turn(id, "three");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reprefilled"));
    KV_CHECK_EQ(f.get(id).at("state"), Json(nullptr));

    // a continuation from disk
    f.patch(id, Tier::disk);
    r = f.turn(id, "four");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reprefilled"));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));

    Fixture reference;
    const std::string ref = reference.put();
    for (const char * text : {"one", "two", "three", "four"}) {
        reference.turn(ref, text);
    }
    KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
}

KV_TEST(service_growth) {
    // 1024 tokens do not hold a 900-byte message and 512 generated tokens
    Fixture f;
    const std::string id = f.put(1024);
    Json r = f.turn(id, "short", 16);
    KV_CHECK_EQ(r.at("context_tokens"), Json(1024));
    KV_CHECK_EQ(r.at("diagnostics").at("grown"), Json(false));

    r = f.cont(id, {user(std::string(900, 'x'))}, text_of(f.get(id).at("etag")), 512);
    KV_CHECK_EQ(r.at("context_tokens"), Json(2048));
    KV_CHECK_EQ(r.at("diagnostics").at("grown"), Json(true));
    KV_CHECK_EQ(r.at("diagnostics").at("grow_by_copy"), Json(true));
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("moved"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));   // the small context is gone
    KV_CHECK_EQ(f.engine->context_capacity(f.engine->live_ids().at(0)), 2048u);
    KV_CHECK_EQ(f.get(id).at("context_tokens"), Json(2048));
    const Json r2 = f.turn(id, "after growth");
    KV_CHECK_EQ(r2.at("diagnostics").at("state_source"), Json("reused"));   // the copied state is used

    // growth rebuilds instead of copying when moves are off
    Fixture g(4096, false);
    const std::string gid = g.put(1024);
    g.turn(gid, "short", 16);
    const Json r3 = g.cont(gid, {user(std::string(900, 'x'))}, text_of(g.get(gid).at("etag")), 512);
    KV_CHECK_EQ(r3.at("diagnostics").at("grown"), Json(true));
    KV_CHECK_EQ(r3.at("diagnostics").at("grow_by_copy"), Json(false));
    KV_CHECK_EQ(r3.at("diagnostics").at("state_source"), Json("reprefilled"));
    g.turn(gid, "after growth");
    KV_CHECK_EQ(g.get(gid).at("etag"), f.get(id).at("etag"));   // the path does not matter for the record
    KV_CHECK_EQ(g.get(gid).at("n_tokens"), f.get(id).at("n_tokens"));

    // more than the maximum allows: refused, nothing changed
    Fixture h(4096, true, EvictPolicy::lru, 2048);
    const std::string hid = h.put(1024);
    h.turn(hid, "short", 16);
    const Json before = h.get(hid);
    expect_error(409, "context_overflow", [&] { h.cont(hid, {user(std::string(5000, 'x'))}, text_of(before.at("etag")), 512); });
    KV_CHECK_EQ(h.get(hid), before);
    KV_CHECK_EQ(h.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(h.engine->context_capacity(h.engine->live_ids().at(0)), 1024u);
}

KV_TEST(service_eviction) {
    // 4096 MiB hold three contexts of 8192 tokens (256 MiB + 128 KiB per token = 1.25 GiB), not four
    Fixture f;
    const std::string a = f.put();
    const std::string b = f.put();
    const std::string c = f.put();
    f.turn(a, "a");
    f.turn(b, "b");
    f.turn(c, "c");
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(3));

    const std::string d = f.put();
    const Json r = f.turn(d, "d");
    KV_CHECK_EQ(r.at("diagnostics").at("evicted"), Json::array({a}));   // the least recently used
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(f.get(a).at("tier"), Json("memory"));
    KV_CHECK_EQ(f.get(b).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.get(c).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.get(d).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(3));
    const Json evicted = f.get(a);
    KV_CHECK(evicted.at("state").is_object());

    // a comes back from memory: the next least recently used session makes room
    const Json r2 = f.turn(a, "a2");
    KV_CHECK_EQ(r2.at("diagnostics").at("evicted"), Json::array({b}));
    KV_CHECK_EQ(r2.at("diagnostics").at("state_source"), Json("moved"));
    KV_CHECK_EQ(r2.at("diagnostics").at("cached_tokens"), evicted.at("kv_tokens"));   // what the parked state covers
    KV_CHECK_EQ(f.get(a).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.get(b).at("tier"), Json("memory"));
    // the history of a is exactly what it would be without evictions
    Fixture reference;
    const std::string ref = reference.put();
    reference.turn(ref, "a");
    reference.turn(ref, "a2");
    KV_CHECK_EQ(f.get(a).at("etag"), reference.get(ref).at("etag"));
    KV_CHECK_EQ(f.get(a).at("messages"), reference.get(ref).at("messages"));

    // with eviction disabled nothing is demoted and the request fails
    Fixture g(4096, true, EvictPolicy::never);
    const std::string ga = g.put();
    const std::string gb = g.put();
    const std::string gc = g.put();
    const std::string gd = g.put();
    g.turn(ga, "a");
    g.turn(gb, "b");
    g.turn(gc, "c");
    const Json before_a = g.get(ga);
    const Json before_b = g.get(gb);
    const Json before_d = g.get(gd);
    expect_error(409, "vram_full", [&] { g.turn(gd, "d"); });
    KV_CHECK_EQ(g.get(ga), before_a);
    KV_CHECK_EQ(g.get(gb), before_b);
    KV_CHECK_EQ(g.get(gd), before_d);
    KV_CHECK_EQ(g.get(ga).at("tier"), Json("vram"));
    KV_CHECK_EQ(g.get(gc).at("tier"), Json("vram"));
    KV_CHECK_EQ(g.engine->live_contexts(), size_t(3));
    // parking a session by hand makes room
    g.patch(ga, Tier::memory);
    const Json ok = g.turn(gd, "d");
    KV_CHECK_EQ(ok.at("diagnostics").at("evicted"), Json::array());
    KV_CHECK_EQ(g.get(gd).at("tier"), Json("vram"));
}

KV_TEST(service_continuation_from_every_tier) {
    for (const Tier tier : {Tier::memory, Tier::disk, Tier::none}) {
        Fixture f;
        const std::string id = f.put();
        f.turn(id, "one");
        const Json parked = tier == Tier::none ? f.get(id) : f.patch(id, tier);
        if (tier == Tier::none) {
            // a lost state: park on disk, damage the file, ask for it in memory
            f.patch(id, Tier::disk);
            const fs::path bin = f.session_file(id, "state.bin");
            std::vector<uint8_t> damaged = read_file(bin);
            damaged[20] ^= 1;
            write_file_atomic(bin, damaged);
            expect_error(409, "state_lost", [&] { f.patch(id, Tier::memory); });
            KV_CHECK(!file_exists(bin));
        }
        KV_CHECK_EQ(f.get(id).at("tier"), Json(name(tier)));
        KV_CHECK_EQ(f.get(id).at("etag"), Json(etag_of({user("one"), parked.at("messages").at(1)})));
        KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));

        // one call per turn: the continuation promotes the session itself
        const Json r = f.turn(id, "two");
        const Json d = r.at("diagnostics");
        KV_CHECK_EQ(d.at("state_source"), Json(tier == Tier::none ? "reprefilled" : "moved"));
        KV_CHECK_EQ(d.at("cached_tokens"), Json(tier == Tier::none ? 0 : parked.at("kv_tokens").get<int>()));
        KV_CHECK_EQ(f.get(id).at("tier"), Json("vram"));
        KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
        KV_CHECK(!file_exists(f.session_file(id, "state.bin")));   // no copy of the previous turn is left
        KV_CHECK_EQ(f.get(id).at("state"), Json(nullptr));
        KV_CHECK_EQ(f.turn(id, "three").at("diagnostics").at("state_source"), Json("reused"));

        // the chain is the one of a session that was never parked
        Fixture reference;
        const std::string ref = reference.put();
        reference.turn(ref, "one");
        reference.turn(ref, "two");
        reference.turn(ref, "three");
        KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
        KV_CHECK_EQ(f.get(id).at("n_tokens"), reference.get(ref).at("n_tokens"));
    }
}

KV_TEST(service_etag_is_a_function_of_the_history) {
    Fixture f;
    const std::string a = f.put();
    f.turn(a, "one");
    f.turn(a, "two");
    const std::string chain_a = text_of(f.get(a).at("etag"));
    const Json messages_a = f.get(a).at("messages");
    KV_CHECK_EQ(Json(chain_a), Json(etag_of(messages_a.get<std::vector<Json>>())));

    // the same history in another live session: the same etag, although the session id differs
    const std::string b = f.put();
    f.turn(b, "one");
    f.turn(b, "two");
    KV_CHECK_EQ(f.get(b).at("etag"), Json(chain_a));
    KV_CHECK(f.get(b).at("id") != f.get(a).at("id"));

    // delete, create again, send the same messages: every etag of the chain is reproduced
    const std::vector<Json> history = messages_a.get<std::vector<Json>>();
    f.del(a);
    const std::string c = f.put();
    std::string etag_c = empty_etag();
    std::vector<Json> replayed;
    for (size_t i = 0; i < history.size(); i += 2) {
        KV_CHECK_EQ(Json(etag_c), Json(etag_of(replayed)));
        const Json r = f.cont(c, {history[i]}, etag_c);
        KV_CHECK_EQ(r.at("message"), history[i + 1]);   // the fake engine is deterministic
        replayed.push_back(history[i]);
        replayed.push_back(r.at("message"));
        etag_c = text_of(r.at("etag"));
    }
    KV_CHECK_EQ(Json(etag_c), Json(chain_a));
    KV_CHECK_EQ(f.get(c).at("messages"), messages_a);
}

std::vector<std::string> keys_of(const Json & object) {
    std::vector<std::string> keys;
    for (auto it = object.begin(); it != object.end(); ++it) {
        keys.push_back(it.key());
    }
    return keys;
}

KV_TEST(service_reply_and_its_thinking) {
    // The fake engine in channels mode reports the first half of every reply as thinking; the service
    // stores and returns the reply as {"role", "content", "reasoning_content"} and hashes exactly that.
    Fixture f(4096, true, EvictPolicy::lru, 65536, false, true);
    const std::string id = f.put();
    const Json r = f.turn(id, "What is two plus two?", 40);
    const Json message = r.at("message");
    KV_CHECK_EQ(keys_of(message), std::vector<std::string>({"content", "reasoning_content", "role"}));
    KV_CHECK_EQ(message.at("role"), Json("assistant"));
    KV_CHECK(message.at("content").get<std::string>().size() > 0);
    KV_CHECK(message.at("reasoning_content").get<std::string>().size() > 0);
    KV_CHECK(message.at("content") != message.at("reasoning_content"));
    KV_CHECK_EQ(f.get(id).at("messages"), std::vector<Json>({user("What is two plus two?"), message}));
    KV_CHECK_EQ(r.at("etag"), Json(etag_of({user("What is two plus two?"), message})));
    const Json r2 = f.turn(id, "And plus three?", 40);
    KV_CHECK_EQ(r2.at("diagnostics").at("state_source"), Json("reused"));   // the reply with its thinking stays in the conversation
    KV_CHECK_EQ(r2.at("etag"), Json(etag_of({user("What is two plus two?"), message, user("And plus three?"), r2.at("message")})));

    // A reply of a single word has no thinking to report: the member is left out, not sent empty.
    const std::string one = f.put();
    const Json r3 = f.turn(one, "One word.", 6);
    KV_CHECK_EQ(keys_of(r3.at("message")), std::vector<std::string>({"content", "role"}));
    KV_CHECK_EQ(f.get(one).at("etag"), Json(etag_of({user("One word."), r3.at("message")})));

    // Without channels a reply never has the member.
    Fixture plain;
    const Json p = plain.turn(plain.put(), "hello", 40);
    KV_CHECK_EQ(keys_of(p.at("message")), std::vector<std::string>({"content", "role"}));

    // A client may send an assistant message with its reasoning: stored and hashed like any other member.
    Fixture g(4096, true, EvictPolicy::lru, 65536, false, true);
    const std::string gid = g.put();
    const Json thought = Json::parse(R"({"role":"assistant","content":"Four.","reasoning_content":"Two and two make four."})");
    const Json asked = user("Times ten?");
    const Json r4 = g.cont(gid, {thought, asked}, empty_etag(), 40);
    KV_CHECK_EQ(r4.at("etag"), Json(etag_of({thought, asked, r4.at("message")})));
    KV_CHECK_EQ(g.get(gid).at("messages").at(0), thought);
}

KV_TEST(service_canonical_state) {
    // --canonical-state on: every turn continues from a restored state, so a turn does not depend on
    // where the state was before it. The record is the same as without the option.
    Fixture f(4096, true, EvictPolicy::lru, 65536, false, false, true);
    Fixture reference;
    const std::string id = f.put();
    const std::string ref = reference.put();
    // The first turn of a new session has no state to restore: it is "reused" as everywhere else.
    const char * texts[] = {"one", "two", "three"};
    const char * expected[] = {"reused", "moved", "moved"};
    for (size_t i = 0; i < 3; i++) {
        const std::vector<ContextId> before = f.engine->live_ids();
        const Json r = f.turn(id, texts[i]);
        KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json(expected[i]));
        KV_CHECK_EQ(std::make_pair(r.at("diagnostics").at("grown"), r.at("diagnostics").at("grow_by_copy")), std::make_pair(Json(false), Json(false)));
        reference.turn(ref, texts[i]);
        if (i > 0) {
            // the round trip happens in the session's own context: the reply is the one of the reference
            KV_CHECK_EQ(f.engine->live_ids(), before);
            KV_CHECK_EQ(r.at("message"), reference.get(ref).at("messages").back());
        }
    }
    KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
    KV_CHECK_EQ(f.get(id).at("n_tokens"), reference.get(ref).at("n_tokens"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    // parked sessions are restored as everywhere else
    f.patch(id, Tier::memory);
    KV_CHECK_EQ(f.turn(id, "four").at("diagnostics").at("state_source"), Json("moved"));
    KV_CHECK_EQ(f.get(id).at("tier"), Json("vram"));
    reference.turn(ref, "four");
    // When the round trip fails in the session's own context, the state goes through memory: the session
    // is promoted again into a new context, with the same reply and record as when nothing failed.
    {
        const std::vector<ContextId> before = f.engine->live_ids();
        f.engine->break_reload();
        const Json r = f.turn(id, "five");
        KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("moved"));
        KV_CHECK_EQ(r.at("message"), reference.turn(ref, "five").at("message"));
        KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
        KV_CHECK_EQ(f.get(id).at("tier"), Json("vram"));
        KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
        KV_CHECK(f.engine->live_ids() != before);
        KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), size_t(f.get(id).at("kv_tokens").get<int>())));
        // the next turn makes its round trip in that context
        KV_CHECK_EQ(f.turn(id, "six").at("diagnostics").at("state_source"), Json("moved"));
        KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
        KV_CHECK_EQ(f.get(id).at("etag"), reference.turn(ref, "six").at("etag"));
    }
    // growth still works: by copy from the old context into the larger one
    Fixture g(4096, true, EvictPolicy::lru, 65536, false, false, true);
    const std::string gid = g.put(1024);
    g.turn(gid, "short", 16);
    const Json big = g.cont(gid, {user(std::string(900, 'x'))}, text_of(g.get(gid).at("etag")), 256);
    KV_CHECK_EQ(big.at("context_tokens"), Json(2048));
    KV_CHECK_EQ(std::make_pair(big.at("diagnostics").at("grown"), big.at("diagnostics").at("grow_by_copy")), std::make_pair(Json(true), Json(true)));
    KV_CHECK_EQ(big.at("diagnostics").at("state_source"), Json("moved"));
    // with moves off there is nothing to restore: the option has no effect
    Fixture h(4096, false, EvictPolicy::lru, 65536, false, false, true);
    const std::string hid = h.put();
    h.turn(hid, "one");
    KV_CHECK_EQ(h.turn(hid, "two").at("diagnostics").at("state_source"), Json("reused"));
}

KV_TEST(service_fallback_when_the_reply_is_not_found) {
    // The stored token stream is used as it is. When the engine cannot find the last reply in the rendering
    // (a template that changed or split the text), the whole conversation is rendered again: that stream
    // does not extend the stored one (it lacks the model's sampled ids), so everything is fed again and
    // the response says so.
    Fixture f;
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const Json before = f.get(id);
    f.engine->lose_the_reply();
    const Json r = f.turn(id, "three");
    KV_CHECK_EQ(r.at("diagnostics").at("prefix_mismatch"), Json(true));
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reprefilled"));
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(f.get(id).at("tier"), Json("vram"));
    // afterwards the session is consistent again: the next turn is cached
    const int held_before = f.get(id).at("kv_tokens");
    const Json r2 = f.turn(id, "four");
    KV_CHECK_EQ(r2.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK_EQ(r2.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(r2.at("diagnostics").at("cached_tokens"), Json(held_before));
    // the record was never at risk
    KV_CHECK_EQ(f.get(id).at("n_messages"), Json(8));
    KV_CHECK(before.at("etag") != f.get(id).at("etag"));

    // The normal path: the stored stream is the prefix of the next prompt, byte for byte.
    Fixture g;
    const std::string gid = g.put();
    g.turn(gid, "one");
    const Json stored = g.get(gid);
    const std::vector<Token> stream = g.service->session_tokens(gid);
    KV_CHECK_EQ(stream.size(), size_t(stored.at("n_tokens").get<int>()));
    g.turn(gid, "two");
    const std::vector<Token> longer = g.service->session_tokens(gid);
    KV_CHECK_EQ(std::vector<Token>(longer.begin(), longer.begin() + std::ptrdiff_t(stream.size())), stream);
    Fixture reference;
    const std::string ref = reference.put();
    reference.turn(ref, "one");
    reference.turn(ref, "two");
    KV_CHECK_EQ(g.get(gid).at("etag"), reference.get(ref).at("etag"));
    KV_CHECK_EQ(g.get(gid).at("n_tokens"), reference.get(ref).at("n_tokens"));
}

KV_TEST(service_tokens_of_another_engine_are_dropped) {
    Fixture f;
    const std::string id = f.put();
    f.turn(id, "one");
    f.patch(id, Tier::disk);
    f.stop();
    const fs::path meta_path = f.session_file(id, "meta.json");
    Json meta = Json::parse(read_file(meta_path));
    meta["engine"] = "another-engine-v9";
    write_file_atomic(meta_path, bytes_of(meta.dump()));
    f.start();
    // The session survives with its messages; the cached tokens and the state are not usable, so it
    // behaves like a new session: tier vram (nothing to restore), and the first turn feeds everything.
    const Json s = f.get(id);
    KV_CHECK_EQ(s.at("tier"), Json("vram"));
    KV_CHECK_EQ(s.at("n_tokens"), Json(0));
    KV_CHECK_EQ(s.at("kv_tokens"), Json(0));
    KV_CHECK_EQ(s.at("n_messages"), Json(2));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    ContinuationRequest r = Fixture::request({user("two")}, text_of(s.at("etag")));
    const Json res = f.service->continuation(id, r, std::nullopt);
    KV_CHECK_EQ(res.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(res.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(f.get(id).at("n_messages"), Json(4));
    KV_CHECK_EQ(f.get(id).at("kv_tokens").get<int>() > 0, true);
}
