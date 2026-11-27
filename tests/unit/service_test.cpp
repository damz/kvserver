// service_test.cpp - the service against the fake engine: the manual KV lifecycle (tiers, capacity,
// refusals that change nothing, the history of transitions), preconditions, restarts, lost or invalid
// states, and the etag chain, which is always compared with etag_of() over the stored messages.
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

    // `setup` changes engine_config and config before the service starts
    explicit Fixture(const std::function<void(Fixture &)> & setup = nullptr) : store(dir / "sessions") {
        config.canonical_state = false;   // the plain behaviour; the tests of the round trip turn it on
        if (setup) {
            setup(*this);
        }
        start();
    }
    ~Fixture() {
        if (service) {
            service->shutdown();
        }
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
    Json patch(const std::string & id, Tier tier) {
        PatchSessionRequest r;
        r.tier = tier;
        return service->patch_session(id, r);
    }
    Json resize(const std::string & id, uint32_t context_tokens) {
        PatchSessionRequest r;
        r.context_tokens = context_tokens;
        return service->patch_session(id, r);
    }
    void del(const std::string & id) { service->delete_session(id); }
    std::string tier(const std::string & id) { return text_of(get(id).at("tier")); }
    std::string etag(const std::string & id) { return text_of(get(id).at("etag")); }
    // the events of the session's history, oldest first
    std::vector<std::string> events(const std::string & id) {
        std::vector<std::string> out;
        const Json session = get(id);
        for (const Json & entry : session.at("history")) {
            out.push_back(text_of(entry.at("event")) + ":" + text_of(entry.at("from")) + ">" + text_of(entry.at("to")));
        }
        return out;
    }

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
        return cont(id, {user(text)}, etag(id), max_tokens);
    }
    // a turn as a Turn object: for the tests that watch or cancel it
    TurnPtr submit(const std::string & id, std::vector<Json> messages, int max_tokens,
                   const std::function<void(TurnRequest &)> & change = nullptr) {
        TurnRequest r;
        r.request_id = "test";
        r.session = id;
        r.etag = etag(id);
        for (const Json & m : messages) {
            r.messages.push_back(message_view(m));
        }
        r.gen.max_tokens = max_tokens;
        if (change) {
            change(r);
        }
        return service->submit(std::move(r));
    }
    static Json wait(const TurnPtr & turn) {
        std::vector<Token> ignored;
        while (!turn->wait_tokens(SIZE_MAX, std::chrono::milliseconds(1000), ignored)) {
        }
        return turn->result();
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

std::vector<std::string> keys_of(const Json & object) {
    std::vector<std::string> keys;
    for (auto it = object.begin(); it != object.end(); ++it) {
        keys.push_back(it.key());
    }
    return keys;
}

const Json kTools = Json::parse(R"([{"name":"lookup","description":"looks a thing up","parameters":{"type":"object","properties":{"q":{"type":"string"}}}},
                                    {"name":"add","parameters":{"type":"object"}}])");

}   // namespace

KV_TEST(service_create_read_delete) {
    Fixture f;
    CreateSessionRequest request;
    const Json created = f.service->create_session(request);
    KV_CHECK_EQ(created.at("etag"), Json(empty_etag()));
    KV_CHECK_EQ(created.at("tier"), Json("vram"));
    KV_CHECK_EQ(created.at("n_messages"), Json(0));
    KV_CHECK_EQ(created.at("n_tokens"), Json(0));
    KV_CHECK_EQ(created.at("kv_tokens"), Json(0));
    KV_CHECK_EQ(created.at("context_tokens"), Json(8192));
    KV_CHECK_EQ(created.at("messages"), Json::array());
    KV_CHECK_EQ(created.at("state"), Json(nullptr));
    KV_CHECK_EQ(created.at("busy"), Json(false));
    KV_CHECK_EQ(created.at("usage"),
                parse(R"({"prompt_tokens":0,"generation_tokens":0,"reasoning_tokens":0,"total_tokens":0,"cached_tokens":0,"requests":0})"));
    KV_CHECK_EQ(created.at("created_at"), created.at("updated_at"));
    KV_CHECK_EQ(created.at("history").size(), size_t(1));
    KV_CHECK_EQ(created.at("history").at(0).at("event"), Json("created"));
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
    // every listing shows where each state is and how large its context is
    const Json expected_summary = Json{{"id", id}, {"etag", empty_etag()}, {"tier", "vram"}, {"n_messages", 0}, {"n_tokens", 0}, {"kv_tokens", 0},
                                        {"context_tokens", 8192}, {"updated_at", created.at("updated_at")}, {"busy", false}};
    KV_CHECK_EQ(by_id(list, id), expected_summary);
    KV_CHECK(!by_id(list, small).contains("messages"));   // the list holds summaries only

    expect_error(404, "session_not_found", [&] { f.get("00000000000000000000000000000000"); });
    f.del(id);
    expect_error(404, "session_not_found", [&] { f.get(id); });
    expect_error(404, "session_not_found", [&] { f.del(id); });
    expect_error(404, "session_not_found", [&] { f.patch(id, Tier::disk); });
    expect_error(404, "session_not_found", [&] { f.cont(id, {user("x")}, empty_etag()); });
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
        // every response says where the state is, how much it covers and how large its context is
        KV_CHECK_EQ(r.at("tier"), Json("vram"));
        KV_CHECK_EQ(r.at("context_tokens"), Json(8192));
        const Json d = r.at("diagnostics");
        KV_CHECK_EQ(d.at("state_source"), Json("reused"));
        KV_CHECK_EQ(d.at("cached_tokens"), Json(previous_tokens));   // everything before this turn was cached
        KV_CHECK_EQ(r.at("usage").at("cached_tokens"), Json(previous_tokens));
        KV_CHECK_EQ(d.at("prefix_mismatch"), Json(false));
        KV_CHECK_EQ(d.at("stop_reason").get<std::string>() == "stop" || d.at("stop_reason").get<std::string>() == "length", true);

        const Json s = f.get(id);
        KV_CHECK_EQ(s.at("tier"), Json("vram"));
        KV_CHECK_EQ(s.at("n_messages"), Json(history.size()));
        KV_CHECK_EQ(s.at("messages"), array_of(history));
        KV_CHECK_EQ(s.at("etag"), Json(etag));
        KV_CHECK_EQ(s.at("usage").at("requests"), Json(turn + 1));
        KV_CHECK_EQ(r.at("kv_tokens"), s.at("kv_tokens"));
        previous_tokens = s.at("kv_tokens");   // what the context held when the turn started
        cached_total += d.at("cached_tokens").get<int>();
    }
    KV_CHECK(previous_tokens > 0);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(f.get(id).at("usage").at("cached_tokens"), Json(cached_total));
    KV_CHECK_EQ(f.events(id), std::vector<std::string>({"created:none>vram"}));   // turns are not transitions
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
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));   // a refused request allocates nothing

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

    // an older etag of the same session is refused as well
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
    const std::string etag = f.etag(id);
    const Json record = f.get(id);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));

    // vram -> memory
    Json s = f.patch(id, Tier::memory);
    KV_CHECK_EQ(s.at("tier"), Json("memory"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));
    KV_CHECK(s.at("state").at("bytes").get<uint64_t>() > 0);
    KV_CHECK_EQ(s.at("state").at("sha256").get<std::string>().size(), size_t(64));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    // PATCH to the current tier is a no-op: no transition is recorded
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

    // every transition is in the history, with the tier before and after
    KV_CHECK_EQ(f.events(id), std::vector<std::string>({"created:none>vram", "moved:vram>memory", "moved:memory>disk", "moved:disk>memory",
                                                        "moved:memory>vram"}));
    const Json last = f.get(id).at("history").back();
    KV_CHECK_EQ(last.at("detail"), Json("state loaded"));
    KV_CHECK_EQ(last.at("kv_tokens"), record.at("kv_tokens"));
    KV_CHECK_EQ(last.at("context_tokens"), Json(8192));

    // tiers never touch the record
    const Json after = f.get(id);
    for (const char * key : {"etag", "messages", "n_messages", "n_tokens", "kv_tokens", "context_tokens", "usage", "created_at"}) {
        KV_CHECK_EQ(after.at(key), record.at(key));
    }
    // the context covers exactly what the record says: the token stream minus the last sampled token
    // when the turn ended at max_tokens (it is pending and is fed with the next turn)
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), size_t(after.at("kv_tokens").get<int>())));
    const int covered = after.at("kv_tokens").get<int>();
    KV_CHECK(covered > 0 && covered <= after.at("n_tokens").get<int>());

    // the disk copy outlives the move to vram until the tokens change
    KV_CHECK(file_exists(f.session_file(id, "state.bin")));
    const Json r = f.turn(id, "three");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), Json(covered));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    KV_CHECK_EQ(f.get(id).at("state"), Json(nullptr));

    // A session without tokens has no state: every PATCH of its tier is a no-op and the tier stays vram.
    const std::string fresh = f.put();
    KV_CHECK_EQ(f.patch(fresh, Tier::disk).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.patch(fresh, Tier::memory).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.patch(fresh, Tier::vram).at("tier"), Json("vram"));
    KV_CHECK(!file_exists(f.session_file(fresh, "state.bin")));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    // ... and its first turn creates the context
    const Json first = f.turn(fresh, "hello");
    KV_CHECK_EQ(first.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(first.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(2));
}

KV_TEST(service_a_continuation_never_moves_a_state) {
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
            KV_CHECK_EQ(f.events(id).back(), std::string("state_lost:disk>none"));
        }
        KV_CHECK_EQ(f.tier(id), std::string(name(tier)));
        KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));

        // the continuation is refused, names the tier, and changes nothing
        const Json before = f.get(id);
        const ApiError e = expect_error(409, "not_resident", [&] { f.turn(id, "two"); });
        KV_CHECK_EQ(e.to_json().at("error").at("details").at(0).at("field"), Json("tier"));
        KV_CHECK_EQ(e.to_json().at("error").at("details").at(0).at("code"), Json(name(tier)));
        KV_CHECK_EQ(f.get(id), before);
        KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));

        // the client moves the state, then continues
        const Json moved = f.patch(id, Tier::vram);
        KV_CHECK_EQ(moved.at("tier"), Json("vram"));
        KV_CHECK_EQ(moved.at("history").back().at("detail"), Json(tier == Tier::none ? "rebuilt from the tokens" : "state loaded"));
        const Json r = f.turn(id, "two");
        KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reused"));
        KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), parked.at("kv_tokens"));
        KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
        KV_CHECK(!file_exists(f.session_file(id, "state.bin")));   // no copy of the previous turn is left
        KV_CHECK_EQ(f.get(id).at("state"), Json(nullptr));

        // the chain is the one of a session that was never parked
        Fixture reference;
        const std::string ref = reference.put();
        reference.turn(ref, "one");
        reference.turn(ref, "two");
        KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
        KV_CHECK_EQ(f.get(id).at("n_tokens"), reference.get(ref).at("n_tokens"));
    }
}

KV_TEST(service_nothing_is_evicted) {
    // 4096 MiB hold three contexts of 8192 tokens (256 MiB + 128 KiB per token = 1.25 GiB), not four
    Fixture f;
    const std::string a = f.put();
    const std::string b = f.put();
    const std::string c = f.put();
    const std::string d = f.put();
    f.turn(a, "a");
    f.turn(b, "b");
    f.turn(c, "c");
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(3));
    const Json before_a = f.get(a);
    const Json before_d = f.get(d);
    // the first turn of d needs a context: refused, and no session is touched
    expect_error(409, "vram_full", [&] { f.turn(d, "d"); });
    KV_CHECK_EQ(f.get(a), before_a);
    KV_CHECK_EQ(f.get(d), before_d);
    for (const std::string & id : {a, b, c}) {
        KV_CHECK_EQ(f.tier(id), std::string("vram"));
    }
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(3));
    // the client chooses what to park
    f.patch(a, Tier::memory);
    KV_CHECK_EQ(f.turn(d, "d").at("tier"), Json("vram"));
    // ... and bringing a back needs room as well
    const Json parked = f.get(a);
    expect_error(409, "vram_full", [&] { f.patch(a, Tier::vram); });
    KV_CHECK_EQ(f.get(a), parked);
    f.patch(b, Tier::disk);
    KV_CHECK_EQ(f.patch(a, Tier::vram).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.turn(a, "a2").at("diagnostics").at("cached_tokens"), parked.at("kv_tokens"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(3));
}

KV_TEST(service_capacity_is_explicit) {
    // 1024 tokens do not hold a 900-byte message and 512 generated tokens
    Fixture f;
    const std::string id = f.put(1024);
    f.turn(id, "short", 16);
    const Json before = f.get(id);
    const ApiError e = expect_error(409, "context_full", [&] { f.cont(id, {user(std::string(900, 'x'))}, f.etag(id), 512); });
    const Json detail = e.to_json().at("error").at("details").at(0);
    KV_CHECK_EQ(detail.at("field"), Json("context_tokens"));
    KV_CHECK_EQ(detail.at("code"), Json("needed_tokens"));
    const int needed = std::stoi(text_of(detail.at("message")));
    KV_CHECK(needed > 1024 && needed < 2048);
    KV_CHECK_EQ(f.get(id), before);
    KV_CHECK_EQ(f.engine->context_capacity(f.engine->live_ids().at(0)), 1024u);

    // one token less than needed is refused the same way; exactly the needed capacity is enough
    f.resize(id, uint32_t(needed - 1));
    expect_error(409, "context_full", [&] { f.cont(id, {user(std::string(900, 'x'))}, f.etag(id), 512); });
    const Json grown = f.resize(id, uint32_t(needed));
    KV_CHECK_EQ(grown.at("context_tokens"), Json(needed));
    KV_CHECK_EQ(grown.at("tier"), Json("vram"));
    KV_CHECK_EQ(grown.at("kv_tokens"), before.at("kv_tokens"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));   // the old context is gone
    KV_CHECK_EQ(f.engine->context_capacity(f.engine->live_ids().at(0)), uint32_t(needed));
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), size_t(before.at("kv_tokens").get<int>())));
    KV_CHECK_EQ(text_of(grown.at("history").back().at("event")), std::string("resized"));
    const Json r = f.cont(id, {user(std::string(900, 'x'))}, f.etag(id), 512);
    KV_CHECK_EQ(r.at("context_tokens"), Json(needed));
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), before.at("kv_tokens"));   // the copied state is used

    // a context cannot become smaller than what the session holds
    expect_error(409, "context_too_small", [&] { f.resize(id, 1024); });
    // a parked session only changes its record
    f.patch(id, Tier::disk);
    KV_CHECK_EQ(f.resize(id, 4096).at("tier"), Json("disk"));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));
    f.patch(id, Tier::vram);
    KV_CHECK_EQ(f.engine->context_capacity(f.engine->live_ids().at(0)), 4096u);
    // a tier and a capacity in one request: the capacity first
    PatchSessionRequest both;
    both.tier = Tier::memory;
    both.context_tokens = 8192;
    const Json s = f.service->patch_session(id, both);
    KV_CHECK_EQ(s.at("tier"), Json("memory"));
    KV_CHECK_EQ(s.at("context_tokens"), Json(8192));

    // the old context is freed before the new one is created: a context that fits alone is enough
    Fixture g([](Fixture & x) { x.engine_config.vram_bytes = size_t(1400) << 20; });
    const std::string gid = g.put(8192);
    g.turn(gid, "one");
    KV_CHECK_EQ(g.resize(gid, 8448).at("context_tokens"), Json(8448));
    g.resize(gid, 8192);
    // one that does not fit alone is refused with nothing changed, and the old context is back
    const Json g_before = g.get(gid);
    expect_error(409, "vram_full", [&] { g.resize(gid, 9728); });
    KV_CHECK_EQ(g.get(gid), g_before);
    KV_CHECK_EQ(g.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(g.engine->context_capacity(g.engine->live_ids().at(0)), 8192u);
    KV_CHECK(g.engine->context_holds(g.engine->live_ids().at(0), size_t(g_before.at("kv_tokens").get<int>())));

    // with --state-moves off the new context is rebuilt from the tokens: the same record
    Fixture h([](Fixture & x) { x.config.state_moves = false; });
    const std::string hid = h.put(1024);
    h.turn(hid, "short", 16);
    h.resize(hid, uint32_t(needed));
    KV_CHECK(h.engine->context_holds(h.engine->live_ids().at(0), size_t(before.at("kv_tokens").get<int>())));
    h.cont(hid, {user(std::string(900, 'x'))}, h.etag(hid), 512);
    KV_CHECK_EQ(h.get(hid).at("etag"), r.at("etag"));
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
    const std::string etag_a = f.etag(a);
    const int a_tokens = f.get(a).at("kv_tokens");

    f.restart();

    KV_CHECK_EQ(f.list().at("sessions").size(), size_t(2));
    KV_CHECK_EQ(f.tier(a), std::string("disk"));   // written by the shutdown: the one move the server makes on its own
    KV_CHECK_EQ(f.tier(b), std::string("disk"));
    KV_CHECK_EQ(f.events(a).back(), std::string("shutdown:vram>disk"));
    KV_CHECK_EQ(f.events(b).back(), std::string("moved:vram>disk"));
    KV_CHECK_EQ(f.get(a).at("messages"), array_of(sa));
    KV_CHECK_EQ(f.get(b).at("messages"), array_of(sb));
    KV_CHECK_EQ(f.get(a).at("etag"), Json(etag_a));
    KV_CHECK(file_exists(f.session_file(a, "state.bin")));

    // nothing comes back to vram by itself
    expect_error(409, "not_resident", [&] { f.turn(a, "a3"); });
    f.patch(a, Tier::vram);
    const Json r = f.turn(a, "a3");
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), Json(a_tokens));
    // ... and the chain is the chain of a session that never restarted
    const std::string c = f.put();
    f.patch(b, Tier::memory);
    f.turn(c, "a1");
    f.turn(c, "a2");
    f.turn(c, "a3");
    KV_CHECK_EQ(f.get(a).at("etag"), f.get(c).at("etag"));
    KV_CHECK_EQ(f.get(a).at("messages"), f.get(c).at("messages"));
    KV_CHECK_EQ(f.get(a).at("n_tokens"), f.get(c).at("n_tokens"));
}

KV_TEST(service_lost_state_is_rebuilt_on_request) {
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
    KV_CHECK_EQ(s.at("tier"), Json("none"));   // noticed at startup, and written into the history
    KV_CHECK_EQ(f.events(id).back(), std::string("startup:disk>none"));
    KV_CHECK_EQ(s.at("state"), Json(nullptr));
    KV_CHECK(s.at("n_tokens").get<int>() > 0);   // the record is intact
    KV_CHECK(!file_exists(bin));

    // the client asks for the state: it is rebuilt from the stored tokens
    expect_error(409, "not_resident", [&] { f.turn(id, "two"); });
    KV_CHECK_EQ(f.patch(id, Tier::vram).at("history").back().at("detail"), Json("rebuilt from the tokens"));
    const Json r = f.turn(id, "two");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), s.at("kv_tokens"));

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
    KV_CHECK_EQ(f.tier(other), std::string("none"));
    KV_CHECK_EQ(f.get(other).at("messages").size(), size_t(2));
}

KV_TEST(service_state_moves_off) {
    Fixture f([](Fixture & x) { x.config.state_moves = false; });   // the conservative mode
    Fixture reference;                                             // the same turns with moves allowed
    const std::string id = f.put();
    const std::string ref = reference.put();

    f.turn(id, "one");
    f.patch(id, Tier::memory);
    KV_CHECK_EQ(f.patch(id, Tier::vram).at("history").back().at("detail"), Json("rebuilt from the tokens"));
    Json r = f.turn(id, "two");
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reused"));

    f.turn(id, "three");
    f.patch(id, Tier::disk);
    f.patch(id, Tier::vram);
    f.turn(id, "four");

    for (const char * text : {"one", "two", "three", "four"}) {
        reference.turn(ref, text);
    }
    KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
    KV_CHECK_EQ(f.get(id).at("messages"), reference.get(ref).at("messages"));
}

KV_TEST(service_invalid_parked_state_is_discarded) {
    Fixture f([](Fixture & x) { x.engine_config.corrupt_states = true; });   // every saved state fails validation
    const std::string id = f.put();
    f.turn(id, "one");

    Json s = f.patch(id, Tier::memory);
    KV_CHECK_EQ(s.at("state").is_object(), true);
    s = f.patch(id, Tier::vram);
    KV_CHECK_EQ(s.at("tier"), Json("vram"));
    KV_CHECK_EQ(s.at("state"), Json(nullptr));   // the useless copy is gone
    KV_CHECK_EQ(s.at("history").back().at("detail"), Json("rebuilt from the tokens"));
    KV_CHECK_EQ(f.engine->live_ids().size(), size_t(1));
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), size_t(f.get(id).at("kv_tokens").get<int>())));

    f.turn(id, "two");
    f.patch(id, Tier::disk);
    f.patch(id, Tier::vram);
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    f.turn(id, "three");

    Fixture reference;
    const std::string ref = reference.put();
    for (const char * text : {"one", "two", "three"}) {
        reference.turn(ref, text);
    }
    KV_CHECK_EQ(f.get(id).at("etag"), reference.get(ref).at("etag"));
}

KV_TEST(service_budgets_refuse) {
    Fixture f([](Fixture & x) {
        x.config.memory_budget = 1500;   // bytes: one state of these conversations, not two
        x.config.disk_budget = 1500;
    });
    const std::string a = f.put();
    const std::string b = f.put();
    f.turn(a, std::string(200, 'a'));
    f.turn(b, std::string(200, 'b'));
    KV_CHECK_EQ(f.patch(a, Tier::memory).at("tier"), Json("memory"));
    const Json before = f.get(b);
    expect_error(409, "memory_full", [&] { f.patch(b, Tier::memory); });
    KV_CHECK_EQ(f.get(b), before);
    KV_CHECK_EQ(f.tier(a), std::string("memory"));   // nothing was demoted to make room
    KV_CHECK_EQ(f.patch(a, Tier::disk).at("tier"), Json("disk"));
    expect_error(409, "disk_full", [&] { f.patch(b, Tier::disk); });
    KV_CHECK_EQ(f.get(b), before);
    KV_CHECK_EQ(f.patch(b, Tier::memory).at("tier"), Json("memory"));
    const Json in_memory = f.get(b);
    expect_error(409, "disk_full", [&] { f.patch(b, Tier::disk); });
    KV_CHECK_EQ(f.get(b), in_memory);
    f.del(a);
    KV_CHECK_EQ(f.patch(b, Tier::disk).at("tier"), Json("disk"));
    const Json stats = f.service->stats();
    KV_CHECK_EQ(stats.at("sessions").at("by_tier").at("disk"), Json(1));
    KV_CHECK(stats.at("memory").at("disk_states_bytes").get<uint64_t>() > 0);
    KV_CHECK_EQ(stats.at("memory").at("ram_states_bytes"), Json(0));
}

KV_TEST(service_etag_is_a_function_of_the_history) {
    Fixture f;
    const std::string a = f.put();
    f.turn(a, "one");
    f.turn(a, "two");
    const std::string chain_a = f.etag(a);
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

KV_TEST(service_reply_and_its_thinking) {
    // The fake model in channels mode writes the first half of every reply as thinking; the service
    // stores and returns the reply as {"role", "content", "reasoning_content"} and hashes exactly that.
    Fixture f([](Fixture & x) { x.engine_config.channels = true; });
    const std::string id = f.put();
    const Json r = f.turn(id, "What is two plus two?", 40);
    const Json message = r.at("message");
    KV_CHECK_EQ(keys_of(message), std::vector<std::string>({"content", "reasoning_content", "role"}));
    KV_CHECK_EQ(message.at("role"), Json("assistant"));
    KV_CHECK(message.at("content").get<std::string>().size() > 0);
    KV_CHECK(message.at("reasoning_content").get<std::string>().size() > 0);
    KV_CHECK(message.at("content") != message.at("reasoning_content"));
    // usage tells the thinking from the rest: one byte is one token in the fake model, and the marker of
    // the answer is neither
    const size_t thinking = message.at("reasoning_content").get<std::string>().size();
    KV_CHECK_EQ(r.at("usage").at("reasoning_tokens"), Json(thinking));
    KV_CHECK_EQ(r.at("usage").at("generation_tokens"), Json(thinking + 1 + message.at("content").get<std::string>().size()));
    KV_CHECK_EQ(f.get(id).at("usage").at("reasoning_tokens"), Json(thinking));
    KV_CHECK_EQ(f.get(id).at("messages"), std::vector<Json>({user("What is two plus two?"), message}));
    KV_CHECK_EQ(r.at("etag"), Json(etag_of({user("What is two plus two?"), message})));
    const Json r2 = f.turn(id, "And plus three?", 40);
    KV_CHECK_EQ(r2.at("diagnostics").at("state_source"), Json("reused"));   // the reply with its thinking stays in the conversation
    KV_CHECK_EQ(r2.at("etag"), Json(etag_of({user("What is two plus two?"), message, user("And plus three?"), r2.at("message")})));

    // A reply of a single word has no thinking to report: the member is left out, not sent empty.
    const std::string one = f.put();
    const Json r3 = f.turn(one, "One word.", 6);
    KV_CHECK_EQ(keys_of(r3.at("message")), std::vector<std::string>({"content", "role"}));
    KV_CHECK_EQ(r3.at("usage").at("reasoning_tokens"), Json(0));
    KV_CHECK_EQ(f.get(one).at("etag"), Json(etag_of({user("One word."), r3.at("message")})));

    // Without channels a reply never has the member.
    Fixture plain;
    const Json p = plain.turn(plain.put(), "hello", 40);
    KV_CHECK_EQ(keys_of(p.at("message")), std::vector<std::string>({"content", "role"}));

    // A client may send an assistant message with its reasoning: stored and hashed like any other member.
    const std::string gid = f.put();
    const Json thought = Json::parse(R"({"role":"assistant","content":"Four.","reasoning_content":"Two and two make four."})");
    const Json asked = user("Times ten?");
    const Json r4 = f.cont(gid, {thought, asked}, empty_etag(), 40);
    KV_CHECK_EQ(r4.at("etag"), Json(etag_of({thought, asked, r4.at("message")})));
    KV_CHECK_EQ(f.get(gid).at("messages").at(0), thought);
}

KV_TEST(service_canonical_state) {
    // --canonical-state on: every turn continues from a restored state, so a turn does not depend on
    // where the state was before it. The record is the same as without the option, and the tier never changes.
    Fixture f([](Fixture & x) { x.config.canonical_state = true; });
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
        KV_CHECK_EQ(r.at("tier"), Json("vram"));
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
    KV_CHECK_EQ(f.events(id), std::vector<std::string>({"created:none>vram"}));   // the round trip is not a transition

    // When the state does not survive the round trip, the turn fails. The session is unchanged and still
    // in vram: its context was rebuilt from the tokens. Nothing was promoted from anywhere.
    {
        const Json before = f.get(id);
        const std::vector<ContextId> contexts = f.engine->live_ids();
        f.engine->break_rollback();
        expect_error(500, "canonical_state_failed", [&] { f.turn(id, "four"); });
        // the snapshots were taken over cells that the rebuilt context did not compute: they are gone
        Json after = f.get(id);
        KV_CHECK_EQ(after.at("checkpoints").size(), size_t(0));
        after["checkpoints"] = before.at("checkpoints");
        KV_CHECK_EQ(after, before);
        KV_CHECK_EQ(f.engine->live_ids(), contexts);
        KV_CHECK(f.engine->context_holds(contexts.at(0), size_t(before.at("kv_tokens").get<int>())));
        // the retry works, with the reply of the reference
        const Json r = f.turn(id, "four");
        KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("moved"));
        KV_CHECK_EQ(r.at("message"), reference.turn(ref, "four").at("message"));
    }
    // with moves off there is nothing to restore: the option has no effect
    Fixture h([](Fixture & x) {
        x.config.canonical_state = true;
        x.config.state_moves = false;
    });
    const std::string hid = h.put();
    h.turn(hid, "one");
    KV_CHECK_EQ(h.turn(hid, "two").at("diagnostics").at("state_source"), Json("reused"));
}

KV_TEST(service_fallback_when_the_reply_is_not_found) {
    // The stored token stream is used as it is. When the engine cannot find the last reply in the rendering
    // (a template that changed or split the text), the whole conversation is rendered again: that stream
    // does not extend the stored one (it lacks the model's sampled ids), so everything is fed again and
    // the response says so. The session stays in vram.
    Fixture f;
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const Json before = f.get(id);
    f.engine->lose_the_reply();
    const Json r = f.turn(id, "three");
    KV_CHECK_EQ(r.at("diagnostics").at("prefix_mismatch"), Json(true));
    KV_CHECK_EQ(r.at("diagnostics").at("state_source"), Json("reprefilled"));
    // the snapshot of the start of the second turn lies inside the common prefix: that much is kept
    KV_CHECK_EQ(r.at("diagnostics").at("cached_tokens"), before.at("checkpoints").back().at("kv_tokens"));
    KV_CHECK_EQ(f.tier(id), std::string("vram"));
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
    KV_CHECK_EQ(f.events(id).back(), std::string("engine_changed:disk>vram"));
    KV_CHECK_EQ(s.at("n_tokens"), Json(0));
    KV_CHECK_EQ(s.at("kv_tokens"), Json(0));
    KV_CHECK_EQ(s.at("n_messages"), Json(2));
    KV_CHECK(!file_exists(f.session_file(id, "state.bin")));
    const Json res = f.cont(id, {user("two")}, text_of(s.at("etag")));
    KV_CHECK_EQ(res.at("diagnostics").at("state_source"), Json("reused"));
    KV_CHECK_EQ(res.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(f.get(id).at("n_messages"), Json(4));
    KV_CHECK_EQ(f.get(id).at("kv_tokens").get<int>() > 0, true);
}

// ---- the scheduler -------------------------------------------------------------------------------------

KV_TEST(stop_strings_cut_and_hold) {
    std::string text = "one two three";
    KV_CHECK(cut_at_stop(text, {"zzz", "two"}));
    KV_CHECK_EQ(text, std::string("one "));
    KV_CHECK(!cut_at_stop(text, {"two", ""}));
    KV_CHECK_EQ(safe_length("one tw", {"two"}), size_t(4));   // "tw" may be the beginning of the stop string
    KV_CHECK_EQ(safe_length("one t", {"two", "three"}), size_t(4));
    KV_CHECK_EQ(safe_length("one", {"two"}), size_t(3));
    KV_CHECK_EQ(safe_length("", {"two"}), size_t(0));
    KV_CHECK_EQ(safe_length("abc", {}), size_t(3));
}

KV_TEST(turns_a_long_prompt_does_not_hold_up_a_generation) {
    Fixture f([](Fixture & x) {
        x.engine_config.step_us = 200;
        x.engine_config.prefill_chunk = 64;
    });
    const std::string a = f.put();
    const std::string b = f.put();
    // a: a prompt of about 6,000 tokens (some hundred evaluations). b: a short prompt, 12 tokens to generate.
    const TurnPtr ta = f.submit(a, {user(std::string(6000, 'p'))}, 12);
    const TurnPtr tb = f.submit(b, {user("short")}, 12);
    const Json rb = Fixture::wait(tb);
    const Json ra = Fixture::wait(ta);
    const double a_prompt_done = ra.at("diagnostics").at("timings_ms").at("prefill").get<double>();
    const double b_done = rb.at("diagnostics").at("timings_ms").at("total").get<double>();
    KV_CHECK(b_done < a_prompt_done);   // the short turn ended while the long prompt was still being processed
    KV_CHECK(f.engine->evaluations() >= 90);
    // each reply is what the same conversation gives alone
    Fixture alone;
    const std::string c = alone.put();
    KV_CHECK_EQ(alone.cont(c, {user("short")}, empty_etag(), 12).at("message"), rb.at("message"));
    const std::string d = alone.put();
    KV_CHECK_EQ(alone.cont(d, {user(std::string(6000, 'p'))}, empty_etag(), 12).at("message"), ra.at("message"));
}

KV_TEST(turns_queue_limits_priorities_and_busy_sessions) {
    Fixture f([](Fixture & x) {
        x.engine_config.step_us = 500;
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.max_active = 1;
        x.config.max_queue = 2;
    });
    const std::string a = f.put();
    const std::string b = f.put();
    const std::string c = f.put();
    const TurnPtr first = f.submit(a, {user("one")}, 200);
    first->wait_started();
    const TurnPtr low = f.submit(b, {user("low")}, 4, [](TurnRequest & r) { r.priority = Priority::low; });
    const TurnPtr high = f.submit(c, {user("high")}, 4, [](TurnRequest & r) { r.priority = Priority::high; });
    const std::string d = f.put();
    expect_error(429, "queue_full", [&] { f.submit(d, {user("too many")}, 4); });
    // the session of the running turn is busy for everything that would move, resize or continue it elsewhere
    expect_error(409, "session_busy", [&] { f.patch(a, Tier::disk); });
    expect_error(409, "session_busy", [&] { f.resize(a, 16384); });
    KV_CHECK_EQ(f.get(a).at("busy"), Json(true));
    KV_CHECK_EQ(by_id(f.list(), a).at("busy"), Json(true));
    Fixture::wait(high);
    Fixture::wait(low);
    Fixture::wait(first);
    // the turn of higher priority was started first although it came later
    KV_CHECK(text_of(f.get(c).at("updated_at")) <= text_of(f.get(b).at("updated_at")));
    KV_CHECK_EQ(f.service->stats().at("turns").at("queue_rejections"), Json(1));
    // a second turn for a session that is generating waits for the first; its etag is stale by then
    const TurnPtr t1 = f.submit(d, {user("one")}, 30);
    t1->wait_started();
    const TurnPtr t2 = f.submit(d, {user("two")}, 4);
    Fixture::wait(t1);
    expect_error(412, "precondition_failed", [&] { Fixture::wait(t2); });
    KV_CHECK_EQ(f.get(d).at("n_messages"), Json(2));
    KV_CHECK_EQ(f.service->turns_in_flight(), size_t(0));
    // after the stop signal new turns are refused
    f.service->begin_shutdown();
    expect_error(503, "shutting_down", [&] { f.submit(d, {user("late")}, 4); });
}

KV_TEST(turns_cancellation_leaves_the_session_consistent) {
    Fixture f([](Fixture & x) {
        x.engine_config.step_us = 300;
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = true;
    });
    const std::string id = f.put(16384);
    f.turn(id, "first");
    // cancelled while it generates: what was generated is committed, the etag moves on
    const std::string etag_before = f.etag(id);
    const TurnPtr gen = f.submit(id, {user("long")}, 2000);
    std::vector<Token> seen;
    while (seen.size() < 5) {
        gen->wait_tokens(0, std::chrono::milliseconds(100), seen);
    }
    gen->cancel();
    const Json r = Fixture::wait(gen);
    KV_CHECK_EQ(r.at("diagnostics").at("stop_reason"), Json("cancelled"));
    const int generated = r.at("usage").at("generation_tokens");
    KV_CHECK(generated >= 5 && generated < 2000);
    Json s = f.get(id);
    KV_CHECK_EQ(s.at("n_messages"), Json(4));
    KV_CHECK_EQ(s.at("busy"), Json(false));
    KV_CHECK_EQ(s.at("tier"), Json("vram"));
    KV_CHECK(text_of(s.at("etag")) != etag_before);
    KV_CHECK_EQ(s.at("etag"), r.at("etag"));
    KV_CHECK_EQ(s.at("messages").back(), r.at("message"));   // the stored reply is exactly the tokens that were generated
    KV_CHECK_EQ(s.at("kv_tokens").get<int>() + 1, s.at("n_tokens").get<int>());   // the last sampled token is pending
    KV_CHECK_EQ(f.engine->live_samplers(), size_t(0));

    // cancelled while its prompt is processed: no reply, the record is untouched, and the context holds
    // the state from before the turn again (the round trip of the turn left a copy to load back)
    const TurnPtr pre = f.submit(id, {user(std::string(12000, 'q'))}, 8);
    pre->wait_started();
    pre->cancel();
    expect_error(499, "cancelled", [&] { Fixture::wait(pre); });
    Json after = f.get(id);
    // the one trace of the turn: the state it serialized at its start stays as a checkpoint
    KV_CHECK_EQ(after.at("checkpoints").back().at("kv_tokens"), s.at("kv_tokens"));
    after["checkpoints"] = s.at("checkpoints");
    KV_CHECK_EQ(after, s);
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), size_t(s.at("kv_tokens").get<int>())));
    // and the conversation goes on from it, cached
    const Json next = f.turn(id, "short");
    KV_CHECK_EQ(next.at("diagnostics").at("cached_tokens"), s.at("kv_tokens"));

    // the explicit cancel: the turn ends, the partial reply is committed, and the answer is the session
    // with its new etag, from which the conversation goes on
    const std::string cid = f.put();
    KV_CHECK(f.get(cid).at("last_stop_reason").is_null());
    expect_error(409, "not_generating", [&] { f.service->cancel_turns(cid); });
    const TurnPtr long_turn = f.submit(cid, {user("a long one")}, 2000);
    std::vector<Token> some;
    while (some.size() < 3) {
        long_turn->wait_tokens(0, std::chrono::milliseconds(1000), some);
    }
    const Json cancelled = f.service->cancel_turns(cid);
    KV_CHECK_EQ(Fixture::wait(long_turn).at("diagnostics").at("stop_reason"), Json("cancelled"));
    KV_CHECK_EQ(cancelled.at("etag"), Fixture::wait(long_turn).at("etag"));
    KV_CHECK_EQ(cancelled.at("etag"), Json(etag_of(cancelled.at("messages").get<std::vector<Json>>())));
    KV_CHECK_EQ(cancelled.at("last_stop_reason"), Json("cancelled"));
    KV_CHECK_EQ(cancelled.at("busy"), Json(false));
    const Json resumed = f.cont(cid, {user("go on")}, text_of(cancelled.at("etag")));
    KV_CHECK_EQ(resumed.at("diagnostics").at("cached_tokens"), cancelled.at("kv_tokens"));
    KV_CHECK_EQ(f.get(cid).at("last_stop_reason"), resumed.at("diagnostics").at("stop_reason"));
    expect_error(404, "session_not_found", [&] { f.service->cancel_turns("00000000000000000000000000000000"); });
    f.del(cid);

    // deleting a session with a turn in progress cancels the turn first
    const std::string doomed = f.put();
    const TurnPtr running = f.submit(doomed, {user("x")}, 2000);
    running->wait_started();
    f.del(doomed);
    expect_error(404, "session_not_found", [&] { f.get(doomed); });
    KV_CHECK_EQ(f.engine->live_samplers(), size_t(0));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));

    // Without --canonical-state a context that was fed part of a prompt cannot be taken back: the state
    // is lost, the session says so, and the client rebuilds it.
    Fixture g([](Fixture & x) {
        x.engine_config.step_us = 300;
        x.config.checkpoints_per_session = 0;   // no snapshot of the start: nothing to go back to
    });
    const std::string gid = g.put(16384);
    g.turn(gid, "first");
    const Json g_before = g.get(gid);
    const Json evaluations = g.service->stats().at("throughput").at("evaluations");
    const TurnPtr g_pre = g.submit(gid, {user(std::string(12000, 'q'))}, 8);
    g_pre->wait_started();
    // a turn that is cancelled before its first evaluation leaves its context as it was: wait for one
    while (g.service->stats().at("throughput").at("evaluations") == evaluations) {
        std::this_thread::yield();
    }
    g_pre->cancel();
    expect_error(499, "cancelled", [&] { Fixture::wait(g_pre); });
    KV_CHECK_EQ(g.tier(gid), std::string("none"));
    KV_CHECK_EQ(g.events(gid).back(), std::string("state_lost:vram>none"));
    KV_CHECK_EQ(g.get(gid).at("etag"), g_before.at("etag"));
    KV_CHECK_EQ(g.service->stats().at("states_lost"), Json(1));
    expect_error(409, "not_resident", [&] { g.turn(gid, "short"); });
    g.patch(gid, Tier::vram);
    KV_CHECK_EQ(g.turn(gid, "short").at("diagnostics").at("cached_tokens"), g_before.at("kv_tokens"));
}

KV_TEST(turns_stop_strings_and_sampling) {
    Fixture f;
    const std::string a = f.put();
    const Json full = f.cont(a, {user("words")}, empty_etag(), 64);
    const std::string text = text_of(full.at("message").at("content"));
    const size_t second_space = text.find(' ', text.find(' ') + 1);
    KV_CHECK(second_space != std::string::npos);
    const std::string stop = text.substr(second_space + 1, 3);
    const std::string b = f.put();
    const Json cut = Fixture::wait(f.submit(b, {user("words")}, 64, [&](TurnRequest & r) { r.gen.stop = {"zzzz", stop}; }));
    KV_CHECK_EQ(text_of(cut.at("message").at("content")), text.substr(0, text.find(stop)));
    KV_CHECK_EQ(cut.at("diagnostics").at("stop_reason"), Json("stop"));
    // the token that completed the stop string is pending, like the last token of a reply cut at its length
    const Json s = f.get(b);
    KV_CHECK_EQ(s.at("kv_tokens").get<int>() + 1, s.at("n_tokens").get<int>());
    // the next turn continues from that state
    KV_CHECK_EQ(f.turn(b, "more").at("diagnostics").at("cached_tokens"), s.at("kv_tokens"));
    // the sampling parameters reach the engine: another seed is another reply of the fake model
    const std::string c = f.put();
    const Json seeded = Fixture::wait(f.submit(c, {user("words")}, 64, [](TurnRequest & r) {
        r.gen.temperature = 0.7;
        r.gen.seed = 7;
    }));
    KV_CHECK(seeded.at("message") != full.at("message"));

    // a stop string in the thinking does not end the turn
    Fixture g([](Fixture & x) { x.engine_config.channels = true; });
    bool tested = false;
    for (int i = 0; i < 10 && !tested; i++) {
        const std::string one = g.put();
        const Json whole = g.cont(one, {user("words " + std::to_string(i))}, empty_etag(), 64);
        const std::string thinking = whole.at("message").value("reasoning_content", std::string());
        const std::string answer = text_of(whole.at("message").at("content"));
        const std::string word = thinking.substr(0, thinking.find(' '));
        if (word.empty() || answer.find(word) != std::string::npos) {
            continue;   // a word of the thinking that the answer does not have is needed
        }
        const std::string two = g.put();
        const Json out = Fixture::wait(g.submit(two, {user("words " + std::to_string(i))}, 64, [&](TurnRequest & r) { r.gen.stop = {word}; }));
        KV_CHECK_EQ(out.at("message"), whole.at("message"));
        tested = true;
    }
    KV_CHECK(tested);
}

KV_TEST(turns_tool_calls) {
    Fixture f([](Fixture & x) { x.engine_config.vram_bytes = size_t(64) << 30; });
    const auto with_tools = [](TurnRequest & r) { r.options.tools = kTools; };
    // one call: the reply is the call, with an id; the etag covers it
    const std::string id = f.put();
    const Json ask = user("CALL lookup {\"q\": \"x\", \"deep\": {\"a\": [1, 2, {\"b\": null}]}}");
    const TurnPtr turn = f.submit(id, {ask}, 200, with_tools);
    const Json called = Fixture::wait(turn);
    KV_CHECK_EQ(called.at("diagnostics").at("stop_reason"), Json("tool_calls"));
    KV_CHECK_EQ(called.at("diagnostics").at("malformed_tool_calls"), Json::array());
    const Json message = called.at("message");
    KV_CHECK_EQ(keys_of(message), std::vector<std::string>({"content", "role", "tool_calls"}));
    const Json call = message.at("tool_calls").at(0);
    KV_CHECK_EQ(keys_of(call), std::vector<std::string>({"function", "id", "type"}));
    KV_CHECK_EQ(call.at("function").at("name"), Json("lookup"));
    KV_CHECK_EQ(Json::parse(text_of(call.at("function").at("arguments"))), Json::parse(R"({"q":"x","deep":{"a":[1,2,{"b":null}]}})"));
    KV_CHECK_EQ(text_of(call.at("id")), turn->tool_call_id(0));
    KV_CHECK(text_of(call.at("id")).starts_with("call_"));
    KV_CHECK_EQ(called.at("etag"), Json(etag_of({ask, message})));
    KV_CHECK_EQ(f.get(id).at("messages").back(), message);   // the history holds the call exactly as it was returned

    // the result of the tool, and the final answer: only the result is processed
    const Json result = Json{{"role", "tool"}, {"tool_call_id", call.at("id")}, {"content", "the thing is here"}};
    const Json before = f.get(id);
    const Json answered = Fixture::wait(f.submit(id, {result}, 40, with_tools));
    KV_CHECK_EQ(answered.at("diagnostics").at("stop_reason").get<std::string>() != "tool_calls", true);
    KV_CHECK_EQ(answered.at("diagnostics").at("cached_tokens"), before.at("kv_tokens"));
    KV_CHECK_EQ(answered.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK(answered.at("usage").at("prompt_tokens").get<int>() - before.at("kv_tokens").get<int>() < 60);
    KV_CHECK_EQ(answered.at("etag"), Json(etag_of({ask, message, result, answered.at("message")})));
    // the history round-trips: the same messages in a new session give the same etag
    const std::string replay = f.put();
    const Json replayed = Fixture::wait(f.submit(replay, {ask, message, result}, 40, with_tools));
    KV_CHECK_EQ(replayed.at("etag"), answered.at("etag"));

    // several calls in one reply, after some text
    const std::string many = f.put();
    const Json two = Fixture::wait(f.submit(many, {user("SAY let me check CALL lookup {\"q\":\"a\"} ; CALL add {\"x\":1,\"y\":2}")}, 300, with_tools));
    KV_CHECK_EQ(two.at("message").at("content"), Json("let me check"));
    KV_CHECK_EQ(two.at("message").at("tool_calls").size(), size_t(2));
    KV_CHECK_EQ(two.at("message").at("tool_calls").at(1).at("function").at("name"), Json("add"));
    KV_CHECK(two.at("message").at("tool_calls").at(0).at("id") != two.at("message").at("tool_calls").at(1).at("id"));
    // ... or one at most, when the request says so
    const std::string single = f.put();
    const Json one = Fixture::wait(f.submit(single, {user("CALL lookup {\"q\":\"a\"} ; CALL add {\"x\":1}")}, 300, [](TurnRequest & r) {
        r.options.tools = kTools;
        r.options.parallel_tool_calls = false;
    }));
    KV_CHECK_EQ(one.at("message").at("tool_calls").size(), size_t(1));
    // tool_choice none: no call
    const std::string none = f.put();
    const Json no_call = Fixture::wait(f.submit(none, {user("CALL lookup {\"q\":\"a\"}")}, 40, [](TurnRequest & r) {
        r.options.tools = kTools;
        r.options.tool_choice = "none";
    }));
    KV_CHECK(!no_call.at("message").contains("tool_calls"));

    // a call whose arguments are not JSON is returned as the model wrote it, and reported
    const std::string bad = f.put();
    const Json broken = Fixture::wait(f.submit(bad, {user("BADCALL lookup")}, 200, with_tools));
    KV_CHECK_EQ(broken.at("diagnostics").at("malformed_tool_calls"), Json::array({0}));
    // the call is not part of the message (the template cannot render it), and the diagnostics have it
    KV_CHECK(!broken.at("message").contains("tool_calls"));
    const Json dropped = broken.at("diagnostics").at("dropped_tool_calls").at(0);
    KV_CHECK_EQ(dropped.at("name"), Json("lookup"));
    KV_CHECK(Json::parse(text_of(dropped.at("arguments")), nullptr, false).is_discarded());
    // the session still works: the next turn does not answer 500
    const Json after_broken = Fixture::wait(f.submit(bad, {user("try again")}, 20, with_tools));
    KV_CHECK_EQ(after_broken.at("tier"), Json("vram"));
    KV_CHECK_EQ(f.get(bad).at("n_messages"), Json(4));
    // a reply cut by max_tokens inside a call, and one cancelled inside a call
    const std::string cut = f.put();
    const Json cut_reply = Fixture::wait(f.submit(cut, {user("CALL lookup {\"q\": \"a long argument that does not fit\"}")}, 6, with_tools));
    KV_CHECK_EQ(cut_reply.at("diagnostics").at("stop_reason"), Json("length"));
    KV_CHECK(!cut_reply.at("message").contains("tool_calls"));
    KV_CHECK_EQ(Fixture::wait(f.submit(cut, {user("continue")}, 20, with_tools)).at("tier"), Json("vram"));

    // the tools are part of the prompt: other tools on a later turn mean that everything is processed again
    const Json changed = Fixture::wait(f.submit(id, {user("and now")}, 20, [](TurnRequest & r) {
        r.options.tools = Json::parse(R"([{"name":"other"}])");
    }));
    KV_CHECK_EQ(changed.at("diagnostics").at("prefix_mismatch"), Json(true));
    KV_CHECK_EQ(changed.at("diagnostics").at("state_source"), Json("reprefilled"));
    KV_CHECK_EQ(changed.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(changed.at("tier"), Json("vram"));
    // the same tools again on the next turn: cached
    const Json same = Fixture::wait(f.submit(id, {user("again")}, 20, [](TurnRequest & r) {
        r.options.tools = Json::parse(R"([{"name":"other"}])");
    }));
    KV_CHECK_EQ(same.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK(same.at("diagnostics").at("cached_tokens").get<int>() > 0);
    // what does not change the rendering of the tools does not change the key: tool_choice,
    // parallel_tool_calls, a member of a tool that the layout does not render
    const Json choice = Fixture::wait(f.submit(id, {user("once more")}, 20, [](TurnRequest & r) {
        r.options.tools = Json::parse(R"([{"name":"other","description":"not rendered by the fake layout"}])");
        r.options.tool_choice = "none";
        r.options.parallel_tool_calls = false;
    }));
    KV_CHECK_EQ(choice.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK_EQ(choice.at("diagnostics").at("cached_tokens"), same.at("kv_tokens"));
}

KV_TEST(turns_thinking_effort_and_budget) {
    Fixture f([](Fixture & x) {
        x.engine_config.channels = true;
        x.engine_config.vram_bytes = size_t(64) << 30;
    });
    const auto ask = [&](const std::string & id, const std::function<void(TurnRequest &)> & change) {
        return Fixture::wait(f.submit(id, {user("Explain the tides in detail.")}, 80, change));
    };
    // without a limit the fake model thinks for half of its words
    const Json free_reply = ask(f.put(), nullptr);
    const size_t free_thinking = free_reply.at("usage").at("reasoning_tokens").get<size_t>();
    KV_CHECK(free_thinking > 8);

    // a budget: the thinking stops there, the answer is the one of the free reply
    const Json limited = ask(f.put(), [](TurnRequest & r) { r.gen.thinking_budget = 5; });
    KV_CHECK_EQ(limited.at("usage").at("reasoning_tokens"), Json(5));
    KV_CHECK_EQ(limited.at("message").at("reasoning_content"), Json(text_of(free_reply.at("message").at("reasoning_content")).substr(0, 5)));
    KV_CHECK_EQ(limited.at("message").at("content"), free_reply.at("message").at("content"));
    // a budget larger than what the model thinks changes nothing
    KV_CHECK_EQ(ask(f.put(), [](TurnRequest & r) { r.gen.thinking_budget = 4000; }).at("message"), free_reply.at("message"));
    // budget 0: no thinking at all, and no member for it
    const Json none = ask(f.put(), [](TurnRequest & r) { r.gen.thinking_budget = 0; });
    KV_CHECK_EQ(none.at("usage").at("reasoning_tokens"), Json(0));
    KV_CHECK(!none.at("message").contains("reasoning_content"));
    KV_CHECK_EQ(none.at("message").at("content"), free_reply.at("message").at("content"));

    // the effort is part of the prompt: "none" gives a reply without thinking
    const std::string id = f.put();
    const Json quiet = ask(id, [](TurnRequest & r) { r.options.effort = "none"; });
    KV_CHECK_EQ(quiet.at("usage").at("reasoning_tokens"), Json(0));
    KV_CHECK(FakeEngine::detokenize(f.service->session_tokens(id)).find("effort: none") != std::string::npos);
    // the same effort on the next turn continues from the state
    const Json again = Fixture::wait(f.submit(id, {user("go on")}, 20, [](TurnRequest & r) { r.options.effort = "none"; }));
    KV_CHECK_EQ(again.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK_EQ(again.at("diagnostics").at("cached_tokens"), quiet.at("kv_tokens"));
    // another effort renders another prompt: everything is processed again
    const Json louder = Fixture::wait(f.submit(id, {user("and more")}, 20, [](TurnRequest & r) { r.options.effort = "low"; }));
    KV_CHECK_EQ(louder.at("diagnostics").at("prefix_mismatch"), Json(true));
    KV_CHECK_EQ(louder.at("diagnostics").at("cached_tokens"), Json(0));
    // "high" is what the layout renders without the member: the two are one prompt
    const std::string plain = f.put();
    ask(plain, nullptr);
    const Json high = Fixture::wait(f.submit(plain, {user("go on")}, 20, [](TurnRequest & r) { r.options.effort = "high"; }));
    KV_CHECK_EQ(high.at("diagnostics").at("prefix_mismatch"), Json(false));
    // a budget is not part of the prompt: it changes from turn to turn at no cost
    const Json budget_turn = Fixture::wait(f.submit(plain, {user("and then")}, 60, [](TurnRequest & r) { r.gen.thinking_budget = 2; }));
    KV_CHECK_EQ(budget_turn.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK(budget_turn.at("usage").at("reasoning_tokens").get<int>() <= 2);
}

KV_TEST(turns_request_validation) {
    const Limits limits;
    const auto issues = [&](const char * body) {
        Validator v;
        validate_continuation(Json::parse(body), limits, v);
        std::vector<std::string> fields;
        for (const Issue & issue : v.take_issues()) {
            fields.push_back(issue.field + ":" + issue.code);
        }
        return fields;
    };
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}]})"), std::vector<std::string>());
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}],"stream":"yes","stop":["a",""],"min_p":2,"frequency_penalty":3})"),
                std::vector<std::string>({"stream:type", "min_p:range", "frequency_penalty:range", "stop[1]:empty"}));
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"description":"d"},{"name":""},{"name":"a","function":{}},{"name":"a"}]})"),
                std::vector<std::string>({"tools[0].name:required", "tools[1].name:empty", "tools[2].function:unknown_field", "tools[3].name:duplicate"}));
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}],"tool_choice":"required"})"), std::vector<std::string>({"tool_choice:no_tools"}));
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}],"thinking":{"effort":"extreme","budget_tokens":-1,"mode":"on"}})"),
                std::vector<std::string>({"thinking.mode:unknown_field", "thinking.effort:enum", "thinking.budget_tokens:range"}));
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}],"thinking":"off"})"), std::vector<std::string>({"thinking:type"}));
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}],"thinking":{"effort":"none","budget_tokens":0}})"), std::vector<std::string>());
    KV_CHECK_EQ(issues(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"name":"a"}],"tool_choice":"always","parallel_tool_calls":1})"),
                std::vector<std::string>({"tool_choice:enum", "parallel_tool_calls:type"}));
    Validator v;
    const ContinuationRequest r = validate_continuation(Json::parse(R"({"messages":[{"role":"user","content":"x"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c","content":"ok"}],
        "max_tokens":77,"temperature":0.5,"top_p":0.9,"top_k":20,"min_p":0.1,"seed":3,"stop":["END"],"frequency_penalty":0.5,"presence_penalty":-0.5,
        "stream":true,"tools":[{"name":"f","description":"d","parameters":{"type":"object"}}],"tool_choice":"required","parallel_tool_calls":false})"),
                                                         limits, v);
    KV_CHECK(!v.failed());
    KV_CHECK_EQ(r.messages.size(), size_t(3));
    KV_CHECK_EQ(r.gen.max_tokens, 77);
    KV_CHECK_EQ(r.gen.stop, std::vector<std::string>({"END"}));
    KV_CHECK(r.gen.top_k == 20 && r.gen.seed == 3u && r.gen.min_p == 0.1 && r.stream);
    KV_CHECK_EQ(r.options.tool_choice, std::string("required"));
    KV_CHECK(!r.options.parallel_tool_calls);
    KV_CHECK_EQ(r.options.tools.size(), size_t(1));
}

// ---- PUT messages and fork ---------------------------------------------------------------------------

namespace {

Json system_message(const std::string & text) { return Json{{"role", "system"}, {"content", text}}; }

std::vector<Json> messages_of(const Json & session) { return session.at("messages").get<std::vector<Json>>(); }

ReplaceMessagesRequest replace_request(const std::vector<Json> & messages, const std::string & etag) {
    ReplaceMessagesRequest r;
    r.etag = etag;
    for (const Json & m : messages) {
        r.messages.push_back(message_view(m));
    }
    return r;
}

Json put_messages(Fixture & f, const std::string & id, const std::vector<Json> & messages) {
    return f.service->replace_messages(id, replace_request(messages, f.etag(id)), std::nullopt);
}

// the reply to what the session holds: a continuation without messages
Json answer(Fixture & f, const std::string & id, int max_tokens = 8) { return f.cont(id, {}, f.etag(id), max_tokens); }

std::function<void(Fixture &)> roomy(bool canonical = true) {
    return [canonical](Fixture & x) {
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = canonical;
    };
}

}   // namespace

KV_TEST(rewrite_drops_the_last_turn_and_goes_back_to_its_checkpoint) {
    Fixture f(roomy());
    const std::string id = f.put();
    f.turn(id, "one");
    const Json after_two = f.turn(id, "two");
    const Json s2 = f.get(id);
    const Json three = f.turn(id, "three");
    const Json s3 = f.get(id);
    // the round trip of every turn left the state of its start
    KV_CHECK_EQ(s3.at("checkpoints").size(), size_t(2));
    KV_CHECK_EQ(s3.at("checkpoints").back().at("kv_tokens"), s2.at("kv_tokens"));

    // the conversation without its last turn
    const Json back = put_messages(f, id, messages_of(s2));
    KV_CHECK_EQ(back.at("etag"), s2.at("etag"));
    KV_CHECK_EQ(back.at("messages"), s2.at("messages"));
    KV_CHECK_EQ(back.at("n_tokens"), s2.at("n_tokens"));
    KV_CHECK_EQ(back.at("kv_tokens"), s2.at("kv_tokens"));   // all of it from the checkpoint
    KV_CHECK_EQ(back.at("tier"), Json("vram"));
    KV_CHECK(back.at("last_stop_reason").is_null());
    KV_CHECK_EQ(f.events(id).back(), std::string("rewritten:vram>vram"));
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), s2.at("kv_tokens").get<size_t>()));
    KV_CHECK(f.service->session_tokens(id).size() == s2.at("n_tokens").get<size_t>());
    // the same turn again gives the same reply, from the cache
    const Json again = f.turn(id, "three");
    KV_CHECK_EQ(again.at("message"), three.at("message"));
    KV_CHECK_EQ(again.at("etag"), three.at("etag"));
    KV_CHECK_EQ(again.at("diagnostics").at("cached_tokens"), s2.at("kv_tokens"));
    KV_CHECK_EQ(again.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK_EQ(f.get(id).at("n_tokens"), s3.at("n_tokens"));

    // a conversation that ends with another user message: stored as it is, answered by a continuation
    // without messages, and the reply is the one of a session that got there turn by turn
    std::vector<Json> other = messages_of(s2);
    other.push_back(user("something else"));
    const Json replaced = put_messages(f, id, other);
    KV_CHECK_EQ(replaced.at("etag"), Json(etag_of(other)));
    KV_CHECK_EQ(replaced.at("n_messages"), Json(5));
    KV_CHECK_EQ(replaced.at("kv_tokens"), s2.at("kv_tokens"));
    KV_CHECK(replaced.at("n_tokens").get<int>() > s2.at("n_tokens").get<int>());
    const Json reply = answer(f, id);
    KV_CHECK_EQ(reply.at("diagnostics").at("cached_tokens"), s2.at("kv_tokens"));
    KV_CHECK_EQ(reply.at("diagnostics").at("prefix_mismatch"), Json(false));
    const std::string fresh = f.put();
    f.turn(fresh, "one");
    f.turn(fresh, "two");
    const Json expected = f.turn(fresh, "something else");
    KV_CHECK_EQ(reply.at("message"), expected.at("message"));
    KV_CHECK_EQ(reply.at("etag"), expected.at("etag"));
    KV_CHECK(f.service->session_tokens(id) == f.service->session_tokens(fresh));

    // nothing to answer: the conversation ends with a reply, or is empty
    expect_error(409, "nothing_to_answer", [&] { answer(f, id); });
    expect_error(409, "nothing_to_answer", [&] { answer(f, f.put()); });

    // the same messages again change nothing
    const Json before = f.get(id);
    const Json same = put_messages(f, id, messages_of(before));
    KV_CHECK_EQ(same.at("etag"), before.at("etag"));
    KV_CHECK_EQ(same.at("kv_tokens"), before.at("kv_tokens"));
    KV_CHECK_EQ(same.at("n_tokens"), before.at("n_tokens"));
    KV_CHECK_EQ(same.at("last_stop_reason"), before.at("last_stop_reason"));

    // no messages at all: an empty session
    const Json emptied = put_messages(f, id, {});
    KV_CHECK_EQ(emptied.at("etag"), Json(empty_etag()));
    KV_CHECK_EQ(emptied.at("n_tokens"), Json(0));
    KV_CHECK_EQ(emptied.at("kv_tokens"), Json(0));
    KV_CHECK_EQ(emptied.at("checkpoints").size(), size_t(0));
    KV_CHECK_EQ(f.turn(id, "one").at("message"), messages_of(s2).at(1));

    // the record survives a restart
    const Json kept = put_messages(f, id, {user("only this")});
    f.restart();
    const Json reloaded = f.get(id);
    KV_CHECK_EQ(reloaded.at("etag"), kept.at("etag"));
    KV_CHECK_EQ(reloaded.at("messages"), kept.at("messages"));
    KV_CHECK_EQ(reloaded.at("n_tokens"), kept.at("n_tokens"));
}

KV_TEST(rewrite_keeps_what_the_token_streams_share) {
    Fixture f(roomy());
    const std::string system_text = "You are a careful assistant. " + std::string(200, 's');
    const std::string id = f.put();
    f.cont(id, {system_message(system_text), user("first question")}, empty_etag());
    f.turn(id, "second question");
    const Json s = f.get(id);
    // the first prompt left a checkpoint after the system message
    const size_t system_tokens = FakeEngine::tokenize("<|system|>\n" + system_text + "<|end|>\n").size();
    KV_CHECK_EQ(s.at("checkpoints").at(0).at("kv_tokens"), Json(system_tokens));

    // compaction: the system message stays, everything after it is replaced by a summary
    const std::vector<Json> compacted = {system_message(system_text), user("Summary so far: two questions were asked.")};
    const Json c = put_messages(f, id, compacted);
    KV_CHECK_EQ(c.at("etag"), Json(etag_of(compacted)));
    KV_CHECK_EQ(c.at("kv_tokens"), Json(system_tokens));
    KV_CHECK_EQ(c.at("checkpoints").size(), size_t(1));
    const Json reply = answer(f, id);
    KV_CHECK_EQ(reply.at("diagnostics").at("cached_tokens"), Json(system_tokens));
    KV_CHECK_EQ(reply.at("diagnostics").at("prefix_mismatch"), Json(false));
    const std::string fresh = f.put();
    KV_CHECK_EQ(f.cont(fresh, compacted, empty_etag()).at("message"), reply.at("message"));
    KV_CHECK(f.service->session_tokens(id) == f.service->session_tokens(fresh));

    // a system message that changes near its end: the tokens before the change are shared, and no
    // checkpoint lies inside them, so nothing of the state is kept
    std::vector<Json> edited = messages_of(f.get(id));
    edited[0] = system_message(system_text + " Answer briefly.");
    const Json e = put_messages(f, id, edited);
    KV_CHECK_EQ(e.at("kv_tokens"), Json(0));
    KV_CHECK_EQ(e.at("checkpoints").size(), size_t(0));
    KV_CHECK(e.at("n_tokens").get<int>() > 200);
    const Json next = f.turn(id, "third question");
    KV_CHECK_EQ(next.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(next.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK_EQ(next.at("usage").at("prompt_tokens").get<size_t>(), f.get(id).at("n_tokens").get<size_t>() - next.at("usage").at("generation_tokens").get<size_t>());

    // with --checkpoint-interval the same change keeps the state up to the last checkpoint before it
    Fixture g([](Fixture & x) {
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = true;
        x.config.checkpoint_interval = 50;
        x.config.checkpoints_per_session = 16;
    });
    const std::string gid = g.put();
    g.cont(gid, {system_message(system_text), user("first question")}, empty_etag());
    std::vector<Json> g_edited = messages_of(g.get(gid));
    g_edited[0] = system_message(system_text + " Answer briefly.");
    const size_t shared = FakeEngine::tokenize("<|system|>\n" + system_text).size();
    const Json ge = put_messages(g, gid, g_edited);
    KV_CHECK_EQ(ge.at("kv_tokens"), Json(shared / 50 * 50));
    const Json g_next = g.turn(gid, "second question");
    KV_CHECK_EQ(g_next.at("diagnostics").at("cached_tokens"), Json(shared / 50 * 50));
    const std::string g_fresh = g.put();
    g.cont(g_fresh, g_edited, empty_etag(), 1);   // (its reply is not compared: only the tokens of the prompt)
    const std::vector<Token> a = g.service->session_tokens(gid);
    const std::vector<Token> b = g.service->session_tokens(g_fresh);
    KV_CHECK(std::equal(b.begin(), b.begin() + std::ptrdiff_t(ge.at("n_tokens").get<size_t>()), a.begin()));
}

KV_TEST(rewrite_with_other_tools_and_its_refusals) {
    Fixture f(roomy());
    const std::string id = f.put(2048);
    const auto with = [](const char * tools) {
        return [tools](TurnRequest & r) { r.options.tools = Json::parse(tools); };
    };
    Fixture::wait(f.submit(id, {user("hello")}, 8, with(R"([{"name":"alpha"},{"name":"beta"}])")));
    const Json s = f.get(id);
    KV_CHECK(FakeEngine::detokenize(f.service->session_tokens(id)).find("tools: alpha beta") != std::string::npos);

    // without options in the body the conversation is rendered with the tools of the session
    const Json same = put_messages(f, id, messages_of(s));
    KV_CHECK_EQ(same.at("kv_tokens"), s.at("kv_tokens"));
    KV_CHECK_EQ(same.at("n_tokens"), s.at("n_tokens"));

    // another tool list with the same messages: the session is kept, the tokens change from the list on
    ReplaceMessagesRequest r = replace_request(messages_of(s), f.etag(id));
    r.options = PromptOptions{};
    r.options->tools = Json::parse(R"([{"name":"alpha"},{"name":"gamma"}])");
    const Json changed = f.service->replace_messages(id, r, std::nullopt);
    KV_CHECK_EQ(changed.at("etag"), s.at("etag"));
    KV_CHECK_EQ(changed.at("kv_tokens"), Json(0));
    KV_CHECK(FakeEngine::detokenize(f.service->session_tokens(id)).find("tools: alpha gamma") != std::string::npos);
    const Json next = Fixture::wait(f.submit(id, {user("go on")}, 8, with(R"([{"name":"alpha"},{"name":"gamma"}])")));
    KV_CHECK_EQ(next.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK_EQ(next.at("diagnostics").at("cached_tokens"), Json(0));

    // refusals change nothing
    const Json before = f.get(id);
    expect_error(412, "precondition_failed", [&] { f.service->replace_messages(id, replace_request({user("x")}, empty_etag()), std::nullopt); });
    ReplaceMessagesRequest no_etag = replace_request({user("x")}, "");
    no_etag.etag.reset();
    expect_error(428, "precondition_required", [&] { f.service->replace_messages(id, no_etag, std::nullopt); });
    const ApiError full = expect_error(409, "context_full", [&] { put_messages(f, id, {user(std::string(3000, 'x'))}); });
    KV_CHECK(full.to_json().at("error").at("details").at(0).at("message").get<std::string>() == std::to_string(3000 + FakeEngine::tokenize("<|system|>\ntools: alpha gamma<|end|>\n<|user|>\n<|end|>\n").size() + 4));
    expect_error(404, "session_not_found", [&] { put_messages(f, "00000000000000000000000000000000", {}); });
    f.patch(id, Tier::memory);
    expect_error(409, "not_resident", [&] { f.service->replace_messages(id, replace_request({user("x")}, text_of(before.at("etag"))), std::nullopt); });
    f.patch(id, Tier::vram);
    KV_CHECK_EQ(f.get(id).at("messages"), before.at("messages"));
    KV_CHECK_EQ(f.get(id).at("etag"), before.at("etag"));

    // a session that never had a context gets one here, or the refusal of a continuation
    Fixture small([](Fixture & x) { x.engine_config.vram_bytes = size_t(600) << 20; });
    const std::string first = small.put(2048);
    KV_CHECK_EQ(put_messages(small, first, {user("stored, not answered")}).at("tier"), Json("vram"));
    KV_CHECK_EQ(small.engine->live_contexts(), size_t(1));
    const std::string second = small.put(2048);
    expect_error(409, "vram_full", [&] { put_messages(small, second, {user("no room")}); });
    KV_CHECK_EQ(small.get(second).at("n_messages"), Json(0));

    // a turn in progress: session_busy
    Fixture slow([](Fixture & x) {
        x.engine_config.step_us = 300;
        x.engine_config.vram_bytes = size_t(64) << 30;
    });
    const std::string busy = slow.put();
    const TurnPtr running = slow.submit(busy, {user("long")}, 2000);
    running->wait_started();
    expect_error(409, "session_busy", [&] { slow.service->replace_messages(busy, replace_request({}, empty_etag()), std::nullopt); });
    expect_error(409, "session_busy", [&] { slow.service->fork(busy, ForkRequest{empty_etag(), std::nullopt, std::nullopt}, std::nullopt); });
    slow.service->cancel_turns(busy);
}

KV_TEST(rewrite_without_checkpoints_processes_again) {
    // with --checkpoints 0 no turn leaves a snapshot: only the one after the system message
    Fixture f([](Fixture & x) {
        roomy(false)(x);
        x.config.checkpoints_per_session = 0;
    });
    const std::string id = f.put();
    f.turn(id, "one");
    const Json s1 = f.get(id);
    const Json two = f.turn(id, "two");
    KV_CHECK_EQ(f.get(id).at("checkpoints").size(), size_t(0));
    const Json back = put_messages(f, id, messages_of(s1));
    KV_CHECK_EQ(back.at("kv_tokens"), Json(0));
    KV_CHECK_EQ(back.at("n_tokens"), s1.at("n_tokens"));
    const Json again = f.turn(id, "two");
    KV_CHECK_EQ(again.at("message"), two.at("message"));
    KV_CHECK_EQ(again.at("diagnostics").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(again.at("diagnostics").at("state_source"), Json("reused"));

    // --checkpoints 0: none at all
    Fixture g([](Fixture & x) {
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = true;
        x.config.checkpoints_per_session = 0;
    });
    const std::string gid = g.put();
    g.cont(gid, {system_message("sys"), user("one")}, empty_etag());
    g.turn(gid, "two");
    KV_CHECK_EQ(g.get(gid).at("checkpoints").size(), size_t(0));

    // the budget of all sessions: the oldest checkpoints go first
    Fixture h([](Fixture & x) {
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = true;
        x.config.checkpoint_budget = 700;   // bytes
        x.engine_config.snapshot_pad_bytes = 100;   // a fake snapshot is 140 bytes: five fit
    });
    const std::string a = h.put();
    const std::string b = h.put();
    for (int i = 0; i < 4; i++) {
        h.turn(a, "question " + std::to_string(i));
        h.turn(b, "question " + std::to_string(i));
    }
    const size_t bytes = h.service->stats().at("memory").at("checkpoints_bytes").get<size_t>();
    KV_CHECK(bytes > 0 && bytes <= 700);
    KV_CHECK(h.get(a).at("checkpoints").size() + h.get(b).at("checkpoints").size() < 6);
}

KV_TEST(fork_copies_the_messages_and_the_state) {
    Fixture f(roomy());
    const std::string parent = f.put();
    f.turn(parent, "one");
    f.turn(parent, "two");
    const Json p = f.get(parent);
    const Json child = f.service->fork(parent, ForkRequest{text_of(p.at("etag")), std::nullopt, std::nullopt}, std::nullopt);
    const std::string cid = text_of(child.at("id"));
    KV_CHECK(cid != parent);
    for (const char * key : {"etag", "messages", "n_tokens", "kv_tokens", "context_tokens", "tier", "last_stop_reason"}) {
        KV_CHECK_EQ(child.at(key), p.at(key));
    }
    KV_CHECK_EQ(child.at("usage").at("requests"), Json(0));
    KV_CHECK_EQ(child.at("checkpoints").size(), size_t(0));
    KV_CHECK_EQ(f.events(cid), std::vector<std::string>({"forked:none>vram"}));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(2));
    // the parent is what it was
    KV_CHECK_EQ(f.get(parent), p);
    KV_CHECK(f.service->session_tokens(cid) == f.service->session_tokens(parent));

    // a side request on the fork: cached, and the parent does not see it
    const Json side = f.turn(cid, "summarize");
    KV_CHECK_EQ(side.at("diagnostics").at("cached_tokens"), p.at("kv_tokens"));
    KV_CHECK_EQ(side.at("diagnostics").at("prefix_mismatch"), Json(false));
    KV_CHECK_EQ(f.get(parent), p);
    f.del(cid);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    // the parent goes on, and gives what the fork gave for the same message
    const Json main_turn = f.turn(parent, "summarize");
    KV_CHECK_EQ(main_turn.at("message"), side.at("message"));
    KV_CHECK_EQ(main_turn.at("diagnostics").at("cached_tokens"), p.at("kv_tokens"));

    // a fork with another capacity; a fork of an empty session
    const Json wide = f.service->fork(parent, ForkRequest{f.etag(parent), 16384u, std::nullopt}, std::nullopt);
    KV_CHECK_EQ(wide.at("context_tokens"), Json(16384));
    KV_CHECK_EQ(wide.at("kv_tokens"), f.get(parent).at("kv_tokens"));
    const std::string blank = f.put();
    const Json blank_fork = f.service->fork(blank, ForkRequest{empty_etag(), std::nullopt, std::nullopt}, std::nullopt);
    KV_CHECK_EQ(blank_fork.at("n_messages"), Json(0));
    KV_CHECK_EQ(blank_fork.at("tier"), Json("vram"));

    // the fork survives a restart as a session of its own
    const std::string wid = text_of(wide.at("id"));
    f.restart();
    KV_CHECK_EQ(f.get(wid).at("messages"), f.get(parent).at("messages"));

    // refusals
    const std::string again = f.put();
    f.turn(again, "one");
    const Json before = f.get(again);
    expect_error(412, "precondition_failed", [&] { f.service->fork(again, ForkRequest{empty_etag(), std::nullopt, std::nullopt}, std::nullopt); });
    expect_error(428, "precondition_required", [&] { f.service->fork(again, ForkRequest{}, std::nullopt); });
    expect_error(404, "session_not_found", [&] { f.service->fork("00000000000000000000000000000000", ForkRequest{empty_etag(), std::nullopt, std::nullopt}, std::nullopt); });
    f.patch(again, Tier::memory);
    expect_error(409, "not_resident", [&] { f.service->fork(again, ForkRequest{f.etag(again), std::nullopt, std::nullopt}, std::nullopt); });
    KV_CHECK_EQ(f.get(again).at("tier"), Json("memory"));

    // no room for the second context: vram_full, and nothing was created
    Fixture small([](Fixture & x) { x.engine_config.vram_bytes = size_t(600) << 20; });
    const std::string only = small.put(2048);
    small.turn(only, "one");
    const size_t sessions = small.service->session_count();
    expect_error(409, "vram_full", [&] { small.service->fork(only, ForkRequest{small.etag(only), std::nullopt, std::nullopt}, std::nullopt); });
    KV_CHECK_EQ(small.service->session_count(), sessions);
    KV_CHECK_EQ(small.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(small.turn(only, "two").at("diagnostics").at("prefix_mismatch"), Json(false));
}

// ---- ephemeral turns ---------------------------------------------------------------------------------

namespace {

void ephemeral(TurnRequest & r) { r.commit = false; }

// the session without what an ephemeral turn may leave: the checkpoint of its start
Json without_checkpoints(Json session) {
    session.erase("checkpoints");
    return session;
}

}   // namespace

KV_TEST(ephemeral_turn_leaves_the_session_as_it_was) {
    for (const bool canonical : {true, false}) {
        Fixture f(roomy(canonical));
        const std::string id = f.put();
        f.cont(id, {system_message("Be terse."), user("one")}, empty_etag());
        f.turn(id, "two");
        const Json before = f.get(id);
        const std::vector<Token> tokens_before = f.service->session_tokens(id);

        // the side request: answered from the state of the session, and not stored
        const Json side = Fixture::wait(f.submit(id, {user("summarize the conversation")}, 40, ephemeral));
        KV_CHECK_EQ(side.at("committed"), Json(false));
        KV_CHECK_EQ(side.at("etag"), before.at("etag"));
        KV_CHECK(side.at("message").at("content").get<std::string>().size() > 0);
        KV_CHECK_EQ(side.at("usage").at("cached_tokens"), before.at("kv_tokens"));
        KV_CHECK_EQ(side.at("kv_tokens"), before.at("kv_tokens"));
        KV_CHECK_EQ(side.at("tier"), Json("vram"));
        const Json after = f.get(id);
        KV_CHECK_EQ(after, before);   // the checkpoints as well: the turn adds none and drops none
        KV_CHECK(f.service->session_tokens(id) == tokens_before);
        KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), before.at("kv_tokens").get<size_t>()));
        KV_CHECK_EQ(f.engine->live_samplers(), size_t(0));

        // A/B: the next turn of this session against the same turn of a session that never had the side request
        const Json next = f.turn(id, "three");
        const std::string fresh = f.put();
        f.cont(fresh, {system_message("Be terse."), user("one")}, empty_etag());
        f.turn(fresh, "two");
        const Json expected = f.turn(fresh, "three");
        KV_CHECK_EQ(next.at("message"), expected.at("message"));
        KV_CHECK_EQ(next.at("etag"), expected.at("etag"));
        KV_CHECK_EQ(next.at("diagnostics").at("cached_tokens"), before.at("kv_tokens"));
        KV_CHECK_EQ(next.at("diagnostics").at("prefix_mismatch"), Json(false));
        KV_CHECK(f.service->session_tokens(id) == f.service->session_tokens(fresh));
        // the side request itself is what a committed turn would have answered
        const std::string third = f.put();
        f.cont(third, {system_message("Be terse."), user("one")}, empty_etag());
        f.turn(third, "two");
        KV_CHECK_EQ(f.turn(third, "summarize the conversation", 40).at("message"), side.at("message"));

        // an ephemeral turn on a session that holds nothing: it holds nothing afterwards, not even a context
        const size_t contexts = f.engine->live_contexts();
        const std::string blank = f.put();
        const Json first = Fixture::wait(f.submit(blank, {user("hello")}, 8, ephemeral));
        KV_CHECK_EQ(first.at("etag"), Json(empty_etag()));
        KV_CHECK_EQ(f.get(blank).at("n_messages"), Json(0));
        KV_CHECK_EQ(f.get(blank).at("n_tokens"), Json(0));
        KV_CHECK_EQ(f.engine->live_contexts(), contexts);
        KV_CHECK_EQ(f.turn(blank, "hello").at("message"), first.at("message"));
    }
}

KV_TEST(ephemeral_turn_cancelled_and_refused) {
    Fixture f([](Fixture & x) {
        x.engine_config.step_us = 300;
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = true;
    });
    const std::string id = f.put();
    f.turn(id, "one");
    const Json before = f.get(id);
    // the session is busy while the turn runs, and a cancel rolls back like the end does
    const TurnPtr running = f.submit(id, {user("a long side request")}, 2000, ephemeral);
    std::vector<Token> some;
    while (some.size() < 3) {
        running->wait_tokens(0, std::chrono::milliseconds(1000), some);
    }
    KV_CHECK_EQ(f.get(id).at("busy"), Json(true));
    expect_error(409, "session_busy", [&] { f.patch(id, Tier::memory); });
    expect_error(409, "session_busy", [&] { f.service->replace_messages(id, replace_request({}, text_of(before.at("etag"))), std::nullopt); });
    const Json cancelled = f.service->cancel_turns(id);
    const Json partial = Fixture::wait(running);
    KV_CHECK_EQ(partial.at("diagnostics").at("stop_reason"), Json("cancelled"));
    KV_CHECK_EQ(partial.at("committed"), Json(false));
    KV_CHECK_EQ(partial.at("etag"), before.at("etag"));
    KV_CHECK_EQ(without_checkpoints(cancelled), without_checkpoints(before));
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), before.at("kv_tokens").get<size_t>()));
    // cancelled while its prompt is processed: nothing to roll back but the context
    const TurnPtr pre = f.submit(id, {user(std::string(6000, 'q'))}, 8, ephemeral);
    pre->wait_started();
    pre->cancel();
    expect_error(499, "cancelled", [&] { Fixture::wait(pre); });
    KV_CHECK_EQ(without_checkpoints(f.get(id)), without_checkpoints(before));
    KV_CHECK_EQ(f.turn(id, "two").at("diagnostics").at("cached_tokens"), before.at("kv_tokens"));
    // a second request for the session waits for the ephemeral turn; its etag still holds afterwards
    const TurnPtr side = f.submit(id, {user("side")}, 400, ephemeral);
    const TurnPtr queued = f.submit(id, {user("three")}, 8);
    KV_CHECK_EQ(Fixture::wait(side).at("committed"), Json(false));
    KV_CHECK_EQ(Fixture::wait(queued).at("committed"), Json(true));
    KV_CHECK_EQ(f.get(id).at("n_messages"), Json(6));

    // the precondition holds for an ephemeral turn as for any other
    expect_error(412, "precondition_failed", [&] { f.service->continuation(id, [] {
        ContinuationRequest r = Fixture::request({user("x")}, empty_etag());
        r.commit = false;
        return r;
    }(), std::nullopt); });

    // a server that does not use saved states cannot roll back
    Fixture g([](Fixture & x) { x.config.state_moves = false; });
    const std::string gid = g.put();
    expect_error(400, "ephemeral_not_supported", [&] { Fixture::wait(g.submit(gid, {user("x")}, 8, ephemeral)); });
}

KV_TEST(long_contexts_and_the_share_of_one_session) {
    // a context of a million tokens and a conversation of 300,000: nothing in the service counts in 16 or 31 bits
    Fixture f([](Fixture & x) {
        x.engine_config.vram_bytes = size_t(1) << 40;
        x.engine_config.max_context_tokens = 1000000;
        x.config.limits.max_context_tokens = 1000000;
        x.config.canonical_state = true;
        x.config.checkpoint_budget = uint64_t(4) << 20;   // 4 MiB
        x.config.checkpoint_session_share = 50;
        x.engine_config.snapshot_pad_bytes = size_t(1200) << 10;   // a snapshot is 1.2 MiB at every depth
    });
    const std::string id = f.put(1000000);
    const Json first = f.cont(id, {user(std::string(300000, 'h'))}, empty_etag(), 16);
    KV_CHECK(first.at("usage").at("prompt_tokens").get<int>() > 300000);
    const Json second = f.turn(id, "and more");
    KV_CHECK(second.at("diagnostics").at("cached_tokens").get<int>() > 300000);
    // the snapshot of the start of that turn is 1.2 MiB: inside the share of 2 MiB, so it is kept
    KV_CHECK_EQ(f.get(id).at("checkpoints").size(), size_t(1));
    f.turn(id, "a third turn");
    // two of them are 2.4 MiB: over the share, the older one went
    const Json s = f.get(id);
    KV_CHECK_EQ(s.at("checkpoints").size(), size_t(1));
    KV_CHECK_EQ(s.at("checkpoints").at(0).at("kv_tokens"), second.at("kv_tokens"));
    KV_CHECK(f.service->stats().at("memory").at("checkpoints_bytes").get<uint64_t>() <= (uint64_t(2) << 20));
    // growth to a larger context, a move to memory and back
    KV_CHECK_EQ(f.patch(id, Tier::memory).at("tier"), Json("memory"));
    KV_CHECK_EQ(f.patch(id, Tier::vram).at("tier"), Json("vram"));
    // a conversation of 600,000 tokens: a snapshot costs the same at any depth, and the share still holds one
    f.turn(id, std::string(300000, 'j'));
    f.turn(id, "after the long one");
    KV_CHECK_EQ(f.get(id).at("checkpoints").size(), size_t(1));
    KV_CHECK(f.get(id).at("checkpoints").at(0).at("kv_tokens").get<int>() > 600000);
    KV_CHECK(f.get(id).at("n_tokens").get<int>() > 600000);
    // an ephemeral turn rolls back at that size as well
    const Json before = f.get(id);
    KV_CHECK_EQ(Fixture::wait(f.submit(id, {user("summarize")}, 16, ephemeral)).at("etag"), before.at("etag"));
    KV_CHECK_EQ(without_checkpoints(f.get(id)), without_checkpoints(before));
}

KV_TEST(the_micro_batch_shrinks_with_the_capacity) {
    KV_CHECK_EQ(micro_batch_for(8192, 64), uint32_t(64));
    KV_CHECK_EQ(micro_batch_for(100000, 64), uint32_t(64));
    KV_CHECK_EQ(micro_batch_for(100000, 512), uint32_t(104));
    KV_CHECK_EQ(micro_batch_for(200000, 64), uint32_t(48));
    KV_CHECK_EQ(micro_batch_for(300000, 64), uint32_t(32));
    KV_CHECK_EQ(micro_batch_for(400000, 64), uint32_t(24));
    KV_CHECK_EQ(micro_batch_for(1000000, 64), uint32_t(8));
    KV_CHECK_EQ(micro_batch_for(16777216, 64), kMicroBatchStep);
    KV_CHECK_EQ(micro_batch_for(0, 64), uint32_t(64));
    // the bias of a prompt evaluation stays at about 1 GiB: cells x tokens x 24 heads x 4 bytes
    for (const uint32_t n_ctx : {100000u, 200000u, 300000u, 400000u}) {
        KV_CHECK(uint64_t(n_ctx) * micro_batch_for(n_ctx, 2048) * 24 * 4 <= (uint64_t(1) << 30));
    }
}

KV_TEST(a_prompt_in_a_large_context_is_evaluated_in_smaller_chunks) {
    const auto config = [](Fixture & x) {
        x.engine_config.vram_bytes = size_t(1) << 40;
        x.engine_config.max_context_tokens = 400000;
        x.engine_config.prefill_chunk = 64;
        x.engine_config.depth_micro_batch = true;
        x.config.limits.max_context_tokens = 400000;
    };
    const auto evaluations_of_prompt = [&](uint32_t n_ctx, size_t & prompt_tokens) {
        Fixture f(config);
        const std::string id = f.put(n_ctx);
        const uint64_t before = f.engine->evaluations();
        const Json r = f.cont(id, {user(std::string(2400, 'q'))}, empty_etag(), 4);
        prompt_tokens = r.at("usage").at("prompt_tokens").get<size_t>();
        return f.engine->evaluations() - before - r.at("usage").at("generation_tokens").get<uint64_t>();
    };
    size_t small_prompt = 0;
    size_t large_prompt = 0;
    const uint64_t small = evaluations_of_prompt(8192, small_prompt);
    const uint64_t large = evaluations_of_prompt(400000, large_prompt);
    KV_CHECK_EQ(small_prompt, large_prompt);
    const auto chunks = [](size_t n, size_t chunk) { return uint64_t((n + chunk - 1) / chunk); };
    // the same prompt: 64 tokens per evaluation in a context of 8,192, 24 in a context of 400,000
    KV_CHECK_EQ(large - small, chunks(large_prompt, 24) - chunks(small_prompt, 64));
    KV_CHECK(large > 2 * small);
}

// ---- snapshots: rollback in place -----------------------------------------------------------------------

namespace {

std::function<void(Fixture &)> snapshots(bool canonical, size_t recent = 8) {
    return [canonical, recent](Fixture & x) {
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = canonical;
        x.config.checkpoints_per_session = recent;
    };
}

std::vector<size_t> kept_at(const Json & session) {
    std::vector<size_t> out;
    for (const Json & c : session.at("checkpoints")) {
        out.push_back(c.at("kv_tokens").get<size_t>());
    }
    return out;
}

}   // namespace

KV_TEST(snapshot_every_turn_start_is_kept_without_the_canonical_round_trip) {
    Fixture f(snapshots(false));
    const std::string id = f.put();
    f.turn(id, "one");
    const Json s1 = f.get(id);
    f.turn(id, "two");
    const Json s2 = f.get(id);
    f.turn(id, "three");
    KV_CHECK_EQ(kept_at(f.get(id)), std::vector<size_t>({s1.at("kv_tokens").get<size_t>(), s2.at("kv_tokens").get<size_t>()}));
    KV_CHECK_EQ(f.engine->snapshots_taken(), uint64_t(2));   // none for the first turn: nothing to take
    KV_CHECK_EQ(f.engine->full_reloads(), uint64_t(0));
    KV_CHECK_EQ(f.get(id).at("checkpoints").at(0).at("stored"), Json("ram"));
    // with --canonical-state off the snapshot is only kept; with it on the snapshot is loaded back in place
    KV_CHECK_EQ(f.engine->rollbacks(), uint64_t(0));
    Fixture g(snapshots(true));
    const std::string gid = g.put();
    g.turn(gid, "one");
    g.turn(gid, "two");
    g.turn(gid, "three");
    KV_CHECK_EQ(g.engine->rollbacks(), uint64_t(2));
    KV_CHECK_EQ(g.engine->full_reloads(), uint64_t(0));   // no full state round trip any more
}

KV_TEST(snapshot_retention_thins_old_turns) {
    Fixture f(snapshots(false, 3));
    const std::string id = f.put();
    for (int i = 0; i < 12; i++) {
        f.turn(id, "question number " + std::to_string(i));
    }
    const std::vector<size_t> kept = kept_at(f.get(id));
    KV_CHECK_EQ(kept.size(), size_t(3));   // the head is far below 2^13 tokens: no spaced ones
    KV_CHECK(kept.back() < f.get(id).at("kv_tokens").get<size_t>());
    // zero: nothing is retained
    Fixture z(snapshots(false, 0));
    const std::string zid = z.put();
    z.turn(zid, "one");
    z.turn(zid, "two");
    KV_CHECK_EQ(z.get(zid).at("checkpoints").size(), size_t(0));
    KV_CHECK_EQ(z.engine->snapshots_taken(), uint64_t(0));
}

KV_TEST(snapshot_pinned_turn_start_outlives_the_recent_ones) {
    Fixture f(snapshots(false, 2));
    const std::string id = f.put();
    f.turn(id, "one");
    const size_t pinned_at = f.get(id).at("kv_tokens").get<size_t>();
    Fixture::wait(f.submit(id, {user("two")}, 8, [](TurnRequest & r) { r.pin = true; }));
    for (int i = 0; i < 6; i++) {
        f.turn(id, "later " + std::to_string(i));
    }
    const Json s = f.get(id);
    KV_CHECK_EQ(s.at("checkpoints").size(), size_t(3));
    KV_CHECK_EQ(s.at("checkpoints").at(0).at("kv_tokens").get<size_t>(), pinned_at);
    KV_CHECK_EQ(s.at("checkpoints").at(0).at("pinned"), Json(true));
    // a pinned snapshot is also what a rewrite goes back to
    Json messages = Json::array();
    for (const Json & m : s.at("messages")) {
        messages.push_back(m);
    }
    const std::vector<Json> first_turn(messages.begin(), messages.begin() + 2);
    const Json back = f.service->replace_messages(id, replace_request(first_turn, text_of(s.at("etag"))), std::nullopt);
    KV_CHECK_EQ(back.at("kv_tokens").get<size_t>(), pinned_at);
    KV_CHECK_EQ(back.at("checkpoints").size(), size_t(1));
}

KV_TEST(snapshot_cancelled_turn_goes_back_in_place_without_canonical_state) {
    Fixture f([](Fixture & x) {
        x.engine_config.step_us = 300;
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.config.canonical_state = false;
    });
    const std::string id = f.put(16384);
    f.turn(id, "first");
    const Json before = f.get(id);
    const Json evaluations = f.service->stats().at("throughput").at("evaluations");
    const TurnPtr pre = f.submit(id, {user(std::string(12000, 'q'))}, 8);
    pre->wait_started();
    while (f.service->stats().at("throughput").at("evaluations") == evaluations) {
        std::this_thread::yield();
    }
    pre->cancel();
    expect_error(499, "cancelled", [&] { Fixture::wait(pre); });
    // the context went back to the snapshot of the start of the cancelled turn
    KV_CHECK_EQ(f.tier(id), std::string("vram"));
    KV_CHECK_EQ(f.service->stats().at("states_lost"), Json(0));
    KV_CHECK_EQ(f.get(id).at("kv_tokens"), before.at("kv_tokens"));
    KV_CHECK_EQ(f.get(id).at("etag"), before.at("etag"));
    KV_CHECK_EQ(f.engine->full_reloads(), uint64_t(0));
    KV_CHECK_EQ(f.turn(id, "short").at("diagnostics").at("cached_tokens"), before.at("kv_tokens"));
}

KV_TEST(snapshot_ephemeral_turn_rolls_back_without_a_full_state) {
    Fixture f(snapshots(true));
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const Json before = f.get(id);
    const uint64_t rollbacks = f.engine->rollbacks();
    const Json side = Fixture::wait(f.submit(id, {user("summarize")}, 20, ephemeral));
    KV_CHECK_EQ(side.at("etag"), before.at("etag"));
    KV_CHECK_EQ(f.get(id), before);
    KV_CHECK_EQ(f.engine->rollbacks(), rollbacks + 2);   // the canonical load, and the end of the turn
    KV_CHECK_EQ(f.engine->full_reloads(), uint64_t(0));
}

KV_TEST(snapshot_ephemeral_turn_with_another_prompt_gives_the_cells_back) {
    // other tools: the whole conversation is rendered again, the context goes back to a snapshot, and the
    // turn ends with a full state load: the session is what it was
    Fixture f(snapshots(true));
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const Json before = f.get(id);
    const auto other_tools = [](TurnRequest & r) {
        r.commit = false;
        r.options.tools = Json::parse(R"([{"name":"other"}])");
    };
    Fixture::wait(f.submit(id, {user("summarize")}, 20, other_tools));
    KV_CHECK_EQ(f.get(id).at("kv_tokens"), before.at("kv_tokens"));
    KV_CHECK_EQ(f.get(id).at("etag"), before.at("etag"));
    KV_CHECK(f.engine->context_holds(f.engine->live_ids().at(0), before.at("kv_tokens").get<size_t>()));
    KV_CHECK_EQ(f.engine->full_reloads(), uint64_t(1));
    KV_CHECK_EQ(f.turn(id, "three").at("diagnostics").at("prefix_mismatch"), Json(false));
}

KV_TEST(snapshot_put_messages_rolls_back_to_a_boundary_and_replays_a_gap) {
    Fixture f(snapshots(true, 8));
    const std::string id = f.put();
    f.turn(id, "one");
    const Json s1 = f.get(id);
    f.turn(id, "two");
    const Json s2 = f.get(id);
    f.turn(id, "three");
    // to a snapshot boundary: exact, nothing to replay
    const Json back = put_messages(f, id, messages_of(s1));
    KV_CHECK_EQ(back.at("kv_tokens"), s1.at("kv_tokens"));
    KV_CHECK_EQ(f.engine->full_reloads(), uint64_t(0));
    // a position inside a turn: the nearest earlier snapshot, the gap is processed by the next turn
    const Json again = f.turn(id, "two");
    KV_CHECK_EQ(again.at("diagnostics").at("cached_tokens"), s1.at("kv_tokens"));
    KV_CHECK_EQ(again.at("etag"), s2.at("etag"));
    // the snapshot of a boundary after the common prefix is gone
    const Json now = f.get(id);
    for (const Json & c : now.at("checkpoints")) {
        KV_CHECK(c.at("kv_tokens").get<size_t>() <= now.at("kv_tokens").get<size_t>());
    }
}

KV_TEST(snapshot_replaying_a_thinned_boundary_matches_the_original_reply) {
    // a boundary whose snapshot was thinned out: the context goes to the nearest earlier snapshot and the
    // gap is processed again; the fake model is exact, so the reply is the original one
    Fixture f(snapshots(true, 1));
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const Json s2 = f.get(id);
    const Json three = f.turn(id, "three");
    f.turn(id, "four");
    const Json back = put_messages(f, id, messages_of(s2));
    KV_CHECK(back.at("kv_tokens").get<size_t>() < s2.at("kv_tokens").get<size_t>());   // only the newest snapshot was kept
    const Json replay = f.turn(id, "three");
    KV_CHECK_EQ(replay.at("message"), three.at("message"));
}

KV_TEST(snapshot_files_survive_a_restart_and_a_park) {
    Fixture f(snapshots(true, 4));
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const Json s2 = f.get(id);
    f.turn(id, "three");
    const Json s3 = f.get(id);
    const std::vector<size_t> kept = kept_at(s3);
    KV_CHECK_EQ(kept.size(), size_t(2));
    // a session in memory keeps its snapshots in RAM
    f.patch(id, Tier::memory);
    KV_CHECK_EQ(kept_at(f.get(id)), kept);
    f.patch(id, Tier::vram);
    KV_CHECK_EQ(kept_at(f.get(id)), kept);
    // to disk: the snapshots are written next to the state
    f.patch(id, Tier::disk);
    KV_CHECK_EQ(f.get(id).at("checkpoints").at(0).at("stored"), Json("ram+disk"));
    KV_CHECK(fs::exists(f.session_file(id, "snapshots") / (std::to_string(kept.at(0)) + ".bin")));
    f.restart();
    const Json restarted = f.get(id);
    KV_CHECK_EQ(kept_at(restarted), kept);
    KV_CHECK_EQ(restarted.at("checkpoints").at(0).at("stored"), Json("disk"));
    f.patch(id, Tier::vram);
    // the rollback reads the file
    const Json back = put_messages(f, id, messages_of(s2));
    KV_CHECK_EQ(back.at("kv_tokens"), s2.at("kv_tokens"));
    KV_CHECK_EQ(f.engine->full_reloads(), uint64_t(0));
}

KV_TEST(snapshot_file_that_does_not_match_is_dropped) {
    Fixture f(snapshots(true, 4));
    const std::string id = f.put();
    f.turn(id, "one");
    const Json s1 = f.get(id);
    f.turn(id, "two");
    f.patch(id, Tier::disk);
    const fs::path file = f.session_file(id, "snapshots") / (std::to_string(s1.at("kv_tokens").get<size_t>()) + ".bin");
    std::vector<uint8_t> damaged = read_file(file);
    damaged.at(10) ^= 0xff;
    write_file_atomic(file, damaged);
    f.restart();
    f.patch(id, Tier::vram);
    const Json s2 = f.get(id);
    const Json back = put_messages(f, id, messages_of(s1));
    // the damaged snapshot is dropped: the context is emptied and the next turn processes everything
    KV_CHECK_EQ(back.at("kv_tokens"), Json(0));
}

KV_TEST(snapshot_budget_gives_up_the_least_valuable_first) {
    Fixture f([](Fixture & x) {
        x.engine_config.vram_bytes = size_t(64) << 30;
        x.engine_config.snapshot_pad_bytes = 1000;
        x.config.canonical_state = false;
        x.config.checkpoint_budget = 3200;   // three snapshots of 1,040 bytes fit
        x.config.checkpoint_session_share = 100;
    });
    const std::string id = f.put();
    f.turn(id, "one");
    Fixture::wait(f.submit(id, {user("two")}, 8, [](TurnRequest & r) { r.pin = true; }));
    for (int i = 0; i < 5; i++) {
        f.turn(id, "more " + std::to_string(i));
    }
    const Json s = f.get(id);
    KV_CHECK_EQ(s.at("checkpoints").size(), size_t(3));
    KV_CHECK_EQ(s.at("checkpoints").at(0).at("pinned"), Json(true));
    KV_CHECK(f.service->stats().at("memory").at("checkpoints_bytes").get<uint64_t>() <= 3200);
}

KV_TEST(snapshot_that_does_not_load_drops_the_state_and_the_session_recovers) {
    Fixture f(snapshots(true));
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    const Json s2 = f.get(id);
    f.turn(id, "three");
    f.engine->break_rollback();
    // the rewrite meets a snapshot that does not load: it is dropped, the next one down is tried
    const Json back = put_messages(f, id, messages_of(s2));
    KV_CHECK(back.at("kv_tokens").get<size_t>() < s2.at("kv_tokens").get<size_t>());
    KV_CHECK_EQ(f.tier(id), std::string("vram"));
    const Json next = f.turn(id, "four");
    KV_CHECK_EQ(next.at("diagnostics").at("cached_tokens"), back.at("kv_tokens"));
    KV_CHECK_EQ(next.at("tier"), Json("vram"));
}

KV_TEST(snapshot_device_copy_is_used_for_the_newest_only) {
    Fixture f([](Fixture & x) {
        snapshots(true)(x);
        x.engine_config.snapshot_device = true;
    });
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    f.turn(id, "three");
    KV_CHECK_EQ(f.engine->rollbacks(), uint64_t(2));
    KV_CHECK_EQ(f.engine->device_rollbacks(), uint64_t(2));   // the canonical loads read the snapshot just taken
    const uint64_t before = f.engine->device_rollbacks();
    const Json s = f.get(id);
    const std::vector<Json> messages = messages_of(s);
    const std::vector<Json> first_turn(messages.begin(), messages.begin() + 2);
    put_messages(f, id, first_turn);   // an older snapshot: the host copy
    KV_CHECK_EQ(f.engine->device_rollbacks(), before);
}

KV_TEST(snapshot_without_retention_stays_on_the_device) {
    // --checkpoints 0 with the canonical state: the snapshot of a turn start is only loaded back, so the engine
    // keeps no host copy of it
    Fixture f([](Fixture & x) {
        snapshots(true, 0)(x);
        x.engine_config.snapshot_device = true;
    });
    const std::string id = f.put();
    f.turn(id, "one");
    f.turn(id, "two");
    f.turn(id, "three");
    KV_CHECK_EQ(f.engine->snapshots_taken(), uint64_t(2));
    KV_CHECK_EQ(f.engine->device_rollbacks(), uint64_t(2));
    KV_CHECK_EQ(f.get(id).at("checkpoints").size(), size_t(0));
    // a cancelled prompt goes back through the same device copy
    const Json before = f.get(id);
    const TurnPtr pre = f.submit(id, {user(std::string(3000, 'q'))}, 8);
    pre->cancel();
    try {
        Fixture::wait(pre);
    } catch (const ApiError &) {
    }
    KV_CHECK_EQ(f.get(id).at("kv_tokens"), before.at("kv_tokens"));
    KV_CHECK_EQ(f.tier(id), std::string("vram"));
}

// ---- --max-resident and the empty-session sweep -------------------------------------------------------

namespace {

std::function<void(Fixture &)> residents(size_t limit) {
    return [limit](Fixture & x) { x.config.max_resident = limit; };
}

std::vector<std::string> resident_ids(Fixture & f) {
    std::vector<std::string> ids;
    const Json stats = f.service->stats();
    for (const Json & id : stats.at("sessions").at("resident_sessions")) {
        ids.push_back(text_of(id));
    }
    return ids;
}

}   // namespace

KV_TEST(resident_second_session_is_refused_and_the_body_lists_the_resident) {
    Fixture f(residents(1));
    const std::string a = f.put();
    const std::string b = f.put();
    f.turn(a, "a");
    const Json before_a = f.get(a);
    const Json before_b = f.get(b);
    const ApiError e = expect_error(409, "vram_full", [&] { f.turn(b, "b"); });
    KV_CHECK(e.retry_after() > 0);
    const Json body = e.to_json().at("error").at("details");
    KV_CHECK_EQ(body.size(), size_t(1));
    KV_CHECK_EQ(body.at(0).at("id"), Json(a));
    KV_CHECK_EQ(body.at(0).at("tier"), Json("vram"));
    KV_CHECK_EQ(body.at(0).at("kv_tokens"), before_a.at("kv_tokens"));
    KV_CHECK_EQ(body.at(0).at("context_tokens"), Json(8192));
    KV_CHECK_EQ(body.at(0).at("busy"), Json(false));
    KV_CHECK(body.at(0).at("idle_seconds").is_number());
    KV_CHECK_EQ(f.get(a), before_a);
    KV_CHECK_EQ(f.get(b), before_b);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
}

KV_TEST(resident_promotion_of_a_second_session_is_refused_until_the_first_is_parked) {
    Fixture f(residents(1));
    const std::string a = f.put();
    const std::string b = f.put();
    f.turn(a, "a");
    f.patch(a, Tier::memory);
    f.turn(b, "b");
    const Json parked = f.get(a);
    const ApiError e = expect_error(409, "vram_full", [&] { f.patch(a, Tier::vram); });
    KV_CHECK_EQ(e.to_json().at("error").at("details").at(0).at("id"), Json(b));
    KV_CHECK_EQ(f.get(a), parked);
    f.patch(b, Tier::disk);
    KV_CHECK_EQ(f.patch(a, Tier::vram).at("tier"), Json("vram"));
    KV_CHECK_EQ(f.turn(a, "a2").at("diagnostics").at("cached_tokens"), parked.at("kv_tokens"));
    KV_CHECK_EQ(resident_ids(f), std::vector<std::string>{a});
    // b comes back only after a is parked
    expect_error(409, "vram_full", [&] { f.patch(b, Tier::vram); });
    f.patch(a, Tier::memory);
    KV_CHECK_EQ(f.patch(b, Tier::vram).at("tier"), Json("vram"));
}

KV_TEST(resident_two_sessions_fit_and_a_third_is_refused) {
    Fixture f(residents(2));
    const std::string a = f.put();
    const std::string b = f.put();
    const std::string c = f.put();
    f.turn(a, "a");
    f.turn(b, "b");
    const ApiError e = expect_error(409, "vram_full", [&] { f.turn(c, "c"); });
    KV_CHECK_EQ(e.to_json().at("error").at("details").size(), size_t(2));
    f.patch(a, Tier::memory);
    KV_CHECK_EQ(f.turn(c, "c").at("tier"), Json("vram"));
    KV_CHECK_EQ(f.service->stats().at("sessions").at("residents"), Json(2));
    KV_CHECK_EQ(f.service->stats().at("sessions").at("max_resident"), Json(2));
}

KV_TEST(resident_zero_means_no_limit) {
    Fixture f(residents(0));
    const std::string a = f.put();
    const std::string b = f.put();
    f.turn(a, "a");
    f.turn(b, "b");
    KV_CHECK_EQ(f.list().at("residents"), Json(2));
    KV_CHECK_EQ(f.list().at("max_resident"), Json(0));
}

KV_TEST(resident_create_and_parked_sessions_use_no_slot) {
    Fixture f(residents(1));
    const std::string a = f.put();
    f.turn(a, "a");
    // a create allocates no context: allowed while a session is resident, and it is not counted
    const std::string b = f.put();
    KV_CHECK_EQ(f.list().at("residents"), Json(1));
    KV_CHECK_EQ(f.tier(b), std::string("vram"));
    // a parked copy of the resident session takes no slot; a live copy does
    const Json parked_copy = f.service->fork(a, ForkRequest{f.etag(a), std::nullopt, Tier::memory}, std::nullopt);
    KV_CHECK_EQ(parked_copy.at("tier"), Json("memory"));
    const ApiError e = expect_error(409, "vram_full", [&] { f.service->fork(a, ForkRequest{f.etag(a), std::nullopt, std::nullopt}, std::nullopt); });
    KV_CHECK_EQ(e.to_json().at("error").at("details").at(0).at("id"), Json(a));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(f.list().at("sessions").size(), size_t(3));
}

KV_TEST(resident_fork_in_vram_works_with_room_for_two) {
    Fixture f(residents(2));
    const std::string a = f.put();
    f.turn(a, "a");
    const Json child = f.service->fork(a, ForkRequest{f.etag(a), std::nullopt, std::nullopt}, std::nullopt);
    KV_CHECK_EQ(child.at("tier"), Json("vram"));
    expect_error(409, "vram_full", [&] { f.service->fork(a, ForkRequest{f.etag(a), std::nullopt, std::nullopt}, std::nullopt); });
}

KV_TEST(resident_an_ephemeral_turn_on_a_parked_session_needs_residency_first) {
    Fixture f(residents(1));
    const std::string a = f.put();
    const std::string b = f.put();
    f.turn(a, "a");
    f.patch(a, Tier::memory);
    f.turn(b, "b");
    const TurnPtr t = f.submit(a, {user("probe")}, 8, [](TurnRequest & r) { r.commit = false; });
    try {
        Fixture::wait(t);
        kvtest::fail(__FILE__, __LINE__, "expected not_resident");
    } catch (const ApiError & e) {
        KV_CHECK_EQ(e.code(), std::string("not_resident"));
    }
    // a resident session takes an ephemeral turn without a new context
    const TurnPtr ok = f.submit(b, {user("probe")}, 8, [](TurnRequest & r) { r.commit = false; });
    Fixture::wait(ok);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
}

KV_TEST(resident_a_session_without_context_takes_the_slot_with_its_first_call) {
    Fixture f(residents(1));
    const std::string a = f.put();
    const std::string b = f.put();
    f.turn(a, "a");
    // PUT messages on a session that holds no context makes it resident, so it is refused too
    expect_error(409, "vram_full", [&] { put_messages(f, b, {user("x")}); });
    f.del(a);
    put_messages(f, b, {user("x")});
    KV_CHECK_EQ(resident_ids(f), std::vector<std::string>{b});
}

KV_TEST(resident_growth_of_the_only_resident_frees_the_old_context_first) {
    // 16384 tokens: 256 MiB + 2 GiB. 24000 tokens: 256 MiB + 2.93 GiB. Both at once: 5.4 GiB, more than the 4 GiB.
    Fixture f(residents(1));
    const std::string a = f.put(16384);
    f.turn(a, "a");
    const size_t old_bytes = f.engine->used_bytes();
    f.engine->reset_peak();
    const Json grown = f.resize(a, 24000);
    KV_CHECK_EQ(grown.at("context_tokens"), Json(24000));
    KV_CHECK_EQ(grown.at("tier"), Json("vram"));
    const size_t new_bytes = f.engine->used_bytes();
    KV_CHECK(new_bytes > old_bytes);
    KV_CHECK_EQ(f.engine->peak_used_bytes(), new_bytes);
    KV_CHECK(f.engine->peak_used_bytes() < old_bytes + new_bytes);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(f.turn(a, "b").at("diagnostics").at("cached_tokens"), grown.at("kv_tokens"));
}

KV_TEST(resident_growth_that_does_not_fit_changes_nothing) {
    Fixture f(residents(1));
    const std::string a = f.put(16384);
    f.turn(a, "a");
    const Json before = f.get(a);
    const size_t bytes = f.engine->used_bytes();
    expect_error(409, "vram_full", [&] { f.resize(a, 60000); });   // 8 GiB: never fits
    const Json after = f.get(a);
    KV_CHECK_EQ(after.at("context_tokens"), before.at("context_tokens"));
    KV_CHECK_EQ(after.at("tier"), Json("vram"));
    KV_CHECK_EQ(after.at("kv_tokens"), before.at("kv_tokens"));
    KV_CHECK_EQ(after.at("etag"), before.at("etag"));
    KV_CHECK_EQ(f.engine->used_bytes(), bytes);
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
    KV_CHECK_EQ(f.turn(a, "b").at("diagnostics").at("cached_tokens"), before.at("kv_tokens"));
}

KV_TEST(resident_a_replacement_session_takes_the_slot_of_the_deleted_one) {
    Fixture f(residents(1));
    const std::string a = f.put(16384);
    f.turn(a, "a");
    f.engine->reset_peak();
    f.del(a);
    const std::string b = f.put(16384);
    KV_CHECK_EQ(f.turn(b, "b").at("tier"), Json("vram"));
    KV_CHECK_EQ(f.engine->peak_used_bytes(), f.engine->used_bytes());
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(1));
}

KV_TEST(resident_a_busy_session_keeps_its_slot_and_is_reported_busy) {
    Fixture f([](Fixture & x) {
        x.config.max_resident = 1;
        x.engine_config.step_us = 2000;
    });
    const std::string a = f.put();
    const std::string b = f.put();
    const TurnPtr t = f.submit(a, {user(std::string(400, 'z'))}, 2000);
    t->wait_started();
    const ApiError e = expect_error(409, "vram_full", [&] { f.patch(b, Tier::vram); f.turn(b, "b"); });
    KV_CHECK_EQ(e.to_json().at("error").at("details").at(0).at("busy"), Json(true));
    t->cancel();
    try {
        Fixture::wait(t);
    } catch (const ApiError &) {
    }
}

KV_TEST(sweep_deletes_an_empty_session_after_its_ttl) {
    Fixture f([](Fixture & x) {
        x.config.empty_session_ttl_s = 0.05;
        x.config.empty_session_min_age_s = 0.0;
    });
    const std::string empty = f.put();
    const std::string used = f.put();
    f.turn(used, "hello");
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    f.service->sweep_empty_sessions();
    expect_error(404, "session_not_found", [&] { f.get(empty); });
    KV_CHECK_EQ(f.tier(used), std::string("vram"));
    KV_CHECK(!fs::exists(f.dir / "sessions" / empty));
}

KV_TEST(sweep_leaves_a_session_younger_than_the_minimum_age) {
    Fixture f([](Fixture & x) { x.config.empty_session_ttl_s = 0.01; });   // minimum age: the default 5 s
    const std::string id = f.put();
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    KV_CHECK(f.service->sweep_empty_sessions().empty());
    KV_CHECK_EQ(f.tier(id), std::string("vram"));
}

KV_TEST(sweep_is_off_with_a_ttl_of_zero) {
    Fixture f([](Fixture & x) { x.config.empty_session_min_age_s = 0.0; });
    const std::string id = f.put();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    KV_CHECK(f.service->sweep_empty_sessions().empty());
    KV_CHECK_EQ(f.tier(id), std::string("vram"));
}

KV_TEST(sweep_frees_the_slot_of_a_resident_session_that_was_emptied) {
    Fixture f([](Fixture & x) {
        x.config.max_resident = 1;
        x.config.empty_session_ttl_s = 0.05;
        x.config.empty_session_min_age_s = 0.0;
    });
    const std::string a = f.put();
    f.turn(a, "a");
    put_messages(f, a, {});   // no messages, no tokens, a context that is still held
    KV_CHECK_EQ(resident_ids(f), std::vector<std::string>{a});
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    f.service->sweep_empty_sessions();
    KV_CHECK_EQ(resident_ids(f).size(), size_t(0));
    KV_CHECK_EQ(f.engine->live_contexts(), size_t(0));
    const std::string b = f.put();
    KV_CHECK_EQ(f.turn(b, "b").at("tier"), Json("vram"));
}

KV_TEST(sweep_leaves_a_session_with_a_parked_state_or_messages) {
    Fixture f([](Fixture & x) {
        x.config.empty_session_ttl_s = 0.05;
        x.config.empty_session_min_age_s = 0.0;
    });
    const std::string parked = f.put();
    f.turn(parked, "p");
    f.patch(parked, Tier::disk);
    const std::string stored = f.put();
    put_messages(f, stored, {user("kept")});
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    f.service->sweep_empty_sessions();
    KV_CHECK_EQ(f.tier(parked), std::string("disk"));
    KV_CHECK_EQ(f.get(stored).at("n_messages"), Json(1));
}
