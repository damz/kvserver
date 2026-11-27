// prefix_cache_test.cpp - the cache of shared prompt prefixes: the store itself (lookup, budgets, disk) and the
// service against the fake engine (a new session starts from a stored prefix, partial matches go back to a rung).
#include "test_framework.h"
#include "fake_engine.h"
#include "prefix_cache.h"
#include "service.h"

using namespace kv;
using namespace kvtest;

namespace {

std::vector<Token> tokens_of(size_t n, Token first = 1) {
    std::vector<Token> out(n);
    for (size_t i = 0; i < n; i++) {
        out[i] = first + Token(i % 97);
    }
    return out;
}

std::vector<uint8_t> blob(size_t n, uint8_t fill = 7) { return std::vector<uint8_t>(n, fill); }

std::shared_ptr<const Snapshot> snapshot_of(size_t held, size_t bytes) {
    auto s = std::make_shared<Snapshot>();
    s->held = held;
    s->data = blob(bytes, 3);
    return s;
}

PrefixCacheConfig ram_only(uint64_t budget) {
    PrefixCacheConfig c;
    c.engine_tag = "fake";
    c.ram_budget = budget;
    c.min_tokens = 8;
    return c;
}

KV_TEST(prefix_cache_is_off_without_a_budget) {
    PrefixCache cache(ram_only(0));
    KV_CHECK(!cache.enabled());
    KV_CHECK(!cache.find(tokens_of(100), 64).has_value());
    KV_CHECK(!cache.insert(tokens_of(50), 64, blob(10), {}).has_value());
}

KV_TEST(prefix_cache_finds_the_longest_whole_entry) {
    PrefixCache cache(ram_only(1 << 20));
    cache.insert(tokens_of(40), 64, blob(100), {});
    cache.insert(tokens_of(60), 64, blob(100), {});
    const std::vector<Token> prompt = tokens_of(100);
    const auto match = cache.find(prompt, 64);
    KV_CHECK(match.has_value());
    KV_CHECK_EQ(match->held, size_t(60));
    KV_CHECK(match->whole);
    // another micro-batch is another computation
    KV_CHECK(!cache.find(prompt, 32).has_value());
}

KV_TEST(prefix_cache_takes_at_most_all_but_the_last_token_of_a_prompt) {
    PrefixCache cache(ram_only(1 << 20));
    cache.insert(tokens_of(40), 64, blob(100), {});
    const auto exact = cache.find(tokens_of(40), 64);
    KV_CHECK(!exact.has_value());   // the entry would leave nothing to feed
    KV_CHECK(cache.find(tokens_of(41), 64).has_value());
}

KV_TEST(prefix_cache_partial_match_needs_a_rung) {
    PrefixCache cache(ram_only(1 << 20));
    cache.insert(tokens_of(80), 64, blob(100), {PrefixCache::Rung{16, snapshot_of(16, 10), 0, {}}, PrefixCache::Rung{32, snapshot_of(32, 10), 0, {}}});
    std::vector<Token> other = tokens_of(120);
    other[50] = 5000;   // shares 50 tokens with the entry
    const auto match = cache.find(other, 64);
    KV_CHECK(match.has_value());
    KV_CHECK_EQ(match->held, size_t(32));
    KV_CHECK(!match->whole);
    other[20] = 5000;   // shares 20: the rung of 16
    KV_CHECK_EQ(cache.find(other, 64)->held, size_t(16));
    other[5] = 5000;    // shares 5: below the first rung
    KV_CHECK(!cache.find(other, 64).has_value());
}

KV_TEST(prefix_cache_gives_up_the_least_recently_used_entry) {
    PrefixCache cache(ram_only(250));
    const auto a = cache.insert(tokens_of(10, 1), 64, blob(100), {});
    const auto b = cache.insert(tokens_of(10, 200), 64, blob(100), {});
    KV_CHECK(a && b);
    cache.use(*a);
    cache.insert(tokens_of(10, 400), 64, blob(100), {});
    KV_CHECK_EQ(cache.size(), size_t(2));
    KV_CHECK(cache.contains(tokens_of(10, 1), 10, 64));
    KV_CHECK(!cache.contains(tokens_of(10, 200), 10, 64));
    KV_CHECK_EQ(cache.evicted, uint64_t(1));
    KV_CHECK(cache.ram_bytes() <= 250);
}

KV_TEST(prefix_cache_refuses_an_entry_that_fits_no_budget) {
    PrefixCache cache(ram_only(50));
    KV_CHECK(!cache.insert(tokens_of(10), 64, blob(100), {}).has_value());
    KV_CHECK_EQ(cache.size(), size_t(0));
}

KV_TEST(prefix_cache_same_tokens_are_one_entry) {
    PrefixCache cache(ram_only(1 << 20));
    const auto a = cache.insert(tokens_of(10), 64, blob(100), {});
    const auto b = cache.insert(tokens_of(10), 64, blob(100), {});
    KV_CHECK(a && b && *a == *b);
    KV_CHECK_EQ(cache.size(), size_t(1));
}

KV_TEST(prefix_cache_rung_positions_are_the_multiples_below_the_boundary) {
    PrefixCacheConfig c = ram_only(1 << 20);
    c.rung = 16;
    PrefixCache cache(c);
    KV_CHECK_EQ(cache.rung_positions(0, 50), std::vector<size_t>({16, 32, 48}));
    KV_CHECK_EQ(cache.rung_positions(16, 49), std::vector<size_t>({32, 48}));
    KV_CHECK_EQ(cache.rung_positions(0, 16), std::vector<size_t>());
    PrefixCache none(ram_only(1 << 20));
    KV_CHECK_EQ(none.rung_positions(0, 500), std::vector<size_t>());
}

KV_TEST(prefix_cache_survives_a_restart_through_disk) {
    TempDir dir("prefix");
    PrefixCacheConfig c = ram_only(1 << 20);
    c.dir = dir / "prefix";
    c.disk_budget = 1 << 20;
    std::string id;
    {
        PrefixCache cache(c);
        cache.open();
        const auto e = cache.insert(tokens_of(40), 64, blob(300, 9), {PrefixCache::Rung{16, snapshot_of(16, 20), 0, {}}});
        KV_CHECK(e.has_value());
        id = (*e)->id;
        cache.close();
        KV_CHECK_EQ(cache.disk_bytes(), uint64_t(320));
    }
    PrefixCache again(c);
    again.open();
    KV_CHECK_EQ(again.size(), size_t(1));
    KV_CHECK_EQ(again.ram_bytes(), uint64_t(0));
    const auto match = again.find(tokens_of(80), 64);
    KV_CHECK(match.has_value());
    KV_CHECK_EQ(match->entry->id, id);
    const auto state = again.state_of(match->entry);
    KV_CHECK_EQ(state->size(), size_t(300));
    KV_CHECK_EQ((*state)[0], uint8_t(9));
    KV_CHECK_EQ(again.rung_snapshot(match->entry, 16)->data.size(), size_t(20));
    KV_CHECK_EQ(again.ram_bytes(), uint64_t(300));   // the state stays in RAM, the rung is read when needed
}

KV_TEST(prefix_cache_drops_an_entry_whose_file_was_damaged) {
    TempDir dir("prefix");
    PrefixCacheConfig c = ram_only(0);
    c.dir = dir / "prefix";
    c.disk_budget = 1 << 20;
    {
        PrefixCache cache(c);
        cache.open();
        KV_CHECK(cache.insert(tokens_of(40), 64, blob(300, 9), {}).has_value());
        cache.close();
    }
    PrefixCache again(c);
    again.open();
    const auto match = again.find(tokens_of(80), 64);
    KV_CHECK(match.has_value());
    const fs::path file = c.dir / match->entry->id / "state.bin";
    std::vector<uint8_t> bad = read_file(file);
    bad[5] ^= 1;
    write_file_atomic(file, bad);
    bool threw = false;
    try {
        again.state_of(match->entry);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    KV_CHECK(threw);
    KV_CHECK_EQ(again.size(), size_t(0));
    KV_CHECK(!fs::exists(c.dir / match->entry->id));
}

KV_TEST(prefix_cache_disk_budget_removes_the_oldest_files) {
    TempDir dir("prefix");
    PrefixCacheConfig c = ram_only(1 << 20);
    c.dir = dir / "prefix";
    c.disk_budget = 250;
    PrefixCache cache(c);
    cache.open();
    cache.insert(tokens_of(10, 1), 64, blob(100), {});
    cache.insert(tokens_of(10, 200), 64, blob(100), {});
    cache.insert(tokens_of(10, 400), 64, blob(100), {});
    cache.close();
    KV_CHECK(cache.disk_bytes() <= 250);
    size_t dirs = 0;
    for (const fs::directory_entry & item : fs::directory_iterator(c.dir)) {
        dirs += item.is_directory();
    }
    KV_CHECK_EQ(dirs, size_t(2));
}

// ---- the service -------------------------------------------------------------------------------------------

Json user(const std::string & text) { return Json{{"role", "user"}, {"content", text}}; }
Json system_message(const std::string & text) { return Json{{"role", "system"}, {"content", text}}; }

PromptOptions with_tools(size_t n, size_t skip_one = SIZE_MAX) {
    PromptOptions options;
    for (size_t i = 0; i < n; i++) {
        if (i != skip_one) {
            options.tools.push_back(Json{{"name", "tool_number_" + std::to_string(i)}, {"description", "d"}, {"parameters", Json::object()}});
        }
    }
    return options;
}

struct CacheFixture {
    TempDir dir{"prefixservice"};
    FakeEngineConfig engine_config;
    std::unique_ptr<FakeEngine> engine;
    Store store;
    ServiceConfig config;
    std::unique_ptr<Service> service;

    explicit CacheFixture(const std::function<void(ServiceConfig &)> & setup = nullptr) : store(dir / "sessions") {
        engine_config.vram_bytes = size_t(64) << 30;
        config.canonical_state = true;
        config.prefix_cache = ram_only(1 << 24);
        config.prefix_cache.dir = dir / "prefix";
        if (setup) {
            setup(config);
        }
        start();
    }
    ~CacheFixture() {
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
    void restart() {
        service->shutdown();
        service.reset();
        start();
    }
    std::string put() {
        CreateSessionRequest r;
        r.context_tokens = 16384;
        return service->create_session(r).at("id").get<std::string>();
    }
    Json turn(const std::string & id, const PromptOptions & options, const std::string & system, const std::string & question) {
        ContinuationRequest r;
        r.etag = service->get_session(id).at("etag").get<std::string>();
        r.messages.push_back(message_view(system_message(system)));
        r.messages.push_back(message_view(user(question)));
        r.gen.max_tokens = 8;
        r.options = options;
        return service->continuation(id, r, std::nullopt);
    }
    Json cache_diagnostics(const Json & reply) { return reply.at("diagnostics").at("prefix_cache"); }
};

KV_TEST(a_new_session_starts_from_the_stored_prefix) {
    CacheFixture f;
    const PromptOptions options = with_tools(30);
    const Json first = f.turn(f.put(), options, "You are agent one.", "hello");
    KV_CHECK_EQ(f.cache_diagnostics(first).at("hit"), Json(false));
    KV_CHECK(f.cache_diagnostics(first).at("created").is_string());
    const Json second = f.turn(f.put(), options, "You are agent two, another one.", "something else");
    const Json hit = f.cache_diagnostics(second);
    KV_CHECK_EQ(hit.at("hit"), Json(true));
    KV_CHECK_EQ(hit.at("kind"), Json("whole"));
    KV_CHECK_EQ(hit.at("entry"), f.cache_diagnostics(first).at("created"));
    KV_CHECK(hit.at("tokens").get<size_t>() > 100);
    KV_CHECK_EQ(second.at("usage").at("cached_tokens"), hit.at("tokens"));
    KV_CHECK_EQ(second.at("diagnostics").at("state_source"), Json("moved"));
    const Json stats = f.service->stats().at("prefix_cache");
    KV_CHECK_EQ(stats.at("hits"), Json(1));
    KV_CHECK_EQ(stats.at("created"), Json(1));
    KV_CHECK_EQ(stats.at("tokens_saved"), hit.at("tokens"));
}

KV_TEST(a_session_from_the_cache_gives_the_reply_of_one_that_computed_the_prefix) {
    CacheFixture f;
    const PromptOptions options = with_tools(30);
    const Json cold = f.turn(f.put(), options, "You are the same agent.", "same question");
    const Json warm = f.turn(f.put(), options, "You are the same agent.", "same question");
    KV_CHECK_EQ(f.cache_diagnostics(warm).at("hit"), Json(true));
    KV_CHECK_EQ(warm.at("message"), cold.at("message"));
    KV_CHECK_EQ(warm.at("etag"), cold.at("etag"));
    KV_CHECK_EQ(warm.at("kv_tokens"), cold.at("kv_tokens"));
}

KV_TEST(sessions_without_tools_or_with_a_short_prefix_do_not_store) {
    CacheFixture f([](ServiceConfig & c) { c.prefix_cache.min_tokens = 100000; });
    const Json reply = f.turn(f.put(), with_tools(30), "sys", "q");
    KV_CHECK(f.cache_diagnostics(reply).at("created").is_null());
    CacheFixture g;
    const Json none = g.turn(g.put(), PromptOptions{}, "sys", "q");
    KV_CHECK(g.cache_diagnostics(none).at("created").is_null());
    KV_CHECK_EQ(g.service->stats().at("prefix_cache").at("entries"), Json(0));
}

KV_TEST(another_tool_list_is_another_entry) {
    CacheFixture f;
    f.turn(f.put(), with_tools(30), "sys", "q");
    const Json other = f.turn(f.put(), with_tools(30, 20), "sys", "q");
    KV_CHECK_EQ(f.cache_diagnostics(other).at("hit"), Json(false));
    KV_CHECK_EQ(f.service->stats().at("prefix_cache").at("entries"), Json(2));
}

KV_TEST(a_prompt_that_shares_part_of_a_prefix_goes_back_to_a_rung) {
    CacheFixture f([](ServiceConfig & c) { c.prefix_cache.rung = 64; });
    f.turn(f.put(), with_tools(30), "sys", "q");
    const Json list = f.service->prefix_cache_status();
    KV_CHECK(list.at("entries")[0].at("rungs").size() >= 3);
    // the same list without its 21st tool: the prompts share the tools before it
    const Json partial = f.turn(f.put(), with_tools(30, 20), "sys", "q");
    const Json hit = f.cache_diagnostics(partial);
    KV_CHECK_EQ(hit.at("hit"), Json(true));
    KV_CHECK_EQ(hit.at("kind"), Json("rung"));
    KV_CHECK(hit.at("tokens").get<size_t>() % 64 == 0);
    KV_CHECK(hit.at("tokens").get<size_t>() > 0);
    KV_CHECK_EQ(f.service->stats().at("prefix_cache").at("partial_hits"), Json(1));
    // and it stored its own entry, which has the rungs it inherited
    KV_CHECK_EQ(f.service->stats().at("prefix_cache").at("entries"), Json(2));
}

KV_TEST(the_reply_after_a_rung_is_the_reply_of_a_cold_session) {
    CacheFixture cold_fixture([](ServiceConfig & c) { c.prefix_cache.rung = 64; });
    const Json cold = cold_fixture.turn(cold_fixture.put(), with_tools(30, 20), "sys", "q");
    CacheFixture f([](ServiceConfig & c) { c.prefix_cache.rung = 64; });
    f.turn(f.put(), with_tools(30), "sys", "q");
    const Json partial = f.turn(f.put(), with_tools(30, 20), "sys", "q");
    KV_CHECK_EQ(f.cache_diagnostics(partial).at("kind"), Json("rung"));
    KV_CHECK_EQ(partial.at("message"), cold.at("message"));
    KV_CHECK_EQ(partial.at("kv_tokens"), cold.at("kv_tokens"));
}

KV_TEST(lookup_off_stores_and_never_uses) {
    CacheFixture f([](ServiceConfig & c) { c.prefix_cache.lookup = false; });
    f.turn(f.put(), with_tools(30), "sys", "q");
    const Json second = f.turn(f.put(), with_tools(30), "sys", "q");
    KV_CHECK_EQ(f.cache_diagnostics(second).at("hit"), Json(false));
    KV_CHECK_EQ(second.at("usage").at("cached_tokens"), Json(0));
    KV_CHECK_EQ(f.service->stats().at("prefix_cache").at("entries"), Json(1));
}

KV_TEST(a_stored_prefix_survives_a_restart) {
    CacheFixture f([](ServiceConfig & c) { c.prefix_cache.disk_budget = 1 << 24; });
    f.turn(f.put(), with_tools(30), "sys", "q");
    f.restart();
    KV_CHECK_EQ(f.service->stats().at("prefix_cache").at("entries"), Json(1));
    const Json after = f.turn(f.put(), with_tools(30), "another system text", "q");
    KV_CHECK_EQ(f.cache_diagnostics(after).at("hit"), Json(true));
}

KV_TEST(the_cache_can_be_listed_and_emptied) {
    CacheFixture f;
    f.turn(f.put(), with_tools(30), "sys", "q");
    const Json list = f.service->prefix_cache_status();
    KV_CHECK_EQ(list.at("entries").size(), size_t(1));
    const std::string id = list.at("entries")[0].at("id").get<std::string>();
    f.service->prefix_cache_remove(id);
    KV_CHECK_EQ(f.service->prefix_cache_status().at("entries").size(), size_t(0));
    bool missing = false;
    try {
        f.service->prefix_cache_remove(id);
    } catch (const ApiError & e) {
        missing = e.status() == 404;
    }
    KV_CHECK(missing);
    f.turn(f.put(), with_tools(30), "sys", "q");
    KV_CHECK_EQ(f.service->prefix_cache_clear(), size_t(1));
}

KV_TEST(a_cancelled_turn_that_started_from_the_cache_leaves_the_session_as_it_was) {
    CacheFixture f;
    f.turn(f.put(), with_tools(30), "sys", "q");
    const std::string id = f.put();
    TurnRequest r;
    r.request_id = "t";
    r.session = id;
    r.etag = f.service->get_session(id).at("etag").get<std::string>();
    r.messages.push_back(message_view(system_message("sys")));
    r.messages.push_back(message_view(user("q")));
    r.options = with_tools(30);
    r.gen.max_tokens = 200;
    const TurnPtr turn = f.service->submit(std::move(r));
    turn->cancel();
    std::vector<Token> ignored;
    while (!turn->wait_tokens(SIZE_MAX, std::chrono::milliseconds(1000), ignored)) {
    }
    try {
        turn->result();
    } catch (const ApiError &) {
    }
    const Json session = f.service->get_session(id);
    KV_CHECK_EQ(session.at("kv_tokens"), Json(0));
    KV_CHECK_EQ(session.at("n_messages"), Json(0));
    // and the next turn works
    const Json again = f.turn(id, with_tools(30), "sys", "q");
    KV_CHECK_EQ(again.at("message").at("role"), Json("assistant"));
}

}   // namespace
