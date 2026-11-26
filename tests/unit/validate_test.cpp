// validate_test.cpp - the request validation layer: exact types, ranges, enums, unknown fields,
// the OpenAI message shape, and per-field issue details.
#include "test_framework.h"
#include "validate.h"

using namespace kv;
using namespace kvtest;

namespace {

using Issues = std::vector<std::pair<std::string, std::string>>;   // (field, code), in the order found

Json parse(const char * text) { return Json::parse(text); }
Json parse(const std::string & text) { return Json::parse(text); }

template <typename Validate>
Issues issues_of(const Json & body, Validate validate) {
    Validator v;
    validate(body, v);
    Issues out;
    for (const Issue & issue : v.take_issues()) {
        out.emplace_back(issue.field, issue.code);
    }
    return out;
}

Issues continuation_issues(const char * body) {
    return issues_of(parse(body), [](const Json & j, Validator & v) { validate_continuation(j, Limits{}, v); });
}

ContinuationRequest continuation(const char * body) {
    Validator v;
    ContinuationRequest r = validate_continuation(parse(body), Limits{}, v);
    KV_CHECK(!v.failed());
    return r;
}

struct Case {
    const char * body;
    const char * field;
    const char * code;
};

// every case must produce exactly the one issue described
void expect_cases(const Case * cases, size_t n, bool continuation_body) {
    for (size_t i = 0; i < n; i++) {
        const Case & c = cases[i];
        Issues issues = continuation_body ? continuation_issues(c.body) : Issues{};
        if (!continuation_body) {
            issues = issues_of(parse(c.body), [](const Json & j, Validator & v) { validate_create_session(j, Limits{}, v); });
        }
        KV_CHECK_EQ(issues.size(), size_t(1));
        if (issues.size() == 1) {
            KV_CHECK_EQ(issues[0].first, std::string(c.field));
            KV_CHECK_EQ(issues[0].second, std::string(c.code));
        }
    }
}

}   // namespace

KV_TEST(validation_create_session) {
    Validator v;
    KV_CHECK_EQ(validate_create_session(Json::object(), Limits{}, v).context_tokens, 8192u);
    KV_CHECK_EQ(validate_create_session(parse(R"({"context_tokens":1024})"), Limits{}, v).context_tokens, 1024u);
    KV_CHECK_EQ(validate_create_session(parse(R"({"context_tokens":65536})"), Limits{}, v).context_tokens, 65536u);
    KV_CHECK(!v.failed());

    const Case cases[] = {
        {R"({"context_tokens":1023})", "context_tokens", "range"},
        {R"({"context_tokens":65537})", "context_tokens", "range"},
        {R"({"context_tokens":-1})", "context_tokens", "range"},
        {R"({"context_tokens":2048.0})", "context_tokens", "type"},
        {R"({"context_tokens":2048.5})", "context_tokens", "type"},
        {R"({"context_tokens":"2048"})", "context_tokens", "type"},
        {R"({"context_tokens":true})", "context_tokens", "type"},
        {R"({"context_tokens":null})", "context_tokens", "type"},
        {R"({"context_tokens":2048,"extra":1})", "extra", "unknown_field"},
        {R"({"sessions":[]})", "sessions", "unknown_field"},
        {R"([])", "", "type"},
        {R"("session")", "", "type"},
        {R"(null)", "", "type"},
    };
    expect_cases(cases, sizeof(cases) / sizeof(cases[0]), false);
    // A number is an integer only when it is written as one: 1e3, 2048.0 and 1E3 stay floats and are refused.
    for (const char * text : {"1e3", "1E3", "2048.0", "2048e0"}) {
        Validator w;
        const std::string body = std::string("{\"context_tokens\":") + text + "}";
        const CreateSessionRequest r = validate_create_session(Json::parse(body), Limits{}, w);
        KV_CHECK_EQ(r.context_tokens, 8192u);   // the default stays: the field was refused
        const Issues issues = [&] {
            Issues out;
            for (const Issue & issue : w.take_issues()) {
                out.emplace_back(issue.field, issue.code);
            }
            return out;
        }();
        KV_CHECK_EQ(issues, Issues({{"context_tokens", "type"}}));
    }
    // a huge integer is out of range, not an error of the library
    KV_CHECK_EQ(issues_of(parse(R"({"context_tokens":18446744073709551616})"),
                          [](const Json & j, Validator & v) { validate_create_session(j, Limits{}, v); })
                    .size(),
                size_t(1));
}

KV_TEST(validation_patch_session) {
    Validator v;
    KV_CHECK(validate_patch_session(parse(R"({"tier":"disk"})"), Limits(), v).tier == Tier::disk);
    KV_CHECK(validate_patch_session(parse(R"({"tier":"memory"})"), Limits(), v).tier == Tier::memory);
    KV_CHECK(validate_patch_session(parse(R"({"tier":"vram"})"), Limits(), v).tier == Tier::vram);
    KV_CHECK(!v.failed());

    const Case cases[] = {
        {R"({})", "tier", "required"},
        {R"({"tier":"none"})", "tier", "enum"},
        {R"({"tier":"VRAM"})", "tier", "enum"},
        {R"({"tier":1})", "tier", "type"},
        {R"({"tier":"disk","other":true})", "other", "unknown_field"},
        {R"({"tier":"disk","context_tokens":12})", "context_tokens", "range"},
        {R"({"context_tokens":"2048"})", "context_tokens", "type"},
        {R"(["disk"])", "", "type"},
    };
    for (const Case & c : cases) {
        const Issues issues = issues_of(parse(c.body), [](const Json & j, Validator & v) { validate_patch_session(j, Limits(), v); });
        KV_CHECK_EQ(issues.size(), size_t(1));
        if (issues.size() == 1) {
            KV_CHECK_EQ(issues[0].first, std::string(c.field));
            KV_CHECK_EQ(issues[0].second, std::string(c.code));
        }
    }
}

KV_TEST(validation_continuation_accepts_openai_shape) {
    // every role, every content form, tool calls, unknown members inside messages
    const ContinuationRequest r = continuation(R"({
        "etag": "abc", "max_tokens": 64, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 42,
        "messages": [
            {"role": "system", "content": "Be brief.", "name": "sys", "unknown_top_level_member": {"a": [1]}},
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": [{"type": "text", "text": "part "}, {"type": "text", "text": "two", "extra": 1}]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\": 1}"}, "index": 0}]},
            {"role": "tool", "content": "42", "tool_call_id": "call_1"}
        ]})");
    KV_CHECK_EQ(r.messages.size(), size_t(5));
    KV_CHECK(r.etag.has_value() && *r.etag == "abc");
    KV_CHECK_EQ(r.gen.max_tokens, 64);
    KV_CHECK_EQ(r.gen.temperature, 0.7);
    KV_CHECK(r.gen.top_p.has_value() && *r.gen.top_p == 0.9);
    KV_CHECK(r.gen.top_k.has_value() && *r.gen.top_k == 40);
    KV_CHECK(r.gen.seed.has_value() && *r.gen.seed == 42u);

    // the typed view, and the raw message that is kept for the hash
    KV_CHECK(r.messages[0].role == Role::system && r.messages[0].name == std::optional<std::string>("sys"));
    KV_CHECK_EQ(r.messages[2].text, std::string("part two"));
    KV_CHECK(r.messages[2].raw.contains("content") && r.messages[2].raw["content"].size() == 2);
    KV_CHECK(r.messages[3].tool_calls.has_value() && r.messages[3].tool_calls->size() == 1);
    KV_CHECK_EQ(r.messages[3].tool_calls->at(0).function.name, std::string("lookup"));
    KV_CHECK_EQ(r.messages[3].tool_calls->at(0).function.arguments, std::string("{\"q\": 1}"));
    KV_CHECK(r.messages[3].raw["tool_calls"][0].contains("index"));   // the unknown member is kept
    KV_CHECK(r.messages[4].tool_call_id.has_value() && *r.messages[4].tool_call_id == "call_1");
    KV_CHECK(r.messages[3].text.empty());

    // defaults
    const ContinuationRequest d = continuation(R"({"messages":[{"role":"user","content":"hi"}]})");
    KV_CHECK(!d.etag.has_value());
    KV_CHECK_EQ(d.gen.max_tokens, 512);
    KV_CHECK_EQ(d.gen.temperature, 0.0);
    KV_CHECK(!d.gen.top_p.has_value() && !d.gen.top_k.has_value() && !d.gen.seed.has_value());
    // an integer is a valid number for temperature; boundaries are inclusive
    const ContinuationRequest e = continuation(
        R"({"messages":[{"role":"user","content":"hi"}],"temperature":2,"top_p":1,"top_k":65536,"seed":4294967295,"max_tokens":32768})");
    KV_CHECK_EQ(e.gen.temperature, 2.0);
    KV_CHECK_EQ(e.gen.max_tokens, 32768);
    // empty text parts and empty strings are fine
    continuation(R"({"messages":[{"role":"user","content":[]}]})");
    continuation(R"({"messages":[{"role":"assistant","content":[{"type":"text","text":""}]}]})");
}

KV_TEST(validation_continuation_rejects) {
    const Case cases[] = {
        {R"([])", "", "type"},
        {R"({})", "messages", "required"},
        {R"({"messages":[]})", "messages", "empty"},
        {R"({"messages":"x"})", "messages", "type"},
        {R"({"messages":{}})", "messages", "type"},
        {R"({"messages":[1]})", "messages[0]", "type"},
        {R"({"messages":[{"content":"x"}]})", "messages[0].role", "required"},
        {R"({"messages":[{"role":"robot","content":"x"}]})", "messages[0].role", "enum"},
        {R"({"messages":[{"role":1,"content":"x"}]})", "messages[0].role", "type"},
        {R"({"messages":[{"role":"user"}]})", "messages[0].content", "required"},
        {R"({"messages":[{"role":"user","content":null}]})", "messages[0].content", "null_content"},
        {R"({"messages":[{"role":"user","content":123}]})", "messages[0].content", "type"},
        {R"({"messages":[{"role":"user","content":{}}]})", "messages[0].content", "type"},
        {R"({"messages":[{"role":"user","content":[1]}]})", "messages[0].content[0]", "type"},
        {R"({"messages":[{"role":"user","content":[{"text":"a"}]}]})", "messages[0].content[0].type", "required"},
        {R"({"messages":[{"role":"user","content":[{"type":"text"}]}]})", "messages[0].content[0].text", "required"},
        {R"({"messages":[{"role":"user","content":[{"type":5,"text":"a"}]}]})", "messages[0].content[0].type", "type"},
        {R"({"messages":[{"role":"user","content":[{"type":"text","text":5}]}]})", "messages[0].content[0].text", "type"},
        {R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})", "messages[0].content[0].type", "part_type"},
        {R"({"messages":[{"role":"user","content":[{"type":"input_text","text":"x"}]}]})", "messages[0].content[0].type", "part_type"},
        {R"({"messages":[{"role":"user","content":"x"}],"etag":5})", "etag", "type"},
        {R"({"messages":[{"role":"user","content":"x"}],"max_tokens":0})", "max_tokens", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"max_tokens":32769})", "max_tokens", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"max_tokens":1.5})", "max_tokens", "type"},
        {R"({"messages":[{"role":"user","content":"x"}],"max_tokens":"5"})", "max_tokens", "type"},
        {R"({"messages":[{"role":"user","content":"x"}],"temperature":-0.1})", "temperature", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"temperature":2.1})", "temperature", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"temperature":"warm"})", "temperature", "type"},
        {R"({"messages":[{"role":"user","content":"x"}],"top_p":0})", "top_p", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"top_p":1.5})", "top_p", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"top_k":0})", "top_k", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"seed":-1})", "seed", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"seed":4294967296})", "seed", "range"},
        {R"({"messages":[{"role":"user","content":"x"}],"top-p":0.9})", "top-p", "unknown_field"},
        {R"({"messages":[{"role":"user","content":"x"}],"n":2})", "n", "unknown_field"},
        {R"({"messages":[{"role":"user","content":"x"}],"stream":0})", "stream", "type"},
        {R"({"messages":[{"role":"user","content":"x"}],"grammar":"root ::= x"})", "grammar", "unknown_field"},
        // role-specific members
        {R"({"messages":[{"role":"user","content":"x","tool_calls":[]}]})", "messages[0].tool_calls", "role_field"},
        {R"({"messages":[{"role":"user","content":"x","tool_call_id":"c"}]})", "messages[0].tool_call_id", "role_field"},
        {R"({"messages":[{"role":"user","content":"x","reasoning_content":"why"}]})", "messages[0].reasoning_content", "role_field"},
        {R"({"messages":[{"role":"assistant","content":"x","reasoning_content":5}]})", "messages[0].reasoning_content", "type"},
        // tool calls
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":{}}]})", "messages[0].tool_calls", "type"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[1]}]})", "messages[0].tool_calls[0]", "type"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"f","arguments":""}}]}]})",
         "messages[0].tool_calls[0].id", "required"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":""}}]}]})",
         "messages[0].tool_calls[0].type", "required"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"tool","function":{"name":"f","arguments":""}}]}]})",
         "messages[0].tool_calls[0].type", "enum"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function"}]}]})",
         "messages[0].tool_calls[0].function", "required"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"arguments":""}}]}]})",
         "messages[0].tool_calls[0].function.name", "required"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"f"}}]}]})",
         "messages[0].tool_calls[0].function.arguments", "required"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":5,"arguments":""}}]}]})",
         "messages[0].tool_calls[0].function.name", "type"},
        {R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":{"q":1}}}]}]})",
         "messages[0].tool_calls[0].function.arguments", "type"},
    };
    expect_cases(cases, sizeof(cases) / sizeof(cases[0]), true);
}

KV_TEST(validation_continuation_reports_every_issue) {
    const Issues issues = continuation_issues(
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]},{"content":5}],
            "max_tokens":0,"temperature":9,"top_k":0,"nope":1})");
    const Issues expected = {
        {"nope", "unknown_field"},
        {"messages[0].content[0].type", "part_type"},
        {"messages[1].role", "required"},
        {"messages[1].content", "type"},
        {"max_tokens", "range"},
        {"temperature", "range"},
        {"top_k", "range"},
    };
    KV_CHECK_EQ(issues, expected);

    // an invalid role is reported once; the role-specific members are not judged against it
    const Issues role = continuation_issues(R"({"messages":[{"role":"robot","content":"x","tool_calls":[]}]})");
    KV_CHECK_EQ(role, Issues({{"messages[0].role", "enum"}}));
}

KV_TEST(validation_limits_and_issue_cap) {
    Limits narrow;
    narrow.max_tokens_limit = 100;
    narrow.max_messages = 2;
    Validator v;
    validate_continuation(parse(R"({"messages":[{"role":"user","content":"a"},{"role":"user","content":"b"},{"role":"user","content":"c"}],"max_tokens":101})"),
                           narrow, v);
    const Issues issues = [&] {
        Issues out;
        for (const Issue & issue : v.take_issues()) {
            out.emplace_back(issue.field, issue.code);
        }
        return out;
    }();
    KV_CHECK_EQ(issues, Issues({{"messages", "range"}, {"max_tokens", "range"}}));

    // the number of reported issues is bounded
    Validator many;
    std::string body = R"({"messages":[)";
    for (int i = 0; i < 500; i++) {
        body += i ? ",1" : "1";
    }
    body += "]}";
    validate_continuation(parse(body), Limits{}, many);
    KV_CHECK_EQ(many.take_issues().size(), size_t(100));
}

KV_TEST(message_view_of_stored_message) {
    // a stored reply carries its thinking
    {
        const Message with = message_view(parse(R"({"role":"assistant","content":"Four.","reasoning_content":"Two and two."})"));
        KV_CHECK(with.reasoning == std::optional<std::string>("Two and two."));
        KV_CHECK(!message_view(parse(R"({"role":"assistant","content":"Four."})")).reasoning.has_value());
    }
    const Message m = message_view(parse(R"({"role":"assistant","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}],"name":"n"})"));
    KV_CHECK(m.role == Role::assistant);
    KV_CHECK_EQ(m.text, std::string("ab"));
    KV_CHECK(m.name == std::optional<std::string>("n"));
    KV_CHECK_EQ(m.raw, parse(R"({"role":"assistant","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}],"name":"n"})"));

    const Issue issue{"messages[0].role", "enum", "must be one of: system, user, assistant, tool"};
    KV_CHECK_EQ(issue.to_json(), parse(R"({"field":"messages[0].role","code":"enum","message":"must be one of: system, user, assistant, tool"})"));

    const ApiError error(422, "validation_failed", "the request body is not valid; see details", {issue});
    KV_CHECK_EQ(error.status(), 422);
    KV_CHECK_EQ(error.to_json(), parse(R"({"error":{"code":"validation_failed","message":"the request body is not valid; see details",
        "details":[{"field":"messages[0].role","code":"enum","message":"must be one of: system, user, assistant, tool"}]}})"));
    const ApiError bare(404, "session_not_found", "there is no session x");
    KV_CHECK_EQ(bare.to_json(), parse(R"({"error":{"code":"session_not_found","message":"there is no session x","details":[]}})"));
    KV_CHECK_EQ(name(Tier::vram), std::string("vram"));
    KV_CHECK_EQ(name(Tier::memory), std::string("memory"));
    KV_CHECK_EQ(name(Tier::disk), std::string("disk"));
    KV_CHECK_EQ(name(Tier::none), std::string("none"));
    KV_CHECK_EQ(name(StateSource::reused), std::string("reused"));
    KV_CHECK_EQ(name(StateSource::moved), std::string("moved"));
    KV_CHECK_EQ(name(StateSource::reprefilled), std::string("reprefilled"));
    KV_CHECK_EQ(name(Role::system), std::string("system"));
    KV_CHECK_EQ(name(Role::user), std::string("user"));
    KV_CHECK_EQ(name(Role::assistant), std::string("assistant"));
    KV_CHECK_EQ(name(Role::tool), std::string("tool"));
}
