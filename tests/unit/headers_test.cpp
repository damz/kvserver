// headers_test.cpp - the two header tokenizers on their own: If-Match (RFC 9110) and the media type.
#include "test_framework.h"
#include "headers.h"

using namespace kv;
using namespace kvtest;

namespace {

std::optional<std::vector<ETag>> parse(std::string_view text) { return parse_if_match(text); }

bool strong_only(std::string_view text, std::string_view value) {
    const auto tags = parse(text);
    return tags && tags->size() == 1 && tags->at(0).kind == ETagKind::strong && tags->at(0).value == value;
}

}   // namespace

KV_TEST(if_match_grammar) {
    // star
    {
        const auto tags = parse("*");
        KV_CHECK(tags && tags->size() == 1 && tags->at(0).kind == ETagKind::star);
    }
    // strong tags, with and without optional whitespace
    KV_CHECK(strong_only("\"abc\"", "abc"));
    KV_CHECK(strong_only("  \"abc\"  ", "abc"));
    KV_CHECK(strong_only("\"\"", ""));
    KV_CHECK(strong_only("\"a\tb\"", "a\tb"));     // HTAB is qdtext
    KV_CHECK(strong_only("\"\xc3\xa9\xff\"", "\xc3\xa9\xff"));   // UTF-8 and obs-text pass through
    // a list, with empty elements as the #rule allows
    {
        const auto tags = parse("\"a\", \"b\"");
        KV_CHECK(tags && tags->size() == 2 && tags->at(0).value == "a" && tags->at(1).value == "b");
    }
    {
        const auto tags = parse("\"a\",, \"b\", ,");
        KV_CHECK(tags && tags->size() == 2);
    }
    {
        const auto tags = parse(",");
        KV_CHECK(tags && tags->empty());
    }
    {
        const auto tags = parse("");
        KV_CHECK(tags && tags->empty());
    }
    // weak tags: case-sensitive W/, bound to the tag, never strong
    {
        const auto tags = parse("W/\"abc\"");
        KV_CHECK(tags && tags->size() == 1 && tags->at(0).kind == ETagKind::weak && tags->at(0).value == "abc");
    }
    {
        const auto tags = parse("\"a\", W/\"b\"");
        KV_CHECK(tags && tags->size() == 2 && tags->at(1).kind == ETagKind::weak);
    }
    // quoted-pair: the backslash is an escape, the escaped character is kept
    KV_CHECK(strong_only("\"a\\\"b\"", "a\"b"));
    KV_CHECK(strong_only("\"a\\\\b\"", "a\\b"));
    KV_CHECK(strong_only("\"\\\\\"", "\\"));
    KV_CHECK(strong_only("\"a\\ b\"", "a b"));

    // syntax errors
    for (const std::string bad : {"abc", "\"abc", "abc\"", "\"abc\"x", "\"a\" \"b\"", "\"a\";", "w/\"abc\"", "W/ \"abc\"",
                                  "W\"abc\"", "\"a\x01\"", "\"a\\\x01\"", "\"a\\\"", "\\", "\"a\",b", "*, \"a\"", "\"a\", *", "**",
                                  "\"a\" \""}) {
        const auto tags = parse(bad);
        if (tags) {
            kvtest::fail(__FILE__, __LINE__, "accepted the malformed If-Match value " + kvtest::str(bad));
        }
        ++kvtest::checks();
    }
}

KV_TEST(if_match_strong_comparison) {
    const std::string etag = "0123456789abcdef";
    const auto list = [&](std::string_view text) { return *parse(text); };
    KV_CHECK(if_match_satisfied(list("*"), etag));
    KV_CHECK(if_match_satisfied(list("\"0123456789abcdef\""), etag));
    KV_CHECK(if_match_satisfied(list("\"other\", \"0123456789abcdef\""), etag));
    KV_CHECK(!if_match_satisfied(list("\"0123456789ABCDEf\""), etag));    // byte-identical, nothing else
    KV_CHECK(!if_match_satisfied(list("\"0123456789abcde\""), etag));     // a prefix is not the tag
    KV_CHECK(!if_match_satisfied(list("W/\"0123456789abcdef\""), etag));  // weak tags never match strongly
    KV_CHECK(!if_match_satisfied(list("W/\"x\", W/\"0123456789abcdef\""), etag));
    KV_CHECK(!if_match_satisfied(list(""), etag));                        // an empty list matches nothing
    KV_CHECK(!if_match_satisfied(list("\"\""), etag));
    KV_CHECK(!if_match_satisfied(list("\"a\", \"b\""), etag));
    KV_CHECK_EQ(quote_etag(etag), std::string("\"0123456789abcdef\""));
}

KV_TEST(media_type_grammar) {
    const auto json = [](std::string_view text) {
        const auto media = parse_media_type(text);
        return media && is_json_media_type(*media);
    };
    KV_CHECK(json("application/json"));
    KV_CHECK(json("application/json; charset=utf-8"));
    KV_CHECK(json("APPLICATION/JSON"));
    KV_CHECK(json("Application/JSON ;Charset=UTF-8; boundary=x"));
    KV_CHECK(json("application/problem+json"));
    KV_CHECK(json("application/vnd.api+json; charset=utf-8"));
    KV_CHECK(json("application/json;"));       // an empty parameter list
    KV_CHECK(!json("text/plain"));
    KV_CHECK(!json("text/json"));              // +json is a suffix of application types only
    KV_CHECK(!json("application/xml"));
    KV_CHECK(!json("application/jsonx"));
    KV_CHECK(!json("application/hal+json+xml"));
    // malformed
    for (const std::string bad : {"", "   ", "application", "application/", "/json", "appli cation/json", "application/json x",
                                  "application/json charset=utf-8", "application//json", "application/json/", "applic@tion/json"}) {
        if (parse_media_type(bad)) {
            kvtest::fail(__FILE__, __LINE__, "accepted the malformed media type " + kvtest::str(bad));
        }
        ++kvtest::checks();
    }
    // the type and subtype are reported lower-cased
    const auto media = parse_media_type("Text/HTML; charset=UTF-8");
    KV_CHECK(media && media->type == "text" && media->subtype == "html");
}
