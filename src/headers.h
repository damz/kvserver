// headers.h - tokenizers for the two header fields the server reads. No regular expressions and no
// find/substr scanning: each grammar gets a small hand-written tokenizer that is unit-tested on its own.
//
// If-Match (RFC 9110 §13.1.1 and §8.8.3; the quoted-string is RFC 9112 §2.7):
//   If-Match   = "*" / #entity-tag                       (#rule: empty list elements are allowed)
//   entity-tag = [ weak ] opaque-tag
//   weak       = %s"W/"                                  (case-sensitive)
//   opaque-tag = DQUOTE *etagc DQUOTE
//   quoted-string = DQUOTE *( qdtext / quoted-pair ) DQUOTE
//   qdtext     = HTAB / SP / %x21 / %x23-5B / %x5D-7E / obs-text
//   quoted-pair = "\" ( HTAB / SP / VCHAR / obs-text )   (the escape is removed, the character kept)
//
// Content-Type (RFC 9110 §8.3.1):
//   media-type = type "/" subtype *( OWS ";" OWS parameter )
//   type, subtype and parameter names are tokens: 1*tchar (RFC 9110 §5.6.2). Parameters are not
//   interpreted; anything after the first ";" is accepted.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kv {

enum class ETagKind { star, strong, weak };

struct ETag {
    ETagKind kind = ETagKind::strong;
    std::string value;   // the unescaped content between the quotes
};

// nullopt when the field value does not follow the grammar. An empty field value is an empty list.
std::optional<std::vector<ETag>> parse_if_match(std::string_view field_value);

// Strong comparison (RFC 9110 §8.8.3.2): "*" matches any current representation, a strong tag matches
// when it is byte-identical to `etag`; weak tags never match. An empty list never matches.
bool if_match_satisfied(const std::vector<ETag> & tags, std::string_view etag);

// The form used in response headers: the etag in double quotes.
std::string quote_etag(std::string_view etag);

struct MediaType {
    std::string type;     // lower-cased
    std::string subtype;  // lower-cased
};

// nullopt when the field value is not a media type (empty or malformed).
std::optional<MediaType> parse_media_type(std::string_view field_value);

// application/json and application/<anything>+json (RFC 6839)
bool is_json_media_type(const MediaType & media_type);

}   // namespace kv
