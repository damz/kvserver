#include "headers.h"

namespace kv {

namespace {

constexpr bool is_ows(char c) { return c == ' ' || c == '\t'; }

// lower-cases [first, last) and returns it
std::string lowered(std::string_view::const_iterator first, std::string_view::const_iterator last) {
    std::string out(first, last);
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = char(c - 'A' + 'a');
        }
    }
    return out;
}

constexpr bool is_qdtext(unsigned char c) {
    return c == '\t' || c == ' ' || c == 0x21 || (c >= 0x23 && c <= 0x5B) || (c >= 0x5D && c <= 0x7E) || c >= 0x80;
}

constexpr bool is_quoted_pair_char(unsigned char c) { return c == '\t' || c == ' ' || (c >= 0x21 && c <= 0x7E) || c >= 0x80; }

}   // namespace

std::optional<std::vector<ETag>> parse_if_match(std::string_view s) {
    std::vector<ETag> tags;
    size_t i = 0;
    for (;;) {
        while (i < s.size() && is_ows(s[i])) {
            i++;
        }
        if (i < s.size() && s[i] == ',') {
            i++;   // an empty element, which the #rule allows anywhere in the list
            continue;
        }
        if (i == s.size()) {
            break;
        }
        if (s[i] == '*') {
            // "*" replaces the whole list (If-Match = "*" / #entity-tag): it is the only element
            i++;
            while (i < s.size() && is_ows(s[i])) {
                i++;
            }
            if (i != s.size() || !tags.empty()) {
                return std::nullopt;
            }
            tags.push_back(ETag{ETagKind::star, ""});
            break;
        } else {
            ETag tag;
            // weak: exactly "W/" followed directly by the quote
            if (s.size() - i >= 2 && s[i] == 'W' && s[i + 1] == '/') {
                tag.kind = ETagKind::weak;
                i += 2;
            }
            if (i == s.size() || s[i] != '"') {
                return std::nullopt;
            }
            i++;
            bool closed = false;
            while (i < s.size()) {
                const unsigned char c = s[i];
                if (c == '"') {
                    closed = true;
                    i++;
                    break;
                }
                if (c == '\\') {
                    if (i + 1 >= s.size() || !is_quoted_pair_char(s[i + 1])) {
                        return std::nullopt;
                    }
                    tag.value += s[i + 1];
                    i += 2;
                    continue;
                }
                if (!is_qdtext(c)) {
                    return std::nullopt;
                }
                tag.value += char(c);
                i++;
            }
            if (!closed) {
                return std::nullopt;
            }
            tags.push_back(std::move(tag));
        }
        while (i < s.size() && is_ows(s[i])) {
            i++;
        }
        if (i == s.size()) {
            break;
        }
        if (s[i] != ',') {
            return std::nullopt;
        }
        i++;
    }
    return tags;
}

bool if_match_satisfied(const std::vector<ETag> & tags, std::string_view etag) {
    for (const ETag & tag : tags) {
        if (tag.kind == ETagKind::star) {
            return true;
        }
        if (tag.kind == ETagKind::strong && tag.value == etag) {
            return true;
        }
    }
    return false;
}

std::string quote_etag(std::string_view etag) { return "\"" + std::string(etag) + "\""; }

// ---- media type -------------------------------------------------------------------------------

namespace {

// RFC 9110 §5.6.2 tchar, ASCII only
constexpr bool is_tchar(unsigned char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
        return true;
    }
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*': case '+': case '-': case '.':
        case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

}   // namespace

std::optional<MediaType> parse_media_type(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && is_ows(s[i])) {
        i++;
    }
    const size_t type_start = i;
    while (i < s.size() && is_tchar(s[i])) {
        i++;
    }
    if (i == type_start || i == s.size() || s[i] != '/') {
        return std::nullopt;
    }
    MediaType out;
    out.type = lowered(s.begin() + std::ptrdiff_t(type_start), s.begin() + std::ptrdiff_t(i));
    i++;
    const size_t subtype_start = i;
    while (i < s.size() && is_tchar(s[i])) {
        i++;
    }
    if (i == subtype_start) {
        return std::nullopt;
    }
    out.subtype = lowered(s.begin() + std::ptrdiff_t(subtype_start), s.begin() + std::ptrdiff_t(i));
    while (i < s.size() && is_ows(s[i])) {
        i++;
    }
    if (i < s.size() && s[i] != ';') {
        return std::nullopt;
    }
    return out;
}

bool is_json_media_type(const MediaType & media_type) {
    return media_type.type == "application" && (media_type.subtype == "json" || media_type.subtype.ends_with("+json"));
}

}   // namespace kv
