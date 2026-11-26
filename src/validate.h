// validate.h - turns parsed JSON into typed requests. Every function validates the whole body and
// records each problem as an Issue (field path, code, message); nothing is executed or modified
// before validation has passed.
#pragma once

#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include "types.h"

namespace kv {

struct Limits {
    uint32_t min_context_tokens = 1024;
    uint32_t max_context_tokens = 65536;
    int32_t max_tokens_limit = 32768;
    size_t max_messages = 65536;
};

// Collects the problems of one request. The typed getters return false (and record an issue) when the
// JSON value is not of the exact type; ranges and enums are checked by the caller-specific code.
class Validator {
public:
    // false once anything was recorded
    bool failed() const { return !issues_.empty(); }
    std::vector<Issue> take_issues() { return std::move(issues_); }

    void fail(const std::string & field, std::string code, std::string message);
    // every member of `object` that is not listed becomes an "unknown_field" issue
    void reject_unknown(const Json & object, std::initializer_list<const char *> allowed, const std::string & path);

    bool is_object(const Json & value, const std::string & path);
    bool is_array(const Json & value, const std::string & path);
    bool get_string(const Json & value, const std::string & path, std::string & out);
    // integer in [lo, hi]: floating point numbers, booleans and strings are not integers
    bool get_int(const Json & value, const std::string & path, int64_t lo, int64_t hi, int64_t & out);
    bool get_double(const Json & value, const std::string & path, double lo, double hi, double & out);

private:
    void add(std::string field, std::string code, std::string message);
    std::vector<Issue> issues_;
};

// Each returns the request when `v.failed()` is false afterwards (fields of a failed request are unspecified).
CreateSessionRequest validate_create_session(const Json & body, const Limits & limits, Validator & v);
PatchSessionRequest validate_patch_session(const Json & body, const Limits & limits, Validator & v);
ContinuationRequest validate_continuation(const Json & body, const Limits & limits, Validator & v);
ReplaceMessagesRequest validate_replace_messages(const Json & body, const Limits & limits, Validator & v);
ForkRequest validate_fork(const Json & body, const Limits & limits, Validator & v);

bool is_session_id(const std::string & id);                           // 32 lowercase hexadecimal digits
bool priority_from(const std::string & text, Priority & priority);    // low | normal | high

// The validated view of a message that was accepted earlier (stored in a session).
Message message_view(const Json & message);

// One chat message (OpenAI shape, text only) at `path`; unknown members are kept in Message::raw.
std::optional<Message> validate_message(const Json & message, const std::string & path, Validator & v);

// Field lookup that tolerates values that are not objects (returns nullptr).
const Json * field(const Json & object, const char * key);

}   // namespace kv
