// types.h - the typed model of the API: requests, sessions, errors. Built from and serialized to
// JSON only in validate.cpp (requests) and service.cpp / store.cpp (records and responses).
#pragma once

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include "etag.h"

namespace kv {

enum class Role { system, user, assistant, tool };
enum class Tier { none, disk, memory, vram };
enum class StateSource { reused, moved, reprefilled };

const char * name(Role role);
const char * name(Tier tier);
const char * name(StateSource source);

struct ToolCallFunction {
    std::string name;
    std::string arguments;
};

struct ToolCall {
    std::string id;
    std::string type;   // always "function" once validated
    ToolCallFunction function;
};

// A chat message. `raw` is the message exactly as received (unknown fields included); it is what is
// stored, hashed and echoed. The other members are the validated view the engine renders.
struct Message {
    Json raw;
    Role role = Role::user;
    std::optional<std::string> name;
    std::string text;   // the string content, or the text parts joined in order; empty when null
    std::optional<std::vector<ToolCall>> tool_calls;
    std::optional<std::string> tool_call_id;
    std::optional<std::string> reasoning;   // "reasoning_content": the thinking a reply came with
};

struct GenParams {
    int32_t max_tokens = 512;
    double temperature = 0.0;   // 0 = greedy
    std::optional<double> top_p;
    std::optional<int32_t> top_k;
    std::optional<double> min_p;
    std::optional<uint32_t> seed;
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    std::vector<std::string> stop;   // generation ends before the first of these appears in the answer
    // The most tokens the reply may spend inside thinking blocks. When they are spent, an open block is
    // closed and no other is opened. 0: the reply has no thinking. Not set: no limit.
    std::optional<int32_t> thinking_budget;
};

// What, besides the messages, changes the prompt and the way the model's output is read: the tools.
// A session remembers Engine::prompt_key() of the options its tokens were rendered with; a turn whose
// options have another key cannot continue from its state.
struct PromptOptions {
    Json tools = Json::array();          // [{"name", "description", "parameters"}], as received
    std::string tool_choice = "auto";    // auto | none | required
    bool parallel_tool_calls = true;
    // The thinking effort the template is rendered with: none | minimal | low | medium | high | max.
    // Empty: the template's default.
    std::string effort;
};

// What the model wrote, split by the model's own parser.
struct ParsedReply {
    std::string content;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    bool unparsed = false;   // the parser could not read the output: `content` is its text without the model's markers
};

// The place of a turn in the queue, and its share of the evaluations while others are active.
enum class Priority { low, normal, high };

struct CreateSessionRequest {
    uint32_t context_tokens = 8192;
};

struct PatchSessionRequest {
    std::optional<Tier> tier;
    std::optional<uint32_t> context_tokens;
};

struct ContinuationRequest {
    std::optional<std::string> etag;
    std::vector<Message> messages;
    GenParams gen;
    PromptOptions options;
    bool stream = false;   // the reply as server-sent events
    bool commit = true;    // false: an ephemeral turn, after which the session is what it was before
    bool pin = false;      // "checkpoint": true pins the snapshot of the start of this turn
};

// PUT /sessions/{id}/messages: the whole conversation, replaced. Without options: the ones the session has.
struct ReplaceMessagesRequest {
    std::optional<std::string> etag;
    std::vector<Message> messages;
    std::optional<PromptOptions> options;
};

// POST /sessions/{id}/fork
struct ForkRequest {
    std::optional<std::string> etag;
    std::optional<uint32_t> context_tokens;   // not set: the capacity of the parent
    std::optional<Tier> tier;                 // not set (or vram): the copy is live; memory or disk: a parked copy, no VRAM
};

struct Issue {
    std::string field;    // path into the request, e.g. "messages[2].content[0].type"
    std::string code;
    std::string message;
    Json to_json() const;
};

// The only error type that leaves the service; the HTTP layer maps it to status + JSON body.
class ApiError : public std::exception {
public:
    ApiError(int status, std::string code, std::string message, std::vector<Issue> details = {});
    int status() const { return status_; }
    const std::string & code() const { return code_; }
    const std::string & message() const { return message_; }
    Json to_json() const;   // {"error": {"code": string, "message": string, "details": [objects]}}
    const char * what() const noexcept override { return message_.c_str(); }
    // seconds a client should wait before it retries (the Retry-After header); 0: no hint
    ApiError & retry_after(int seconds) { retry_after_ = seconds; return *this; }
    int retry_after() const { return retry_after_; }
    // Replaces `details` by these objects (an array of JSON objects): for a refusal whose details are
    // records, not issues of the request.
    ApiError & records(Json objects) { records_ = std::move(objects); return *this; }
    const Json & records() const { return records_; }

private:
    int status_;
    std::string code_;
    std::string message_;
    std::vector<Issue> details_;
    int retry_after_ = 0;
    Json records_ = Json::array();
};

}   // namespace kv
