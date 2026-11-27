#include "validate.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace kv {

namespace {

constexpr size_t kMaxIssues = 100;
constexpr int64_t kTopKMax = 65536;
constexpr size_t kMaxStops = 16;
constexpr size_t kMaxTools = 256;

bool role_from(const std::string & s, Role & role) {
    if (s == "system") { role = Role::system; return true; }
    if (s == "user") { role = Role::user; return true; }
    if (s == "assistant") { role = Role::assistant; return true; }
    if (s == "tool") { role = Role::tool; return true; }
    return false;
}

// Validates one tool call object: id (string), type "function", function {name (string), arguments (string)}.
// Unknown members are kept in the raw message.
std::optional<ToolCall> validate_tool_call(const Json & call, const std::string & path, Validator & v) {
    if (!v.is_object(call, path)) {
        return std::nullopt;
    }
    ToolCall c;
    bool ok = true;
    if (const Json * id = field(call, "id")) {
        ok = v.get_string(*id, path + ".id", c.id) && ok;
    } else {
        v.fail(path + ".id", "required", "is required");
        ok = false;
    }
    std::string type;
    if (const Json * t = field(call, "type")) {
        if (v.get_string(*t, path + ".type", type)) {
            if (type != "function") {
                v.fail(path + ".type", "enum", "must be \"function\"");
                ok = false;
            }
        } else {
            ok = false;
        }
    } else {
        v.fail(path + ".type", "required", "is required");
        ok = false;
    }
    if (const Json * fn = field(call, "function")) {
        if (v.is_object(*fn, path + ".function")) {
            if (const Json * n = field(*fn, "name")) {
                ok = v.get_string(*n, path + ".function.name", c.function.name) && ok;
            } else {
                v.fail(path + ".function.name", "required", "is required");
                ok = false;
            }
            if (const Json * a = field(*fn, "arguments")) {
                ok = v.get_string(*a, path + ".function.arguments", c.function.arguments) && ok;
            } else {
                v.fail(path + ".function.arguments", "required", "is required (a string holding the JSON arguments)");
                ok = false;
            }
        } else {
            ok = false;
        }
    } else {
        v.fail(path + ".function", "required", "is required");
        ok = false;
    }
    c.type = std::move(type);
    if (!ok) {
        return std::nullopt;
    }
    return c;
}

}   // namespace

const Json * field(const Json & object, const char * key) {
    if (!object.is_object()) {
        return nullptr;
    }
    const auto it = object.find(key);
    return it == object.end() ? nullptr : &*it;
}

// ---- Validator --------------------------------------------------------------------------------

void Validator::fail(const std::string & field_name, std::string code, std::string message) {
    add(field_name, std::move(code), std::move(message));
}

void Validator::add(std::string field_name, std::string code, std::string message) {
    if (issues_.size() < kMaxIssues) {
        issues_.push_back(Issue{std::move(field_name), std::move(code), std::move(message)});
    }
}

bool Validator::is_object(const Json & value, const std::string & path) {
    if (value.is_object()) {
        return true;
    }
    add(path, "type", "must be an object");
    return false;
}

void Validator::reject_unknown(const Json & object, std::initializer_list<const char *> allowed, const std::string & path) {
    for (auto it = object.begin(); it != object.end(); ++it) {
        const bool known = std::any_of(allowed.begin(), allowed.end(), [&](const char * a) { return it.key() == a; });
        if (!known) {
            add(path.empty() ? it.key() : path + "." + it.key(), "unknown_field", "is not a known field");
        }
    }
}

bool Validator::is_array(const Json & value, const std::string & path) {
    if (value.is_array()) {
        return true;
    }
    add(path, "type", "must be an array");
    return false;
}

bool Validator::get_string(const Json & value, const std::string & path, std::string & out) {
    if (value.is_string()) {
        out = value.get_ref<const std::string &>();
        return true;
    }
    add(path, "type", "must be a string");
    return false;
}

bool Validator::get_int(const Json & value, const std::string & path, int64_t lo, int64_t hi, int64_t & out) {
    if (!value.is_number_integer()) {
        add(path, "type", value.is_number() ? "must be an integer, not a fractional number" : "must be an integer");
        return false;
    }
    if (value.is_number_unsigned()) {
        // an unsigned value is above a negative lower bound by construction; the upper bound is never negative
        const uint64_t u = value.get<uint64_t>();
        if (u <= uint64_t(hi) && (lo <= 0 || u >= uint64_t(lo))) {
            out = int64_t(u);
            return true;
        }
    } else {
        const int64_t i = value.get<int64_t>();
        if (i >= lo && i <= hi) {
            out = i;
            return true;
        }
    }
    add(path, "range", "must be between " + std::to_string(lo) + " and " + std::to_string(hi));
    return false;
}

bool Validator::get_double(const Json & value, const std::string & path, double lo, double hi, double & out) {
    if (!value.is_number()) {
        add(path, "type", "must be a number");
        return false;
    }
    const double d = value.get<double>();
    if (!std::isfinite(d) || d < lo || d > hi) {
        add(path, "range", "must be between " + std::to_string(lo) + " and " + std::to_string(hi));
        return false;
    }
    out = d;
    return true;
}

// ---- requests ---------------------------------------------------------------------------------

CreateSessionRequest validate_create_session(const Json & body, const Limits & limits, Validator & v) {
    CreateSessionRequest r;
    if (!v.is_object(body, "")) {
        return r;
    }
    v.reject_unknown(body, {"context_tokens"}, "");
    if (const Json * f = field(body, "context_tokens")) {
        int64_t n = 0;
        if (v.get_int(*f, "context_tokens", limits.min_context_tokens, limits.max_context_tokens, n)) {
            r.context_tokens = uint32_t(n);
        }
    }
    return r;
}

PatchSessionRequest validate_patch_session(const Json & body, const Limits & limits, Validator & v) {
    PatchSessionRequest r;
    if (!v.is_object(body, "")) {
        return r;
    }
    v.reject_unknown(body, {"tier", "context_tokens"}, "");
    const Json * tier = field(body, "tier");
    const Json * capacity = field(body, "context_tokens");
    if (!tier && !capacity) {
        v.fail("tier", "required", "tier or context_tokens is required");
        return r;
    }
    std::string s;
    if (tier && v.get_string(*tier, "tier", s)) {
        if (s == "disk") {
            r.tier = Tier::disk;
        } else if (s == "memory") {
            r.tier = Tier::memory;
        } else if (s == "vram") {
            r.tier = Tier::vram;
        } else {
            v.fail("tier", "enum", "must be one of: disk, memory, vram");
        }
    }
    if (capacity) {
        int64_t n = 0;
        if (v.get_int(*capacity, "context_tokens", limits.min_context_tokens, limits.max_context_tokens, n)) {
            r.context_tokens = uint32_t(n);
        }
    }
    return r;
}

// The members that change the prompt (tools, tool_choice, parallel_tool_calls, thinking.effort) and the
// thinking budget of a turn. Returns true when the body has at least one of them.
static bool read_options(const Json & body, const Limits & limits, Validator & v, PromptOptions & options, std::optional<int32_t> * budget_out) {
    // tools: [{"name": string, "description": string (optional), "parameters": JSON schema object (optional)}]
    if (const Json * f = field(body, "tools")) {
        if (v.is_array(*f, "tools")) {
            if (f->size() > kMaxTools) {
                v.fail("tools", "range", "must contain at most " + std::to_string(kMaxTools) + " tools");
            }
            std::vector<std::string> names;
            for (size_t k = 0; k < f->size() && k < kMaxTools; k++) {
                const std::string path = "tools[" + std::to_string(k) + "]";
                const Json & tool = (*f)[k];
                if (!v.is_object(tool, path)) {
                    continue;
                }
                v.reject_unknown(tool, {"name", "description", "parameters"}, path);
                std::string text;
                if (const Json * n = field(tool, "name")) {
                    if (v.get_string(*n, path + ".name", text)) {
                        if (text.empty()) {
                            v.fail(path + ".name", "empty", "must not be empty");
                        } else if (std::find(names.begin(), names.end(), text) != names.end()) {
                            v.fail(path + ".name", "duplicate", "two tools have this name");
                        }
                        names.push_back(text);
                    }
                } else {
                    v.fail(path + ".name", "required", "is required");
                }
                if (const Json * d = field(tool, "description")) {
                    v.get_string(*d, path + ".description", text);
                }
                if (const Json * p = field(tool, "parameters")) {
                    v.is_object(*p, path + ".parameters");
                }
            }
            options.tools = *f;
        }
    }
    if (const Json * f = field(body, "tool_choice")) {
        if (v.get_string(*f, "tool_choice", options.tool_choice) && options.tool_choice != "auto" && options.tool_choice != "none" &&
            options.tool_choice != "required") {
            v.fail("tool_choice", "enum", "must be one of: auto, none, required");
        }
    }
    if (const Json * f = field(body, "parallel_tool_calls")) {
        if (f->is_boolean()) {
            options.parallel_tool_calls = f->get<bool>();
        } else {
            v.fail("parallel_tool_calls", "type", "must be a boolean");
        }
    }
    // thinking: {"effort": none|minimal|low|medium|high|max, "budget_tokens": integer}
    if (const Json * f = field(body, "thinking")) {
        if (v.is_object(*f, "thinking")) {
            v.reject_unknown(*f, {"effort", "budget_tokens"}, "thinking");
            if (const Json * e = field(*f, "effort")) {
                static const char * const kEfforts[] = {"none", "minimal", "low", "medium", "high", "max"};
                if (v.get_string(*e, "thinking.effort", options.effort) &&
                    std::none_of(std::begin(kEfforts), std::end(kEfforts), [&](const char * known) { return options.effort == known; })) {
                    v.fail("thinking.effort", "enum", "must be one of: none, minimal, low, medium, high, max");
                }
            }
            if (const Json * b = field(*f, "budget_tokens")) {
                int64_t budget = 0;
                if (v.get_int(*b, "thinking.budget_tokens", 0, limits.max_tokens_limit, budget)) {
                    if (budget_out) {
                        *budget_out = int32_t(budget);
                    } else {
                        v.fail("thinking.budget_tokens", "not_applicable", "a budget belongs to a continuation: it is not part of the prompt");
                    }
                }
            }
        }
    }
    if (options.tools.empty() && (options.tool_choice == "required")) {
        v.fail("tool_choice", "no_tools", "\"required\" needs at least one tool");
    }
    return field(body, "tools") || field(body, "tool_choice") || field(body, "parallel_tool_calls") || field(body, "thinking");
}

ContinuationRequest validate_continuation(const Json & body, const Limits & limits, Validator & v) {
    ContinuationRequest r;
    if (!v.is_object(body, "")) {
        return r;
    }
    v.reject_unknown(body, {"etag", "messages", "max_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "frequency_penalty",
                            "presence_penalty", "stop", "stream", "commit", "checkpoint", "tools", "tool_choice", "parallel_tool_calls", "thinking"}, "");

    if (const Json * e = field(body, "etag")) {
        std::string s;
        if (v.get_string(*e, "etag", s)) {
            r.etag = std::move(s);
        }
    }

    const Json * m = field(body, "messages");
    if (!m) {
        v.fail("messages", "required", "is required");
    } else if (v.is_array(*m, "messages")) {
        if (m->size() > limits.max_messages) {
            v.fail("messages", "range", "must contain at most " + std::to_string(limits.max_messages) + " messages");
        }
        const size_t n = std::min(m->size(), limits.max_messages);
        for (size_t i = 0; i < n; i++) {
            if (auto msg = validate_message((*m)[i], "messages[" + std::to_string(i) + "]", v)) {
                r.messages.push_back(std::move(*msg));
            }
        }
    }

    if (const Json * f = field(body, "stream")) {
        if (f->is_boolean()) {
            r.stream = f->get<bool>();
        } else {
            v.fail("stream", "type", "must be a boolean");
        }
    }

    if (const Json * f = field(body, "commit")) {
        if (f->is_boolean()) {
            r.commit = f->get<bool>();
        } else {
            v.fail("commit", "type", "must be a boolean");
        }
    }

    if (const Json * f = field(body, "checkpoint")) {
        if (f->is_boolean()) {
            r.pin = f->get<bool>();
        } else {
            v.fail("checkpoint", "type", "must be a boolean");
        }
    }

    GenParams & g = r.gen;
    int64_t i = 0;
    if (const Json * f = field(body, "max_tokens")) {
        if (v.get_int(*f, "max_tokens", 1, limits.max_tokens_limit, i)) {
            g.max_tokens = int32_t(i);
        }
    }
    if (const Json * f = field(body, "temperature")) {
        v.get_double(*f, "temperature", 0.0, 2.0, g.temperature);
    }
    if (const Json * f = field(body, "top_p")) {
        double d = 0.0;
        if (v.get_double(*f, "top_p", 0.0, 1.0, d)) {
            if (d > 0.0) {
                g.top_p = d;
            } else {
                v.fail("top_p", "range", "must be greater than 0");
            }
        }
    }
    if (const Json * f = field(body, "top_k")) {
        if (v.get_int(*f, "top_k", 1, kTopKMax, i)) {
            g.top_k = int32_t(i);
        }
    }
    if (const Json * f = field(body, "seed")) {
        if (v.get_int(*f, "seed", 0, int64_t(UINT32_MAX), i)) {
            g.seed = uint32_t(i);
        }
    }
    if (const Json * f = field(body, "min_p")) {
        double d = 0.0;
        if (v.get_double(*f, "min_p", 0.0, 1.0, d)) {
            g.min_p = d;
        }
    }
    if (const Json * f = field(body, "frequency_penalty")) {
        v.get_double(*f, "frequency_penalty", -2.0, 2.0, g.frequency_penalty);
    }
    if (const Json * f = field(body, "presence_penalty")) {
        v.get_double(*f, "presence_penalty", -2.0, 2.0, g.presence_penalty);
    }
    if (const Json * f = field(body, "stop")) {
        if (v.is_array(*f, "stop")) {
            if (f->size() > kMaxStops) {
                v.fail("stop", "range", "must contain at most " + std::to_string(kMaxStops) + " strings");
            }
            for (size_t k = 0; k < f->size() && k < kMaxStops; k++) {
                std::string one;
                const std::string path = "stop[" + std::to_string(k) + "]";
                if (v.get_string((*f)[k], path, one)) {
                    if (one.empty()) {
                        v.fail(path, "empty", "must not be empty");
                    } else {
                        g.stop.push_back(std::move(one));
                    }
                }
            }
        }
    }

    read_options(body, limits, v, r.options, &g.thinking_budget);
    return r;
}

ReplaceMessagesRequest validate_replace_messages(const Json & body, const Limits & limits, Validator & v) {
    ReplaceMessagesRequest r;
    if (!v.is_object(body, "")) {
        return r;
    }
    v.reject_unknown(body, {"etag", "messages", "tools", "tool_choice", "parallel_tool_calls", "thinking"}, "");
    if (const Json * e = field(body, "etag")) {
        std::string s;
        if (v.get_string(*e, "etag", s)) {
            r.etag = std::move(s);
        }
    }
    const Json * m = field(body, "messages");
    if (!m) {
        v.fail("messages", "required", "is required");
    } else if (v.is_array(*m, "messages")) {
        if (m->size() > limits.max_messages) {
            v.fail("messages", "range", "must contain at most " + std::to_string(limits.max_messages) + " messages");
        }
        const size_t n = std::min(m->size(), limits.max_messages);
        for (size_t i = 0; i < n; i++) {
            if (auto msg = validate_message((*m)[i], "messages[" + std::to_string(i) + "]", v)) {
                r.messages.push_back(std::move(*msg));
            }
        }
    }
    PromptOptions options;
    if (read_options(body, limits, v, options, nullptr)) {
        r.options = std::move(options);
    }
    return r;
}

ForkRequest validate_fork(const Json & body, const Limits & limits, Validator & v) {
    ForkRequest r;
    if (!v.is_object(body, "")) {
        return r;
    }
    v.reject_unknown(body, {"etag", "context_tokens", "tier"}, "");
    if (const Json * e = field(body, "etag")) {
        std::string s;
        if (v.get_string(*e, "etag", s)) {
            r.etag = std::move(s);
        }
    }
    if (const Json * capacity = field(body, "context_tokens")) {
        int64_t n = 0;
        if (v.get_int(*capacity, "context_tokens", limits.min_context_tokens, limits.max_context_tokens, n)) {
            r.context_tokens = uint32_t(n);
        }
    }
    if (const Json * tier = field(body, "tier")) {
        std::string s;
        if (v.get_string(*tier, "tier", s)) {
            if (s == "vram") {
                r.tier = Tier::vram;
            } else if (s == "memory") {
                r.tier = Tier::memory;
            } else if (s == "disk") {
                r.tier = Tier::disk;
            } else {
                v.fail("tier", "enum", "must be one of: vram, memory, disk");
            }
        }
    }
    return r;
}

bool is_session_id(const std::string & id) {
    return id.size() == 32 && std::all_of(id.begin(), id.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool priority_from(const std::string & text, Priority & priority) {
    if (text == "low") { priority = Priority::low; return true; }
    if (text == "normal") { priority = Priority::normal; return true; }
    if (text == "high") { priority = Priority::high; return true; }
    return false;
}

Message message_view(const Json & message) {
    Validator discard;
    if (auto msg = validate_message(message, "", discard)) {
        return std::move(*msg);
    }
    return Message{};   // cannot happen for messages that passed validation
}

// ---- messages ---------------------------------------------------------------------------------

std::optional<Message> validate_message(const Json & m, const std::string & path, Validator & v) {
    if (!v.is_object(m, path)) {
        return std::nullopt;
    }
    Message msg;
    msg.raw = m;

    bool role_ok = false;
    if (const Json * r = field(m, "role")) {
        std::string s;
        if (v.get_string(*r, path + ".role", s)) {
            if (role_from(s, msg.role)) {
                role_ok = true;
            } else {
                v.fail(path + ".role", "enum", "must be one of: system, user, assistant, tool");
            }
        }
    } else {
        v.fail(path + ".role", "required", "is required");
    }

    // content: string | null (assistant only) | array of {"type": "text", "text": string}
    if (const Json * c = field(m, "content")) {
        if (c->is_null()) {
            if (role_ok && msg.role != Role::assistant) {
                v.fail(path + ".content", "null_content", "null is allowed only for assistant messages");
            }
        } else if (c->is_string()) {
            msg.text = c->get_ref<const std::string &>();
        } else if (c->is_array()) {
            for (size_t i = 0; i < c->size(); i++) {
                const std::string pp = path + ".content[" + std::to_string(i) + "]";
                const Json & part = (*c)[i];
                if (!v.is_object(part, pp)) {
                    continue;
                }
                const Json * t = field(part, "type");
                std::string type;
                if (!t) {
                    v.fail(pp + ".type", "required", "is required");
                    continue;
                }
                if (!v.get_string(*t, pp + ".type", type)) {
                    continue;
                }
                if (type != "text") {
                    v.fail(pp + ".type", "part_type", "only parts of type \"text\" are supported");
                    continue;
                }
                const Json * tx = field(part, "text");
                std::string text;
                if (!tx) {
                    v.fail(pp + ".text", "required", "is required for a text part");
                } else if (v.get_string(*tx, pp + ".text", text)) {
                    msg.text += text;
                }
            }
        } else {
            v.fail(path + ".content", "type", "must be a string, null or an array of text parts");
        }
    } else {
        v.fail(path + ".content", "required", "is required");
    }

    if (const Json * n = field(m, "name")) {
        std::string s;
        if (v.get_string(*n, path + ".name", s)) {
            msg.name = std::move(s);
        }
    }

    // tool_calls: assistant messages only
    if (const Json * tc = field(m, "tool_calls")) {
        if (role_ok && msg.role != Role::assistant) {
            v.fail(path + ".tool_calls", "role_field", "is allowed only for assistant messages");
        } else if (v.is_array(*tc, path + ".tool_calls")) {
            std::vector<ToolCall> calls;
            bool ok = true;
            for (size_t i = 0; i < tc->size(); i++) {
                if (auto call = validate_tool_call((*tc)[i], path + ".tool_calls[" + std::to_string(i) + "]", v)) {
                    calls.push_back(std::move(*call));
                } else {
                    ok = false;
                }
            }
            if (ok) {
                msg.tool_calls = std::move(calls);
            }
        }
    }

    // reasoning_content: assistant messages only
    if (const Json * r = field(m, "reasoning_content")) {
        if (role_ok && msg.role != Role::assistant) {
            v.fail(path + ".reasoning_content", "role_field", "is allowed only for assistant messages");
        } else {
            std::string s;
            if (v.get_string(*r, path + ".reasoning_content", s)) {
                msg.reasoning = std::move(s);
            }
        }
    }

    // tool_call_id: tool messages only
    if (const Json * t = field(m, "tool_call_id")) {
        if (role_ok && msg.role != Role::tool) {
            v.fail(path + ".tool_call_id", "role_field", "is allowed only for tool messages");
        } else {
            std::string s;
            if (v.get_string(*t, path + ".tool_call_id", s)) {
                msg.tool_call_id = std::move(s);
            }
        }
    }
    return msg;
}

}   // namespace kv
