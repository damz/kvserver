#include "types.h"

namespace kv {

const char * name(Role role) {
    switch (role) {
        case Role::system: return "system";
        case Role::user: return "user";
        case Role::assistant: return "assistant";
        case Role::tool: return "tool";
    }
    return "?";
}

const char * name(Tier tier) {
    switch (tier) {
        case Tier::none: return "none";
        case Tier::disk: return "disk";
        case Tier::memory: return "memory";
        case Tier::vram: return "vram";
    }
    return "?";
}

const char * name(StateSource source) {
    switch (source) {
        case StateSource::reused: return "reused";
        case StateSource::moved: return "moved";
        case StateSource::reprefilled: return "reprefilled";
    }
    return "?";
}

Json Issue::to_json() const {
    return Json{{"field", field}, {"code", code}, {"message", message}};
}

ApiError::ApiError(int status, std::string code, std::string message, std::vector<Issue> details) :
    status_(status), code_(std::move(code)), message_(std::move(message)), details_(std::move(details)) {}

Json ApiError::to_json() const {
    Json details = Json::array();
    for (const Issue & issue : details_) {
        details.push_back(issue.to_json());
    }
    for (const Json & record : records_) {
        details.push_back(record);
    }
    return Json{{"error", Json{{"code", code_}, {"message", message_}, {"details", details}}}};
}

}   // namespace kv
