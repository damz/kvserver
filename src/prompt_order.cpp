#include "prompt_order.h"

namespace kv {

size_t pick_prompt(const std::vector<PromptCandidate> & candidates) {
    size_t first = 0;
    for (size_t i = 1; i < candidates.size(); i++) {
        const PromptCandidate & a = candidates[i];
        const PromptCandidate & b = candidates[first];
        const bool a_starved = a.skipped >= kMaxSkippedRounds;
        const bool b_starved = b.skipped >= kMaxSkippedRounds;
        if (a_starved != b_starved) {
            if (a_starved && a.priority >= b.priority) {
                first = i;
            } else if (!a_starved && a.priority > b.priority) {
                first = i;
            }
            continue;
        }
        if (a.priority != b.priority) {
            if (a.priority > b.priority) {
                first = i;
            }
        } else if (a_starved ? a.skipped > b.skipped : a.left < b.left) {
            first = i;
        }
    }
    return first;
}

}   // namespace kv
