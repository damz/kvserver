// prompt_order.h - which waiting prompt takes the next chunk of an evaluation.
//
// The one of the highest priority with the least left to process goes first: a short prompt does not
// wait behind a long one. That alone starves a long prompt while shorter ones keep arriving (a first
// token after 497 s was seen with four agents prefilling), so a prompt that was passed over
// kMaxSkippedRounds times goes first, the one that was passed over most before the others.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "types.h"

namespace kv {

inline constexpr uint32_t kMaxSkippedRounds = 8;

struct PromptCandidate {
    Priority priority = Priority::normal;
    size_t left = 0;         // tokens still to be processed
    uint32_t skipped = 0;    // rounds in which another prompt took the chunk
};

// Index of the candidate that takes the chunk. `candidates` must not be empty.
size_t pick_prompt(const std::vector<PromptCandidate> & candidates);

}   // namespace kv
