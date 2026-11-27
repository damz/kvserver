// prompt_order_test.cpp - which prompt takes the next chunk.
#include "prompt_order.h"

#include "test_framework.h"

using namespace kv;
using namespace kvtest;

namespace {
PromptCandidate prompt(size_t left, uint32_t skipped = 0, Priority priority = Priority::normal) { return PromptCandidate{priority, left, skipped}; }
}   // namespace

KV_TEST(prompt_order_the_shortest_goes_first) {
    KV_CHECK_EQ(pick_prompt({prompt(5000), prompt(300), prompt(900)}), size_t(1));
    KV_CHECK_EQ(pick_prompt({prompt(5000)}), size_t(0));
}

KV_TEST(prompt_order_priority_comes_before_length) {
    KV_CHECK_EQ(pick_prompt({prompt(300), prompt(50000, 0, Priority::high), prompt(100, 0, Priority::low)}), size_t(1));
}

KV_TEST(prompt_order_a_long_prompt_that_was_passed_over_goes_first) {
    KV_CHECK_EQ(pick_prompt({prompt(300), prompt(50000, kMaxSkippedRounds)}), size_t(1));
    KV_CHECK_EQ(pick_prompt({prompt(300), prompt(50000, kMaxSkippedRounds - 1)}), size_t(0));
    // the one passed over most goes first
    KV_CHECK_EQ(pick_prompt({prompt(50000, kMaxSkippedRounds + 2), prompt(60000, kMaxSkippedRounds + 5)}), size_t(1));
    // aging does not beat a higher priority
    KV_CHECK_EQ(pick_prompt({prompt(300, 0, Priority::high), prompt(50000, 100)}), size_t(0));
}

KV_TEST(prompt_order_four_prompts_are_all_served_while_short_ones_keep_arriving) {
    // a long prompt and a stream of short ones: the long one gets a chunk at least once in kMaxSkippedRounds + 1 rounds
    std::vector<PromptCandidate> active = {prompt(100000), prompt(640), prompt(640), prompt(640)};
    size_t long_chunks = 0;
    for (int round = 0; round < 300; round++) {
        const size_t first = pick_prompt(active);
        for (size_t i = 0; i < active.size(); i++) {
            active[i].skipped = i == first ? 0 : active[i].skipped + 1;
        }
        if (first == 0) {
            long_chunks++;
            active[0].left -= 64;
        } else {
            active[first].left = active[first].left > 64 ? active[first].left - 64 : 640;   // a finished prompt is replaced by a new one
        }
    }
    KV_CHECK(long_chunks >= 300 / (kMaxSkippedRounds + 1) - 1);
}
