// snapshot_policy.h - which snapshots of a session are worth their RAM. Pure functions, no engine.
//
// A session keeps: every snapshot the client pinned, the compaction point (the boundary after the
// opening system messages), the `recent` newest others, and of the older ones the one nearest to
// each head - 2^k tokens for k = 13, 14, ... That is at most recent + 1 + log2(head / 8192) + pins.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kv {

struct SnapshotPoint {
    size_t held = 0;       // the boundary, in tokens
    uint64_t made = 0;     // order of creation over all sessions
    bool pinned = false;
    bool compaction = false;
};

inline constexpr size_t kSpacingFirstExponent = 13;

// Why a snapshot is kept; also the order in which they are given up when the budget is short.
enum class SnapshotClass : int { spaced = 0, recent = 1, compaction = 2, protected_ = 3 };

// `points` ascend by `held`. `head` is the session's current boundary (what its context holds).
// The class of every point, or -1 for a point the policy does not keep.
std::vector<int> classify_snapshots(const std::vector<SnapshotPoint> & points, size_t head, size_t recent);

}   // namespace kv
