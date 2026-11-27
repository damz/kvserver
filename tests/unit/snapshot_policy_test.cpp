// snapshot_policy_test.cpp - which snapshots of a session are kept.
#include "snapshot_policy.h"

#include "test_framework.h"

using namespace kv;
using namespace kvtest;

namespace {

std::vector<SnapshotPoint> turns(std::initializer_list<size_t> held) {
    std::vector<SnapshotPoint> points;
    uint64_t made = 0;
    for (const size_t h : held) {
        points.push_back(SnapshotPoint{h, ++made, false, false});
    }
    return points;
}

size_t kept(const std::vector<int> & classes) {
    size_t n = 0;
    for (const int c : classes) {
        n += c >= 0;
    }
    return n;
}

constexpr int kSpaced = int(SnapshotClass::spaced);
constexpr int kRecent = int(SnapshotClass::recent);
constexpr int kCompaction = int(SnapshotClass::compaction);
constexpr int kProtected = int(SnapshotClass::protected_);

}   // namespace

KV_TEST(snapshot_policy_keeps_everything_while_there_are_few) {
    const auto points = turns({100, 200, 300});
    const std::vector<int> classes = classify_snapshots(points, 300, 8);
    KV_CHECK_EQ(kept(classes), size_t(3));
    KV_CHECK_EQ(classes[0], kRecent);
    KV_CHECK_EQ(classes[2], kProtected);   // the newest is the last to go
}

KV_TEST(snapshot_policy_nothing_to_classify) {
    KV_CHECK_EQ(classify_snapshots({}, 0, 8).size(), size_t(0));
}

KV_TEST(snapshot_policy_thins_old_turns_to_power_of_two_distances) {
    // 60 turns of 5,000 tokens: the head is at 300,000
    std::vector<SnapshotPoint> points;
    for (size_t i = 1; i <= 60; i++) {
        points.push_back(SnapshotPoint{i * 5000, i, false, false});
    }
    const std::vector<int> classes = classify_snapshots(points, 300000, 8);
    size_t recent = 0, spaced = 0;
    for (size_t i = 0; i < classes.size(); i++) {
        recent += classes[i] == kRecent || classes[i] == kProtected;
        spaced += classes[i] == kSpaced;
    }
    KV_CHECK_EQ(recent, size_t(8));
    // k = 13 .. 18 (8192 .. 262144 tokens before the head), at most one each
    KV_CHECK(spaced >= 3 && spaced <= 6);
    KV_CHECK(kept(classes) <= 14);
    // the one nearest to head - 2^18 = 37,856 is the boundary at 40,000 or 35,000
    bool near_far_target = false;
    for (size_t i = 0; i < points.size(); i++) {
        near_far_target = near_far_target || (classes[i] == kSpaced && (points[i].held == 35000 || points[i].held == 40000));
    }
    KV_CHECK(near_far_target);
}

KV_TEST(snapshot_policy_never_drops_pinned_or_compaction) {
    std::vector<SnapshotPoint> points;
    for (size_t i = 1; i <= 30; i++) {
        points.push_back(SnapshotPoint{i * 1000, i, false, false});
    }
    points[2].pinned = true;
    points[0].compaction = true;
    const std::vector<int> classes = classify_snapshots(points, 30000, 4);
    KV_CHECK_EQ(classes[0], kCompaction);
    KV_CHECK_EQ(classes[2], kProtected);
    KV_CHECK(classes[10] < 0);   // an old unpinned turn goes
    KV_CHECK_EQ(classes[29], kProtected);
}

KV_TEST(snapshot_policy_pinned_do_not_count_as_recent) {
    std::vector<SnapshotPoint> points = turns({10, 20, 30, 40});
    points[3].pinned = true;
    const std::vector<int> classes = classify_snapshots(points, 40, 2);
    KV_CHECK_EQ(classes[3], kProtected);
    KV_CHECK_EQ(classes[2], kProtected);   // the newest of the others
    KV_CHECK_EQ(classes[1], kRecent);
    KV_CHECK(classes[0] < 0);
}

KV_TEST(snapshot_policy_short_head_has_no_spaced_snapshots) {
    const auto points = turns({10, 20, 30, 40, 50, 60});
    const std::vector<int> classes = classify_snapshots(points, 60, 2);
    KV_CHECK_EQ(kept(classes), size_t(2));
}
