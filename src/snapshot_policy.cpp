#include "snapshot_policy.h"

#include <algorithm>

namespace kv {

std::vector<int> classify_snapshots(const std::vector<SnapshotPoint> & points, size_t head, size_t recent) {
    std::vector<int> classes(points.size(), -1);
    std::vector<size_t> ordinary;   // indexes of the points that are neither pinned nor the compaction point
    for (size_t i = 0; i < points.size(); i++) {
        if (points[i].pinned) {
            classes[i] = int(SnapshotClass::protected_);
        } else if (points[i].compaction) {
            classes[i] = int(SnapshotClass::compaction);
        } else {
            ordinary.push_back(i);
        }
    }
    const size_t newest = ordinary.size() > recent ? ordinary.size() - recent : 0;
    for (size_t k = newest; k < ordinary.size(); k++) {
        classes[ordinary[k]] = int(SnapshotClass::recent);
    }
    // the newest point of the session is never the first one to go
    if (!ordinary.empty() && recent > 0) {
        classes[ordinary.back()] = int(SnapshotClass::protected_);
    }
    for (size_t exponent = kSpacingFirstExponent; newest > 0 && exponent < 40; exponent++) {
        const size_t distance = size_t(1) << exponent;
        if (distance >= head) {
            break;
        }
        const size_t target = head - distance;
        size_t best = SIZE_MAX;
        size_t best_gap = SIZE_MAX;
        for (size_t k = 0; k < newest; k++) {
            const size_t held = points[ordinary[k]].held;
            const size_t gap = held > target ? held - target : target - held;
            if (gap < best_gap) {
                best_gap = gap;
                best = ordinary[k];
            }
        }
        if (best != SIZE_MAX && classes[best] < 0) {
            classes[best] = int(SnapshotClass::spaced);
        }
    }
    return classes;
}

}   // namespace kv
