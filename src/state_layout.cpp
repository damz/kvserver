#include "state_layout.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <utility>

namespace kv {

namespace {

constexpr uint32_t kIoMagic = 0xaf143cd8;   // llama-context.cpp
constexpr uint32_t kMaxStreams = 64;
constexpr uint32_t kMaxLayers = 4096;
constexpr uint64_t kMaxRow = 1ull << 32;

// A bounds-checked reader over the state; the first problem is recorded and everything after is a no-op.
class Cursor {
public:
    Cursor(const uint8_t * data, size_t size, std::string & error) : p_(data), n_(size), error_(error) {}

    template <typename T> T get(const char * what) {
        T value{};
        if (failed() || n_ - i_ < sizeof(T)) {
        fail(std::string("truncated at ") + what);
            return value;
        }
        std::memcpy(&value, p_ + i_, sizeof(T));
        i_ += sizeof(T);
        return value;
    }

    void skip(uint64_t bytes, const char * what) {
        if (failed() || bytes > n_ - i_) {
            fail(std::string("truncated at ") + what);
            return;
        }
        i_ += size_t(bytes);
    }

    void fail(const std::string & why) {
        if (!failed()) {
            error_ = why;
        }
    }

    bool failed() const { return !error_.empty(); }
    size_t left() const { return n_ - i_; }
    size_t i() const { return i_; }

private:
    const uint8_t * p_;
    size_t n_;
    std::string & error_;
    size_t i_ = 0;
};

// layer rows: per layer a type and a row size, then cell_count rows
void skip_layer_rows(Cursor & c, uint32_t n_layer, uint32_t cell_count, std::vector<LayerRows> & out) {
    for (uint32_t l = 0; l < n_layer && !c.failed(); l++) {
        c.get<int32_t>("tensor type");
        const uint64_t row = c.get<uint64_t>("row size");
        if (row > kMaxRow) {   // 0 is an empty tensor: this model's second recurrent tensor has no rows
            c.fail("implausible row size");
            return;
        }
        const size_t offset = c.i();
        c.skip(uint64_t(cell_count) * row, "tensor rows");
        out.push_back(LayerRows{offset, row});
    }
}

void parse_kv(Cursor & c, int32_t seq_id, std::vector<KvStreamLayout> & streams) {
    const uint32_t n_stream = c.get<uint32_t>("kv n_stream");
    if (n_stream > kMaxStreams) {
        c.fail("implausible number of KV streams");
        return;
    }
    for (uint32_t s = 0; s < n_stream && !c.failed(); s++) {
        KvStreamLayout stream;
        stream.cell_count = c.get<uint32_t>("kv cell_count");
        if (c.failed()) {
            return;
        }
        if (stream.cell_count == 0) {   // an empty stream has no metadata and no data
            streams.push_back(stream);
            continue;
        }
        stream.pos.reserve(stream.cell_count);
        for (uint32_t i = 0; i < stream.cell_count && !c.failed(); i++) {
            const int32_t pos = c.get<int32_t>("cell pos");
            const uint32_t n_seq_id = c.get<uint32_t>("cell n_seq_id");
            if (n_seq_id != 1) {
                c.fail("a KV cell that belongs to several sequences, or to none, or that carries an extension");
                return;
            }
            if (c.get<int32_t>("cell seq_id") != seq_id) {
                c.fail("a KV cell that belongs to another sequence than the state");
                return;
            }
            stream.pos.push_back(pos);
        }
        const uint32_t v_trans = c.get<uint32_t>("v_trans");
        const uint32_t n_layer = c.get<uint32_t>("kv n_layer");
        c.get<uint32_t>("n_rot_k");
        c.get<uint32_t>("n_rot_v");
        if (c.failed()) {
            return;
        }
        if (v_trans != 0) {
            c.fail("transposed value cache");
            return;
        }
        if (n_layer > kMaxLayers) {
            c.fail("implausible number of layers");
            return;
        }
        skip_layer_rows(c, n_layer, stream.cell_count, stream.keys);
        skip_layer_rows(c, n_layer, stream.cell_count, stream.values);
        streams.push_back(std::move(stream));
    }
}

void parse_recurrent(Cursor & c, RecurrentLayout & rec) {
    rec.cell_count = c.get<uint32_t>("recurrent cell_count");
    if (c.failed()) {
        return;
    }
    if (rec.cell_count > kMaxStreams) {
        c.fail("implausible number of recurrent cells");
        return;
    }
    for (uint32_t i = 0; i < rec.cell_count && !c.failed(); i++) {
        const int32_t pos = c.get<int32_t>("recurrent pos");
        const uint32_t n_seq_id = c.get<uint32_t>("recurrent n_seq_id");
        if (n_seq_id > kMaxStreams) {
            c.fail("implausible number of sequences in a recurrent cell");
            return;
        }
        for (uint32_t s = 0; s < n_seq_id; s++) {
            c.get<int32_t>("recurrent seq_id");
        }
        rec.pos.push_back(pos);
    }
    const uint32_t s_trans = c.get<uint32_t>("s_trans");
    rec.n_layer = c.get<uint32_t>("recurrent n_layer");
    if (c.failed()) {
        return;
    }
    if (s_trans != 0) {
        c.fail("transposed recurrent state");
        return;
    }
    if (rec.n_layer > kMaxLayers) {
        c.fail("implausible number of layers");
        return;
    }
    skip_layer_rows(c, rec.n_layer, rec.cell_count, rec.r);
    skip_layer_rows(c, rec.n_layer, rec.cell_count, rec.s);
}

// the cells are exactly the consecutive positions from `first` to `last`
bool covers(const std::vector<int32_t> & stored, int32_t first, int64_t last) {
    std::vector<int32_t> pos = stored;
    std::sort(pos.begin(), pos.end());
    if (pos.empty() || pos.front() != first || pos.back() != int32_t(last)) {
        return false;
    }
    for (size_t i = 0; i < pos.size(); i++) {
        if (int64_t(pos[i]) != int64_t(first) + int64_t(i)) {
            return false;
        }
    }
    return true;
}

}   // namespace

StateLayout parse_state_layout(std::span<const uint8_t> state) {
    StateLayout out;
    out.bytes = state.size();
    out.ok = true;
    Cursor c(state.data(), state.size(), out.error);
    if (c.get<uint32_t>("magic") != kIoMagic) {
        c.fail("not a llama.cpp sequence state (wrong magic)");
    }
    out.seq_id = c.get<int32_t>("sequence id");
    if (!c.failed()) {
        parse_kv(c, out.seq_id, out.full);
        parse_kv(c, out.seq_id, out.window);
        if (!c.failed() && c.left() > 0) {
            parse_recurrent(c, out.recurrent);
        }
    }
    if (!c.failed() && c.left() != 0) {
        c.fail("the layout differs from what this server reads: " + std::to_string(c.left()) + " bytes are left over");
    }
    out.ok = !c.failed();
    return out;
}

bool state_holds_tokens(const StateLayout & layout, size_t n_tokens, std::string & why) {
    why.clear();
    if (!layout.ok) {
        why = layout.error;
        return false;
    }
    if (n_tokens == 0) {
        why = "a state of zero tokens does not exist";
        return false;
    }
    if (layout.seq_id != 0) {
        why = "written for sequence " + std::to_string(layout.seq_id) + ", this server uses sequence 0";
        return false;
    }
    const int64_t last = int64_t(n_tokens) - 1;

    // full attention: every position, once
    if (layout.full.empty()) {
        if (layout.window.empty() || layout.window[0].cell_count != n_tokens || !covers(layout.window[0].pos, 0, last)) {
            why = "no full-attention cells, and the sliding-window cells are not the whole sequence";
            return false;
        }
    } else if (layout.full[0].cell_count != n_tokens || !covers(layout.full[0].pos, 0, last)) {
        why = "the full-attention cache holds " + std::to_string(layout.full[0].cell_count) + " cells, the sequence has " +
              std::to_string(n_tokens) + " tokens";
        return false;
    }

    // the sliding window: the newest cells, a contiguous range that ends at the last token. A model
    // without sliding-window attention writes an empty second section: nothing to check then.
    if (!layout.window.empty() && layout.window[0].cell_count > 0) {
        const KvStreamLayout & w = layout.window[0];
        if (w.cell_count > n_tokens) {
            why = "the sliding-window cache holds " + std::to_string(w.cell_count) + " cells for " + std::to_string(n_tokens) + " tokens";
            return false;
        }
        if (!covers(w.pos, int32_t(n_tokens - w.cell_count), last)) {
            why = "the sliding-window cells are not the last " + std::to_string(w.cell_count) + " positions";
            return false;
        }
    }

    // the recurrent state: one running cell per sequence, at the position of the last token
    if (layout.recurrent.cell_count != 0 || !layout.recurrent.pos.empty()) {
        if (layout.recurrent.cell_count != 1 || layout.recurrent.pos[0] != int32_t(last)) {
            why = "the recurrent state holds " + std::to_string(layout.recurrent.cell_count) + " cells" +
                  (layout.recurrent.cell_count == 1 ? " at position " + std::to_string(layout.recurrent.pos[0]) : "") +
                  ", expected one at position " + std::to_string(last);
            return false;
        }
    }
    return true;
}


namespace {

// one row of one layer tensor of each state: byte-identical?
bool same_row(const LayerRows & layer, uint32_t i, const LayerRows & other, uint32_t j, std::span<const uint8_t> x_bytes,
              std::span<const uint8_t> y_bytes) {
    const size_t bytes = size_t(layer.row);
    const size_t x0 = layer.offset + size_t(i) * bytes;
    const size_t y0 = other.offset + size_t(j) * bytes;
    return layer.row == other.row && x0 + bytes <= x_bytes.size() && y0 + bytes <= y_bytes.size() &&
           std::memcmp(x_bytes.data() + x0, y_bytes.data() + y0, bytes) == 0;
}

}   // namespace

StateComparison compare_state_data(const StateLayout & a, std::span<const uint8_t> a_bytes, const StateLayout & b,
                                   std::span<const uint8_t> b_bytes, size_t & cells_differing) {
    cells_differing = 0;
    bool same_order = true;
    const auto section = [&](const std::vector<KvStreamLayout> & sa, const std::vector<KvStreamLayout> & sb) {
        for (size_t s = 0; s < std::max(sa.size(), sb.size()); s++) {
            if (s >= sa.size() || s >= sb.size()) {
                cells_differing++;
                same_order = false;
                continue;
            }
            const KvStreamLayout & x = sa[s];
            const KvStreamLayout & y = sb[s];
            if (x.cell_count != y.cell_count || x.keys.size() != y.keys.size() || x.values.size() != y.values.size()) {
                cells_differing += std::max(x.cell_count, y.cell_count);
                same_order = false;
                continue;
            }
            std::map<int32_t, uint32_t> index;   // position -> cell of y
            for (uint32_t j = 0; j < y.cell_count; j++) {
                index[y.pos[j]] = j;
            }
            for (uint32_t i = 0; i < x.cell_count; i++) {
                const auto it = index.find(x.pos[i]);
                if (it == index.end()) {
                    cells_differing++;
                    same_order = false;
                    continue;
                }
                const uint32_t j = it->second;
                same_order = same_order && j == i;
                bool same = true;
                for (size_t l = 0; same && l < x.keys.size(); l++) {
                    same = same_row(x.keys[l], i, y.keys[l], j, a_bytes, b_bytes) &&
                           same_row(x.values[l], i, y.values[l], j, a_bytes, b_bytes);
                }
                if (!same) {
                    cells_differing++;
                }
            }
        }
    };
    section(a.full, b.full);
    section(a.window, b.window);

    const RecurrentLayout & x = a.recurrent;
    const RecurrentLayout & y = b.recurrent;
    if (x.cell_count != y.cell_count || x.pos != y.pos || x.r.size() != y.r.size() || x.s.size() != y.s.size()) {
        cells_differing += std::max(x.cell_count, y.cell_count);
        same_order = false;
    } else {
        for (uint32_t i = 0; i < x.cell_count; i++) {
            bool same = true;
            for (size_t l = 0; same && l < x.r.size(); l++) {
                same = same_row(x.r[l], i, y.r[l], i, a_bytes, b_bytes) && same_row(x.s[l], i, y.s[l], i, a_bytes, b_bytes);
            }
            if (!same) {
                cells_differing++;
            }
        }
    }
    if (cells_differing > 0) {
        return StateComparison::different;
    }
    return same_order ? StateComparison::identical : StateComparison::same_data_other_order;
}

}   // namespace kv
