// state_layout.h - reads the byte layout of a single-sequence state as llama_state_seq_get_data()
// writes it in the llama.cpp tree this server is built against (llama-context.cpp,
// llama-kv-cache.cpp, llama-memory-recurrent.cpp):
//
//   u32 magic (0xaf143cd8) | i32 seq_id
//   KV section, twice (the full-attention cache, then the sliding-window cache):
//     u32 n_stream; per stream: u32 cell_count (nothing follows when it is 0)
//       per cell: i32 pos, u32 n_seq_id, i32 seq_id * n_seq_id
//       u32 v_trans, u32 n_layer, u32 n_rot_k, u32 n_rot_v
//       per layer: i32 type, u64 row_size, cell_count * row_size bytes     (the keys)
//       per layer: i32 type, u64 row_size, cell_count * row_size bytes     (the values)
//   recurrent section:
//     u32 cell_count; per cell: i32 pos (the position of the last token), u32 n_seq_id, i32 seq_id * n_seq_id
//     u32 s_trans, u32 n_layer
//     per layer: i32 type, u64 row_size, cell_count * row_size bytes      (the running state)
//     per layer: i32 type, u64 row_size, cell_count * row_size bytes      (may be empty: row_size 0)
//
// Nothing else is understood: cell extensions, a cell shared by several sequences, rollback
// snapshots, extra recurrent rows, transposed tensors. Such a state does not parse to its exact end
// and is refused. LlamaEngine proves at startup that a state of this build and model does parse.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace kv {

// The rows of one layer tensor: cell i's row starts at `offset + i * row` bytes.
struct LayerRows {
    size_t offset = 0;
    uint64_t row = 0;
};

struct KvStreamLayout {
    uint32_t cell_count = 0;
    std::vector<int32_t> pos;   // the position of every cell, in the order the cells are stored
    std::vector<LayerRows> keys;
    std::vector<LayerRows> values;
};

struct RecurrentLayout {
    uint32_t cell_count = 0;
    std::vector<int32_t> pos;
    uint32_t n_layer = 0;
    std::vector<LayerRows> r;
    std::vector<LayerRows> s;
};

struct StateLayout {
    bool ok = false;
    std::string error;   // set when !ok
    int32_t seq_id = -1;
    std::vector<KvStreamLayout> full;     // streams of the full-attention cache
    std::vector<KvStreamLayout> window;   // streams of the sliding-window cache
    RecurrentLayout recurrent;
    size_t bytes = 0;
};

StateLayout parse_state_layout(std::span<const uint8_t> state);

// true when the state is the KV state of exactly the tokens 0..n_tokens-1: every position in the
// full-attention cache, a contiguous range of positions that ends at n_tokens-1 in the sliding-window
// cache (its oldest cells are dropped), one recurrent cell.
bool state_holds_tokens(const StateLayout & layout, size_t n_tokens, std::string & why);

enum class StateComparison {
    identical,            // the same cells in the same order, and the same tensor data
    same_data_other_order,
    different,            // cells or tensor data differ; `cells_differing` says how many cells
};

// Compares the tensor data of two parsed states, cell by cell (matched by position) and layer by
// layer. Both layouts must be ok.
StateComparison compare_state_data(const StateLayout & a, std::span<const uint8_t> a_bytes, const StateLayout & b,
                                   std::span<const uint8_t> b_bytes, size_t & cells_differing);

}   // namespace kv
