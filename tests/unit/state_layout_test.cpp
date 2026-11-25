// state_layout_test.cpp - the reader of the state layout on synthetic states written in the layout
// that state_layout.h documents. The proof that the real library writes this layout is done by the
// engine itself at startup (LlamaEngine::check_state_layout) and by the GPU tests.
#include "test_framework.h"
#include "state_layout.h"

using namespace kv;

namespace {

void put(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        out.push_back(uint8_t(v >> (8 * i)));
    }
}

void put_i(std::vector<uint8_t> & out, int32_t v) { put(out, uint32_t(v)); }

void put8(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        out.push_back(uint8_t(v >> (8 * i)));
    }
}

// a KV section of the layout: one stream with the given cells, `layers` layers of keys and of values, rows of `row` bytes
void kv_section(std::vector<uint8_t> & out, const std::vector<int32_t> & pos, uint32_t layers, uint32_t row) {
    put(out, 1);
    put(out, uint32_t(pos.size()));
    if (pos.empty()) {
        return;
    }
    for (const int32_t p : pos) {
        put_i(out, p);
        put(out, 1);
        put_i(out, 0);
    }
    put(out, 0);
    put(out, layers);
    put(out, 128);
    put(out, 128);
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t l = 0; l < layers; l++) {
            put_i(out, 1);
            put8(out, row);
            out.insert(out.end(), row * pos.size(), 0);
        }
    }
}

void recurrent(std::vector<uint8_t> & out, const std::vector<int32_t> & pos, uint32_t layers, uint32_t row, uint32_t second_row) {
    put(out, uint32_t(pos.size()));
    for (const int32_t p : pos) {
        put_i(out, p);
        put(out, 0);
    }
    put(out, 0);
    put(out, layers);
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t l = 0; l < layers; l++) {
            put_i(out, 1);
            put8(out, pass == 0 ? row : second_row);
            out.insert(out.end(), (pass == 0 ? row : second_row) * pos.size(), 0);
        }
    }
}

std::vector<int32_t> range(int32_t a, int32_t b) {
    std::vector<int32_t> out;
    for (int32_t i = a; i < b; i++) {
        out.push_back(i);
    }
    return out;
}

std::vector<uint8_t> sequence(const std::vector<int32_t> & full, const std::vector<int32_t> & window, int32_t seq = 0) {
    std::vector<uint8_t> out;
    put(out, 0xaf143cd8);
    put_i(out, seq);
    kv_section(out, full, 8, 256);
    kv_section(out, window, 40, 4096);
    recurrent(out, {full.back()}, 48, 1024, 0);   // as the real model writes it: no second tensor
    return out;
}

bool contains(const std::string & text, const char * part) { return text.find(part) != std::string::npos; }

}   // namespace

KV_TEST(state_layout_reads_the_documented_layout) {
    const std::vector<uint8_t> state = sequence(range(0, 1500), range(0, 1500));
    const StateLayout l = parse_state_layout(state);
    KV_CHECK(l.ok);
    KV_CHECK_EQ(l.error, std::string());
    KV_CHECK_EQ(l.seq_id, 0);
    KV_CHECK_EQ(l.full.size(), size_t(1));
    KV_CHECK_EQ(l.full[0].cell_count, 1500u);
    KV_CHECK_EQ(l.window[0].cell_count, 1500u);
    KV_CHECK_EQ(l.recurrent.cell_count, 1u);
    KV_CHECK_EQ(l.recurrent.n_layer, 48u);
    KV_CHECK_EQ(l.bytes, state.size());

    // every byte is accounted for by the layout
    const size_t header = 4 + 4;
    const size_t full = 4 + 4 + 1500 * 12 + 16 + 2 * 8 * (12 + 1500 * 256);
    const size_t window = 4 + 4 + 1500 * 12 + 16 + 2 * 40 * (12 + 1500 * 4096);
    const size_t rec = 4 + 8 + 8 + 48 * (12 + 1024) + 48 * 12;
    KV_CHECK_EQ(state.size(), header + full + window + rec);

    std::string why;
    KV_CHECK(state_holds_tokens(l, 1500, why));
    KV_CHECK_EQ(why, std::string());
    KV_CHECK(!state_holds_tokens(l, 1499, why) && contains(why, "full-attention"));
    KV_CHECK(!state_holds_tokens(l, 1501, why) && contains(why, "full-attention"));
}

KV_TEST(state_layout_validates_tokens_and_positions) {
    std::string why;
    // the window has dropped its oldest cells: still the state of 1500 tokens
    KV_CHECK(state_holds_tokens(parse_state_layout(sequence(range(0, 1500), range(452, 1500))), 1500, why));
    // a window that does not end at the last token
    KV_CHECK(!state_holds_tokens(parse_state_layout(sequence(range(0, 1500), range(451, 1499))), 1500, why));
    KV_CHECK(contains(why, "sliding-window"));
    // a window with more cells than the sequence has tokens
    KV_CHECK(!state_holds_tokens(parse_state_layout(sequence(range(0, 5), range(0, 6))), 5, why));
    // a hole in the full-attention cells
    {
        std::vector<int32_t> full = range(0, 1500);
        full[700] = 1500;
        KV_CHECK(!state_holds_tokens(parse_state_layout(sequence(full, range(0, 1500))), 1500, why));
    }
    // the order in which the cells are stored does not matter (a ring buffer wraps)
    {
        std::vector<int32_t> window = range(452, 1500);
        std::rotate(window.begin(), window.begin() + 300, window.end());
        KV_CHECK(state_holds_tokens(parse_state_layout(sequence(range(0, 1500), window)), 1500, why));
    }
    // written for another sequence, or for no token at all
    KV_CHECK(!state_holds_tokens(parse_state_layout(sequence(range(0, 5), range(0, 5), 1)), 5, why));
    KV_CHECK(!state_holds_tokens(parse_state_layout(sequence(range(0, 5), range(0, 5))), 0, why));
    // the recurrent cell at another position than the last token
    {
        const auto with_recurrent_cell = [&](int32_t pos) {
            std::vector<uint8_t> b;
            put(b, 0xaf143cd8);
            put_i(b, 0);
            kv_section(b, range(0, 5), 8, 256);
            kv_section(b, range(0, 5), 40, 4096);
            recurrent(b, {pos}, 48, 1024, 2048);   // a model with a second recurrent tensor
            return parse_state_layout(b);
        };
        const StateLayout ok = with_recurrent_cell(4);   // the cell at the last token
        KV_CHECK(ok.ok);
        KV_CHECK(state_holds_tokens(ok, 5, why));
        KV_CHECK_EQ(ok.recurrent.pos, std::vector<int32_t>({4}));
        KV_CHECK(!state_holds_tokens(with_recurrent_cell(0), 5, why) && contains(why, "position 0"));
        KV_CHECK(!state_holds_tokens(with_recurrent_cell(3), 5, why) && contains(why, "position 3"));
    }
    // a model without sliding-window attention: an empty second section
    {
        std::vector<uint8_t> b;
        put(b, 0xaf143cd8);
        put_i(b, 0);
        kv_section(b, range(0, 5), 8, 256);
        kv_section(b, {}, 0, 0);
        const StateLayout l = parse_state_layout(b);
        KV_CHECK(l.ok);
        KV_CHECK_EQ(l.window.size(), size_t(1));
        KV_CHECK(state_holds_tokens(l, 5, why));
    }
}

KV_TEST(state_layout_refuses_what_it_does_not_understand) {
    std::string why;
    const std::vector<uint8_t> good = sequence(range(0, 5), range(0, 5));
    const auto refused = [&](std::vector<uint8_t> bytes, const char * what) {
        const StateLayout l = parse_state_layout(bytes);
        if (l.ok) {
            kvtest::fail(__FILE__, __LINE__, std::string("accepted ") + what);
        }
        ++kvtest::checks();
        KV_CHECK(!state_holds_tokens(l, 5, why));   // a refused layout never validates
    };
    refused(std::vector<uint8_t>(), "an empty buffer");
    refused(std::vector<uint8_t>(good.begin(), good.begin() + 4), "a magic and nothing else");
    {
        auto b = good;
        b[0] ^= 0xFF;
        refused(b, "a wrong magic");
    }
    {
        auto b = good;
        b.pop_back();
        refused(b, "a truncated state");
    }
    {
        auto b = good;
        b.push_back(0);
        refused(b, "a trailing byte");
    }
    {
        auto b = good;
        b[8 + 4 + 4 + 4] = 2;   // n_seq_id of the first cell: a cell shared by two sequences shifts everything
        refused(b, "a cell that belongs to two sequences");
    }
    {
        auto b = good;
        b[8 + 4 + 4 + 12 * 5 + 4] = 200;   // n_layer right after v_trans: absurdly many layers
        refused(b, "an implausible layer count");
    }
    {
        auto b = good;
        b[8 + 4 + 4 + 8] = 3;   // the first cell belongs to sequence 3
        refused(b, "a cell of another sequence");
    }
    // the untouched synthetic state is fine
    KV_CHECK(parse_state_layout(good).ok);
}
