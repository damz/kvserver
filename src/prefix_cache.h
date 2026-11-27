// prefix_cache.h - the states of prompt prefixes that sessions share, kept so that a new session does not
// process them again. No engine in here: the service takes the states and gives them back.
//
// An entry is the state of a context after the first `boundary` tokens of a prompt (for the agents of a
// harness: the declaration of the tools, which opens every prompt), the tokens themselves, and the
// snapshots at the rungs below the boundary. A state is valid at its own length only. A prompt that
// begins with the whole entry loads the state. A prompt that shares only the first `c` tokens of it
// loads the state, goes back in place to the largest rung of at most `c` tokens (the snapshot load and
// the cut of the full-attention cells of the rollback of a session) and processes the tokens from there.
//
// The key of an entry is the SHA-256 of the engine tag, the micro-batch and the token ids: a prefix that
// was processed with another micro-batch is not the same computation. Entries are kept in host RAM, within
// a budget, and written to disk in the background within another; the least recently used go first.
//
// Not thread-safe: the engine thread of the service calls everything. The disk writer is the one
// background thread, and it touches nothing but its own copy of the bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <future>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine.h"

namespace kv {

struct PrefixCacheConfig {
    fs::path dir;               // <data>/prefix; empty: nothing is written to disk
    std::string engine_tag;     // entries of another engine are ignored and removed
    uint64_t ram_budget = 0;    // bytes of states and rungs in host RAM
    uint64_t disk_budget = 0;   // bytes of files; 0: no files
    uint32_t rung = 0;          // tokens between two rungs below the boundary; 0: none
    uint32_t min_tokens = 4096; // a prefix shorter than this is not worth a state
    bool lookup = true;         // false (test hook): entries are made and never used
};

class PrefixCache {
public:
    struct Rung {
        size_t held = 0;
        std::shared_ptr<const Snapshot> snapshot;   // null: on disk only
        uint64_t bytes = 0;
        std::string sha256;                         // of the file, once written
    };
    struct Entry {
        std::string id;
        std::vector<Token> tokens;                  // the prefix; its length is the boundary
        uint32_t chunk = 0;                         // micro-batch of the context that computed it
        std::shared_ptr<const std::vector<uint8_t>> state;   // null: on disk only
        uint64_t state_bytes = 0;
        std::string state_sha256;                   // of the file, once written
        std::vector<Rung> rungs;                    // ascending by held, all below the boundary
        bool on_disk = false;
        bool writing = false;                       // the background writer holds it
        uint64_t last_used = 0;
        uint64_t hits = 0;
        std::string created_at;
        size_t boundary() const { return tokens.size(); }
    };
    using EntryPtr = std::shared_ptr<Entry>;

    // What a prompt can take from the cache: `held` tokens end up in the context after the state of
    // `entry` is loaded and, when `held` is below the boundary, the rung of `held` tokens is rolled back to.
    struct Match {
        EntryPtr entry;
        size_t held = 0;
        bool whole = false;   // the prompt begins with the whole entry
    };

    explicit PrefixCache(PrefixCacheConfig config);
    ~PrefixCache();

    bool enabled() const { return cfg_.ram_budget > 0 || cfg_.disk_budget > 0; }
    const PrefixCacheConfig & config() const { return cfg_; }

    // Reads the entries found on disk. Call once, before serving.
    void open();
    // Waits for the background writes. Call once after the last turn.
    void close();

    // The entry that covers the most of `prompt`, at most prompt.size() - 1 tokens (the last token is fed
    // for its logits). Nothing when the cache is off, lookup is off, or no entry gives at least one token.
    std::optional<Match> find(const std::vector<Token> & prompt, uint32_t chunk);
    // True when an entry for exactly these `n` tokens exists.
    bool contains(const std::vector<Token> & tokens, size_t n, uint32_t chunk) const;
    // The rungs of `entry` of at most `at_most` tokens (shared with a new entry that has the same tokens up to there).
    std::vector<Rung> rungs_up_to(const EntryPtr & entry, size_t at_most) const;
    // The tokens at which a prompt that is processed from `from` takes a rung: the multiples of the rung
    // spacing between `from` (exclusive) and `boundary` (exclusive).
    std::vector<size_t> rung_positions(size_t from, size_t boundary) const;

    // The state of an entry, read from disk and verified when it is not in RAM. Throws std::runtime_error
    // when the files are gone or damaged (the entry is removed first).
    std::shared_ptr<const std::vector<uint8_t>> state_of(const EntryPtr & entry);
    std::shared_ptr<const Snapshot> rung_snapshot(const EntryPtr & entry, size_t held);

    // Stores a new entry. Returns it, or nothing when it fits neither budget.
    std::optional<EntryPtr> insert(std::vector<Token> tokens, uint32_t chunk, std::vector<uint8_t> state, std::vector<Rung> rungs);
    void use(const EntryPtr & entry);   // a hit: the entry becomes the most recent
    bool erase(const std::string & id);
    size_t clear();

    uint64_t ram_bytes() const;
    uint64_t disk_bytes() const;
    size_t size() const { return entries_.size(); }
    std::vector<EntryPtr> entries() const { return entries_; }
    Json to_json() const;               // GET /prefix-cache
    Json entry_json(const Entry & e) const;

    // counters of the service
    uint64_t hits = 0, partial_hits = 0, misses = 0, created = 0, evicted = 0, tokens_saved = 0;

    static std::string key_of(const std::string & engine_tag, uint32_t chunk, const std::vector<Token> & tokens, size_t n);

private:
    struct WriteResult {
        std::string error;   // empty: written
        std::string state_sha256;
        std::vector<std::string> rung_sha256;
    };
    struct Write {
        EntryPtr entry;
        std::future<WriteResult> done;
    };
    void harvest(bool wait);
    void write_in_background(const EntryPtr & entry);
    void make_room_in_ram(uint64_t bytes);
    void make_room_on_disk(uint64_t bytes);
    uint64_t entry_ram_bytes(const Entry & e) const;
    uint64_t entry_disk_bytes(const Entry & e) const;
    void remove(const EntryPtr & entry);
    fs::path dir_of(const Entry & e) const { return cfg_.dir / e.id; }

    PrefixCacheConfig cfg_;
    std::vector<EntryPtr> entries_;
    std::list<Write> writes_;
    uint64_t clock_ = 0;
};

}   // namespace kv
