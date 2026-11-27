#include "prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace kv {

namespace {

constexpr const char * kMetaFile = "meta.json";
constexpr const char * kStateFile = "state.bin";
constexpr int kMetaVersion = 1;

std::span<const uint8_t> bytes_of(const std::string & text) {
    return std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(text.data()), text.size());
}

std::string rung_file(size_t held) { return "rung-" + std::to_string(held) + ".bin"; }

size_t common_prefix(const std::vector<Token> & a, const std::vector<Token> & b) {
    return size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
}

}   // namespace

std::string PrefixCache::key_of(const std::string & engine_tag, uint32_t chunk, const std::vector<Token> & tokens, size_t n) {
    Sha256 hash;
    hash.update(engine_tag);
    const uint8_t zero = 0;
    hash.update(std::span<const uint8_t>(&zero, 1));
    uint8_t c[4];
    std::memcpy(c, &chunk, 4);
    hash.update(std::span<const uint8_t>(c, 4));
    hash.update(std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(tokens.data()), n * sizeof(Token)));
    return to_hex(hash.digest());
}

PrefixCache::PrefixCache(PrefixCacheConfig config) : cfg_(std::move(config)) {}

PrefixCache::~PrefixCache() {
    try {
        close();
    } catch (...) {
    }
}

// ---- disk --------------------------------------------------------------------------------------------------

void PrefixCache::open() {
    if (cfg_.dir.empty()) {
        return;
    }
    make_directories(cfg_.dir);
    std::vector<fs::path> dirs;
    for (const fs::directory_entry & item : fs::directory_iterator(cfg_.dir)) {
        if (item.is_directory()) {
            dirs.push_back(item.path());
        }
    }
    std::sort(dirs.begin(), dirs.end());
    for (const fs::path & dir : dirs) {
        bool keep = false;
        try {
            if (cfg_.disk_budget > 0 && file_exists(dir / kMetaFile)) {
                const std::vector<uint8_t> raw = read_file(dir / kMetaFile);
                const Json meta = Json::parse(raw.begin(), raw.end());
                auto e = std::make_shared<Entry>();
                e->id = meta.at("id").get<std::string>();
                e->chunk = meta.at("chunk").get<uint32_t>();
                e->tokens = meta.at("tokens").get<std::vector<Token>>();
                e->state_bytes = meta.at("state").at("bytes").get<uint64_t>();
                e->state_sha256 = meta.at("state").at("sha256").get<std::string>();
                e->created_at = meta.value("created_at", std::string());
                bool whole = meta.at("version").get<int>() == kMetaVersion && meta.at("engine").get<std::string>() == cfg_.engine_tag &&
                             e->id == dir.filename().string() && e->id == key_of(cfg_.engine_tag, e->chunk, e->tokens, e->tokens.size()) &&
                             file_bytes(dir / kStateFile) == e->state_bytes;
                for (const Json & r : meta.at("rungs")) {
                    Rung rung;
                    rung.held = r.at("held").get<size_t>();
                    rung.bytes = r.at("bytes").get<uint64_t>();
                    rung.sha256 = r.at("sha256").get<std::string>();
                    whole = whole && file_bytes(dir / rung_file(rung.held)) == rung.bytes && rung.held < e->tokens.size();
                    e->rungs.push_back(std::move(rung));
                }
                if (whole) {
                    e->on_disk = true;
                    e->last_used = ++clock_;
                    entries_.push_back(e);
                    keep = true;
                }
            }
        } catch (const std::exception & e) {
            log_line("prefix cache: " + dir.string() + " is removed (" + e.what() + ")");
        }
        if (!keep) {
            remove_tree(dir);
        }
    }
    make_room_on_disk(0);
    log_line("prefix cache: " + std::to_string(entries_.size()) + " entries on disk, " + std::to_string(disk_bytes()) + " bytes");
}

void PrefixCache::close() {
    harvest(true);
}

void PrefixCache::harvest(bool wait) {
    for (auto it = writes_.begin(); it != writes_.end();) {
        if (!wait && it->done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++it;
            continue;
        }
        const WriteResult result = it->done.get();
        Entry & e = *it->entry;
        e.writing = false;
        if (!result.error.empty()) {
            log_line("prefix cache: entry " + e.id + " was not written: " + result.error);
            remove_tree(dir_of(e));
        } else {
            e.on_disk = true;
            e.state_sha256 = result.state_sha256;
            for (size_t i = 0; i < e.rungs.size() && i < result.rung_sha256.size(); i++) {
                e.rungs[i].sha256 = result.rung_sha256[i];
            }
        }
        it = writes_.erase(it);
    }
}

void PrefixCache::write_in_background(const EntryPtr & entry) {
    const fs::path dir = dir_of(*entry);
    const std::shared_ptr<const std::vector<uint8_t>> state = entry->state;
    std::vector<std::shared_ptr<const Snapshot>> snapshots;
    for (const Rung & r : entry->rungs) {
        snapshots.push_back(r.snapshot);
    }
    const Json base{{"version", kMetaVersion}, {"id", entry->id}, {"engine", cfg_.engine_tag}, {"chunk", entry->chunk},
                    {"tokens", entry->tokens}, {"created_at", entry->created_at}};
    std::vector<size_t> held;
    for (const Rung & r : entry->rungs) {
        held.push_back(r.held);
    }
    entry->writing = true;
    Write w;
    w.entry = entry;
    w.done = std::async(std::launch::async, [dir, state, snapshots, base, held]() {
        WriteResult result;
        try {
            make_directories(dir);
            remove_file_if_exists(dir / kMetaFile);
            write_file_atomic(dir / kStateFile, *state);
            result.state_sha256 = to_hex(sha256(*state));
            Json rungs = Json::array();
            for (size_t i = 0; i < snapshots.size(); i++) {
                write_file_atomic(dir / rung_file(held[i]), snapshots[i]->data);
                result.rung_sha256.push_back(to_hex(sha256(snapshots[i]->data)));
                rungs.push_back(Json{{"held", held[i]}, {"bytes", snapshots[i]->data.size()}, {"sha256", result.rung_sha256.back()}});
            }
            Json meta = base;
            meta["state"] = Json{{"bytes", state->size()}, {"sha256", result.state_sha256}};
            meta["rungs"] = rungs;
            const std::string text = meta.dump();
            write_file_atomic(dir / kMetaFile, bytes_of(text));
        } catch (const std::exception & e) {
            result.error = e.what();
        }
        return result;
    });
    writes_.push_back(std::move(w));
}

// ---- budgets -----------------------------------------------------------------------------------------------

uint64_t PrefixCache::entry_ram_bytes(const Entry & e) const {
    uint64_t total = e.state ? e.state->size() : 0;
    for (const Rung & r : e.rungs) {
        total += r.snapshot ? r.snapshot->data.size() : 0;
    }
    return total;
}

uint64_t PrefixCache::entry_disk_bytes(const Entry & e) const {
    if (!e.on_disk && !e.writing) {
        return 0;
    }
    uint64_t total = e.state_bytes;
    for (const Rung & r : e.rungs) {
        total += r.bytes;
    }
    return total;
}

uint64_t PrefixCache::ram_bytes() const {
    uint64_t total = 0;
    for (const EntryPtr & e : entries_) {
        total += entry_ram_bytes(*e);
    }
    return total;
}

uint64_t PrefixCache::disk_bytes() const {
    uint64_t total = 0;
    for (const EntryPtr & e : entries_) {
        total += entry_disk_bytes(*e);
    }
    return total;
}

void PrefixCache::remove(const EntryPtr & entry) {
    for (auto it = writes_.begin(); it != writes_.end(); ++it) {
        if (it->entry == entry) {
            it->done.wait();
            break;
        }
    }
    harvest(false);
    if (!cfg_.dir.empty() && fs::exists(dir_of(*entry))) {
        remove_tree(dir_of(*entry));
    }
    entries_.erase(std::remove(entries_.begin(), entries_.end(), entry), entries_.end());
}

void PrefixCache::make_room_in_ram(uint64_t bytes) {
    while (ram_bytes() + bytes > cfg_.ram_budget) {
        EntryPtr victim;
        for (const EntryPtr & e : entries_) {
            if (entry_ram_bytes(*e) > 0 && (!victim || e->last_used < victim->last_used)) {
                victim = e;
            }
        }
        if (!victim) {
            return;
        }
        harvest(false);
        if (victim->on_disk) {
            victim->state.reset();
            for (Rung & r : victim->rungs) {
                r.snapshot.reset();
            }
        } else {
            evicted++;
            remove(victim);
        }
    }
}

void PrefixCache::make_room_on_disk(uint64_t bytes) {
    while (disk_bytes() + bytes > cfg_.disk_budget) {
        EntryPtr victim;
        for (const EntryPtr & e : entries_) {
            if (entry_disk_bytes(*e) > 0 && (!victim || e->last_used < victim->last_used)) {
                victim = e;
            }
        }
        if (!victim) {
            return;
        }
        evicted++;
        const bool resident = victim->state != nullptr;
        if (resident && !victim->writing) {
            remove_tree(dir_of(*victim));
            victim->on_disk = false;
        } else {
            remove(victim);
        }
    }
}

// ---- lookup and insertion ---------------------------------------------------------------------------------

std::optional<PrefixCache::Match> PrefixCache::find(const std::vector<Token> & prompt, uint32_t chunk) {
    if (!enabled() || !cfg_.lookup || prompt.size() < 2) {
        return std::nullopt;
    }
    std::optional<Match> best;
    for (const EntryPtr & e : entries_) {
        if (e->chunk != chunk) {
            continue;
        }
        const size_t limit = prompt.size() - 1;
        const size_t c = std::min(common_prefix(e->tokens, prompt), limit);
        size_t held = 0;
        bool whole = false;
        if (c == e->tokens.size()) {
            held = c;
            whole = true;
        } else {
            for (const Rung & r : e->rungs) {
                if (r.held <= c) {
                    held = r.held;
                }
            }
        }
        if (held > 0 && (!best || held > best->held || (held == best->held && e->last_used > best->entry->last_used))) {
            best = Match{e, held, whole};
        }
    }
    return best;
}

bool PrefixCache::contains(const std::vector<Token> & tokens, size_t n, uint32_t chunk) const {
    const std::string id = key_of(cfg_.engine_tag, chunk, tokens, n);
    return std::any_of(entries_.begin(), entries_.end(), [&](const EntryPtr & e) { return e->id == id; });
}

std::vector<PrefixCache::Rung> PrefixCache::rungs_up_to(const EntryPtr & entry, size_t at_most) const {
    std::vector<Rung> out;
    for (const Rung & r : entry->rungs) {
        if (r.held <= at_most && r.snapshot) {
            out.push_back(r);
        }
    }
    return out;
}

std::vector<size_t> PrefixCache::rung_positions(size_t from, size_t boundary) const {
    std::vector<size_t> out;
    if (cfg_.rung == 0) {
        return out;
    }
    for (size_t p = (from / cfg_.rung + 1) * cfg_.rung; p < boundary; p += cfg_.rung) {
        out.push_back(p);
    }
    return out;
}

std::shared_ptr<const std::vector<uint8_t>> PrefixCache::state_of(const EntryPtr & entry) {
    harvest(false);
    if (entry->state) {
        return entry->state;
    }
    const fs::path file = dir_of(*entry) / kStateFile;
    std::vector<uint8_t> bytes;
    std::string why;
    try {
        bytes = read_file(file);
        if (bytes.size() != entry->state_bytes) {
            why = "the file has " + std::to_string(bytes.size()) + " bytes, the record " + std::to_string(entry->state_bytes);
        } else if (to_hex(sha256(bytes)) != entry->state_sha256) {
            why = "SHA-256 differs from the record";
        }
    } catch (const std::exception & e) {
        why = e.what();
    }
    if (!why.empty()) {
        log_line("prefix cache: entry " + entry->id + " is removed: " + why);
        remove(entry);
        throw std::runtime_error("prefix cache entry " + entry->id + ": " + why);
    }
    auto state = std::make_shared<const std::vector<uint8_t>>(std::move(bytes));
    if (state->size() <= cfg_.ram_budget) {
        make_room_in_ram(state->size());
        entry->state = state;
    }
    return state;
}

std::shared_ptr<const Snapshot> PrefixCache::rung_snapshot(const EntryPtr & entry, size_t held) {
    for (Rung & r : entry->rungs) {
        if (r.held != held) {
            continue;
        }
        if (r.snapshot) {
            return r.snapshot;
        }
        auto snap = std::make_shared<Snapshot>();
        snap->held = held;
        snap->data = read_file(dir_of(*entry) / rung_file(held));
        if (snap->data.size() != r.bytes || to_hex(sha256(snap->data)) != r.sha256) {
            throw std::runtime_error("prefix cache entry " + entry->id + ": the rung of " + std::to_string(held) + " tokens is damaged");
        }
        return snap;
    }
    throw std::runtime_error("prefix cache entry " + entry->id + " has no rung of " + std::to_string(held) + " tokens");
}

std::optional<PrefixCache::EntryPtr> PrefixCache::insert(std::vector<Token> tokens, uint32_t chunk, std::vector<uint8_t> state,
                                                         std::vector<Rung> rungs) {
    harvest(false);
    const std::string id = key_of(cfg_.engine_tag, chunk, tokens, tokens.size());
    for (const EntryPtr & e : entries_) {
        if (e->id == id) {
            use(e);
            return e;
        }
    }
    auto e = std::make_shared<Entry>();
    e->id = id;
    e->tokens = std::move(tokens);
    e->chunk = chunk;
    e->state_bytes = state.size();
    e->state = std::make_shared<const std::vector<uint8_t>>(std::move(state));
    e->rungs = std::move(rungs);
    uint64_t ram = e->state_bytes;
    uint64_t disk = e->state_bytes;
    for (Rung & r : e->rungs) {
        r.bytes = r.snapshot ? r.snapshot->data.size() : 0;
        ram += r.bytes;
        disk += r.bytes;
    }
    const bool to_disk = cfg_.disk_budget > 0 && !cfg_.dir.empty() && disk <= cfg_.disk_budget;
    if (ram > cfg_.ram_budget && !to_disk) {
        return std::nullopt;
    }
    e->created_at = now_rfc3339();
    e->last_used = ++clock_;
    if (to_disk) {
        make_room_on_disk(disk);
    }
    const bool resident = ram <= cfg_.ram_budget;
    if (resident) {
        make_room_in_ram(ram);
    }
    entries_.push_back(e);
    created++;
    if (to_disk) {
        write_in_background(e);   // the writer keeps its own references to the bytes until they are written
    }
    if (!resident) {
        e->state.reset();   // too big for RAM: it lives on disk and is read when it is needed
        for (Rung & r : e->rungs) {
            r.snapshot.reset();
        }
    }
    return e;
}

void PrefixCache::use(const EntryPtr & entry) {
    entry->last_used = ++clock_;
    entry->hits++;
}

bool PrefixCache::erase(const std::string & id) {
    for (const EntryPtr & e : entries_) {
        if (e->id == id) {
            remove(e);
            return true;
        }
    }
    return false;
}

size_t PrefixCache::clear() {
    const std::vector<EntryPtr> all = entries_;
    for (const EntryPtr & e : all) {
        remove(e);
    }
    return all.size();
}

Json PrefixCache::entry_json(const Entry & e) const {
    Json rungs = Json::array();
    for (const Rung & r : e.rungs) {
        rungs.push_back(r.held);
    }
    const bool ram = e.state != nullptr;
    return Json{{"id", e.id}, {"kv_tokens", e.boundary()}, {"micro_batch", e.chunk}, {"state_bytes", e.state_bytes},
                 {"rungs", rungs}, {"stored", ram ? (e.on_disk ? "ram+disk" : (e.writing ? "ram+writing" : "ram")) : "disk"},
                 {"ram_bytes", entry_ram_bytes(e)}, {"disk_bytes", entry_disk_bytes(e)}, {"hits", e.hits}, {"created_at", e.created_at}};
}

Json PrefixCache::to_json() const {
    Json list = Json::array();
    for (const EntryPtr & e : entries_) {
        list.push_back(entry_json(*e));
    }
    return Json{{"enabled", enabled()},
                 {"ram_budget_bytes", cfg_.ram_budget},
                 {"disk_budget_bytes", cfg_.disk_budget},
                 {"ram_bytes", ram_bytes()},
                 {"disk_bytes", disk_bytes()},
                 {"rung_tokens", cfg_.rung},
                 {"min_tokens", cfg_.min_tokens},
                 {"lookup", cfg_.lookup},
                 {"hits", hits},
                 {"partial_hits", partial_hits},
                 {"misses", misses},
                 {"created", created},
                 {"evicted", evicted},
                 {"tokens_saved", tokens_saved},
                 {"entries", list}};
}

}   // namespace kv
