#include "store.h"

#include <algorithm>
#include <stdexcept>

#include "validate.h"

namespace kv {

namespace {

constexpr const char * kMetaFile = "meta.json";
constexpr const char * kStateFile = "state.bin";
constexpr const char * kSnapshotDir = "snapshots";

std::span<const uint8_t> as_bytes(const std::string & text) {
    return std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(text.data()), text.size());
}

}   // namespace

Json StateRef::to_json() const { return Json{{"bytes", bytes}, {"sha256", sha256}}; }

Json SnapshotRef::to_json() const {
    return Json{{"held", held}, {"bytes", bytes}, {"sha256", sha256}, {"pinned", pinned}, {"compaction", compaction}};
}

Json Usage::to_json() const {
    return Json{{"prompt_tokens", prompt_tokens},
                 {"generation_tokens", generation_tokens},
                 {"total_tokens", prompt_tokens + generation_tokens},
                 {"cached_tokens", cached_tokens},
                 {"reasoning_tokens", reasoning_tokens},
                 {"requests", requests}};
}

StateRef describe_state(std::span<const uint8_t> state) {
    return StateRef{state.size(), to_hex(sha256(state))};
}

Json SessionData::to_json() const {
    Json msgs = Json::array();
    for (const Json & m : messages) {
        msgs.push_back(m);
    }
    Json toks = Json::array();
    for (const Token t : tokens) {
        toks.push_back(t);
    }
    const auto hash_bytes = serialize_sha256_state(hash_state);
    Json ends = Json::array();
    for (const TurnEnd & end : turn_ends) {
        ends.push_back(Json::array({end.n_messages, end.n_tokens}));
    }
    Json snaps = Json::array();
    for (const SnapshotRef & ref : snapshots) {
        snaps.push_back(ref.to_json());
    }
    return Json{{"version", kVersion},
                 {"id", id},
                 {"created_at", created_at},
                 {"updated_at", updated_at},
                 {"context_tokens", context_tokens},
                 {"messages", msgs},
                 {"tokens", toks},
                 {"held_tokens", held},
                 {"hash_state", base64_encode(hash_bytes)},
                 {"etag", etag},
                 {"usage", usage.to_json()},
                 {"tier", name(tier)},
                 {"state", state ? state->to_json() : Json(nullptr)},
                 {"engine", engine},
                 {"prompt_key", prompt_key},
                 {"options", options},
                 {"turn_ends", ends},
                 {"last_stop_reason", last_stop_reason},
                 {"snapshots", snaps},
                 {"history", history}};
}

Store::Store(fs::path root) : root_(std::move(root)) {}

fs::path Store::session_dir(const std::string & id) const { return root_ / id; }

void Store::create_session(const std::string & id) const {
    const fs::path dir = session_dir(id);
    std::error_code ec;
    if (fs::exists(dir, ec)) {
        throw std::runtime_error("session directory \"" + dir.string() + "\" exists already");
    }
    make_directories(dir);
}

std::vector<std::string> Store::list_sessions() const {
    std::vector<std::string> ids;
    std::error_code ec;
    for (fs::directory_iterator it(root_, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_directory(ec)) {
            ids.push_back(it->path().filename().string());
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

void Store::write_meta(const SessionData & data) const {
    const std::string text = data.to_json().dump();
    write_file_atomic(session_dir(data.id) / kMetaFile, as_bytes(text));
}

std::optional<SessionData> Store::read_meta(const std::string & id, std::string & why) const {
    why.clear();
    Json j;
    try {
        const std::vector<uint8_t> raw = read_file(session_dir(id) / kMetaFile);
        j = Json::parse(raw.begin(), raw.end());
    } catch (const std::exception & e) {
        why = e.what();
        return std::nullopt;
    }
    Validator v;
    SessionData d;
    int64_t version = 0, ctx = 0, n = 0, held = 0;
    std::string hash_b64;
    // a required member: a missing one is recorded like a mistyped one
    const auto req = [&](const char * key) -> const Json * {
        const Json * f = field(j, key);
        if (!f) {
            v.fail(key, "required", "is required");
        }
        return f;
    };
    const Json * tokens = field(j, "tokens");
    const Json * st = field(j, "state");
    bool ok = v.is_object(j, "meta.json") && req("version") && req("id") && req("created_at") && req("updated_at") &&
              req("context_tokens") && req("hash_state") && req("etag") && req("engine") && tokens && st;
    ok = ok && v.get_int(*req("version"), "version", SessionData::kVersion, SessionData::kVersion, version);
    ok = ok && v.get_string(*req("id"), "id", d.id);
    ok = ok && v.get_string(*req("created_at"), "created_at", d.created_at);
    ok = ok && v.get_string(*req("updated_at"), "updated_at", d.updated_at);
    ok = ok && v.get_int(*req("context_tokens"), "context_tokens", 1, INT32_MAX, ctx);
    ok = ok && v.get_string(*req("hash_state"), "hash_state", hash_b64);
    ok = ok && v.get_string(*req("etag"), "etag", d.etag);
    ok = ok && v.get_string(*req("engine"), "engine", d.engine);
    if (ok) {
        d.context_tokens = uint32_t(ctx);
        if (const Json * f = field(j, "messages")) {
            ok = v.is_array(*f, "messages");
            for (const Json & m : *f) {
                d.messages.push_back(m);
                ok = v.is_object(m, "messages[" + std::to_string(d.messages.size() - 1) + "]") && ok;
            }
        } else {
            v.fail("messages", "required", "is required");
            ok = false;
        }
        ok = v.is_array(*tokens, "tokens") && ok;
        for (size_t i = 0; ok && i < tokens->size(); i++) {
            ok = v.get_int((*tokens)[i], "tokens[" + std::to_string(i) + "]", INT32_MIN, INT32_MAX, n);
            if (ok) {
                d.tokens.push_back(Token(n));
            }
        }
        ok = ok && v.get_int(*req("held_tokens"), "held_tokens", 0, int64_t(d.tokens.size()), held);
        d.held = ok ? size_t(held) : 0;
        if (st->is_object()) {
            StateRef ref;
            int64_t bytes = 0;
            const Json * b = field(*st, "bytes");
            const Json * h = field(*st, "sha256");
            ok = ok && b && h && v.get_int(*b, "state.bytes", 0, INT64_MAX, bytes) && v.get_string(*h, "state.sha256", ref.sha256);
            if (ok) {
                ref.bytes = uint64_t(bytes);
                d.state = std::move(ref);
            }
        } else if (!st->is_null()) {
            v.fail("state", "type", "must be null or an object");
            ok = false;
        }
        if (ok) {
            std::string tier_name;
            const Json * tier = field(j, "tier");
            ok = tier && v.get_string(*tier, "tier", tier_name);
            if (ok && tier_name == "vram") {
                d.tier = Tier::vram;
            } else if (ok && tier_name == "memory") {
                d.tier = Tier::memory;
            } else if (ok && tier_name == "disk") {
                d.tier = Tier::disk;
            } else if (ok && tier_name == "none") {
                d.tier = Tier::none;
            } else if (ok) {
                v.fail("tier", "enum", "must be one of: none, disk, memory, vram");
                ok = false;
            }
        }
        if (ok) {
            const Json * usage = field(j, "usage");
            if (!usage) {
                v.fail("usage", "required", "is required");
            }
            ok = ok && usage && v.is_object(*usage, "usage");
            const auto counter = [&](const char * key, int64_t & out) {
                const std::string path = std::string("usage.") + key;
                const Json * f = field(*usage, key);
                if (!f) {
                    v.fail(path, "required", "is required");
                    return false;
                }
                out = 0;
                return v.get_int(*f, path, 0, INT64_MAX, out);
            };
            ok = ok && counter("prompt_tokens", d.usage.prompt_tokens);
            ok = ok && counter("generation_tokens", d.usage.generation_tokens);
            ok = ok && counter("cached_tokens", d.usage.cached_tokens);
            ok = ok && counter("requests", d.usage.requests);
            // a record written before the thinking was counted does not have it
            if (ok && field(*usage, "reasoning_tokens")) {
                ok = counter("reasoning_tokens", d.usage.reasoning_tokens);
            }
        }
        if (ok) {
            const auto bytes = base64_decode(hash_b64);
            const auto hash = bytes ? deserialize_sha256_state(*bytes) : std::nullopt;
            if (hash) {
                d.hash_state = *hash;
            } else {
                v.fail("hash_state", "format", "is not a serialized SHA-256 state");
                ok = false;
            }
        }
        // a record written before tools existed does not have it
        if (const Json * f = field(j, "prompt_key"); ok && f) {
            ok = v.get_string(*f, "prompt_key", d.prompt_key);
        }
        if (const Json * f = field(j, "options"); ok && f) {
            d.options = *f;
        }
        if (const Json * f = field(j, "turn_ends"); ok && f) {
            ok = v.is_array(*f, "turn_ends");
            for (size_t i = 0; ok && i < f->size(); i++) {
                const Json & end = (*f)[i];
                const std::string path = "turn_ends[" + std::to_string(i) + "]";
                int64_t n_messages = 0;
                int64_t n_tokens = 0;
                ok = v.is_array(end, path) && end.size() == 2 && v.get_int(end[0], path, 0, int64_t(d.messages.size()), n_messages) &&
                     v.get_int(end[1], path, 0, int64_t(d.tokens.size()), n_tokens);
                d.turn_ends.push_back(SessionData::TurnEnd{size_t(n_messages), size_t(n_tokens)});
            }
        } else if (ok && !d.tokens.empty()) {
            // a record written before the ends were kept: the one end that is certain
            d.turn_ends.push_back(SessionData::TurnEnd{d.messages.size(), d.tokens.size()});
        }
        if (const Json * f = field(j, "last_stop_reason"); ok && f) {
            ok = v.get_string(*f, "last_stop_reason", d.last_stop_reason);
        }
        if (const Json * f = field(j, "snapshots"); ok && f) {
            ok = v.is_array(*f, "snapshots");
            for (size_t i = 0; ok && i < f->size(); i++) {
                const Json & e = (*f)[i];
                const std::string path = "snapshots[" + std::to_string(i) + "]";
                SnapshotRef ref;
                int64_t held_at = 0, bytes = 0;
                const Json * h = ok ? field(e, "held") : nullptr;
                const Json * b = field(e, "bytes");
                const Json * sha = field(e, "sha256");
                ok = v.is_object(e, path) && h && b && sha && v.get_int(*h, path + ".held", 0, int64_t(d.tokens.size()), held_at) &&
                     v.get_int(*b, path + ".bytes", 0, INT64_MAX, bytes) && v.get_string(*sha, path + ".sha256", ref.sha256);
                if (ok) {
                    ref.held = size_t(held_at);
                    ref.bytes = uint64_t(bytes);
                    ref.pinned = e.value("pinned", false);
                    ref.compaction = e.value("compaction", false);
                    d.snapshots.push_back(ref);
                }
            }
        }
        if (const Json * f = field(j, "history"); ok && f) {
            ok = v.is_array(*f, "history");
            for (size_t i = 0; ok && i < f->size(); i++) {
                ok = v.is_object((*f)[i], "history[" + std::to_string(i) + "]");
                d.history.push_back((*f)[i]);
            }
        }
    }
    if (!ok) {
        const auto issues = v.take_issues();
        why = issues.empty() ? "meta.json lacks required members" : issues.front().field + ": " + issues.front().message;
        return std::nullopt;
    }
    return d;
}

std::vector<uint8_t> Store::read_state(const std::string & id) const { return read_file(session_dir(id) / kStateFile); }

void Store::write_state(const std::string & id, std::span<const uint8_t> data) const {
    write_file_atomic(session_dir(id) / kStateFile, data);
}

void Store::remove_state(const std::string & id) const { remove_file_if_exists(session_dir(id) / kStateFile); }

namespace {
fs::path snapshot_path(const fs::path & dir, size_t held) { return dir / kSnapshotDir / (std::to_string(held) + ".bin"); }
}   // namespace

std::vector<uint8_t> Store::read_snapshot(const std::string & id, size_t held) const {
    return read_file(snapshot_path(session_dir(id), held));
}

void Store::write_snapshot(const std::string & id, size_t held, std::span<const uint8_t> data) const {
    make_directories(session_dir(id) / kSnapshotDir);
    write_file_atomic(snapshot_path(session_dir(id), held), data);
}

void Store::remove_snapshot(const std::string & id, size_t held) const { remove_file_if_exists(snapshot_path(session_dir(id), held)); }

std::vector<size_t> Store::list_snapshots(const std::string & id) const {
    std::vector<size_t> out;
    std::error_code ec;
    for (fs::directory_iterator it(session_dir(id) / kSnapshotDir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.size() > 4 && name.ends_with(".bin") && name.find_first_not_of("0123456789") == name.size() - 4) {
            out.push_back(size_t(std::stoull(name.substr(0, name.size() - 4))));
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

void Store::remove_session(const std::string & id) const {
    remove_tree(session_dir(id));
    fsync_dir(root_);
}

}   // namespace kv
