// render_probe.cpp - the composition of a prompt, on the vocabulary alone (no weights, no GPU).
//
//   kv-render-probe MODEL SESSION_META.json
//
// Renders the conversation and the tools of a session record with the server's own engine, and prints one
// JSON object: the token count of the whole prompt, of each message, of the tool block and of each tool, and
// the length of the common token prefix with variants of the same prompt (another system text, fewer tools,
// one more tool, another thinking effort). The record is read only.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>

#include "engine.h"
#include "llama_engine.h"
#include "reply_split.h"
#include "service.h"
#include "validate.h"

using namespace kv;

namespace {

size_t common_prefix(const std::vector<Token> & a, const std::vector<Token> & b) {
    return size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
}

std::vector<Message> views(const std::vector<Json> & raw) {
    std::vector<Message> out;
    for (const Json & m : raw) {
        out.push_back(message_view(m));
    }
    return out;
}

Json tools_without(const Json & tools, const std::set<std::string> & names) {
    Json out = Json::array();
    for (const Json & t : tools) {
        if (!names.count(t.value("name", std::string()))) {
            out.push_back(t);
        }
    }
    return out;
}

}   // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::cerr << "usage: kv-render-probe MODEL SESSION_META.json\n";
        return 2;
    }
    LlamaEngineConfig config;
    config.model_path = argv[1];
    config.vocab_only = true;
    const std::unique_ptr<Engine> engine = make_llama_engine(config);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const auto text_of = [&](const std::vector<Token> & t, size_t from, size_t to) {
        std::string s;
        for (size_t i = from; i < std::min(to, t.size()); i++) {
            s += token_text(*vocab, t[i], true);
        }
        return s;
    };

    std::ifstream in(argv[2]);
    const Json meta = Json::parse(in);
    const std::vector<Json> raw = meta["messages"].get<std::vector<Json>>();
    const std::vector<Message> all = views(raw);
    PromptOptions options = options_from(meta["options"]);
    const Json tools = options.tools;

    Json out;
    const std::vector<Token> full = engine->render_prompt(all, options, true).tokens;
    out["prompt_tokens"] = full.size();
    out["stored_tokens"] = meta["tokens"].size();
    out["tools"] = tools.size();
    out["tools_json_bytes"] = tools.dump().size();

    // no tools at all: what is not tools
    PromptOptions bare = options;
    bare.tools = Json::array();
    const std::vector<Token> no_tools = engine->render_prompt(all, bare, true).tokens;
    out["prompt_tokens_without_tools"] = no_tools.size();
    out["tool_tokens_by_difference"] = int64_t(full.size()) - int64_t(no_tools.size());
    out["prefix_with_no_tools_variant"] = common_prefix(full, no_tools);

    // the end of the tool block: the first system message is something else
    {
        std::vector<Message> probe{all[0]};
        probe[0].text = "x";
        probe[0].raw = Json{{"role", "system"}, {"content", "x"}};
        const std::vector<Token> t = engine->render_prompt(probe, options, false).tokens;
        const size_t b = common_prefix(full, t);
        out["tools_end"] = b;
        out["text_around_tools_end"] = text_of(full, b > 12 ? b - 12 : 0, b + 12);
        out["text_start"] = text_of(full, 0, 24);
    }

    // each message: where it ends in the rendering of the conversation up to it
    {
        Json ends = Json::array();
        size_t before = 0;
        for (size_t k = 1; k <= all.size() && k <= 4; k++) {
            const std::vector<Message> head(all.begin(), all.begin() + std::ptrdiff_t(k));
            const std::vector<Token> t = engine->render_prompt(head, options, false).tokens;
            const size_t end = common_prefix(full, t);
            ends.push_back(Json{{"message", k - 1}, {"role", name(all[k - 1].role)}, {"ends_at", end}, {"tokens", end - before}});
            before = end;
        }
        out["message_ends"] = ends;
    }

    // each tool: the common prefix with the prompt of the first k tools alone
    {
        Json per_tool = Json::array();
        size_t before = 0;
        for (size_t k = 1; k <= tools.size(); k++) {
            PromptOptions p = options;
            p.tools = Json::array();
            for (size_t i = 0; i < k; i++) {
                p.tools.push_back(tools[i]);
            }
            const std::vector<Token> t = engine->render_prompt({all[0]}, p, false).tokens;
            const size_t end = common_prefix(full, t);
            per_tool.push_back(Json::array({tools[k - 1].value("name", std::string()), end, end - before}));
            before = end;
        }
        out["tool_ends"] = per_tool;
    }

    // variants: the common prefix with the full prompt
    Json variants = Json::object();
    const auto add = [&](const std::string & label, const std::vector<Message> & messages, const PromptOptions & opts) {
        const std::vector<Token> t = engine->render_prompt(messages, opts, true).tokens;
        variants[label] = Json{{"tokens", t.size()}, {"common_prefix", common_prefix(full, t)}};
    };
    {
        std::vector<Message> m = all;
        std::string text = m[0].text;
        const size_t at = text.find("agt_");
        if (at != std::string::npos) {
            text.replace(at, 20, "agt_zzzzzzzzzzzzzzzz");
        }
        text.replace(0, std::min<size_t>(text.size(), 32), "You are the agent other-name (xx");
        m[0].text = text;
        m[0].raw["content"] = text;
        add("another_system_text_start", m, options);
        std::vector<Message> m2 = all;
        m2[0].text += "\nAn extra line at the end.";
        m2[0].raw["content"] = m2[0].text;
        add("system_text_extended_at_end", m2, options);
    }
    const std::set<std::string> sandbox{"bash", "edit", "list", "read", "write", "web_fetch", "web_search"};
    {
        PromptOptions p = options;
        p.tools = tools_without(tools, sandbox);
        add("without_sandbox_tools", all, p);
        const std::vector<Token> t = engine->render_prompt(all, p, true).tokens;
        Message x = all[0];
        x.text = "x";
        x.raw = Json{{"role", "system"}, {"content", "x"}};
        variants["without_sandbox_tools"]["tools_end"] = common_prefix(t, engine->render_prompt({x}, p, false).tokens);
    }
    {
        PromptOptions p = options;
        p.tools = tools_without(tools, {"web_search"});
        add("without_last_tool", all, p);
        p.tools = tools_without(tools, {"agent_answer"});
        add("without_first_tool", all, p);
        p = options;
        p.tools.push_back(Json{{"name", "zzz_new_tool"}, {"description", "A new tool."}, {"parameters", Json{{"type", "object"}, {"properties", Json::object()}}}});
        add("one_more_tool_at_end", all, p);
        p = options;
        p.effort = "low";
        add("effort_low", all, p);
        p.effort = "none";
        add("effort_none", all, p);
    }
    out["variants"] = variants;

    std::cout << out.dump(1) << "\n";
    llama_model_free(model);
    return 0;
}
