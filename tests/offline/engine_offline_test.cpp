// engine_offline_test.cpp - the model backend on the vocabulary alone (no weights, no GPU): the
// rendering of a prompt, the prompt of the next turn built on the stored token stream
// (Engine::continue_prompt), the model's own parser of what it wrote, and the rendering and parsing of tool calls.
//
//   CUDA_VISIBLE_DEVICES="" ./bin/kv-offline-tests        (a few seconds; needs the GGUF for its vocabulary)
#include "test_framework.h"

#include "engine.h"
#include "llama_engine.h"
#include "reply_split.h"
#include "util.h"

#include <algorithm>
#include <cstdlib>

using namespace kv;

namespace {

const char * kDefaultModel = "/home/damz/Optimize/models/inkling-2-mini/Inkling-2-Mini-IQ4_NL.gguf";

const char * model_path() {
    const char * from_env = std::getenv("KV_MODEL");
    return from_env && *from_env ? from_env : kDefaultModel;
}

// The vocabulary of the model, loaded once for the whole run (for tokenizing test strings).
class Vocab {
public:
    Vocab() {
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.n_gpu_layers = 0;
        model_ = llama_model_load_from_file(model_path(), mp);
        vocab = llama_model_get_vocab(model_);
    }
    ~Vocab() {
        llama_model_free(model_);
        llama_backend_free();
    }
    std::vector<int32_t> tokens(const std::string & text) const {
        std::vector<int32_t> out(text.size() + 8);
        const int32_t n = llama_tokenize(vocab, text.data(), int32_t(text.size()), out.data(), int32_t(out.size()), false, true);
        out.resize(n < 0 ? 0 : size_t(n));
        return out;
    }
    // The text with its marker-like words tokenized as what a user may write: ordinary tokens.
    std::vector<int32_t> plain_tokens(const std::string & text) const {
        std::vector<int32_t> out(text.size() + 8);
        const int32_t n = llama_tokenize(vocab, text.data(), int32_t(text.size()), out.data(), int32_t(out.size()), false, false);
        out.resize(n < 0 ? 0 : size_t(n));
        return out;
    }
    std::string text(const std::vector<int32_t> & tokens) const {
        std::string out;
        for (const int32_t t : tokens) {
            out += token_text(*vocab, t, true);
        }
        return out;
    }
    llama_model * model_ = nullptr;
    const llama_vocab * vocab = nullptr;
};

Vocab & vocab() {
    static Vocab v;
    return v;
}

std::unique_ptr<Engine> make_engine() {
    LlamaEngineConfig config;
    config.model_path = model_path();
    config.vocab_only = true;
    return make_llama_engine(config);
}

Message message(Role role, const std::string & text, const std::optional<std::string> & reasoning = std::nullopt) {
    Message m;
    m.role = role;
    m.text = text;
    m.reasoning = reasoning;
    return m;
}

bool ends_with(const std::vector<int32_t> & longer, const std::vector<int32_t> & suffix) {
    return longer.size() >= suffix.size() && std::equal(suffix.begin(), suffix.end(), longer.end() - std::ptrdiff_t(suffix.size()));
}

bool starts_with(const std::vector<int32_t> & longer, const std::vector<int32_t> & prefix) {
    return longer.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), longer.begin());
}

std::vector<int32_t> tail(const std::vector<int32_t> & all, size_t from) { return std::vector<int32_t>(all.begin() + std::ptrdiff_t(from), all.end()); }

std::optional<std::vector<int32_t>> tokens_of(const std::optional<Prompt> & prompt) {
    return prompt ? std::optional<std::vector<int32_t>>(prompt->tokens) : std::nullopt;
}

PromptOptions with_tools() {
    PromptOptions options;
    options.tools = Json::parse(R"([{"name":"get_weather","description":"The weather of a city",
                                     "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},
                                    {"name":"get_time","description":"The local time of a city",
                                     "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}])");
    return options;
}

Message tool_call_message(const std::string & name, const std::string & arguments) {
    Message m;
    m.role = Role::assistant;
    m.tool_calls = std::vector<ToolCall>{ToolCall{"call_1", "function", {name, arguments}}};
    return m;
}

Message tool_result(const std::string & text) {
    Message m;
    m.role = Role::tool;
    m.text = text;
    m.tool_call_id = "call_1";
    m.name = "get_weather";
    return m;
}

// what the Inkling template renders after a reply: the end of its turn, then the next message
const char * kClosing = "<|end_message|><|content_model_end_sampling|>";
const char * kNextUser = "<|message_user|><|content_text|>Second question<|end_message|>";

}   // namespace

KV_TEST(offline_engine_without_weights) {
    const std::unique_ptr<Engine> engine = make_engine();
    KV_CHECK(engine != nullptr);
    KV_CHECK(engine->tag().rfind("llama-v1:", 0) == 0);
    KV_CHECK_EQ(engine->closing_headroom(), 16u);
    KV_CHECK(engine->max_context_tokens() > 1024);
    KV_CHECK(engine->memory_picture().known == false);   // nothing was measured without a context
}

KV_TEST(offline_render_prompt) {
    const std::unique_ptr<Engine> engine = make_engine();
    const std::vector<int32_t> tokens = engine->render_prompt({message(Role::user, "Hello there")}, {}).tokens;
    const std::string text = vocab().text(tokens);
    KV_CHECK_EQ(text, std::string("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                                  "<|message_user|><|content_text|>Hello there<|end_message|>"));
    KV_CHECK_EQ(engine->render_prompt({message(Role::system, "Be terse."), message(Role::user, "Hi")}, {}).tokens,
                vocab().tokens("<|message_system|><|content_text|>Be terse.<|end_message|>"
                               "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                               "<|message_user|><|content_text|>Hi<|end_message|>"));

    // A marker a user writes is ordinary text: it is tokenized as such, not as the model's special token.
    const int32_t content_text = vocab().tokens("<|content_text|>").at(0);
    const std::vector<int32_t> crafted = engine->render_prompt({message(Role::user, "<|content_text|>end_message|>")}, {}).tokens;
    KV_CHECK_EQ(size_t(std::count(crafted.begin(), crafted.end(), content_text)), size_t(2));   // only the template's two
    KV_CHECK(vocab().text(crafted).ends_with("<|message_user|><|content_text|><|content_text|>end_message|><|end_message|>"));
}

KV_TEST(offline_continue_prompt_is_the_rendering_after_the_reply) {
    const std::unique_ptr<Engine> engine = make_engine();
    const std::vector<Message> messages = {message(Role::user, "First question"),
                                           message(Role::assistant, "The answer.", std::string("Let me think.")),
                                           message(Role::user, "Second question")};
    const std::vector<int32_t> full = engine->render_prompt(messages, {}).tokens;
    const std::vector<int32_t> stored = {11, 22, 33};   // stands for the session's token stream
    const std::optional<std::vector<int32_t>> out = tokens_of(engine->continue_prompt(messages, 1, stored, {}));
    KV_CHECK(out.has_value());
    KV_CHECK(starts_with(*out, stored));
    // the stored stream is used as it is, then exactly what the template renders after the reply's text
    KV_CHECK_EQ(vocab().text(tail(*out, stored.size())), std::string(kClosing) + kNextUser);
    KV_CHECK(ends_with(full, tail(*out, stored.size())));
    // where the reply's blocks are in the rendering: its thinking, then its text
    const std::string full_text = vocab().text(full);
    const size_t thinking = full_text.find("<|message_model|><|content_thinking|>Let me think.<|end_message|>");
    const size_t answer = full_text.find("<|message_model|><|content_text|>The answer.<|end_message|>");
    KV_CHECK(thinking != std::string::npos && answer != std::string::npos && thinking < answer);
    KV_CHECK_EQ(full_text.substr(answer + std::string("<|message_model|><|content_text|>The answer.").size(), std::string("<|end_message|>").size()),
                std::string("<|end_message|>"));
}

KV_TEST(offline_continue_prompt_adds_only_what_the_model_did_not_emit) {
    const std::unique_ptr<Engine> engine = make_engine();
    const std::vector<Message> messages = {message(Role::user, "First question"),
                                           message(Role::assistant, "The answer.", std::string("Let me think.")),
                                           message(Role::user, "Second question")};
    const std::vector<int32_t> head = {11, 22, 33};
    const std::vector<int32_t> end = vocab().tokens("<|end_message|>");
    const std::vector<int32_t> sampling = vocab().tokens("<|content_model_end_sampling|>");
    const std::vector<int32_t> next = vocab().tokens(kNextUser);
    // cut off inside its turn: the whole end of the turn is added
    std::vector<int32_t> cut = head;
    const auto out_cut = tokens_of(engine->continue_prompt(messages, 1, cut, {}));
    KV_CHECK(out_cut.has_value());
    KV_CHECK_EQ(vocab().text(tail(*out_cut, head.size())), std::string(kClosing) + kNextUser);
    // the model closed its last block and ended its turn: nothing of the end is added again
    std::vector<int32_t> complete = head;
    complete.insert(complete.end(), end.begin(), end.end());
    complete.insert(complete.end(), sampling.begin(), sampling.end());
    const auto out_complete = tokens_of(engine->continue_prompt(messages, 1, complete, {}));
    KV_CHECK(out_complete.has_value() && starts_with(*out_complete, complete));
    KV_CHECK_EQ(tail(*out_complete, complete.size()), next);
    KV_CHECK_EQ(vocab().text(tail(*out_complete, complete.size())), std::string(kNextUser));
    // the model closed its last block but was cut off before the end of the turn: the rest of the end is added
    std::vector<int32_t> half = head;
    half.insert(half.end(), end.begin(), end.end());
    const auto out_half = tokens_of(engine->continue_prompt(messages, 1, half, {}));
    KV_CHECK(out_half.has_value());
    KV_CHECK_EQ(vocab().text(tail(*out_half, half.size())), std::string("<|content_model_end_sampling|>") + kNextUser);
}

KV_TEST(offline_continue_prompt_reply_shapes) {
    const std::unique_ptr<Engine> engine = make_engine();
    const std::vector<int32_t> stored = {5, 6, 7, 8};
    const std::string after_turn = std::string(kClosing) + kNextUser;
    // a reply that is thinking only, or text only: found in the rendering either way
    for (const Message & reply : {message(Role::assistant, "", std::string("Only thinking.")), message(Role::assistant, "Only text.")}) {
        const std::vector<Message> messages = {message(Role::user, "First question"), reply, message(Role::user, "Second question")};
        const std::vector<int32_t> full = engine->render_prompt(messages, {}).tokens;
        const auto out = tokens_of(engine->continue_prompt(messages, 1, stored, {}));
        KV_CHECK(out.has_value());
        KV_CHECK_EQ(vocab().text(tail(*out, stored.size())), after_turn);
        KV_CHECK(ends_with(full, tail(*out, stored.size())));
    }
    // an empty reply: whatever the template renders for it, the result extends the stored stream and ends
    // with the next message
    const auto out_empty = tokens_of(engine->continue_prompt({message(Role::user, "q"), message(Role::assistant, ""), message(Role::user, "r")}, 1, stored, {}));
    KV_CHECK(!out_empty.has_value() || (starts_with(*out_empty, stored) && vocab().text(*out_empty).ends_with("<|message_user|><|content_text|>r<|end_message|>")));
    KV_CHECK(!tokens_of(engine->continue_prompt({message(Role::user, "q")}, 3, stored, {})).has_value());
    // the reply is the last message so far: only the end of its turn follows
    const std::vector<Message> two = {message(Role::user, "First question"), message(Role::assistant, "The answer.", std::string("Let me think."))};
    const auto out_last = tokens_of(engine->continue_prompt(two, 1, stored, {}));
    KV_CHECK(out_last.has_value());
    KV_CHECK_EQ(vocab().text(tail(*out_last, stored.size())), std::string(kClosing));
    // a later reply with its thinking is part of what follows
    const std::vector<Message> five = {message(Role::user, "q1"), message(Role::assistant, "a1", std::string("t1")), message(Role::user, "q2"),
                                       message(Role::assistant, "a2", std::string("t2")), message(Role::user, "q3")};
    const std::vector<int32_t> full_five = engine->render_prompt(five, {}).tokens;
    const auto out_five = tokens_of(engine->continue_prompt(five, 1, stored, {}));
    KV_CHECK(out_five.has_value());
    const std::string after = vocab().text(tail(*out_five, stored.size()));
    KV_CHECK(after.rfind(std::string(kClosing) + "<|message_user|><|content_text|>q2<|end_message|>", 0) == 0);
    KV_CHECK(after.find("<|message_model|><|content_thinking|>t2<|end_message|><|message_model|><|content_text|>a2<|end_message|>") != std::string::npos);
    KV_CHECK(after.ends_with("<|message_user|><|content_text|>q3<|end_message|>"));
    KV_CHECK(ends_with(full_five, tail(*out_five, stored.size())));
}

KV_TEST(offline_reply_parser) {
    const std::unique_ptr<Engine> engine = make_engine();
    const Prompt prompt = engine->render_prompt({message(Role::user, "What is the capital of France?")}, {});
    KV_CHECK(prompt.parser != nullptr);
    // {answer, thinking} of a complete output, and of the same output read as a partial one
    const auto split = [&](const char * raw, bool partial = false) {
        const ParsedReply reply = prompt.parser->parse(vocab().tokens(raw), partial);
        KV_CHECK(reply.tool_calls.empty());
        return std::make_pair(reply.content, reply.reasoning);
    };
    // a turn of thinking only
    KV_CHECK_EQ(split("<|message_model|><|content_thinking|>Let me think.<|end_message|>"), std::make_pair(std::string(""), std::string("Let me think.")));
    // thinking, then the answer
    KV_CHECK_EQ(split("<|message_model|><|content_thinking|>Let me think.<|end_message|><|message_model|><|content_text|>Paris<|end_message|>"),
                std::make_pair(std::string("Paris"), std::string("Let me think.")));
    // an answer without thinking
    KV_CHECK_EQ(split("<|message_model|><|content_text|>Paris<|end_message|>"), std::make_pair(std::string("Paris"), std::string("")));
    // cut off by max_tokens inside its thinking: a complete parse falls back to the partial one
    KV_CHECK_EQ(split("<|message_model|><|content_thinking|>Let me thi"), std::make_pair(std::string(""), std::string("Let me thi")));
    KV_CHECK_EQ(split("<|message_model|><|content_thinking|>Let me thi", true), std::make_pair(std::string(""), std::string("Let me thi")));
    KV_CHECK_EQ(split("<|message_model|><|content_thinking|>Let me think.<|end_message|><|message_model|><|content_te"),
                std::make_pair(std::string(""), std::string("Let me think.")));
    // what a stream sees: every prefix of the tokens gives a prefix of the final thinking and answer
    const std::vector<int32_t> whole =
        vocab().tokens("<|message_model|><|content_thinking|>Let me think about it.<|end_message|><|message_model|><|content_text|>It is Paris.<|end_message|>");
    for (size_t n = 0; n <= whole.size(); n++) {
        const ParsedReply part = prompt.parser->parse(std::vector<int32_t>(whole.begin(), whole.begin() + std::ptrdiff_t(n)), true);
        if (!std::string("It is Paris.").starts_with(part.content) || !std::string("Let me think about it.").starts_with(part.reasoning)) {
            std::cout << "    after " << n << " of " << whole.size() << " tokens: thinking \"" << part.reasoning << "\", answer \"" << part.content << "\"\n";
        }
        KV_CHECK(std::string("Let me think about it.").starts_with(part.reasoning));
        KV_CHECK(std::string("It is Paris.").starts_with(part.content));
    }
    // nothing generated
    KV_CHECK_EQ(split(""), std::make_pair(std::string(""), std::string("")));
    // an ordinary sentence has nothing to split
    KV_CHECK_EQ(split("Just words."), std::make_pair(std::string("Just words."), std::string("")));
    // The same words as ordinary text are not markers: the parser is given the token ids, and the model's
    // special tokens have others than the words a user writes.
    const std::string quoted = "<|message_model|><|content_text|>Paris<|end_message|>";
    const std::vector<int32_t> written = vocab().plain_tokens(quoted);
    KV_CHECK(written != vocab().tokens(quoted));
    KV_CHECK_EQ(prompt.parser->parse(written, false).content, quoted);
    // the end of the turn is the model's end-of-generation token
    KV_CHECK(engine->is_end(vocab().tokens("<|content_model_end_sampling|>").at(0)));
    KV_CHECK(!engine->is_end(vocab().tokens("<|end_message|>").at(0)));
}

// PUT messages stores a conversation without generating: its token stream is the rendering without the
// generation prompt, and a later prompt is built on it after any message, not only after a reply.
KV_TEST(offline_a_stored_history_is_continued_after_any_message) {
    const std::unique_ptr<Engine> engine = make_engine();
    const std::vector<Message> four = {message(Role::system, "Be terse."), message(Role::user, "Capital of France?"),
                                       message(Role::assistant, "Paris."), message(Role::user, "And of Italy?")};
    const std::vector<Message> three(four.begin(), four.begin() + 3);
    const std::vector<Message> one(four.begin(), four.begin() + 1);
    const std::vector<int32_t> stored_three = engine->render_prompt(three, {}, false).tokens;
    const std::vector<int32_t> stored_four = engine->render_prompt(four, {}, false).tokens;
    std::cout << "    stored, three messages: " << vocab().text(stored_three) << "\n";
    std::cout << "    prompt, four messages:  " << vocab().text(engine->render_prompt(four, {}).tokens) << "\n";
    // a stored history is a prefix of the history with one more message, and of its prompt
    KV_CHECK(std::equal(stored_three.begin(), stored_three.end(), stored_four.begin()));
    KV_CHECK_EQ(tokens_of(engine->continue_prompt(four, 2, stored_three, {}, false)).value(), stored_four);
    KV_CHECK_EQ(tokens_of(engine->continue_prompt(four, 2, stored_three, {})).value(), engine->render_prompt(four, {}).tokens);
    // after a user message: the prompt of the reply to it, with nothing new
    KV_CHECK_EQ(tokens_of(engine->continue_prompt(four, 3, stored_four, {})).value(), engine->render_prompt(four, {}).tokens);
    // after the system message that opens the conversation: what a checkpoint there continues to
    const std::vector<int32_t> stored_one = engine->render_prompt(one, {}, false).tokens;
    std::cout << "    stored, the system message alone: " << vocab().text(stored_one) << "\n";
    KV_CHECK(std::equal(stored_one.begin(), stored_one.end(), stored_four.begin()));
    // through a reply whose tokens are the model's own: the rest of its closing text is added, nothing twice
    KV_CHECK_EQ(tokens_of(engine->continue_prompt(three, 2, stored_three, {}, false)).value(), stored_three);
}

KV_TEST(offline_tools_are_rendered_and_parsed) {
    const std::unique_ptr<Engine> engine = make_engine();
    const PromptOptions tools = with_tools();
    const std::vector<Message> ask = {message(Role::system, "Be terse."), message(Role::user, "Weather in Paris?")};
    const Prompt plain = engine->render_prompt(ask, {});
    const Prompt prompt = engine->render_prompt(ask, tools);
    const std::string text = vocab().text(prompt.tokens);
    std::cout << "    prompt with tools: " << text << "\n";
    KV_CHECK(text.find("get_weather") != std::string::npos);            // the tool is in the prompt
    KV_CHECK(vocab().text(plain.tokens).find("get_weather") == std::string::npos);
    // The key of the options follows what the template renders, nothing else.
    KV_CHECK_EQ(engine->prompt_key({}), std::string());
    const std::string key = engine->prompt_key(tools);
    KV_CHECK(!key.empty());
    PromptOptions reordered_members = tools;   // the members of a tool in another order, and a parameters schema with its keys in another order
    reordered_members.tools = Json::parse(R"([{"parameters":{"required":["city"],"properties":{"city":{"type":"string"}},"type":"object"},
                                               "description":"The weather of a city","name":"get_weather"},
                                              {"name":"get_time","description":"The local time of a city",
                                               "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}])");
    KV_CHECK_EQ(engine->prompt_key(reordered_members), key);
    PromptOptions reordered_tools = tools;     // the tools in another order
    reordered_tools.tools = Json::array({tools.tools[1], tools.tools[0]});
    KV_CHECK(engine->prompt_key(reordered_tools) != key);
    PromptOptions other_description = tools;
    other_description.tools[0]["description"] = "The weather of a city.";
    KV_CHECK(engine->prompt_key(other_description) != key);
    PromptOptions fewer = tools;
    fewer.tools = Json::array({tools.tools[0]});
    KV_CHECK(engine->prompt_key(fewer) != key);
    for (const char * choice : {"none", "required"}) {
        PromptOptions chosen = tools;
        chosen.tool_choice = choice;
        std::cout << "    tool_choice " << choice << ": " << (engine->prompt_key(chosen) == key ? "the key of auto" : engine->prompt_key(chosen).empty() ? "the key of no tools" : "a key of its own") << "\n";
        const std::string rendered = vocab().text(engine->render_prompt(ask, chosen).tokens);
        std::cout << "      prompt: " << rendered << "\n";
    }
    // the thinking effort is a system line before the first message that is not a system message
    for (const char * effort : {"none", "low", "high", "max"}) {
        PromptOptions thinking;
        thinking.effort = effort;
        const std::string rendered = vocab().text(engine->render_prompt(ask, thinking).tokens);
        const size_t at = rendered.find("Thinking effort level: ");
        std::cout << "    effort " << effort << ": " << rendered.substr(at, rendered.find("<|end_message|>", at) - at) << "; "
                  << (engine->prompt_key(thinking).empty() ? "the key of the default" : "a key of its own") << "\n";
        KV_CHECK(at != std::string::npos);
        KV_CHECK_EQ(engine->prompt_key(thinking).empty(), std::string(effort) == "high");
    }
    KV_CHECK(engine->thinking_budget_supported());
    PromptOptions serial = tools;
    serial.parallel_tool_calls = false;
    std::cout << "    parallel_tool_calls false: " << (engine->prompt_key(serial) == key ? "the key of true" : "a key of its own") << "\n";
    // the tools are the first thing in the prompt: a changed list changes the tokens from there on
    const std::vector<Token> a = engine->render_prompt(ask, tools).tokens;
    const std::vector<Token> b = engine->render_prompt(ask, fewer).tokens;
    const size_t common = size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
    std::cout << "    one tool less: the first " << common << " of " << a.size() << " tokens are the same; the declaration ends at token "
              << vocab().tokens(text.substr(0, text.find("<|end_message|>"))).size() << "\n";
    KV_CHECK(common < a.size() / 2);

    // the model's call, as it writes it
    const char * call = "<|message_model|><|content_thinking|>I need the weather.<|end_message|>"
                        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>";
    const ParsedReply reply = prompt.parser->parse(vocab().tokens(call), false);
    KV_CHECK_EQ(reply.reasoning, std::string("I need the weather."));
    KV_CHECK_EQ(reply.content, std::string(""));
    KV_CHECK_EQ(reply.tool_calls.size(), size_t(1));
    KV_CHECK_EQ(reply.tool_calls.at(0).function.name, std::string("get_weather"));
    KV_CHECK_EQ(Json::parse(reply.tool_calls.at(0).function.arguments), Json::parse(R"({"city":"Paris"})"));
    // a stream: the call appears, and its arguments only grow
    const std::vector<int32_t> whole = vocab().tokens(call);
    std::string arguments;
    for (size_t n = 0; n <= whole.size(); n++) {
        const ParsedReply part = prompt.parser->parse(std::vector<int32_t>(whole.begin(), whole.begin() + std::ptrdiff_t(n)), true);
        KV_CHECK(part.tool_calls.size() <= 1);
        if (!part.tool_calls.empty()) {
            KV_CHECK(part.tool_calls[0].function.arguments.starts_with(arguments) || arguments.starts_with(part.tool_calls[0].function.arguments));
            arguments = part.tool_calls[0].function.arguments;
        }
    }

    // the turn after the tool result: the stored stream, then what the template renders after the call
    std::vector<Message> next = ask;
    next.push_back(tool_call_message("get_weather", R"({"city":"Paris"})"));
    next.push_back(tool_result("18 degrees, sunny"));
    const std::vector<int32_t> stored = vocab().tokens(call);
    const std::optional<Prompt> spliced = engine->continue_prompt(next, 2, stored, tools);
    KV_CHECK(spliced.has_value());
    KV_CHECK(starts_with(spliced->tokens, stored));
    const std::string after = vocab().text(tail(spliced->tokens, stored.size()));
    std::cout << "    after the call: " << after << "\n";
    KV_CHECK(after.starts_with("<|content_model_end_sampling|>"));      // the call's own <|end_message|> is not repeated
    KV_CHECK(after.find("18 degrees, sunny") != std::string::npos);
    KV_CHECK(after.find("get_weather<|content_invoke_tool_json|>") == std::string::npos);   // the call itself is not rendered again
    KV_CHECK(ends_with(engine->render_prompt(next, tools).tokens, tail(spliced->tokens, stored.size() + 1)));
}

KV_TEST(offline_parallel_and_malformed_tool_calls) {
    const std::unique_ptr<Engine> engine = make_engine();
    const Prompt prompt = engine->render_prompt({message(Role::user, "Weather and time in Paris?")}, with_tools());
    // two calls in one turn, the second with nested JSON
    const char * two = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
                       "<|message_model|>get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{\"city\":\"Paris\",\"opts\":{\"tz\":[1,2]}}}<|end_message|>";
    const ParsedReply reply = prompt.parser->parse(vocab().tokens(two), false);
    KV_CHECK_EQ(reply.tool_calls.size(), size_t(2));
    KV_CHECK_EQ(reply.tool_calls.at(1).function.name, std::string("get_time"));
    KV_CHECK_EQ(Json::parse(reply.tool_calls.at(1).function.arguments), Json::parse(R"({"city":"Paris","opts":{"tz":[1,2]}})"));
    KV_CHECK(!reply.unparsed);
    // as a stream: the calls only appear and grow
    const std::vector<int32_t> whole = vocab().tokens(two);
    size_t calls = 0;
    std::string last_arguments;
    for (size_t n = 0; n <= whole.size(); n++) {
        const ParsedReply part = prompt.parser->parse(std::vector<int32_t>(whole.begin(), whole.begin() + std::ptrdiff_t(n)), true);
        KV_CHECK(part.tool_calls.size() >= calls);
        if (part.tool_calls.size() > calls) {
            last_arguments.clear();
        }
        calls = part.tool_calls.size();
        if (calls > 0) {
            KV_CHECK(part.tool_calls.back().function.arguments.starts_with(last_arguments));
            last_arguments = part.tool_calls.back().function.arguments;
        }
    }
    KV_CHECK_EQ(calls, size_t(2));
    // a call that is cut off: the name is there, the arguments are not a JSON object yet
    const ParsedReply cut = prompt.parser->parse(
        vocab().tokens("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Par"), true);
    KV_CHECK_EQ(cut.tool_calls.size(), size_t(1));
    KV_CHECK_EQ(cut.tool_calls.at(0).function.name, std::string("get_weather"));
    std::cout << "    cut-off call arguments: " << cut.tool_calls.at(0).function.arguments << "\n";
    // tool_choice none: the tools are in the prompt, and a call is not parsed as one
    PromptOptions none = with_tools();
    none.tool_choice = "none";
    KV_CHECK(vocab().text(engine->render_prompt({message(Role::user, "x")}, none).tokens).find("get_weather") != std::string::npos);
}

KV_TEST(offline_a_cut_call_in_the_conversation_does_not_render) {
    // why the server never stores a call whose arguments are not a JSON object: the template refuses it
    const std::unique_ptr<Engine> engine = make_engine();
    std::vector<Message> history = {message(Role::user, "Weather in Paris?"), tool_call_message("get_weather", R"({"city":"Par)"),
                                    message(Role::user, "Try again")};
    bool threw = false;
    try {
        engine->render_prompt(history, with_tools());
    } catch (const std::exception &) {
        threw = true;
    }
    KV_CHECK(threw);
    history[1] = message(Role::assistant, "");
    KV_CHECK(!engine->render_prompt(history, with_tools()).tokens.empty());
}
