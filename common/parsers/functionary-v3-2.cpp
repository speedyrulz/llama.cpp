#include "parsers.h"

// Functionary v3.2 - uses recipient-based format: >>>recipient\n{content}
namespace {

struct functionary_v3_2_dialect final : common_chat_dialect {
    const char * name() const override { return "Functionary v3.2"; }

    common_chat_params init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_params functionary_v3_2_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs, {}, {}, {}, &data.prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.preserved_tokens  = {
        ">>>all",
    };

    auto has_tools         = inputs.tools.is_array() && !inputs.tools.empty();
    auto include_grammar   = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;
        data.generation_prompt = "<|start_header_id|>assistant<|end_header_id|>\n\n>>>all\n" + msg.render_content();
        data.prompt.append(data.generation_prompt);
    }

    data.parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        // Functionary v3.2 format:
        // - Normal content: >>>all\n{content}
        // - Tool calls: >>>function_name\n{json_args}
        // Generation prompt ends with ">>>" so model outputs recipient immediately

        // Build content parser for >>>all\n{content}
        // When no tools, content goes until end
        auto content_until_end  = p.literal("all\n") + p.content(p.rest());
        auto generation_prompt  = p.literal("<|start_header_id|>assistant<|end_header_id|>\n\n>>>");

        // If no tools or tool_choice is NONE, just parse content
        if (!has_tools || inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE) {
            // When no tools, just match the prefix and capture everything after
            return generation_prompt + content_until_end + p.end();
        }

        // Build tool call parsers for each available function
        auto tool_choice = p.choice();
        std::vector<std::string> tool_starts;
        foreach_function(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            const auto   schema   = common_chat_tool_parameters(function);

            // Tool format: >>>function_name\n{json_args}
            auto tool_parser = p.tool(
                p.tool_open(p.tool_name(p.literal(name)) + p.literal("\n")) +
                p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema))
            );

            tool_starts.push_back(">>>" + name + "\n");
            tool_choice |= p.rule("tool-" + std::to_string(tool_index), tool_parser);
        });

        // When tools are present, content stops before the next ">>>" that is followed by a tool name
        auto content_until_tool = p.literal("all\n") + p.content(p.until_one_of(tool_starts)) + p.literal(">>>");
        auto content_only = content_until_end;
        auto tools_only = p.trigger_rule("tools", inputs.parallel_tool_calls ?
            tool_choice + p.zero_or_more(p.literal(">>>") + tool_choice) : tool_choice);
        auto content_and_tools = content_until_tool + tools_only;

        auto ret = p.eps();
        if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
            ret = p.choice({ content_and_tools, tools_only }) + p.end();
        } else {
            ret = p.choice({ content_and_tools, content_only, tools_only }) + p.end();
        }
        return generation_prompt + ret;
    });

    if (include_grammar) {
        data.grammar_lazy = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO;

        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, data.grammar_lazy);
        });

        // Grammar trigger for when the model starts outputting a tool call. The grammar starts at the
        // tool name, so the group leaves out the ">>>"
        std::string names;
        foreach_function(inputs.tools, inputs.tool_choice, [&](size_t, const json & tool) {
            names += (names.empty() ? "" : "|") + regex_escape(tool.at("function").at("name").get<std::string>());
        });
        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN, ">>>((?:" + names + ")\\n)" }
        };
        if (!inputs.has_continuation()) {
            // The ">>>" of the first recipient is in the generation prompt, which the trigger does not see
            data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL, "((?:" + names + ")\\n)[\\s\\S]*" });
        }
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_functionary_v3_2(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // Functionary v3.2 - uses recipient-based format with >>>recipient\n{content}
    // Detection: template has ">>>all" for content and ">>>" prefix for tool calls
    if (src.find(">>>all") != std::string::npos && src.find(">>>${recipient}") != std::string::npos) {
        return std::make_unique<functionary_v3_2_dialect>();
    }
    return nullptr;
}
