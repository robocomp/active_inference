#pragma once
/*
 * llm_factory.h — `[LLM] backend` picks the chat client: "ollama" (default) or "anthropic".
 */
#include <memory>

#include <QString>

#include "claude_client.h"
#include "ollama_client.h"

namespace rc::chat
{

[[nodiscard]] inline std::unique_ptr<LlmClient> make_llm_client(const QString& backend, const OllamaConfig& ollama,
                                                                const ClaudeConfig& claude)
{
    if (backend == "anthropic") return std::make_unique<ClaudeClient>(claude);
    return std::make_unique<OllamaClient>(ollama);
}

}   // namespace rc::chat
