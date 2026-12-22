#pragma once

// Speculative decoding with a separate drafter GGUF (DFlash family, MTP heads such as the Gemma 4
// assistant, or a small model with the same vocabulary). The drafter proposes a few tokens, the
// target checks them in one batch and keeps the longest prefix its own sampler agrees with, so
// the output is the target's alone. Text requests only; image requests keep the plain loop.

#include "llama_chat_handle.h"
#include "llama_chat_template.h"
#include "sampling.h"
#include "speculative.h"
#include <functional>
#include <string>
#include <vector>

namespace agora::chat {

struct Speculation {
    common_speculative_init_result_ptr init;  // owns the draft model and context
    llama_context * ctx_dft = nullptr;
    common_speculative * spec = nullptr;
    std::string path;
    std::string label;  // shown on the info card: "DFlash", "MTP" or "Draft model"
    int32_t n_max = 0;
    // The drafter's cache holds target features for history[begin, size()). Features depend only
    // on the tokens before them, so this stays valid while the target cache is swapped around.
    std::vector<llama_token> history;
    size_t begin = 0;
};

struct DraftStats {
    int32_t passes = 0;    // target verification batches
    int32_t drafted = 0;   // tokens proposed
    int32_t accepted = 0;  // proposed tokens the target kept
};

// Pairs the drafter at `path` with the loaded model, replacing any earlier one. Remakes the target
// context (so it can roll back rejected tokens), which drops its cache. Returns an empty string on
// success, or why the pair was refused; the model then runs as before.
std::string attach_draft(ChatHandle * handle, const std::string & path, int32_t n_max);

// Frees the drafter. With `remake_context`, the target context goes back to its plain form.
void detach_draft(ChatHandle * handle, bool remake_context);

// Call once the prompt cache has settled on its first `cached` tokens of `prompt`. Keeps the
// drafter's matching prefix, or clears it when it cannot continue from there. A cache covering
// the whole prompt is dropped, since the last prompt token is decoded with the first draft.
void begin_speculative(ChatHandle * handle, const std::vector<llama_token> & prompt, int32_t & cached);

// After the target decoded prompt tokens [off, off + n), passes their features to the drafter.
void feed_draft(ChatHandle * handle, const std::vector<llama_token> & prompt, int32_t off, int32_t n);

struct SpeculativeRun {
    const char * stop_reason = nullptr;
    std::string failure;
    int32_t generated = 0;
    DraftStats stats;
};

// Generates after a prefill of all prompt tokens but the last. `emit` streams one accepted token
// and returns false when the consumer stopped (it sets the failure itself).
void generate_speculative(
    ChatHandle * handle,
    common_sampler * sampler,
    const TemplateSamplingMetadata & metadata,
    const std::vector<llama_token> & prompt,
    int32_t generation_limit,
    float temperature,
    const std::function<bool(llama_token, const std::string &)> & emit,
    SpeculativeRun & run
);

} // namespace agora::chat
