#include "llama_chat_speculative.h"
#include "llama_chat_generation.h"
#include "llama_chat_log.h"
#include "common.h"
#include "gguf.h"
#include <algorithm>
#include <numeric>

namespace agora::chat {

static bool abort_callback(void * data) {
    return static_cast<ChatHandle *>(data)->cancelled.load(std::memory_order_relaxed);
}

static std::string gguf_architecture(const std::string & path) {
    gguf_init_params params{/*no_alloc =*/ true, /*ctx =*/ nullptr};
    gguf_context * gguf = gguf_init_from_file(path.c_str(), params);
    if (!gguf) return {};
    std::string arch;
    const int64_t key = gguf_find_key(gguf, "general.architecture");
    if (key >= 0 && gguf_get_kv_type(gguf, key) == GGUF_TYPE_STRING) arch = gguf_get_val_str(gguf, key);
    gguf_free(gguf);
    return arch;
}

// Makes the target context afresh from `cparams`, falling back to the plain parameters the model
// was loaded with. The KV cache and every RAM checkpoint of the old context go with it.
static bool remake_context(ChatHandle * handle, const llama_context_params & cparams) {
    if (handle->ctx) llama_free(handle->ctx);
    handle->ctx = llama_init_from_model(handle->model, cparams);
    if (!handle->ctx) handle->ctx = llama_init_from_model(handle->model, handle->ctx_params);
    handle->decoded_tokens.clear();
    handle->memory_prefix = {};
    handle->memory_turns.clear();
    if (!handle->ctx) return false;
    llama_set_abort_callback(handle->ctx, abort_callback, handle);
    // Disk snapshots of a context that keeps rollback states are kept apart from plain ones.
    std::string kv_type = ggml_type_name(handle->ctx_params.type_k);
    const uint32_t n_rs = llama_n_rs_seq(handle->ctx);
    if (n_rs > 0) kv_type += "+rs" + std::to_string(n_rs);
    handle->kv_type = kv_type;
    return true;
}

void detach_draft(ChatHandle * handle, bool remake_context_now) {
    Speculation * speculation = handle->speculation;
    if (!speculation) return;
    handle->speculation = nullptr;
    // The drafter's implementation unhooks itself from both contexts, so it goes first.
    if (speculation->spec) common_speculative_free(speculation->spec);
    speculation->init.reset();
    delete speculation;
    if (remake_context_now && handle->model) {
        if (!remake_context(handle, handle->ctx_params)) LOGE("Failed to remake the chat context");
    }
}

std::string attach_draft(ChatHandle * handle, const std::string & path, int32_t n_max) {
    detach_draft(handle, false);
    if (!handle->model || n_max < 1) return "no model";

    std::vector<common_speculative_type> types = common_speculative_types_from_gguf(path);
    const std::string arch = gguf_architecture(path);
    if (arch.empty()) return "drafter unreadable";
    if (types.empty()) {
        types = { arch == "gemma4-assistant"
            ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP
            : COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    }
    const common_speculative_type type = types.front();

    // Rejected draft tokens are rolled back; hybrid and recurrent models need this many states.
    llama_context_params cparams = handle->ctx_params;
    cparams.n_rs_seq = static_cast<uint32_t>(n_max);
    if (!remake_context(handle, cparams)) return "context failed";

    common_params params;
    params.n_ctx = static_cast<int32_t>(llama_n_ctx(handle->ctx));
    params.n_batch = static_cast<int32_t>(llama_n_batch(handle->ctx));
    params.n_ubatch = static_cast<int32_t>(llama_n_ubatch(handle->ctx));
    params.n_parallel = 1;
    params.cpuparams.n_threads = cparams.n_threads;
    params.cpuparams_batch.n_threads = cparams.n_threads_batch;
    params.speculative.types = types;
    params.speculative.draft.n_max = n_max;
    params.speculative.draft.mparams.path = path;
    // The drafter runs where the model runs. An empty list would mean every device.
    params.speculative.draft.devices = handle->device
        ? std::vector<ggml_backend_dev_t>{handle->device, nullptr}
        : std::vector<ggml_backend_dev_t>{nullptr};
    params.speculative.draft.n_gpu_layers = handle->device ? 999 : 0;

    auto * speculation = new Speculation();
    speculation->path = path;
    speculation->n_max = n_max;
    const auto refuse = [&](const char * reason) {
        if (speculation->spec) common_speculative_free(speculation->spec);
        speculation->init.reset();
        delete speculation;
        remake_context(handle, handle->ctx_params);
        LOGE("Drafter refused: %s", reason);
        return std::string(reason);
    };

    common_params params_dft = common_base_params_to_speculative(params);
    try {
        speculation->init = common_speculative_init_from_params(params_dft, handle->model, handle->ctx);
    } catch (const std::exception & error) {
        LOGE("Drafter load failed: %s", error.what());
        return refuse("drafter failed to load");
    }
    speculation->ctx_dft = speculation->init->context();
    llama_model * model_dft = speculation->init->model();
    if (!speculation->ctx_dft || !model_dft) return refuse("drafter does not fit this model");
    if (!common_speculative_are_compatible(handle->model, model_dft)) return refuse("vocabulary differs");
    if (type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP &&
        llama_model_n_embd_nextn(model_dft) != llama_model_n_embd_nextn(handle->model)) {
        return refuse("drafter is for another model");
    }

    // Both contexts must drop rejected tokens in place; whole-state checkpoints are not supported.
    const common_context_seq_rm_type rm_tgt = common_context_can_seq_rm(handle->ctx);
    if (rm_tgt == COMMON_CONTEXT_SEQ_RM_TYPE_NO || rm_tgt == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
        return refuse("model cannot roll back");
    }

    params.speculative.draft.ctx_tgt = handle->ctx;
    params.speculative.draft.ctx_dft = speculation->ctx_dft;
    try {
        speculation->spec = common_speculative_init(params.speculative, 1);
    } catch (const std::exception & error) {
        LOGE("Speculative init failed: %s", error.what());
    }
    if (!speculation->spec) return refuse("speculative decoding unavailable");

    const common_context_seq_rm_type rm_dft = common_context_can_seq_rm(speculation->ctx_dft);
    if (rm_dft == COMMON_CONTEXT_SEQ_RM_TYPE_NO || rm_dft == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
        return refuse("drafter cannot roll back");
    }
    llama_memory_clear(llama_get_memory(speculation->ctx_dft), true);
    llama_memory_clear(llama_get_memory(handle->ctx), true);

    speculation->n_max = std::min(n_max, common_speculative_n_max(speculation->spec));
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            speculation->label = "DFlash";
            break;
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            speculation->label = "MTP";
            break;
        default:
            speculation->label = "Draft model";
    }
    handle->speculation = speculation;
    LOGD("Drafter attached: type=%s, n_max=%d, rollback=%s, kv=%s",
         common_speculative_type_to_str(type).c_str(), speculation->n_max,
         rm_tgt == COMMON_CONTEXT_SEQ_RM_TYPE_RS ? "states" : "trim", handle->kv_type.c_str());
    return {};
}

static void clear_draft(Speculation * speculation, const std::vector<llama_token> & prompt, size_t from) {
    llama_memory_seq_rm(llama_get_memory(speculation->ctx_dft), 0, -1, -1);
    speculation->history.assign(prompt.begin(), prompt.begin() + from);
    speculation->begin = from;
}

void begin_speculative(ChatHandle * handle, const std::vector<llama_token> & prompt, int32_t & cached) {
    Speculation * speculation = handle->speculation;
    if (!speculation) return;
    if (cached >= static_cast<int32_t>(prompt.size())) {
        llama_memory_clear(llama_get_memory(handle->ctx), true);
        handle->decoded_tokens.clear();
        cached = 0;
    }
    const size_t target = static_cast<size_t>(std::max(0, cached));
    auto & history = speculation->history;
    size_t common = 0;
    const size_t comparable = std::min(history.size(), prompt.size());
    while (common < comparable && history[common] == prompt[common]) common++;
    const size_t keep = std::min(common, target);
    if (keep == target && keep >= speculation->begin &&
        llama_memory_seq_rm(llama_get_memory(speculation->ctx_dft), 0, static_cast<llama_pos>(keep), -1)) {
        history.resize(keep);
        return;
    }
    // A restored prefix the drafter never saw: it starts over from there and drafts with less
    // context until the conversation moves on.
    LOGD("Drafter context restarts at %zu tokens (had %zu matching)", target, keep);
    clear_draft(speculation, prompt, target);
}

void feed_draft(ChatHandle * handle, const std::vector<llama_token> & prompt, int32_t off, int32_t n) {
    Speculation * speculation = handle->speculation;
    if (!speculation) return;
    // The drafter reads the features of the target's last decode, row by row of this batch.
    common_batch batch(handle->ctx);
    for (int32_t i = 0; i < n; ++i) batch.add(prompt[off + i], off + i, 0, false);
    if (speculation->history.size() == static_cast<size_t>(off) &&
        common_speculative_process(speculation->spec, batch)) {
        speculation->history.insert(speculation->history.end(), prompt.begin() + off, prompt.begin() + off + n);
    } else {
        LOGE("Drafter lost the prompt at %d tokens", off);
        clear_draft(speculation, prompt, static_cast<size_t>(off + n));
    }
}

void generate_speculative(
    ChatHandle * handle,
    common_sampler * sampler,
    const TemplateSamplingMetadata & metadata,
    const std::vector<llama_token> & prompt,
    int32_t generation_limit,
    float temperature,
    const std::function<bool(llama_token, const std::string &)> & emit,
    SpeculativeRun & run
) {
    Speculation * speculation = handle->speculation;
    llama_context * ctx = handle->ctx;
    llama_memory_t memory = llama_get_memory(ctx);
    llama_memory_t memory_dft = llama_get_memory(speculation->ctx_dft);
    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(ctx));
    int32_t n_past = static_cast<int32_t>(prompt.size()) - 1;
    llama_token id_last = prompt.back();
    // The drafter follows only while its features line up with the target's positions.
    bool drafting = speculation->history.size() == static_cast<size_t>(n_past);
    if (drafting) common_speculative_begin(speculation->spec, 0, handle->decoded_tokens);

    common_batch batch(ctx);
    llama_tokens draft;
    std::vector<std::vector<llama_token_data>> draft_q;
    std::vector<int> indices;
    while (run.generated < generation_limit) {
        if (handle->cancelled.load(std::memory_order_relaxed)) {
            run.stop_reason = "cancelled";
            break;
        }
        if (n_past + 1 > n_ctx) {
            run.stop_reason = "context_full";
            break;
        }

        draft.clear();
        draft_q.clear();
        const int32_t room = std::min(n_ctx - n_past - 2, generation_limit - run.generated - 1);
        // DFlash fills its whole block whatever the limit, so a short tail goes without a draft.
        if (drafting && room >= speculation->n_max) {
            common_speculative_get_draft_params(speculation->spec, 0) = {
                /* .drafting = */ true,
                /* .n_max    = */ speculation->n_max,
                /* .pos0     = */ n_past,
                /* .id_last  = */ id_last,
                /* .prompt   = */ &handle->decoded_tokens,
                /* .result   = */ &draft,
                /* .result_q = */ temperature > 0.0f ? &draft_q : nullptr,
                /* .temp     = */ temperature,
                /* .seed     = */ LLAMA_DEFAULT_SEED,
            };
            common_speculative_draft(speculation->spec);
            if (draft.size() > static_cast<size_t>(speculation->n_max)) draft.resize(speculation->n_max);
            if (draft_q.size() != draft.size()) draft_q.clear();
            // The drafter's own block positions go before the target's features take them.
            llama_memory_seq_rm(memory_dft, 0, n_past, -1);
        }

        batch.clear();
        batch.add(id_last, n_past, 0, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            batch.add(draft[i], n_past + 1 + static_cast<llama_pos>(i), 0, true);
        }
        const int32_t decode_result = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (decode_result != 0) {
            const bool was_cancelled = handle->cancelled.load(std::memory_order_relaxed);
            LOGE("Speculative decode failed at token %d (code=%d)", run.generated + 1, decode_result);
            clear_text_cache(handle);
            if (was_cancelled) run.stop_reason = "cancelled";
            else run.failure = "Decode failed";
            break;
        }
        if (drafting && !common_speculative_process(speculation->spec, batch)) {
            LOGE("Drafter failed; finishing without it");
            drafting = false;
        }

        indices.resize(draft.size() + 1);
        std::iota(indices.begin(), indices.end(), 0);
        const std::vector<llama_token> ids = draft_q.empty()
            ? common_sampler_sample_and_accept_n(sampler, ctx, indices, draft)
            : common_sampler_sample_and_accept_n_rejection(sampler, ctx, indices, draft, draft_q);
        const size_t n_accepted = ids.empty() ? 0 : ids.size() - 1;
        if (drafting) common_speculative_accept(speculation->spec, 0, static_cast<uint16_t>(n_accepted));
        run.stats.passes++;
        run.stats.drafted += static_cast<int32_t>(draft.size());
        run.stats.accepted += static_cast<int32_t>(n_accepted);

        // Stream the accepted tokens; the batch's last one is sampled but not yet decoded.
        size_t used = 0;
        bool stop = ids.empty();
        if (stop) run.failure = "Sampling failed";
        for (size_t i = 0; !stop && i < ids.size(); ++i) {
            const llama_token token = ids[i];
            if (llama_vocab_is_eog(handle->vocab, token) && !is_preserved_token(metadata, token)) {
                run.stop_reason = "eog";
                stop = true;
                break;
            }
            std::string piece;
            if (!token_to_piece(handle->vocab, token, piece)) {
                LOGE("llama_token_to_piece failed");
                run.failure = "Token conversion failed";
                stop = true;
                break;
            }
            run.generated++;
            used = i + 1;
            if (!emit(token, piece) || run.generated >= generation_limit) stop = true;
        }

        // Keep id_last and the accepted draft tokens that were streamed; drop the rest.
        const size_t kept = std::min(used, n_accepted);
        handle->decoded_tokens.push_back(id_last);
        handle->decoded_tokens.insert(handle->decoded_tokens.end(), ids.begin(), ids.begin() + kept);
        const int32_t next_past = n_past + 1 + static_cast<int32_t>(kept);
        if (!llama_memory_seq_rm(memory, 0, next_past, -1)) {
            LOGE("Target rollback failed at %d", next_past);
            clear_text_cache(handle);
            if (!stop) run.failure = "Decode failed";
            break;
        }
        if (drafting) {
            llama_memory_seq_rm(memory_dft, 0, next_past, -1);
            speculation->history.push_back(id_last);
            speculation->history.insert(speculation->history.end(), ids.begin(), ids.begin() + kept);
        }
        n_past = next_past;
        if (stop) break;
        id_last = ids[kept];
    }
    if (!drafting) {
        // Out of step: the next request starts the drafter afresh.
        clear_draft(speculation, handle->decoded_tokens, handle->decoded_tokens.size());
    }
}

} // namespace agora::chat
