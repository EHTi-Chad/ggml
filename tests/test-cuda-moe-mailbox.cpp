// Set TIERLM_MAILBOX_HOT=1 to exercise the opt-in CUDA mailbox protocol.
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(ggml_backend_t gpu, ggml_moe_mailbox * mb, int tokens, bool mapped) {
    ggml_context * ctx = ggml_init({ 65536, nullptr, true });
    GGML_ASSERT(ctx);
    auto * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, tokens);
    auto * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 2, tokens);
    auto * map = mapped ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 4) : nullptr;
    auto * post = ggml_moe_post(ctx, x, ids, w, map, 3, mb);
    auto * wait = ggml_moe_wait(ctx, post, 2, mb);
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, wait);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);

    const float input[] = { 1, 2, 3, 4 }, weights[] = { 0.25f, 0.75f, 0.5f, 0.5f };
    const int32_t slots[] = { 0, 1, 2, 2 }; // two cold picks share the zero expert
    ggml_backend_tensor_set(x, input, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(w, weights, 0, ggml_nbytes(w));
    if (map) ggml_backend_tensor_set(map, slots, 0, sizeof(slots));

    auto * base = reinterpret_cast<char *>(mb);
    auto * mx = base + ggml_moe_mailbox_x_off(2, 2);
    auto * mw = base + ggml_moe_mailbox_w_off(2, 2);
    const float reply[] = { 5, 6, 7, 8 };
    const float zeros[4] = {};
    const bool single = mapped && tokens == 1;
    for (int i = 0; i < (single ? 3 : 1); ++i) {
        const int32_t hot[] = { 1, 0, 0, 1 }, cold[] = { 2, 3 };
        const int32_t * picks = i == 1 ? cold : hot;
        const bool skip = single && i != 1;
        ggml_backend_tensor_set(ids, picks, 0, ggml_nbytes(ids));
        std::memcpy(mx, zeros, sizeof(zeros));
        std::memcpy(mw, zeros, sizeof(zeros));
        // Pre-acknowledge the next sequence with a distinctive reply. No CPU thread
        // has to poll, and an incorrect read of stale output on either hot step fails.
        std::memcpy(base + ggml_moe_mailbox_out_off(2, 2, 2), reply, sizeof(reply));
        mb->done = mb->posted + 1;
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(!mb->failed && mb->posted == mb->done && mb->n_tok == tokens);
        GGML_ASSERT(!std::memcmp(base + ggml_moe_mailbox_ids_off(2, 2), picks, ggml_nbytes(ids)));
        GGML_ASSERT(!std::memcmp(mx, skip ? zeros : input, ggml_nbytes(x)));
        GGML_ASSERT(!std::memcmp(mw, skip ? zeros : weights, ggml_nbytes(w)));
        float result[4];
        ggml_backend_tensor_get(wait, result, 0, ggml_nbytes(wait));
        GGML_ASSERT(!std::memcmp(result, skip ? zeros : reply, ggml_nbytes(wait)));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    const char * enabled = std::getenv("TIERLM_MAILBOX_HOT");
    if (!enabled || std::atoi(enabled) <= 0) {
        std::puts("Skipped. Set TIERLM_MAILBOX_HOT=1 to run the CUDA mailbox test.");
        return 77;
    }
    ggml_backend_load_all();
    auto * reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || !ggml_backend_reg_dev_count(reg)) return 77;
    auto alloc = (void * (*)(size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_mailbox_alloc");
    auto release = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_mailbox_free");
    if (!alloc || !release) return 77;
    auto * gpu = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (!gpu) return 77;
    auto * mb = static_cast<ggml_moe_mailbox *>(alloc(ggml_moe_mailbox_size(2, 2, 2, 2)));
    if (!mb) {
        ggml_backend_free(gpu);
        return 77;
    }
    mb->max_tok = mb->n_used = mb->x_dim = mb->out_dim = 2;
    check(gpu, mb, 1, true);
    check(gpu, mb, 2, true);
    check(gpu, mb, 1, false);
    release(mb);
    ggml_backend_free(gpu);
    return 0;
}
