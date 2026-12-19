#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <vector>

// A short repeating sequence of quantized rows keeps the test quick while giving
// the two experts and the two halves of gate_up different weights.
static void fill_weights(ggml_tensor * t) {
    constexpr int rows = 7;
    std::vector<float> values(rows * t->ne[0]);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = (int((i * 47 + i / 13) % 101) - 50) * 0.001f;
    }
    ggml_quantize_chunk(t->type, values.data(), t->data, 0, rows, t->ne[0], nullptr);
    auto * data = static_cast<char *>(t->data);
    for (int64_t i = rows; i < ggml_nrows(t); ++i) {
        std::memcpy(data + i * t->nb[1], data + (i % rows) * t->nb[1], t->nb[1]);
    }
}

static void check(ggml_type type) {
    constexpr int dim = 2816, ff = 704;
    ggml_context * ctx = ggml_init({16 * 1024 * 1024, nullptr, false});
    GGML_ASSERT(ctx);
    ggml_tensor * gu = ggml_new_tensor_3d(ctx, type, dim, 2 * ff, 2);
    ggml_tensor * down = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, ff, dim, 2);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
    ggml_tensor * picks = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    fill_weights(gu);
    fill_weights(down);
    for (int i = 0; i < dim; ++i) {
        ggml_set_f32_1d(x, i, (i % 17 - 8) * 0.125f);
    }

    using step_fn = bool (*)(const ggml_tensor *, const ggml_tensor *, const float *,
                             const int32_t *, const float *, int, int, float *);
    auto step = (step_fn) ggml_backend_reg_get_proc_address(ggml_backend_cpu_reg(), "tierlm_gemma_moe_step");
    GGML_ASSERT(step);
    const float weights[] = { 0.125f, 0.5f, 0.125f, 0.25f };
    float out[dim] = { 123.0f };
    auto run = [&](int threads) {
        return step(gu, down, ggml_get_data_f32(x), static_cast<int32_t *>(picks->data), weights, 4, threads, out);
    };
    ggml_set_i32(picks, -1);
    GGML_ASSERT(!run(1));
    ggml_set_i32_1d(picks, 0, 2);
    GGML_ASSERT(!run(1) && out[0] == 123.0f);
    ggml_set_i32_1d(picks, 0, 1);
    ggml_set_i32_1d(picks, 3, 0);

    const bool supported = ggml_get_type_traits_cpu(type)->nrows == 1 &&
                           ggml_get_type_traits_cpu(down->type)->nrows == 1;
    GGML_ASSERT(run(1) == supported);
    if (supported) {
        ggml_tensor * h = ggml_geglu(ctx, ggml_mul_mat_id(ctx, gu, x, picks));
        ggml_tensor * y = ggml_mul_mat_id(ctx, down, h, picks);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, y);
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
        const float * ref = ggml_get_data_f32(y);
        for (int r = 0; r < dim; ++r) {
            const float sum = ref[r] * weights[0] + ref[3 * dim + r] * weights[3];
            GGML_ASSERT(std::fabs(out[r] - sum) <= 1e-6f * (1.0f + std::fabs(sum)));
        }
#ifdef GGML_TEST_OPENMP
        const std::vector<float> serial(out, out + dim);
        GGML_ASSERT(run(2) && std::memcmp(out, serial.data(), sizeof(out)) == 0);
#else
        GGML_ASSERT(!run(2));
#endif
    }
    ggml_free(ctx);
}

int main() {
    ggml_cpu_init();
    check(GGML_TYPE_Q5_K);
    check(GGML_TYPE_Q6_K);
    return 0;
}
