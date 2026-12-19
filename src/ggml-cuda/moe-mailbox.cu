// The MoE host mailbox (tierlm; see ggml.h): the experts that live in host RAM run on a CPU worker thread while the
// GPU goes on with the layer, without splitting the graph. The mailbox is pinned host memory the GPU reads and writes
// directly (mapped; on HIP also coherent, so a value the CPU writes is seen by a kernel that is already running).
#include "moe-mailbox.cuh"

static constexpr int moe_threads = 256;

static ggml_moe_mailbox * moe_ptr(const ggml_tensor * t) {
    const uint64_t lo = (uint32_t)ggml_get_op_params_i32(t, 0), hi = (uint32_t)ggml_get_op_params_i32(t, 1);
    return (ggml_moe_mailbox *)(uintptr_t)(lo | (hi << 32));
}

// nanoseconds, for the wait's time limit
static __device__ __forceinline__ uint64_t moe_now_ns() {
#if defined(GGML_USE_HIP)
    return wall_clock64() * 10;                          // (a 100 MHz counter)
#else
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

static __global__ void k_moe_post(const float * __restrict__ x, const int32_t * __restrict__ ids, const float * __restrict__ w,
                                  const int32_t * __restrict__ map_hot, int n_hot, ggml_moe_mailbox * mb, int32_t * ids_h,
                                  int n_tok, int n_used, int x_dim, bool hot_skip, size_t ids_off, size_t w_off, size_t x_off) {
    char * base = (char *)mb;
    float   * mx = (float   *)(base + x_off);
    int32_t * mi = (int32_t *)(base + ids_off);
    float   * mw = (float   *)(base + w_off);
    const int nx = n_tok * x_dim, ni = n_tok * n_used;
    // The worker still consumes the original picks and acknowledges this post, even on
    // an all-VRAM layer. Only RAM picks need an input vector and routing weights.
    const bool need_cpu = !hot_skip || __syncthreads_or((int)threadIdx.x < ni && map_hot[ids[threadIdx.x]] == n_hot - 1);
    if (need_cpu) {
        for (int i = threadIdx.x; i < nx; i += blockDim.x) mx[i] = x[i];
        for (int i = threadIdx.x; i < ni; i += blockDim.x) mw[i] = w[i];
    }
    for (int i = threadIdx.x; i < ni; i += blockDim.x) mi[i] = ids[i];
    // each token's picks: their places in the VRAM part, made distinct (a token per thread; n_used is small)
    for (int t = threadIdx.x; t < n_tok; t += blockDim.x) {
        int32_t * o = ids_h + (size_t)t * n_used;
        if (!map_hot) { for (int k = 0; k < n_used; ++k) o[k] = ids[(size_t)t * n_used + k]; continue; }
        for (int k = 0; k < n_used; ++k) o[k] = map_hot[ids[(size_t)t * n_used + k]];
        for (int k = 0; k < n_used; ++k) {
            bool dup = o[k] < 0 || o[k] >= n_hot;
            for (int j = 0; j < k && !dup; ++j) dup = o[j] == o[k];
            if (!dup) continue;
            for (int32_t c = 0; c < n_hot; ++c) {
                bool used = false;
                for (int j = 0; j < n_used && !used; ++j) used = o[j] == c;
                if (!used) { o[k] = c; break; }
            }
        }
    }
    __threadfence_system();                              // (each thread's writes to the mailbox: out to the host first)
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();                          // the data is out before the count says so
        mb->n_tok = n_tok;
        __threadfence_system();
        mb->posted = mb->posted + 1;
        __threadfence_system();
    }
}

static __global__ void k_moe_wait(ggml_moe_mailbox * mb, float * dst, int n, size_t out_off, uint64_t limit_ns,
                                  const int32_t * hot_ids, int count, int zero) {
    // POST keeps the first occurrence of the zero expert. Its presence is sufficient
    // to identify a miss, even when later duplicates were given distinct slots.
    // The host joins every job at the end of the graph before reusing its mailbox.
    if (hot_ids && !__syncthreads_or((int)threadIdx.x < count && hot_ids[threadIdx.x] == zero)) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const uint32_t want = mb->posted;
        const uint64_t t0 = moe_now_ns();
        ok = 1;
        while (mb->done != want) {
            if (moe_now_ns() - t0 > limit_ns) { ok = 0; mb->failed = 1; break; }
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= 700
            __nanosleep(256);
#endif
        }
        __threadfence_system();
    }
    __syncthreads();
    const volatile float * src = (const volatile float *)((const char *)mb + out_off);
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = ok ? src[i] : 0.0f;
}

static bool moe_hot_skip(const ggml_tensor * post) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(post);
    return false;
#else
    static const bool enabled = [] {
        const char * env = getenv("TIERLM_MAILBOX_HOT");
        return env && atoi(env) > 0;
    }();
    // Both votes cover the whole list in one block. Each lane examines at most one pick.
    return enabled && post->op == GGML_OP_MOE_POST && post->src[3] &&
           post->ne[1] == 1 && post->ne[0] <= moe_threads;
#endif
}

void ggml_cuda_op_moe_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0], * ids = dst->src[1], * w = dst->src[2], * map = dst->src[3];
    ggml_moe_mailbox * mb = moe_ptr(dst);
    const int n_tok = (int)ids->ne[1], n_used = (int)ids->ne[0], x_dim = (int)x->ne[0], n_hot = ggml_get_op_params_i32(dst, 2);
    const int max_tok = mb->max_tok;                     // (set by the host when it made the mailbox)
    GGML_ASSERT(n_tok <= max_tok && n_used == mb->n_used && x_dim == mb->x_dim);
    k_moe_post<<<1, moe_threads, 0, ctx.stream()>>>((const float *)x->data, (const int32_t *)ids->data, (const float *)w->data,
        map ? (const int32_t *)map->data : nullptr, n_hot, mb, (int32_t *)dst->data, n_tok, n_used, x_dim, moe_hot_skip(dst),
        ggml_moe_mailbox_ids_off(n_used, max_tok), ggml_moe_mailbox_w_off(n_used, max_tok), ggml_moe_mailbox_x_off(n_used, max_tok));
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_moe_wait(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_moe_mailbox * mb = moe_ptr(dst);
    const int n = (int)(dst->ne[0] * dst->ne[1]);
    const ggml_tensor * post = dst->src[0];
    const uint64_t limit_ns = 5ull * 1000 * 1000 * 1000;  // 5 s: well inside nothing a reply step takes, short of the driver's reset
    const bool hot_skip = moe_hot_skip(post);
    k_moe_wait<<<1, moe_threads, 0, ctx.stream()>>>(mb, (float *)dst->data, n,
        ggml_moe_mailbox_out_off(mb->n_used, mb->max_tok, mb->x_dim), limit_ns,
        hot_skip ? (const int32_t *)post->data : nullptr, (int)post->ne[0], hot_skip ? ggml_get_op_params_i32(post, 2) - 1 : -1);
    CUDA_CHECK(cudaGetLastError());
}

void * ggml_cuda_moe_mailbox_alloc(size_t size) {
    void * p = nullptr;
#if defined(GGML_USE_HIP)
    if (hipHostMalloc(&p, size, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable) != hipSuccess) return nullptr;
#else
    if (cudaHostAlloc(&p, size, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return nullptr;
#endif
    memset(p, 0, size);
    return p;
}

void ggml_cuda_moe_mailbox_free(void * p) {
    if (!p) return;
#if defined(GGML_USE_HIP)
    (void)hipHostFree(p);
#else
    (void)cudaFreeHost(p);
#endif
}
