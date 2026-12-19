// (tierlm) Q8_0 weights times a few f32 columns (a reply's steps: 1 to 8 tokens), straight from the GGUF layout.
//
// ggml's MMVQ path first quantizes the activations to q8_1 (a kernel of its own for every product) and then reads
// the weights block by block with 2-byte loads, since a Q8_0 block is 34 bytes. Measured on an RTX 5090 with
// Qwen4-35B-A3B (every layer in VRAM), the Q8_0 products took about 2.1 ms a token and the quantizing 0.7 ms, against
// about 0.9 ms for reading those weights at the card's memory speed.
//
// Here a row whose length is a multiple of 256 values is a whole number of 16-byte pieces (8 blocks are 272 bytes),
// so each warp copies its row into shared memory with 16-byte asynchronous copies (many in flight), and then
// multiplies straight from there with the f32 activations (no quantizing: the sums are of the weights exactly as
// stored times the activations, in f32). Each lane takes 4 values of a block, four blocks a pass, so an activation
// load is 16 bytes (a check of 8 tokens reads its activations 4 times less often than one value a lane would).
#include "tq8.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_pipeline.h>
#define TQ8_ASYNC 1
#endif

#define TQ8_WARPS 4

template <int NCOLS>
static __global__ void k_tq8_mv(const char * __restrict__ w, const int64_t row_bytes, const float * __restrict__ x,
                                const int64_t x_stride, float * __restrict__ dst, const int64_t dst_stride, const int K, const int M) {
    extern __shared__ __align__(16) char tq8_smem[];
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int row = blockIdx.x * TQ8_WARPS + warp;
    if (row >= M) {
        return;
    }
    char * s = tq8_smem + (size_t) warp * row_bytes;
    const char * r = w + (size_t) row * row_bytes;
    const int nch = (int) (row_bytes / 16);
#if defined(TQ8_ASYNC)
    for (int c = lane; c < nch; c += WARP_SIZE) {
        __pipeline_memcpy_async(s + 16 * c, r + 16 * c, 16);
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
#else
    for (int c = lane; c < nch; c += WARP_SIZE) {
        ((int4 *) s)[c] = ((const int4 *) r)[c];
    }
#endif
    __syncwarp();

    // Lane L takes values 4*(L%8) .. 4*(L%8)+3 of block b0 + L/8: four blocks a pass, each activation load 16 bytes
    float acc[NCOLS];
#pragma unroll
    for (int t = 0; t < NCOLS; ++t) {
        acc[t] = 0.0f;
    }
    const int nb = K / QK8_0, sub = lane % 8;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + lane / 8;
        const char * blk = s + (size_t) b * sizeof(block_q8_0);
        const float d = __half2float(*(const half *) blk);
        const uint16_t lo = *(const uint16_t *) (blk + 2 + 4 * sub), hi = *(const uint16_t *) (blk + 4 + 4 * sub);
        const float q0 = d * (float) (int8_t) (lo & 0xff), q1 = d * (float) (int8_t) (lo >> 8);
        const float q2 = d * (float) (int8_t) (hi & 0xff), q3 = d * (float) (int8_t) (hi >> 8);
        const int i = b * QK8_0 + 4 * sub;
#pragma unroll
        for (int t = 0; t < NCOLS; ++t) {
            const float4 xv = *(const float4 *) (x + (size_t) t * x_stride + i);
            acc[t] += q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NCOLS; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xffffffff, v, o, WARP_SIZE);
        }
        if (lane == 0) {
            dst[(size_t) t * dst_stride + row] = v;
        }
    }
}

bool ggml_cuda_tq8_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
#if !defined(TQ8_ASYNC)
    GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(cc);
    return false;
#else
    static const bool off = getenv("GGML_CUDA_TQ8") == nullptr;   // opt-in: on the RTX 5090 it was no faster than mmvq for one column and slower for 4-8 (kbench)
    if (off || cc < GGML_CUDA_CC_AMPERE || GGML_CUDA_CC_IS_AMD(cc)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    return src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_is_contiguous(src0) &&
           src1->ne[1] >= 1 && src1->ne[1] <= 8 && src1->ne[2] == 1 && src1->ne[3] == 1 && src1->nb[0] == sizeof(float) &&
           dst->nb[0] == sizeof(float) && dst->ne[1] == src1->ne[1] && dst->ne[2] == 1 && dst->ne[3] == 1 &&
           K % 256 == 0 && K <= 8192 && src0->nb[1] == (size_t) (K / QK8_0) * sizeof(block_q8_0) &&
           ((uintptr_t) src0->data % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 && src1->nb[1] % 16 == 0;
#endif
}

void ggml_cuda_tq8_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int K = (int) src0->ne[0], M = (int) src0->ne[1], ncols = (int) src1->ne[1];
    const int64_t row_bytes = src0->nb[1];
    const int64_t x_stride = src1->nb[1] / sizeof(float), dst_stride = dst->nb[1] / sizeof(float);
    const dim3 grid((M + TQ8_WARPS - 1) / TQ8_WARPS), block(TQ8_WARPS * WARP_SIZE);
    const size_t smem = (size_t) TQ8_WARPS * row_bytes;
    cudaStream_t st = ctx.stream();
    const char * w = (const char *) src0->data;
    const float * x = (const float *) src1->data;
    float * d = (float *) dst->data;
    switch (ncols) {
#define TQ8_CASE(n) case n: k_tq8_mv<n><<<grid, block, smem, st>>>(w, row_bytes, x, x_stride, d, dst_stride, K, M); break;
        TQ8_CASE(1) TQ8_CASE(2) TQ8_CASE(3) TQ8_CASE(4) TQ8_CASE(5) TQ8_CASE(6) TQ8_CASE(7) TQ8_CASE(8)
#undef TQ8_CASE
        default: GGML_ABORT("tq8: %d columns", ncols);
    }
    CUDA_CHECK(cudaGetLastError());
}
