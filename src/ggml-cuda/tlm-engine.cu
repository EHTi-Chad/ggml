// tierlm's token engine: one reply step of a Qwen hybrid with hyper-connections (Qwen4-35B-A3B), written for that
// model's maths. See include/ggml-tlm.h for what tierlm hands over. CUDA and ROCm (HIP) from this one source.
//
// Why: ggml runs a step as a graph of general operations, about 1,500 GPU kernels a word for Qwen4, most of them tiny
// (norms, scales, sigmoids, the stream mixers' sums), each with its own launch and its own trip through memory. Here a
// word is about 15 kernels a layer, the small steps done inside the matrix kernels that feed or read them, and the
// whole word is one CUDA graph. The matrix products use ggml's own per-block dot products (vecdotq.cuh) on 8-bit
// activations, so every GGUF weight format ggml reads on the GPU reads the same way here, on every card ggml supports.
//
// Every number a step needs that changes from word to word (the position, the attention span) is read by the kernels
// from the card's memory, so the graph is recorded once and replayed.

#include "common.cuh"
#include "vecdotq.cuh"
#include "ggml-tlm.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace tlm {

constexpr int WS = 32;                                   // lanes a warp (RDNA runs HIP in wave32; see the note at create)

static __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
static __device__ __forceinline__ float sigm_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static __device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = WS / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, WS);
    return v;
}
static __device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = WS / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o, WS));
    return v;
}

// One q8_1 block from 32 values, one a lane: as ggml's quantize_q8_1.
static __device__ __forceinline__ void q81_store(block_q8_1 * dst, float v) {
    const int lane = threadIdx.x % WS;
    const float amax = wmax(fabsf(v));
    const float sum  = wsum(v);
    const float d = amax / 127.0f;
    dst->qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    if (lane == 0) dst->ds = make_half2(d, sum);
}

// Sum over a block of up to 1024 threads (scratch: 32 floats of shared memory). Every thread gets the sum.
static __device__ __forceinline__ float bsum(float v, float * scratch) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = (blockDim.x + WS - 1) / WS;
    v = wsum(v);
    __syncthreads();
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    float t = lane < nw ? scratch[lane] : 0.0f;
    return wsum(t);
}

static __device__ __forceinline__ float bmax(float v, float * scratch) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = (blockDim.x + WS - 1) / WS;
    v = wmax(v);
    __syncthreads();
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    float t = lane < nw ? scratch[lane] : -INFINITY;
    return wmax(t);
}

// ---- the weight formats: ggml's per-block dot product with q8_1 activations ----
typedef float (*vdot_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

template <ggml_type T> struct qt;
#define TLM_QT(T, FN, VDR) template <> struct qt<T> { \
        static constexpr int qk = ggml_cuda_type_traits<T>::qk; static constexpr int qi = ggml_cuda_type_traits<T>::qi; \
        static constexpr int vdr = VDR; \
        static __device__ __forceinline__ float dot(const void * vx, const block_q8_1 * y, const int & kbx, const int & iqs) { return FN(vx, y, kbx, iqs); } };
TLM_QT(GGML_TYPE_Q4_0,  vec_dot_q4_0_q8_1,  VDR_Q4_0_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_Q5_0,  vec_dot_q5_0_q8_1,  VDR_Q5_0_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_Q8_0,  vec_dot_q8_0_q8_1,  VDR_Q8_0_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_Q2_K,  vec_dot_q2_K_q8_1,  VDR_Q2_K_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_Q3_K,  vec_dot_q3_K_q8_1,  VDR_Q3_K_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_Q4_K,  vec_dot_q4_K_q8_1,  VDR_Q4_K_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_Q5_K,  vec_dot_q5_K_q8_1,  VDR_Q5_K_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_Q6_K,  vec_dot_q6_K_q8_1,  VDR_Q6_K_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_IQ4_XS, vec_dot_iq4_xs_q8_1, VDR_IQ4_XS_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_IQ4_NL, vec_dot_iq4_nl_q8_1, VDR_IQ4_NL_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_MXFP4, vec_dot_mxfp4_q8_1, VDR_MXFP4_Q8_1_MMVQ)
TLM_QT(GGML_TYPE_NVFP4, vec_dot_nvfp4_q8_1, VDR_NVFP4_Q8_1_MMVQ)
#undef TLM_QT

// The types the engine reads with 8-bit activations, and the call for each (the kernels are templates on the type).
#define TLM_QTYPES(X) X(GGML_TYPE_Q4_0) X(GGML_TYPE_Q5_0) X(GGML_TYPE_Q8_0) X(GGML_TYPE_Q2_K) X(GGML_TYPE_Q3_K) \
    X(GGML_TYPE_Q4_K) X(GGML_TYPE_Q5_K) X(GGML_TYPE_Q6_K) X(GGML_TYPE_IQ4_XS) X(GGML_TYPE_IQ4_NL) X(GGML_TYPE_MXFP4) X(GGML_TYPE_NVFP4)
static bool qtype_ok(int t) {
#define X(T) if (t == T) return true;
    TLM_QTYPES(X)
#undef X
    return false;
}
static bool ftype_ok(int t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }

// One warp's share of a row's dot product with the q8_1 vector y: lanes take the row's blocks as ggml's mmvq does
// (a lane per vdr quants of a block). vx: the matrix; row: its row; srb: blocks a row (the row stride, in blocks).
template <ggml_type T>
static __device__ __forceinline__ float warp_row_dot(const void * vx, int64_t srb, int64_t row, int bpr, const block_q8_1 * y, int lane) {
    constexpr int qk = qt<T>::qk, qi = qt<T>::qi, vdr = qt<T>::vdr;
    constexpr int lpb = qi / vdr;                          // lanes a block
    constexpr int bpi = WS / lpb;                          // blocks an iteration
    float acc = 0.0f;
    const int kqs = vdr * (lane % lpb);
    const int64_t base = row * srb;
    for (int kbx = lane / lpb; kbx < bpr; kbx += bpi) {
        acc += qt<T>::dot(vx, y + kbx * (qk / QK8_1), (int) (base + kbx), kqs);
    }
    return acc;
}

// The same for a whole block of NW warps on one row (as mmvq's one-column kernel): partial sums, then summed.
template <ggml_type T, int NW>
static __device__ __forceinline__ float block_row_dot(const void * vx, int64_t srb, int64_t row, int bpr, const block_q8_1 * y, float * sm, int kb0 = 0) {
    constexpr int qk = qt<T>::qk, qi = qt<T>::qi, vdr = qt<T>::vdr;
    constexpr int bpi = vdr * NW * WS / qi;
    const int tid = threadIdx.x;
    float acc = 0.0f;
    const int kqs = vdr * (tid % (qi / vdr));
    const int64_t base = row * srb + kb0;
    for (int kbx = tid / (qi / vdr); kbx < bpr; kbx += bpi) {
        acc += qt<T>::dot(vx, y + kbx * (qk / QK8_1), (int) (base + kbx), kqs);
    }
    acc = wsum(acc);
    if (NW > 1) {
        if (tid % WS == 0) sm[tid / WS] = acc;
        __syncthreads();
        acc = 0.0f;
        if (tid < WS) {
            acc = tid < NW ? sm[tid] : 0.0f;
            acc = wsum(acc);
        }
    }
    return acc;                                            // (warp 0 holds it, every lane)
}

// ---- matrix x vector, a few matrices of one type reading the same vector, with what follows each row done in place ----
enum Epi : int {
    EPI_STORE = 0,      // out[r] = v * scale
    EPI_SILU,           // out[r] = silu(v * scale)
    EPI_SIG2,           // out[r] = 2 sigmoid(v * scale)
    EPI_PART,           // out[part rows + r] = v * scale: a row's parts from split-K blocks, summed (in order) by the reader
    EPI_INJECT,         // X[k E + r] += v * scale * inj[k], every copy k (inj: each copy's share, made by hcmix)
    EPI_DNCONV,         // r < cd: DeltaNet's causal convolution of channel r, silu, to cout[r] (state shifted); else out[r] = v scale
    EPI_INJECT_SH,      // X[k E + r] += (v * g + add[r]) * inj[k], g = sigmoid(*gate) (or 1 without one): the shared expert
};

// ---- programmatic dependent launch (sm_90+): a kernel may start while the one before it finishes ----
// Each kernel reads only weights (or its own state) before TLM_PDL_WAIT, which waits for the kernel before it to be
// done (and its writes seen); TLM_PDL_LAUNCH after the wait lets the next kernel start its own early part.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define TLM_PDL_WAIT()   asm volatile("griddepcontrol.wait;" ::: "memory")
#define TLM_PDL_LAUNCH() asm volatile("griddepcontrol.launch_dependents;" :::)
#define TLM_L2_PREFETCH(a) asm volatile("prefetch.global.L2 [%0];" :: "l"(a))
#else
#define TLM_PDL_WAIT()   do {} while (0)
#define TLM_PDL_LAUNCH() do {} while (0)
#define TLM_L2_PREFETCH(a) do { (void) (a); } while (0)
#endif
// a range of weights hinted into L2 by a block's threads (before the wait)
static __device__ __forceinline__ void l2_hint(const void * base, int64_t bytes) {
    for (int64_t o = (int64_t) threadIdx.x * 128; o < bytes; o += (int64_t) blockDim.x * 128) TLM_L2_PREFETCH((const char *) base + o);
}

struct Seg {
    const void * w;
    int64_t      srb;          // row stride in blocks (or, for the float kernel, in elements)
    int64_t      rowb;         // a row's bytes (the row stride)
    int          rows;
    int          epi;
    float *      out;
    float        scale;
};

struct Segs {
    Seg   s[4];
    int   n;
    int   start[5];            // first CUDA block of each segment (rows / rows a block, prefix sums)
    const block_q8_1 * y;      // the input as q8_1 ... or null with yf: floats, made q8_1 per block (inputs of up to 4096)
    const float * yf;
    const float * yg;          // with yf: the input is silu(yf) * yg (the shared expert's gate and up)
    int   k;                   // the input's length
    int   ks;                  // (0/1: whole rows) parts a row, a block each (EPI_PART segs)
    // EPI_DNCONV: the convolution's weights [cd][kc] and state [cd][kc - 1]
    const float * cw;
    float *       cst;
    float *       cout;
    int   cd, kc;
    // what the epilogues write to
    float *       X;
    const float * inj;
    const float * add;
    const float * gate;
    int   E, HC;
};

// EPI_DNCONV's rows < cd: the weights and state were read at the block's start (pre: kc weights, kc - 1 state)
constexpr int DN_KC_MAX = 8;
static __device__ __forceinline__ void dnconv_row(const Segs & p, int r, float v, const float * pre) {
    float o = v * pre[p.kc - 1];
    for (int k = 0; k < p.kc - 1; ++k) o += pre[DN_KC_MAX + k] * pre[k];
    float * st = p.cst + (int64_t) r * (p.kc - 1);
    for (int k = 0; k < p.kc - 2; ++k) st[k] = pre[DN_KC_MAX + k + 1];
    if (p.kc > 1) st[p.kc - 2] = v;
    p.cout[r] = silu_f(o);
}
static __device__ __forceinline__ void epi_row(const Segs & p, const Seg & s, int r, float v, int part = 0) {
    switch (s.epi) {
        case EPI_STORE:  s.out[r] = v * s.scale; break;
        case EPI_SILU:   s.out[r] = silu_f(v * s.scale); break;
        case EPI_SIG2:   s.out[r] = 2.0f * sigm_f(v * s.scale); break;
        case EPI_PART:   s.out[(int64_t) part * s.rows + r] = v * s.scale; break;
        case EPI_INJECT: {
            const float t = v * s.scale;
            for (int k = 0; k < p.HC; ++k) p.X[(int64_t) k * p.E + r] += t * p.inj[k];
        } break;
        case EPI_DNCONV: s.out[r] = v * s.scale; break;   // (rows < cd: dnconv_row, with weights read early)
        case EPI_INJECT_SH: {
            const float g = p.gate ? sigm_f(*p.gate) : 1.0f;
            const float t = v * g + p.add[r];
            for (int k = 0; k < p.HC; ++k) p.X[(int64_t) k * p.E + r] += t * p.inj[k];
        } break;
    }
}

constexpr int QG_NW = 4;                                   // warps a block (one row a block, as mmvq)

template <ggml_type T, int NW>
static __global__ void __launch_bounds__(NW * WS) k_qgemv(const Segs p) {
    extern __shared__ char dyn[];
    __shared__ float sm[NW];
    int si = 0;
    while (si + 1 < p.n && (int) blockIdx.x >= p.start[si + 1]) ++si;
    const Seg & s = p.s[si];
    const int ks = p.ks > 1 ? p.ks : 1;
    const int row = (blockIdx.x - p.start[si]) / ks, part = (blockIdx.x - p.start[si]) % ks;
    if (row < s.rows) l2_hint((const char *) s.w + row * s.rowb + part * (s.rowb / ks), s.rowb / ks);   // (weights: before the wait)
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    if (row >= s.rows) return;
    const block_q8_1 * y = p.y;
    if (p.yf) {                                            // the input made q8_1 here (small vectors: no kernel of its own)
        block_q8_1 * yq = (block_q8_1 *) dyn;
        const int nb = p.k / QK8_1;
        for (int b = threadIdx.x / WS; b < nb; b += NW) {
            const int i = b * QK8_1 + threadIdx.x % WS;
            const float v = p.yg ? silu_f(p.yf[i]) * p.yg[i] : p.yf[i];
            q81_store(yq + b, v);
        }
        __syncthreads();
        y = yq;
    }
    const bool dnc = s.epi == EPI_DNCONV && row < p.cd;
    float pre[2 * DN_KC_MAX];
    if (dnc && threadIdx.x == 0) {                         // the convolution's numbers, read while the row's dot runs
#pragma unroll
        for (int k = 0; k < DN_KC_MAX; ++k) {
            pre[k] = k < p.kc ? p.cw[(int64_t) row * p.kc + k] : 0.0f;
            pre[DN_KC_MAX + k] = k < p.kc - 1 ? p.cst[(int64_t) row * (p.kc - 1) + k] : 0.0f;
        }
    }
    const int bpr = p.k / qt<T>::qk / ks, kb0 = part * bpr;
    const float v = block_row_dot<T, NW>(s.w, s.srb, row, bpr, y + kb0 * (qt<T>::qk / QK8_1), sm, kb0);
    if (threadIdx.x == 0) {
        if (dnc) dnconv_row(p, row, v, pre);
        else epi_row(p, s, row, v, part);
    }
}

// Float weights (F32, F16, BF16) times a float vector: a warp a row, four rows a block.
template <typename W> static __device__ __forceinline__ float wf(const W * w, int64_t i);
template <> __device__ __forceinline__ float wf<float>(const float * w, int64_t i) { return w[i]; }
template <> __device__ __forceinline__ float wf<half>(const half * w, int64_t i) { return __half2float(w[i]); }
template <> __device__ __forceinline__ float wf<nv_bfloat16>(const nv_bfloat16 * w, int64_t i) { return __bfloat162float(w[i]); }

constexpr int FG_NW = 4;                                   // warps a row (one row a block)

struct TopkP {
    const float * logits; int ne, nu, renorm; float wscale;
    int * sel; float * wsel;
    int parts;                  // (0/1: one) the logits in parts (a split router product) summed in order
};
template <int TOPK_PER>
static __device__ void topk_warp(const TopkP & t) {
    const int lane = threadIdx.x % WS;
    const int ne = t.ne, nu = t.nu;
    float v[TOPK_PER];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < TOPK_PER; ++i) {
        const int e = i * WS + lane;
        float z = -INFINITY;
        if (e < ne) { z = t.logits[e]; for (int q = 1; q < t.parts; ++q) z += t.logits[q * ne + e]; }
        v[i] = z; mx = fmaxf(mx, v[i]);
    }
    mx = wmax(mx);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < TOPK_PER; ++i) { const int e = i * WS + lane; v[i] = e < ne ? expf(v[i] - mx) : -1.0f; s += e < ne ? v[i] : 0.0f; }
    s = wsum(s);
    const float inv = 1.0f / s;
#pragma unroll
    for (int i = 0; i < TOPK_PER; ++i) if (v[i] >= 0.0f) v[i] *= inv;
    float wv[16];
    int   at[16];
    for (int j = 0; j < nu; ++j) {
        float best = -1.0f; int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < TOPK_PER; ++i) if (v[i] > best) { best = v[i]; bi = i * WS + lane; }
        for (int o = WS / 2; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o, WS);
            const int   oi = __shfl_xor_sync(0xffffffff, bi, o, WS);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        wv[j] = best; at[j] = bi;
        if (bi % WS == lane) {
#pragma unroll
            for (int i = 0; i < TOPK_PER; ++i) if (i == bi / WS) v[i] = -2.0f;
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int j = 0; j < nu; ++j) sum += wv[j];
        const float div = t.renorm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        for (int j = 0; j < nu; ++j) { t.sel[j] = at[j]; t.wsel[j] = wv[j] / div * t.wscale; }
    }
}
template <int TOPK_PER>
static __global__ void __launch_bounds__(32) k_topk(const TopkP t) { TLM_PDL_WAIT(); TLM_PDL_LAUNCH(); topk_warp<TOPK_PER>(t); }


template <typename W>
static __global__ void __launch_bounds__(FG_NW * WS) k_fgemv(const Segs p) {
    __shared__ float sm[FG_NW];
    int si = 0;
    while (si + 1 < p.n && (int) blockIdx.x >= p.start[si + 1]) ++si;
    const Seg & s = p.s[si];
    const int ks = p.ks > 1 ? p.ks : 1;
    const int row = (blockIdx.x - p.start[si]) / ks, part = (blockIdx.x - p.start[si]) % ks;
    const int tid = threadIdx.x;
    const int kl = p.k / ks;                                // (this block's part of the row)
    const W * w = (const W *) s.w + (int64_t) row * s.srb + (int64_t) part * kl;
    const float * yf = p.yf + (int64_t) part * kl;
    l2_hint(w, (int64_t) kl * sizeof(W));
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    float acc = 0.0f;
    constexpr int V = 16 / sizeof(W);                       // numbers in 16 bytes
    if (kl % V == 0 && ((uintptr_t) w % 16) == 0) {
        for (int i = tid * V; i < kl; i += V * FG_NW * WS) {
            const uint4 raw = *(const uint4 *) (w + i);
            const W * wv = (const W *) &raw;
#pragma unroll
            for (int j = 0; j < V; ++j) acc += wf<W>(wv, j) * yf[i + j];
        }
    } else {
        for (int i = tid; i < kl; i += FG_NW * WS) acc += wf<W>(w, i) * yf[i];
    }
    acc = wsum(acc);
    if (tid % WS == 0) sm[tid / WS] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < FG_NW; ++i) t += sm[i];
        epi_row(p, s, row, t, part);
    }
}

// ---- the step's numbers, in the card's memory (written by the graph's first copy) ----
struct StepIn {
    int pos;                    // this token's position (its cache row)
    int pad[3];
};

// ---- the residual stream's copies X [HC E]: start as HC copies of the embedding ----
static __global__ void k_embed(float * X, const float * embd, int E, int HC) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const float v = embd[i];
    for (int k = 0; k < HC; ++k) X[(int64_t) k * E + i] = v;
}

// ---- a stream mixer's norm: every copy RMS-normed on its own, times w [HC E]; floats and q8_1 ----
// A block per copy and 256 of its numbers (each block sums its copy's squares itself: 8 KB from cache), so the norm
// is spread over the card instead of HC blocks.
static __global__ void __launch_bounds__(256) k_hcnorm(const float * X, const float * w, float * xn, block_q8_1 * xq, int E, float eps) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    __shared__ float scratch[32];
    const int chunks = E / 256;
    const int k = blockIdx.x / chunks, c = blockIdx.x % chunks;
    const float * x = X + (int64_t) k * E;
    float ss = 0.0f;
    for (int i = threadIdx.x * 4; i < E; i += 1024) { const float4 v = *(const float4 *) (x + i); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    ss = bsum(ss, scratch);
    const float r = rsqrtf(ss / E + eps);
    const int i = c * 256 + threadIdx.x;
    const float v = x[i] * r * w[(int64_t) k * E + i];
    xn[(int64_t) k * E + i] = v;
    q81_store(xq + ((int64_t) k * E + i) / QK8_1, v);
}

// ---- a stream mixer's read: h[e] = s sum_k sigmoid(up[k E + e] . sd) xn[k E + e] ----
// A block per 32 e and copy k (8 warps, 4 rows each, their loads together) writes sigmoid(up . sd) for its rows;
// the last of a group's HC blocks to finish (a counter per group, set back to 0 by it) makes h for the 32 e and its
// q8_1 block. sd (rank floats) is made q8_1 in each block. scale: 1/HC, or 1 when the norm weights already hold it.
constexpr int MIX_NW = 8, MIX_RPW = 32 / MIX_NW;
template <ggml_type T>
static __global__ void __launch_bounds__(MIX_NW * WS) k_hcmix(const void * up, int64_t srb, const float * sd, int rank, int parts, const float * xn,
                                                             float * gbuf, int * cnt, float * h, block_q8_1 * hq, int E, int HC, float scale,
                                                             const float * injr, float * injf, int64_t rowb) {
    l2_hint((const char *) up + ((int64_t) blockIdx.y * E + blockIdx.x * 32) * rowb, 32 * rowb);
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    if (injf && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < HC) {   // each copy's share: 2 sigmoid of its parts' sum
        float z = 0.0f;
        for (int q = 0; q < parts; ++q) z += injr[q * HC + threadIdx.x];
        injf[threadIdx.x] = 2.0f * sigm_f(z);
    }
    extern __shared__ char dyn[];
    block_q8_1 * yq = (block_q8_1 *) dyn;                  // rank / 32 blocks
    __shared__ int last;
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS;
    for (int b = wid; b < rank / QK8_1; b += MIX_NW) {     // (sd: raw sums, in parts)
        float z = 0.0f;
        for (int q = 0; q < parts; ++q) z += sd[q * rank + b * QK8_1 + lane];
        q81_store(yq + b, silu_f(z));
    }
    __syncthreads();
    const int grp = blockIdx.x, k = blockIdx.y;
    const int e0 = grp * 32 + wid * MIX_RPW;
    constexpr int qk = qt<T>::qk, qi = qt<T>::qi, vdr = qt<T>::vdr, lpb = qi / vdr, bpi = WS / lpb;
    const int bpr = rank / qk, kqs = vdr * (lane % lpb);
    float acc[MIX_RPW];
#pragma unroll
    for (int i = 0; i < MIX_RPW; ++i) acc[i] = 0.0f;
    for (int kbx = lane / lpb; kbx < bpr; kbx += bpi) {
        const block_q8_1 * y = yq + kbx * (qk / QK8_1);
#pragma unroll
        for (int i = 0; i < MIX_RPW; ++i) acc[i] += qt<T>::dot(up, y, (int) (((int64_t) k * E + e0 + i) * srb + kbx), kqs);
    }
#pragma unroll
    for (int i = 0; i < MIX_RPW; ++i) {
        const float v = wsum(acc[i]);
        if (lane == 0) gbuf[(int64_t) k * E + e0 + i] = sigm_f(v);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(cnt + grp, 1) == HC - 1;
        if (last) cnt[grp] = 0;
    }
    __syncthreads();
    if (!last || wid != 0) return;
    __threadfence();
    const int e = grp * 32 + lane;
    float s = 0.0f;
    for (int kk = 0; kk < HC; ++kk) s += ((volatile float *) gbuf)[(int64_t) kk * E + e] * xn[(int64_t) kk * E + e];
    s *= scale;
    h[e] = s;
    q81_store(hq + e / QK8_1, s);
}

// The same with a block per 32 e and all HC copies (a warp per e, its HC rows together): h and its q8_1 block made in
// the block, no counters or second pass. (TIERLM_ENGINE_FUSE=0: k_hcmix.)
template <ggml_type T>
static __global__ void __launch_bounds__(1024) k_hcmix2(const void * up, int64_t srb, const float * sd, int rank, int parts, const float * xn,
                                                       float * h, block_q8_1 * hq, int E, int HC, float scale,
                                                       const float * injr, float * injf, int64_t rowb) {
    for (int k = 0; k < HC; ++k) l2_hint((const char *) up + ((int64_t) k * E + blockIdx.x * 32) * rowb, 32 * rowb);
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    if (injf && blockIdx.x == 0 && threadIdx.x < HC) {      // each copy's share: 2 sigmoid of its parts' sum
        float z = 0.0f;
        for (int q = 0; q < parts; ++q) z += injr[q * HC + threadIdx.x];
        injf[threadIdx.x] = 2.0f * sigm_f(z);
    }
    extern __shared__ char dyn[];
    block_q8_1 * yq = (block_q8_1 *) dyn;                  // rank / 32 blocks
    __shared__ float hs[32];
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS;
    const int e = blockIdx.x * 32 + wid;
    float xv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] = k < HC && lane == 0 ? xn[(int64_t) k * E + e] : 0.0f;
    for (int b = wid; b < rank / QK8_1; b += 32) {          // (sd: raw sums, in parts)
        float z = 0.0f;
        for (int q = 0; q < parts; ++q) z += sd[q * rank + b * QK8_1 + lane];
        q81_store(yq + b, silu_f(z));
    }
    __syncthreads();
    constexpr int qk = qt<T>::qk, qi = qt<T>::qi, vdr = qt<T>::vdr, lpb = qi / vdr, bpi = WS / lpb;
    const int bpr = rank / qk, kqs = vdr * (lane % lpb);
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    for (int kbx = lane / lpb; kbx < bpr; kbx += bpi) {
        const block_q8_1 * y = yq + kbx * (qk / QK8_1);
#pragma unroll
        for (int k = 0; k < 8; ++k) if (k < HC) acc[k] += qt<T>::dot(up, y, (int) (((int64_t) k * E + e) * srb + kbx), kqs);
    }
    float hv = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k < HC) { const float v = wsum(acc[k]); hv += sigm_f(v) * xv[k]; }
    if (lane == 0) hs[wid] = hv * scale;
    __syncthreads();
    if (wid == 0) {
        const float v = hs[lane];
        h[blockIdx.x * 32 + lane] = v;
        q81_store(hq + blockIdx.x, v);
    }
}

// ---- Gated DeltaNet, one token ----
// The short causal convolution (KC taps, the last KC - 1 inputs kept per channel: state [KC - 1, conv_dim]), silu, and
// q and k normed to length 1 per head. One block a head's S channels (q heads, then k heads, then v heads). Block 0
// also makes each value head's beta = sigmoid(b) and log-decay softplus(a + dt) * A.
static __global__ void k_dnconv(const float * proj, const float * ba, const float * conv_w, float * conv_state,
                                const float * dt, const float * A, float * dq, float * dk, float * dv, float * beta, float * dec,
                                int S, int Hk, int Hv, int KC, float eps) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    __shared__ float scratch[32];
    const int b = blockIdx.x, t = threadIdx.x;
    const int c = b * S + t;
    float * st = conv_state + (int64_t) c * (KC - 1);
    const float x = proj[c];
    const float * w = conv_w + (int64_t) c * KC;
    float o = x * w[KC - 1];
    for (int k = 0; k < KC - 1; ++k) o += st[k] * w[k];
    for (int k = 0; k < KC - 2; ++k) st[k] = st[k + 1];
    if (KC > 1) st[KC - 2] = x;
    o = silu_f(o);
    if (b < 2 * Hk) {                                      // q or k: x / sqrt(sum x^2 + eps), as tierlm's l2 (via rms_norm)
        const float ss = bsum(o * o, scratch);
        o *= rsqrtf(ss + eps);
        (b < Hk ? dq : dk)[(b % Hk) * S + t] = o;
    } else {
        dv[(b - 2 * Hk) * S + t] = o;
    }
    if (b == 0) {
        for (int hh = t; hh < Hv; hh += blockDim.x) {
            beta[hh] = sigm_f(ba[hh]);
            dec[hh]  = softplus_f(ba[Hv + hh] + dt[hh]) * A[hh];
        }
    }
}

// The memory's step for one value head (state S x S, kept transposed: M[j S + i] = S[i][j], as ggml keeps it):
//   M *= exp(g);  delta[j] = (v[j] - M[j] . k) beta;  M[j] += delta[j] k;  o[j] = M[j] . q / sqrt(S)
// A block a head and a quarter of its rows (4 warps, 8 rows each, their loads together); S = 128 (4 numbers a lane).
struct DnP {
    float * state;
    const float * dq, * dk, * dv, * beta, * dec;    // apart: from k_dnconv
    const float * cv, * ba, * dt, * A;              // fused: the convolution's output (q, k, v; q and k not normed yet)
    float * o;
    // fused: the last of a head's 4 blocks makes the gated norm and its q8_1 (no k_dngate)
    const float * z, * norm_w; block_q8_1 * oq; int * cnt; int sig_gate;
    int Hk, Hv;
    float eps;
};
template <bool F>
static __global__ void __launch_bounds__(128) k_dnrec(const DnP p) {
    constexpr int S = 128, RW = 8;
    const int iv = blockIdx.x, kh = iv % p.Hk;
    const int lane = threadIdx.x % WS, wk = threadIdx.x / WS;
    float4 q4, k4;
    float eg, bt;
    const float * dv;
    float * M = p.state + (int64_t) iv * S * S;            // (its own state, from the last word: read before the wait)
    const int j0 = blockIdx.y * 32 + wk * RW;
    float4 m[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) m[r] = ((float4 *) (M + (int64_t) (j0 + r) * S))[lane];
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    if constexpr (F) {
        q4 = ((const float4 *) (p.cv + kh * S))[lane];
        k4 = ((const float4 *) (p.cv + (p.Hk + kh) * S))[lane];
        const float rq = rsqrtf(wsum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w) + p.eps);
        const float rk = rsqrtf(wsum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w) + p.eps);
        q4.x *= rq; q4.y *= rq; q4.z *= rq; q4.w *= rq;
        k4.x *= rk; k4.y *= rk; k4.z *= rk; k4.w *= rk;
        bt = sigm_f(p.ba[iv]);
        eg = expf(softplus_f(p.ba[p.Hv + iv] + p.dt[iv]) * p.A[iv]);
        dv = p.cv + 2 * p.Hk * S;
    } else {
        q4 = ((const float4 *) (p.dq + kh * S))[lane];
        k4 = ((const float4 *) (p.dk + kh * S))[lane];
        eg = expf(p.dec[iv]); bt = p.beta[iv];
        dv = p.dv;
    }
    const float qs = rsqrtf((float) S);
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        float4 & x = m[r];
        x.x *= eg; x.y *= eg; x.z *= eg; x.w *= eg;
        const float sk = wsum(x.x * k4.x + x.y * k4.y + x.z * k4.z + x.w * k4.w);
        const float d = (dv[iv * S + j0 + r] - sk) * bt;
        x.x += d * k4.x; x.y += d * k4.y; x.z += d * k4.z; x.w += d * k4.w;
        const float sq = wsum(x.x * q4.x + x.y * q4.y + x.z * q4.z + x.w * q4.w);
        ((float4 *) (M + (int64_t) (j0 + r) * S))[lane] = x;
        if (lane == 0) p.o[iv * S + j0 + r] = sq * qs;
    }
    if constexpr (F) {
        __shared__ int last;
        __shared__ float scratch[32];
        __threadfence();                                   // (each lane 0's outputs seen by the head's last block)
        __syncthreads();
        if (threadIdx.x == 0) last = atomicAdd(p.cnt + iv, 1) == (int) gridDim.y - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        const int j = threadIdx.x;
        const float v = ((const volatile float *) p.o)[iv * S + j];
        const float ss = bsum(v * v, scratch);
        const float zz = p.z[iv * S + j];
        const float val = v * rsqrtf(ss / S + p.eps) * p.norm_w[j] * (p.sig_gate ? sigm_f(zz) : silu_f(zz));
        q81_store(p.oq + (iv * S + j) / QK8_1, val);
        if (j == 0) p.cnt[iv] = 0;
    }
}

// The gated norm of a head's outputs: rms_norm(o) * w * gate(z), gate sigmoid (Flash-Next, Qwen4) or silu; q8_1 out.
static __global__ void __launch_bounds__(128) k_dngate(const float * o, const float * z, const float * norm_w, block_q8_1 * oq, float eps, int sig_gate) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    constexpr int S = 128;
    __shared__ float scratch[32];
    const int iv = blockIdx.x, j = threadIdx.x;
    const float v = o[iv * S + j];
    const float ss = bsum(v * v, scratch);
    const float zz = z[iv * S + j];
    const float val = v * rsqrtf(ss / S + eps) * norm_w[j] * (sig_gate ? sigm_f(zz) : silu_f(zz));
    q81_store(oq + (iv * S + j) / QK8_1, val);
}

// ---- attention ----
// NeoX rotation of the first n_rot numbers of a head held one a thread (t < hd) in sh[]: pairs (i, i + n_rot/2).
static __device__ __forceinline__ float rope_neox(const float * sh, int t, int n_rot, float pos, float base, float fscale, float mscale) {
    if (t >= n_rot) return sh[t];
    const int half = n_rot / 2, i = t % half;
    const float theta = fscale * pos * powf(base, -2.0f * i / n_rot);
    const float cs = cosf(theta) * mscale, sn = sinf(theta) * mscale;
    return t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
}

struct AttnP {
    const float * qg;           // [n_head][2 hd]: query, then gate
    const float * kk;           // [n_head_kv][hd]
    const float * vv;
    const float * q_norm;
    const float * k_norm;
    half *        k_cache;
    half *        v_cache;
    int64_t       k_row, v_row; // in halves
    float *       qbuf;         // [n_head][hd], normed and rotated
    int           n_head, n_head_kv, hd, n_rot;
    float         base, fscale, mscale, eps;
    // QSA's indexer
    const float * iq;           // [qsa_heads][qsa_dim] raw
    const float * ik;           // [qsa_dim] raw
    const float * iq_norm;
    const float * ik_norm;
    half *        kc;           // [ctx][qsa_dim]
    float *       iqbuf;        // normed and rotated
    float *       ik_out;       // the raw key, for the host
    int           qsa_heads, qsa_dim, ratio;
    const StepIn * step;
};

// Blocks: n_head (queries), n_head_kv (keys and values into the cache), and one for the indexer (when there is one).
// hd threads.
static __global__ void __launch_bounds__(256) k_attprep(const AttnP p) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    __shared__ float sh[512];
    __shared__ float scratch[32];
    const int b = blockIdx.x, t = threadIdx.x, hd = p.hd;
    const int pos = p.step->pos;
    if (b < p.n_head) {
        const float x = p.qg[(int64_t) b * 2 * hd + t];
        const float ss = bsum(x * x, scratch);
        sh[t] = x * rsqrtf(ss / hd + p.eps) * p.q_norm[t];
        __syncthreads();
        p.qbuf[b * hd + t] = rope_neox(sh, t, p.n_rot, (float) pos, p.base, p.fscale, p.mscale);
        return;
    }
    if (b < p.n_head + p.n_head_kv) {
        const int g = b - p.n_head;
        const float x = p.kk[g * hd + t];
        const float ss = bsum(x * x, scratch);
        sh[t] = x * rsqrtf(ss / hd + p.eps) * p.k_norm[t];
        __syncthreads();
        const float kr = rope_neox(sh, t, p.n_rot, (float) pos, p.base, p.fscale, p.mscale);
        p.k_cache[(int64_t) pos * p.k_row + g * hd + t] = __float2half(kr);
        p.v_cache[(int64_t) pos * p.v_row + g * hd + t] = __float2half(p.vv[g * hd + t]);
        return;
    }
    // the indexer: the raw key into its cache (and out), the queries normed and rotated, and a block's key when this
    // token finishes one: the mean of its R raw keys (as kept: f16), normed, rotated to the block's first position,
    // kept where its last token's raw key was
    const int D = p.qsa_dim, R = p.ratio;
    if (t < D) {
        const float raw = p.ik[t];
        p.kc[(int64_t) pos * D + t] = __float2half(raw);
        p.ik_out[t] = raw;
    }
    for (int h = 0; h < p.qsa_heads; ++h) {
        const float x = t < D ? p.iq[h * D + t] : 0.0f;
        const float ss = bsum(x * x, scratch);
        if (t < D) sh[t] = x * rsqrtf(ss / D + p.eps) * p.iq_norm[t];
        __syncthreads();
        if (t < D) p.iqbuf[h * D + t] = rope_neox(sh, t, p.n_rot, (float) pos, p.base, 1.0f, 1.0f);
        __syncthreads();
    }
    if ((pos + 1) % R == 0) {
        __syncthreads();
        float m = 0.0f;
        if (t < D) {
            for (int j = 0; j < R; ++j) m += __half2float(p.kc[(int64_t) (pos - R + 1 + j) * D + t]);
            m /= R;
        }
        const float ss = bsum(t < D ? m * m : 0.0f, scratch);
        if (t < D) sh[t] = m * rsqrtf(ss / D + p.eps) * p.ik_norm[t];
        __syncthreads();
        if (t < D) {
            const float v = rope_neox(sh, t, p.n_rot, (float) (pos - R + 1), p.base, 1.0f, 1.0f);
            p.kc[(int64_t) pos * D + t] = __float2half(v);
        }
    }
}

// QSA: past the budget a query attends to the budget / R blocks its indexer scores highest among the whole blocks it
// can see, and to its own unfinished block. Scores: sum over the indexer's heads of relu(q_h . block key) / sqrt(D).
struct QsaP {
    const half *  kc;
    const float * iq;           // normed, rotated [heads][D]
    float *       score;        // [ctx / R]
    int *         sel;          // [top]: the blocks kept
    int *         info;         // [0]: sparse (1) or not; [1]: the span's length L
    int           heads, D, R, top;
    const StepIn * step;
};

static __global__ void __launch_bounds__(256) k_qsa_score(const QsaP p) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    extern __shared__ float qs[];                          // heads x D
    const int pos = p.step->pos, nb = (pos + 1) / p.R;
    if (nb <= p.top) return;
    for (int i = threadIdx.x; i < p.heads * p.D; i += blockDim.x) qs[i] = p.iq[i];
    __syncthreads();
    const int lane = threadIdx.x % WS;
    const int nper = p.D / WS;                             // numbers a lane (D = 128: 4)
    const int warps = gridDim.x * (blockDim.x / WS);
    const float inv = rsqrtf((float) p.D);
    for (int b = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS; b < nb; b += warps) {
        const half * k = p.kc + (int64_t) (b * p.R + p.R - 1) * p.D;
        float kv[8];
        for (int j = 0; j < nper; ++j) kv[j] = __half2float(k[lane * nper + j]);
        float s = 0.0f;
        for (int h = 0; h < p.heads; ++h) {
            float d = 0.0f;
            for (int j = 0; j < nper; ++j) d += kv[j] * qs[h * p.D + lane * nper + j];
            d = wsum(d);
            s += fmaxf(d, 0.0f);
        }
        if (lane == 0) p.score[b] = s * inv;
    }
}

// The top `top` blocks of the scores (exactly that many: ties taken in any order), by a radix select on the scores'
// bits, 8 at a time. One block of 1024 threads. Also writes the span: plain (positions 0..pos) or sparse.
static __device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static __global__ void __launch_bounds__(1024) k_qsa_select(const QsaP p) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, mask_hi, want, taken;
    const int pos = p.step->pos, nb = (pos + 1) / p.R;
    if (nb <= p.top) {
        if (threadIdx.x == 0) { p.info[0] = 0; p.info[1] = pos + 1; }
        return;
    }
    if (threadIdx.x == 0) { prefix = 0; mask_hi = 0; want = p.top; taken = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < nb; b += blockDim.x) {
            const uint32_t k = f2key(p.score[b]);
            if ((k & mask_hi) == prefix) atomicAdd(&hist[(k >> shift) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {                            // the digit where the top `want` end
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) { if (acc + hist[d] >= want) break; acc += hist[d]; }
            want -= acc;
            prefix |= (uint32_t) d << shift;
            mask_hi |= 0xffu << shift;
        }
        __syncthreads();
    }
    // prefix is the top-th largest key; everything above it is kept, and `want` of those equal to it
    const uint32_t thr = prefix;
    __shared__ uint32_t n_above;
    if (threadIdx.x == 0) n_above = 0;
    __syncthreads();
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const uint32_t k = f2key(p.score[b]);
        if (k > thr) { const uint32_t at = atomicAdd(&n_above, 1u); p.sel[at] = b; }
    }
    __syncthreads();
    const uint32_t base = n_above;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const uint32_t k = f2key(p.score[b]);
        if (k == thr) {
            const uint32_t at = atomicAdd(&taken, 1u);
            if (at < want) p.sel[base + at] = b;
        }
    }
    if (threadIdx.x == 0) { p.info[0] = 1; p.info[1] = p.top * p.R + (pos - nb * p.R + 1); }
}

// Attention for one token over its span, in NSPLIT parts (each writes its own partial result, then k_attcomb):
// a block a key/value head and part, its G = n_head / n_head_kv query heads together. Tiles of 32 positions: each
// warp scores 4 positions against all G heads, then the softmax's running max and sum per head, then each thread one
// of the head's hd numbers of the weighted values for all G heads.
constexpr int ATT_SPLIT = 32;
constexpr int ATT_GMAX = 16;

struct AttP {
    const float * q;            // [n_head][hd]
    const half *  k_cache;
    const half *  v_cache;
    int64_t       k_row, v_row;
    float *       part_o;       // [n_head][NSPLIT][hd]
    float *       part_m;       // [n_head][NSPLIT]
    float *       part_l;
    int           n_head, n_head_kv, hd;
    float         scale;
    const int *   sel;          // QSA blocks (sparse)
    const int *   info;         // null: plain span 0..pos
    int           R;
    const StepIn * step;
};

template <int HD>
static __global__ void __launch_bounds__(256) k_attn(const AttP p) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    constexpr int NW = 8, TILE = 32, PER = HD / WS;
    const int g = blockIdx.x, split = blockIdx.y;
    const int G = p.n_head / p.n_head_kv;
    __shared__ float qs[ATT_GMAX * HD];
    __shared__ float sc[TILE][ATT_GMAX];
    __shared__ float mrun[ATT_GMAX], lrun[ATT_GMAX], alpha[ATT_GMAX];
    __shared__ int   pidx[TILE];
    const int pos = p.step->pos;
    const bool sparse = p.info && p.info[0];
    const int L = p.info ? p.info[1] : pos + 1;
    const int chunk = (L + ATT_SPLIT - 1) / ATT_SPLIT;
    const int c0 = split * chunk, c1 = min(L, c0 + chunk);
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i] = p.q[(int64_t) (g * G) * HD + i];
    if (threadIdx.x < ATT_GMAX) { mrun[threadIdx.x] = -INFINITY; lrun[threadIdx.x] = 0.0f; }
    float acc[ATT_GMAX];
    for (int h = 0; h < ATT_GMAX; ++h) acc[h] = 0.0f;
    __syncthreads();
    const int lane = threadIdx.x % WS, wk = threadIdx.x / WS;
    const int nb = (pos + 1) / p.R, top_span = sparse ? L - (pos - nb * p.R + 1) : 0;
    for (int t0 = c0; t0 < c1; t0 += TILE) {
        const int nt = min(TILE, c1 - t0);
        if (threadIdx.x < nt) {
            const int i = t0 + threadIdx.x;
            pidx[threadIdx.x] = !sparse ? i : i < top_span ? p.sel[i / p.R] * p.R + i % p.R : nb * p.R + (i - top_span);
        }
        __syncthreads();
        for (int tt = wk; tt < nt; tt += NW) {
            const half * kr = p.k_cache + (int64_t) pidx[tt] * p.k_row + g * HD;
            float kv[PER];
#pragma unroll
            for (int j = 0; j < PER; ++j) kv[j] = __half2float(kr[lane * PER + j]);
            for (int h = 0; h < G; ++h) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) d += kv[j] * qs[h * HD + lane * PER + j];
                d = wsum(d);
                if (lane == 0) sc[tt][h] = d * p.scale;
            }
        }
        __syncthreads();
        if (threadIdx.x < G) {                             // the running max and sum, and each score's weight
            const int h = threadIdx.x;
            float mx = mrun[h];
            for (int tt = 0; tt < nt; ++tt) mx = fmaxf(mx, sc[tt][h]);
            const float a = expf(mrun[h] - mx);
            float l = lrun[h] * a;
            for (int tt = 0; tt < nt; ++tt) { const float e = expf(sc[tt][h] - mx); sc[tt][h] = e; l += e; }
            mrun[h] = mx; lrun[h] = l; alpha[h] = a;
        }
        __syncthreads();
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            for (int h = 0; h < G; ++h) acc[h] *= alpha[h];
            for (int tt = 0; tt < nt; ++tt) {
                const float v = __half2float(p.v_cache[(int64_t) pidx[tt] * p.v_row + g * HD + d]);
                for (int h = 0; h < G; ++h) acc[h] += sc[tt][h] * v;
            }
        }
        __syncthreads();
    }
    for (int d = threadIdx.x; d < HD; d += blockDim.x)
        for (int h = 0; h < G; ++h) p.part_o[((int64_t) (g * G + h) * ATT_SPLIT + split) * HD + d] = acc[h];
    if (threadIdx.x < G) {
        p.part_m[(g * G + threadIdx.x) * ATT_SPLIT + split] = mrun[threadIdx.x];
        p.part_l[(g * G + threadIdx.x) * ATT_SPLIT + split] = lrun[threadIdx.x];
    }
}

// The parts combined, times the head's output gate sigmoid(gate), written as q8_1 (hd threads, one block a head).
static __global__ void __launch_bounds__(256) k_attcomb(const float * part_o, const float * part_m, const float * part_l,
                                                        const float * qg, block_q8_1 * oq, int hd, float * o_out) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    const int h = blockIdx.x, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < ATT_SPLIT; ++s) M = fmaxf(M, part_m[h * ATT_SPLIT + s]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < ATT_SPLIT; ++s) {
        const float m = part_m[h * ATT_SPLIT + s];
        if (m == -INFINITY) continue;
        const float w = expf(m - M);
        num += w * part_o[((int64_t) h * ATT_SPLIT + s) * hd + d];
        den += w * part_l[h * ATT_SPLIT + s];
    }
    const float o = (den > 0.0f ? num / den : 0.0f) * sigm_f(qg[(int64_t) h * 2 * hd + hd + d]);
    if (o_out) o_out[h * hd + d] = o;
    q81_store(oq + (h * hd + d) / QK8_1, o);
}

// ---- the router: softmax over the experts, the top n_used, their weights (renormed, scaled) ----
// One warp: each lane holds n_expert / 32 probabilities in registers, so the softmax and each round of picking the
// largest are shuffles only (no block-wide waits).
// ---- the chosen experts' gate and up, silu(gate) x up, as q8_1 ----
// blockIdx.y: the pick; blockIdx.x: 32 of its F rows, a warp a row (gate then up), so the block makes one q8_1 block.
// (Measured: smaller blocks, or 4 warps a row, were slower.) gate_up (one tensor: gate rows then up rows) or gate and
// up apart. Each pick's scale (NVFP4 files) times gate and up.
constexpr int GU_RB = 32;                          // rows a block (a warp each: its gate and up), one q8_1 block
struct ExpP {
    const void * gu; int64_t gu_srb, gu_sexp;   // in blocks: a row, an expert
    const void * g;  int64_t g_srb, g_sexp;
    const void * u;  int64_t u_srb, u_sexp;
    const float * sc_gu, * sc_g, * sc_u;
    const block_q8_1 * hq;
    const int * sel;            // null: one "expert" at offset 0
    block_q8_1 * actq;          // [picks][F / 32]
    int F, K;
    TopkP tk;                   // (tk.logits set) each block picks the experts itself from the router's logits; block
                                // (0, 0) writes the picks (tk.sel, tk.wsel) for the down kernel: no top-k kernel
};

template <ggml_type T>
static __global__ void __launch_bounds__(1024) k_expgu(const ExpP p) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    __shared__ float a[32];
    __shared__ int ssel[16];
    __shared__ float swsel[16];
    const int j = blockIdx.y, f0 = blockIdx.x * 32;
    int e;
    if (p.tk.logits) {
        if (threadIdx.x < WS) {
            TopkP t = p.tk;
            const bool first = blockIdx.x == 0 && blockIdx.y == 0;
            t.sel = ssel; t.wsel = swsel;
            if (t.ne <= 8 * WS) topk_warp<8>(t); else topk_warp<32>(t);
            __syncwarp();
            if (first && threadIdx.x < t.nu) { p.tk.sel[threadIdx.x] = ssel[threadIdx.x]; p.tk.wsel[threadIdx.x] = swsel[threadIdx.x]; }
        }
        __syncthreads();
        e = ssel[j];
    } else {
        e = p.sel ? p.sel[j] : 0;
    }
    const int lane = threadIdx.x % WS, wk = threadIdx.x / WS;       // 32 warps: warp wk takes row f0 + wk
    const int bpr = p.K / qt<T>::qk;
    const int f = f0 + wk;
    float gv, uv;
    if (p.gu) {
        const int64_t r0 = (int64_t) e * p.gu_sexp / p.gu_srb;       // (rows of the whole tensor: expert e's first)
        gv = warp_row_dot<T>(p.gu, p.gu_srb, r0 + f, bpr, p.hq, lane);
        uv = warp_row_dot<T>(p.gu, p.gu_srb, r0 + p.F + f, bpr, p.hq, lane);
        gv = wsum(gv); uv = wsum(uv);
        if (p.sc_gu) { gv *= p.sc_gu[e]; uv *= p.sc_gu[e]; }
    } else {
        gv = warp_row_dot<T>(p.g, p.g_srb, (int64_t) e * p.g_sexp / p.g_srb + f, bpr, p.hq, lane);
        uv = warp_row_dot<T>(p.u, p.u_srb, (int64_t) e * p.u_sexp / p.u_srb + f, bpr, p.hq, lane);
        gv = wsum(gv); uv = wsum(uv);
        if (p.sc_g) gv *= p.sc_g[e];
        if (p.sc_u) uv *= p.sc_u[e];
    }
    if (lane == 0) a[wk] = silu_f(gv) * uv;
    __syncthreads();
    if (wk == 0) q81_store(p.actq + (int64_t) j * (p.F / QK8_1) + f0 / QK8_1, a[lane]);
}

// ---- the chosen experts' down products, weighted and summed: y[r] ----
// 8 rows a block, a warp a pick (n_used <= 16 warps).
struct DownP {
    const void * d; int64_t srb, sexp;          // in blocks
    const int * sel; const float * wsel;
    const float * sc_down;
    const block_q8_1 * actq;
    float * y;                                  // (if set) the experts' sum, before the shared expert: for traces
    float * X; const float * inj;               // the sum (with the shared expert) goes into every copy k with inj[k]
    const float * ysh; const float * sg;        // the shared expert's down product, its gate (sigmoid; or none)
    int F, nu, E, HC, sgp;
};
template <ggml_type T>
static __global__ void k_expdown(const DownP p) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    constexpr int RB = 4;                                  // rows a block
    __shared__ float part[16][RB];
    const int lane = threadIdx.x % WS, j = threadIdx.x / WS;
    const int r0 = blockIdx.x * RB;
    constexpr int qk = qt<T>::qk, qi = qt<T>::qi, vdr = qt<T>::vdr, lpb = qi / vdr, bpi = WS / lpb;
    const int bpr = p.F / qk, kqs = vdr * (lane % lpb);
    float px[8], pysh = 0.0f, psg = 0.0f;         // the epilogue's numbers, read while the dots run
    if (threadIdx.x < RB) {
        const int r = r0 + threadIdx.x;
#pragma unroll
        for (int k = 0; k < 8; ++k) px[k] = k < p.HC ? p.X[(int64_t) k * p.E + r] : 0.0f;
        if (p.ysh) { pysh = p.ysh[r]; if (p.sg) for (int q = 0; q < (p.sgp > 1 ? p.sgp : 1); ++q) psg += p.sg[q]; }
    }
    const int e = p.sel[j];
    const int64_t er = (int64_t) e * p.sexp / p.srb;
    const block_q8_1 * a = p.actq + (int64_t) j * (p.F / QK8_1);
    float acc[RB] = {};
    for (int kbx = lane / lpb; kbx < bpr; kbx += bpi) {     // the rows' loads together
#pragma unroll
        for (int i = 0; i < RB; ++i) acc[i] += qt<T>::dot(p.d, a + kbx * (qk / QK8_1), (int) ((er + r0 + i) * p.srb + kbx), kqs);
    }
    const float wj = p.wsel[j] * (p.sc_down ? p.sc_down[e] : 1.0f);
#pragma unroll
    for (int i = 0; i < RB; ++i) {
        const float v = wsum(acc[i]);
        if (lane == 0) part[j][i] = v * wj;
    }
    __syncthreads();
    if (threadIdx.x < RB) {
        const int r = r0 + threadIdx.x;
        float s = 0.0f;
        for (int jj = 0; jj < p.nu; ++jj) s += part[jj][threadIdx.x];
        if (p.y) p.y[r] = s;
        if (p.ysh) s += (p.sg ? sigm_f(psg) : 1.0f) * pysh;
#pragma unroll
        for (int k = 0; k < 8; ++k) if (k < p.HC) p.X[(int64_t) k * p.E + r] = px[k] + s * p.inj[k];
    }
}

// ---- PLE: the n-gram rows' value, gated per copy by key . query, normed, through the dilated causal convolution ----
// One block a copy k: key and query normed over the copy, g = sum(key query) / sqrt(E), sign(g) sqrt(|g|), sigmoid;
// gv = value g; then normed (conv norm) into the convolution (taps ngram apart, state [C, SL]), silu, and
// X[k] += gv + conv.
struct PleP {
    float * X;
    const float * key;          // [HC E] (the key product)
    const float * val;          // [E]
    const float * nk, * nq, * nc, * conv;
    float * state;              // [SL][C]
    int E, HC, K, DIL;
    float eps;
};
constexpr int PLE_SL_MAX = 32;                     // state rows read into registers at once (more: the slow loop)
static __global__ void __launch_bounds__(1024) k_ple(const PleP p) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    __shared__ float scratch[32];
    const int k = blockIdx.x;
    const int64_t C = (int64_t) p.HC * p.E, off = (int64_t) k * p.E;
    const int SL = (p.K - 1) * p.DIL;
    float sk = 0.0f, sq = 0.0f;
    for (int e = threadIdx.x; e < p.E; e += blockDim.x) { const float a = p.key[off + e], b = p.X[off + e]; sk += a * a; sq += b * b; }
    sk = bsum(sk, scratch);
    sq = bsum(sq, scratch);
    const float rk = rsqrtf(sk / p.E + p.eps), rq = rsqrtf(sq / p.E + p.eps);
    float dot = 0.0f;
    for (int e = threadIdx.x; e < p.E; e += blockDim.x)
        dot += p.key[off + e] * rk * p.nk[off + e] * p.X[off + e] * rq * p.nq[off + e];
    dot = bsum(dot, scratch) / sqrtf((float) p.E);
    const float gt = sigm_f(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
    float sg = 0.0f;
    for (int e = threadIdx.x; e < p.E; e += blockDim.x) { const float gv = p.val[e] * gt; sg += gv * gv; }
    sg = bsum(sg, scratch);
    const float rg = rsqrtf(sg / p.E + p.eps);
    for (int e = threadIdx.x; e < p.E; e += blockDim.x) {
        const int64_t c = off + e;
        const float gv = p.val[e] * gt;
        const float gvn = gv * rg * p.nc[c];
        // taps: row k DIL of [state (SL rows) | this input]
        float acc = 0.0f;
        if (SL <= PLE_SL_MAX) {                            // the state's rows read all at once, then shifted
            float st[PLE_SL_MAX];
#pragma unroll
            for (int r = 0; r < PLE_SL_MAX; ++r) st[r] = r < SL ? p.state[(int64_t) r * C + c] : 0.0f;
            for (int t = 0; t < p.K; ++t) {
                const int r = t * p.DIL;
                float xin = gvn;
#pragma unroll
                for (int q = 0; q < PLE_SL_MAX; ++q) if (q == r && r < SL) xin = st[q];
                acc += xin * p.conv[c * p.K + t];
            }
#pragma unroll
            for (int r = 0; r + 1 < PLE_SL_MAX; ++r) if (r + 1 < SL) p.state[(int64_t) r * C + c] = st[r + 1];
        } else {
            for (int t = 0; t < p.K; ++t) {
                const int r = t * p.DIL;
                const float xin = r < SL ? p.state[(int64_t) r * C + c] : gvn;
                acc += xin * p.conv[c * p.K + t];
            }
            for (int r = 0; r + 1 < SL; ++r) p.state[(int64_t) r * C + c] = p.state[(int64_t) (r + 1) * C + c];
        }
        if (SL > 0) p.state[(int64_t) (SL - 1) * C + c] = gvn;
        p.X[c] += gv + silu_f(acc);
    }
}


template <typename W>
static __global__ void k_to_f32(const W * src, float * dst, int64_t n) {
    TLM_PDL_WAIT();
    TLM_PDL_LAUNCH();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = wf<W>(src, i);
}

// ================================ the host side ================================

// TIERLM_ENGINE_FUSE=0: the router's expert picks and the shared expert's branch as plain steps (to compare)
static bool fuse_on() { static const bool on = [] { const char * e = getenv("TIERLM_ENGINE_FUSE"); return !(e && e[0] == '0'); }(); return on; }
static int64_t srb_of(const ggml_tlm_mat & m) { return (int64_t) (m.nb1 / ggml_type_size((ggml_type) m.type)); }

struct Engine {
    int device = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t side = nullptr;     // the shared expert runs here, alongside the router and the experts
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    ggml_tlm_model m{};
    std::vector<ggml_tlm_layer> layers;
    std::string err;
    bool graphs = true;
    const ggml_tlm_layer * dn_next = nullptr;  // set for DeltaNet's in products: EPI_DNCONV segs convolve with its weights
    int ks_next = 1;                 // set for a mixer's down products: each row in this many parts (EPI_PART)
    bool trace = false;          // TIERLM_ENGINE_TRACE=1: each layer's results summed, as TIERLM_TRACE prints ggml's (no graph)
    cudaGraphExec_t exec = nullptr;
    int steps = 0;

    // working memory on the card
    float *X = nullptr, *tbuf = nullptr, *gmix = nullptr, *xn = nullptr, *sd = nullptr, *inj = nullptr, *injf = nullptr, *h = nullptr;
    float *proj = nullptr, *dno = nullptr, *ba = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr, *beta = nullptr, *dec = nullptr, *dcv = nullptr;
    float *qg = nullptr, *kk = nullptr, *vv = nullptr, *qbuf = nullptr, *iq = nullptr, *ik = nullptr, *iqbuf = nullptr, *score = nullptr;
    float *part_o = nullptr, *part_m = nullptr, *part_l = nullptr;
    float *rlog = nullptr, *shg = nullptr, *shu = nullptr, *sgraw = nullptr, *wsel = nullptr, *yexp = nullptr, *ysh = nullptr, *logits = nullptr, *pkey = nullptr, *pval = nullptr;
    float *embd = nullptr, *ple = nullptr, *idxk = nullptr;
    block_q8_1 *xq = nullptr, *hq = nullptr, *oq = nullptr, *actq = nullptr, *shq = nullptr;
    int *sel = nullptr, *qsel = nullptr, *qinfo = nullptr, *mixcnt = nullptr, *dncnt = nullptr;
    StepIn * d_step = nullptr;
    std::vector<void *> allocs;
    // pinned host memory: the step's inputs and outputs (the graph copies from and to these)
    StepIn * h_step = nullptr;
    float * h_embd = nullptr, * h_ple = nullptr, * h_logits = nullptr, * h_idx = nullptr;

    bool fail(const std::string & why) { if (err.empty()) err = why; return false; }

    // kernels on the stream; with pdl (sm_90+, TIERLM_ENGINE_PDL=0: off) each may start while the one before finishes
    bool pdl = false;
    template <typename... K, typename... A>
    void launch(void (*k)(K...), dim3 g, dim3 b, size_t smem, A &&... args) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        k<<<g, b, smem, stream>>>(std::forward<A>(args)...);
#else
        if (!pdl) { k<<<g, b, smem, stream>>>(std::forward<A>(args)...); return; }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...);
#endif
    }

    template <typename P> bool dalloc(P *& p, size_t n) {
        void * v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n, 16)) != cudaSuccess) { (void) cudaGetLastError(); return fail("not enough VRAM for the engine's working memory"); }
        cudaMemset(v, 0, std::max<size_t>(n, 16));
        allocs.push_back(v);
        p = (P *) v;
        return true;
    }
    template <typename P> bool halloc(P *& p, size_t n) {
        void * v = nullptr;
        if (cudaMallocHost(&v, std::max<size_t>(n, 16)) != cudaSuccess) { (void) cudaGetLastError(); return fail("couldn't pin host memory for the engine"); }
        memset(v, 0, std::max<size_t>(n, 16));
        p = (P *) v;
        return true;
    }

    ~Engine() {
        if (exec) cudaGraphExecDestroy(exec);
        for (void * v : allocs) cudaFree(v);
        for (void * v : {(void *) h_step, (void *) h_embd, (void *) h_ple, (void *) h_logits, (void *) h_idx}) if (v) cudaFreeHost(v);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
        if (side) cudaStreamDestroy(side);
        if (stream) cudaStreamDestroy(stream);
    }

    void trinj(const char * what, int li) { tr(what, li, injf, m.hc); }   // (injf: each copy's share, as ggml's inj)
    void tr(const char * what, int li, const float * d, int64_t n) {
        if (!trace) return;
        cudaStreamSynchronize(stream);
        std::vector<float> v((size_t) n);
        cudaMemcpy(v.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
        double sm = 0, ss = 0;
        for (float f : v) { sm += f; ss += (double) f * f; }
        char name[64];
        snprintf(name, sizeof name, "%s-%d", what, li);
        fprintf(stderr, "trace %-16s [%lld,1,1] sum %.6g rms %.6g | last: %.5g %.5g %.5g %.5g\n", name, (long long) n, sm, std::sqrt(ss / std::max<int64_t>(1, n)),
                v[0], n > 1 ? v[1] : 0.0f, n > 2 ? v[2] : 0.0f, n > 3 ? v[3] : 0.0f);
    }

    // ---- launches ----
    bool check(const char * what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return fail(std::string(what) + ": " + cudaGetErrorString(e));
        return true;
    }

    // Matrices of one type reading the same input (q8_1 y, or floats yf made q8_1 in each block).
    bool qgemv(Segs p, int type, const char * what) {
        p.ks = ks_next;
        if (dn_next) {
            p.cw = dn_next->conv_w; p.cst = dn_next->conv_state; p.cout = dcv;
            p.cd = 2 * m.ssm_state * m.ssm_k_heads + m.ssm_state * m.ssm_v_heads; p.kc = m.ssm_conv;
        }
        const int ks = p.ks > 1 ? p.ks : 1;
        int blocks = 0;
        for (int i = 0; i < p.n; ++i) { p.start[i] = blocks; blocks += p.s[i].rows * ks; }
        p.start[p.n] = blocks;
        if (blocks == 0) return true;
        const size_t smem = p.yf ? (size_t) (p.k / QK8_1) * sizeof(block_q8_1) : 0;
        // few rows of long inputs (the mixers' down/inject: 260 rows of 8192): 8 warps a row, so the card is busier
        const bool wide = blocks < 1024 && p.k >= 4096;
        switch (type) {
#define X(T) case T: if (wide) launch(k_qgemv<T, 8>, blocks, 8 * WS, smem, p); else launch(k_qgemv<T, QG_NW>, blocks, QG_NW * WS, smem, p); break;
            TLM_QTYPES(X)
#undef X
            default: return fail(std::string(what) + ": weight type " + ggml_type_name((ggml_type) type) + " isn't read by the engine");
        }
        return check(what);
    }
    bool fgemv(Segs p, int type, const char * what) {
        p.ks = ks_next > 1 && p.k % (ks_next * 16) == 0 ? ks_next : 1;
        const int ks = p.ks;
        int blocks = 0;
        for (int i = 0; i < p.n; ++i) { p.start[i] = blocks; blocks += p.s[i].rows * ks; }
        p.start[p.n] = blocks;
        if (blocks == 0) return true;
        switch (type) {
            case GGML_TYPE_F32:  launch(k_fgemv<float>, blocks, FG_NW * WS, 0, p); break;
            case GGML_TYPE_F16:  launch(k_fgemv<half>, blocks, FG_NW * WS, 0, p); break;
            case GGML_TYPE_BF16: launch(k_fgemv<nv_bfloat16>, blocks, FG_NW * WS, 0, p); break;
            default: return fail(std::string(what) + ": weight type " + ggml_type_name((ggml_type) type) + " isn't read by the engine");
        }
        return check(what);
    }
    static Seg seg(const ggml_tlm_mat & w, int epi, float * out, float scale = 1.0f, int64_t row0 = 0, int rows = -1) {
        Seg s{};
        s.w = (const char *) w.data + row0 * w.nb1;
        s.srb = srb_of(w);
        s.rowb = (int64_t) w.nb1;
        s.rows = rows >= 0 ? rows : (int) w.ne1;
        s.epi = epi; s.out = out; s.scale = scale;
        return s;
    }
    Segs segs_base() const {
        Segs p{};
        p.X = X; p.inj = injf; p.E = m.n_embd; p.HC = m.hc;
        return p;
    }
    // A set of products from one input: grouped by weight type, a launch a type. Float types read yf; the others y
    // (or yf, made q8_1 in each block, when y is null).
    bool products(std::vector<std::pair<ggml_tlm_mat, Seg>> list, const block_q8_1 * y, const float * yf, int k, const char * what,
                  const float * add = nullptr, const float * gate = nullptr) {
        while (!list.empty()) {
            const int t = list[0].first.type;
            Segs p = segs_base();
            p.y = ftype_ok(t) ? nullptr : y;
            p.yf = ftype_ok(t) ? yf : (y ? nullptr : yf);
            p.k = k; p.add = add; p.gate = gate;
            std::vector<std::pair<ggml_tlm_mat, Seg>> rest;
            for (auto & e : list) {
                if (e.first.type == t && p.n < 4) p.s[p.n++] = e.second;
                else rest.push_back(e);
            }
            if (!(ftype_ok(t) ? fgemv(p, t, what) : qgemv(p, t, what))) return false;
            list.swap(rest);
        }
        return true;
    }

    // a stream mixer: norm, down/inject, up and the gated mean; h and hq out. inject: also each copy's share.
    bool mixer(const ggml_tlm_mixer & mx, bool inject, const char * what) {
        const int E = m.n_embd, HC = m.hc, rank = m.hc_rank;
        const float s = m.hc_prescaled ? 1.0f : 1.0f / HC;
        // the down/inject products keep raw sums (sd, inj; silu and 2 sigmoid where they're read), each row split in HC
        // parts (a copy each) that add up, so the few rows spread over the card
        launch(k_hcnorm, HC * (E / 256), 256, 0, X, mx.norm, xn, xq, E, m.rms_eps);
        if (!check(what)) return false;
        std::vector<std::pair<ggml_tlm_mat, Seg>> l;
        if (mx.di.data) {
            l.push_back({mx.di, seg(mx.di, EPI_PART, sd, s, 0, rank)});
            if (inject) l.push_back({mx.di, seg(mx.di, EPI_PART, inj, s, rank, HC)});
        } else {
            l.push_back({mx.down, seg(mx.down, EPI_PART, sd, s)});
            if (inject) l.push_back({mx.inj, seg(mx.inj, EPI_PART, inj, s)});
        }
        auto splits = [&](const ggml_tlm_mat & w) { return !w.data || (qtype_ok(w.type) && (HC * E / (int) ggml_blck_size((ggml_type) w.type)) % HC == 0); };
        const int ks = fuse_on() && (mx.di.data ? splits(mx.di) : splits(mx.down) && (!inject || splits(mx.inj))) ? HC : 1;
        ks_next = ks;
        const bool okd = products(l, xq, xn, HC * E, what);
        ks_next = 1;
        if (!okd) return false;
        const size_t smem = (size_t) (rank / QK8_1) * sizeof(block_q8_1);
        switch (mx.up.type) {
#define X(T) case T: if (fuse_on()) launch(k_hcmix2<T>, dim3(E / 32), 1024, smem, mx.up.data, srb_of(mx.up), sd, rank, ks, xn, h, hq, E, HC, s, inj, inject ? injf : nullptr, (int64_t) mx.up.nb1); \
                           else launch(k_hcmix<T>, dim3(E / 32, HC), MIX_NW * WS, smem, mx.up.data, srb_of(mx.up), sd, rank, ks, xn, gmix, mixcnt, h, hq, E, HC, s, inj, inject ? injf : nullptr, (int64_t) mx.up.nb1); break;
            TLM_QTYPES(X)
#undef X
            default: return fail(std::string(what) + ": the mixer's up weights are " + ggml_type_name((ggml_type) mx.up.type));
        }
        return check(what);
    }

    bool gu_launch(int type, dim3 grid, const ExpP & p, const char * what) {
        switch (type) {
#define X(T) case T: launch(k_expgu<T>, grid, GU_RB * WS, 0, p); break;
            TLM_QTYPES(X)
#undef X
            default: return fail(std::string(what) + ": expert weights of type " + ggml_type_name((ggml_type) type));
        }
        return check(what);
    }
    bool down_launch(int type, dim3 grid, int threads, const DownP & p, const char * what) {
        switch (type) {
#define X(T) case T: launch(k_expdown<T>, grid, threads, 0, p); break;
            TLM_QTYPES(X)
#undef X
            default: return fail(std::string(what) + ": expert weights of type " + ggml_type_name((ggml_type) type));
        }
        return check(what);
    }

    // ---- one token, every kernel queued on the stream (recorded once into the graph) ----
    bool record() {
        const int E = m.n_embd, HC = m.hc, S = m.ssm_state, Hk = m.ssm_k_heads, Hv = m.ssm_v_heads;
        const int CD = 2 * S * Hk + S * Hv, hd = m.head_dim, nh = m.n_head, nkv = m.n_head_kv;
        cudaMemcpyAsync(d_step, h_step, sizeof(StepIn), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(embd, h_embd, (size_t) E * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (m.ple_heads > 0) cudaMemcpyAsync(ple, h_ple, (size_t) m.ple_heads * m.ple_dim * sizeof(float), cudaMemcpyHostToDevice, stream);
        launch(k_embed, (E + 255) / 256, 256, 0, X, embd, E, HC);
        if (!check("embedding")) return false;
        for (int li = 0; li < m.n_layer; ++li) {
            const ggml_tlm_layer & L = layers[li];
            if (L.ple_key.data) {                          // the per-layer n-gram embedding
                const int K = m.ple_heads * m.ple_dim;
                if (!products({{L.ple_key, seg(L.ple_key, EPI_STORE, pkey)}, {L.ple_value, seg(L.ple_value, EPI_STORE, pval)}},
                              nullptr, ple, K, "PLE")) return false;
                PleP pp{X, pkey, pval, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv, L.ple_conv, L.ple_state, E, HC,
                        m.ple_kernel, m.ple_dil, m.rms_eps};
                launch(k_ple, HC, 1024, 0, pp);
                if (!check("PLE")) return false;
                tr("ple_res", li, X, (int64_t) HC * E);
            }
            if (!mixer(L.mix_attn, true, "attention mixer")) return false;
            tr("mix_attn", li, h, E); trinj("inj_attn", li);
            if (L.kind == GGML_TLM_DELTANET) {
                // fused (TIERLM_ENGINE_FUSE=0: apart): the convolution in the in products' epilogue, the l2 norms and
                // beta/decay in the memory's step, and the gated norm by each head's last block there
                const bool fd = fuse_on() && qtype_ok(L.qkvz.data ? L.qkvz.type : L.qkv.type) && m.ssm_conv >= 1 && m.ssm_conv <= DN_KC_MAX;
                const int ce = fd ? EPI_DNCONV : EPI_STORE;
                std::vector<std::pair<ggml_tlm_mat, Seg>> l;
                if (L.qkvz.data) l.push_back({L.qkvz, seg(L.qkvz, ce, proj)});
                else { l.push_back({L.qkv, seg(L.qkv, ce, proj)}); l.push_back({L.z, seg(L.z, EPI_STORE, proj + CD)}); }
                if (L.ba.data) l.push_back({L.ba, seg(L.ba, EPI_STORE, ba)});
                else { l.push_back({L.beta, seg(L.beta, EPI_STORE, ba)}); l.push_back({L.alpha, seg(L.alpha, EPI_STORE, ba + Hv)}); }
                if (fd) dn_next = &L;
                const bool okp = products(l, hq, h, E, "DeltaNet in");
                dn_next = nullptr;
                if (!okp) return false;
                DnP dp{};
                dp.state = L.ssm_state; dp.o = dno; dp.Hk = Hk; dp.Hv = Hv; dp.eps = m.rms_eps;
                if (fd) {
                    dp.cv = dcv; dp.ba = ba; dp.dt = L.dt; dp.A = L.a;
                    dp.z = proj + CD; dp.norm_w = L.ssm_norm; dp.oq = oq; dp.cnt = dncnt; dp.sig_gate = m.dn_sigmoid_gate;
                    launch(k_dnrec<true>, dim3(Hv, 4), 128, 0, dp);
                } else {
                    launch(k_dnconv, CD / S, S, 0, proj, ba, L.conv_w, L.conv_state, L.dt, L.a, dq, dk, dv, beta, dec, S, Hk, Hv, m.ssm_conv, m.rms_eps);
                    if (!check("DeltaNet convolution")) return false;
                    dp.dq = dq; dp.dk = dk; dp.dv = dv; dp.beta = beta; dp.dec = dec;
                    launch(k_dnrec<false>, dim3(Hv, 4), 128, 0, dp);
                    launch(k_dngate, Hv, 128, 0, dno, proj + CD, L.ssm_norm, oq, m.rms_eps, m.dn_sigmoid_gate);
                }
                if (!check("DeltaNet memory")) return false;
                if (trace) { if (!products({{L.ssm_out, seg(L.ssm_out, EPI_STORE, tbuf)}}, oq, nullptr, S * Hv, "trace")) return false; tr("attn_out", li, tbuf, E); }
                if (!products({{L.ssm_out, seg(L.ssm_out, EPI_INJECT, nullptr)}}, oq, nullptr, S * Hv, "DeltaNet out")) return false;
            } else {
                std::vector<std::pair<ggml_tlm_mat, Seg>> l = {{L.wq, seg(L.wq, EPI_STORE, qg)}, {L.wk, seg(L.wk, EPI_STORE, kk)},
                                                               {L.wv, seg(L.wv, EPI_STORE, vv)}};
                if (L.qsa_ratio) { l.push_back({L.idx_q, seg(L.idx_q, EPI_STORE, iq)}); l.push_back({L.idx_k, seg(L.idx_k, EPI_STORE, ik)}); }
                if (!products(l, hq, h, E, "attention in")) return false;
                AttnP ap{};
                ap.qg = qg; ap.kk = kk; ap.vv = vv; ap.q_norm = L.q_norm; ap.k_norm = L.k_norm;
                ap.k_cache = (half *) L.k_cache; ap.v_cache = (half *) L.v_cache;
                ap.k_row = (int64_t) (L.k_row / sizeof(half)); ap.v_row = (int64_t) (L.v_row / sizeof(half));
                ap.qbuf = qbuf; ap.n_head = nh; ap.n_head_kv = nkv; ap.hd = hd; ap.n_rot = m.n_rot;
                ap.base = m.rope_base; ap.fscale = m.rope_scale; ap.mscale = m.rope_attn_factor; ap.eps = m.rms_eps;
                ap.iq = iq; ap.ik = ik; ap.iq_norm = L.idx_q_norm; ap.ik_norm = L.idx_k_norm; ap.kc = (half *) L.kc;
                ap.iqbuf = iqbuf; ap.ik_out = idxk + (int64_t) std::max(0, L.qsa_slot) * m.qsa_dim;
                ap.qsa_heads = m.qsa_heads; ap.qsa_dim = m.qsa_dim; ap.ratio = L.qsa_ratio; ap.step = d_step;
                launch(k_attprep, nh + nkv + (L.qsa_ratio ? 1 : 0), hd, 0, ap);
                if (!check("attention prep")) return false;
                tr("attn_v", li, vv, (int64_t) nkv * hd); tr("attn_qr", li, qbuf, (int64_t) nh * hd);
                AttP at{};
                at.q = qbuf; at.k_cache = ap.k_cache; at.v_cache = ap.v_cache; at.k_row = ap.k_row; at.v_row = ap.v_row;
                at.part_o = part_o; at.part_m = part_m; at.part_l = part_l; at.n_head = nh; at.n_head_kv = nkv; at.hd = hd;
                at.scale = m.kq_scale > 0 ? m.kq_scale : 1.0f / sqrtf((float) hd);
                at.R = L.qsa_ratio ? L.qsa_ratio : 1; at.step = d_step;
                if (L.qsa_ratio) {
                    QsaP qp{(const half *) L.kc, iqbuf, score, qsel, qinfo, m.qsa_heads, m.qsa_dim, L.qsa_ratio, m.qsa_budget / L.qsa_ratio, d_step};
                    launch(k_qsa_score, 256, 256, (size_t) m.qsa_heads * m.qsa_dim * sizeof(float), qp);
                    launch(k_qsa_select, 1, 1024, 0, qp);
                    if (!check("QSA")) return false;
                    at.sel = qsel; at.info = qinfo;
                }
                if (hd == 256) launch(k_attn<256>, dim3(nkv, ATT_SPLIT), 256, 0, at);
                else           launch(k_attn<128>, dim3(nkv, ATT_SPLIT), 256, 0, at);
                launch(k_attcomb, nh, hd, 0, part_o, part_m, part_l, qg, oq, hd, trace ? tbuf : nullptr);
                if (!check("attention")) return false;
                tr("attn_o", li, tbuf, (int64_t) nh * hd);
                if (trace) { if (!products({{L.wo, seg(L.wo, EPI_STORE, tbuf)}}, oq, nullptr, hd * nh, "trace")) return false; tr("attn_out", li, tbuf, E); }
                if (!products({{L.wo, seg(L.wo, EPI_INJECT, nullptr)}}, oq, nullptr, hd * nh, "attention out")) return false;
            }
            tr("res_attn", li, X, (int64_t) HC * E);
            if (!mixer(L.mix_ffn, true, "feed-forward mixer")) return false;
            tr("mix_ffn", li, h, E); trinj("inj_ffn", li);
            // ---- the experts ----
            {
                // the shared expert on the side stream: gate/up, then its down product into ysh (the experts' down adds it)
                const bool shx = L.down_s.data != nullptr;
                const bool br = shx && fuse_on();       // (off: same work, one stream)
                if (shx) {
                    if (br) cudaEventRecord(ev_fork, stream);
                    if (br) { cudaStreamWaitEvent(side, ev_fork, 0); std::swap(stream, side); }
                    bool ok = products({{L.gate_s, seg(L.gate_s, EPI_STORE, shg)}, {L.up_s, seg(L.up_s, EPI_STORE, shu)}}, hq, h, E, "shared expert gate/up");
                    if (ok) {
                        Segs p = segs_base();
                        p.s[0] = seg(L.down_s, EPI_STORE, ysh); p.n = 1;
                        p.y = nullptr; p.yf = shg; p.yg = shu; p.k = m.n_ff_shexp;
                        ok = qgemv(p, L.down_s.type, "shared expert down");
                    }
                    if (br) { cudaEventRecord(ev_join, stream); std::swap(stream, side); }
                    if (!ok) return false;
                }
                std::vector<std::pair<ggml_tlm_mat, Seg>> l = {{L.router, seg(L.router, EPI_STORE, rlog)}};
                if (L.gate_inp_s.data) l.push_back({L.gate_inp_s, seg(L.gate_inp_s, EPI_STORE, sgraw)});
                // a float router (with the shared gate, or none) in 4 parts a row (TIERLM_ENGINE_FUSE=0: whole rows)
                const int rks = fuse_on() && ftype_ok(L.router.type) && (!L.gate_inp_s.data || L.gate_inp_s.type == L.router.type) &&
                                E % 64 == 0 ? 4 : 1;
                if (rks > 1) { l[0].second.epi = EPI_PART; if (l.size() > 1) l[1].second.epi = EPI_PART; }
                TopkP tp{rlog, m.n_expert, m.n_expert_used, m.expert_renorm, m.expert_scale != 0.0f ? m.expert_scale : 1.0f, sel, wsel, rks};
                ks_next = rks;
                const bool okr = products(l, hq, h, E, "router");
                ks_next = 1;
                if (!okr) return false;
                const bool tkf = fuse_on();             // (the experts' gate/up kernel picks them itself)
                if (!tkf) {
                    if (m.n_expert <= 8 * WS) launch(k_topk<8>, 1, 32, 0, tp);
                    else                      launch(k_topk<32>, 1, 32, 0, tp);
                }
                if (!check("router")) return false;
                const int F = m.n_ff_exp, NU = m.n_expert_used;
                ExpP ep{};
                int et;
                if (L.gate_up.data) {
                    const int64_t bs = (int64_t) ggml_type_size((ggml_type) L.gate_up.type);
                    ep.gu = L.gate_up.data; ep.gu_srb = (int64_t) L.gate_up.nb1 / bs; ep.gu_sexp = (int64_t) L.gate_up.nb2 / bs; ep.sc_gu = L.sc_gu;
                    et = L.gate_up.type;
                } else {
                    const int64_t bg = (int64_t) ggml_type_size((ggml_type) L.gate.type), bu = (int64_t) ggml_type_size((ggml_type) L.up.type);
                    ep.g = L.gate.data; ep.g_srb = (int64_t) L.gate.nb1 / bg; ep.g_sexp = (int64_t) L.gate.nb2 / bg; ep.sc_g = L.sc_gate;
                    ep.u = L.up.data; ep.u_srb = (int64_t) L.up.nb1 / bu; ep.u_sexp = (int64_t) L.up.nb2 / bu; ep.sc_u = L.sc_up;
                    et = L.gate.type;
                }
                ep.hq = hq; ep.sel = sel; ep.actq = actq; ep.F = F; ep.K = E;
                if (tkf) ep.tk = tp;
                if (!gu_launch(et, dim3(F / GU_RB, NU), ep, "experts gate/up")) return false;
                DownP dp{};
                const int64_t bd = (int64_t) ggml_type_size((ggml_type) L.down.type);
                dp.d = L.down.data; dp.srb = (int64_t) L.down.nb1 / bd; dp.sexp = (int64_t) L.down.nb2 / bd;
                dp.sel = sel; dp.wsel = wsel; dp.sc_down = L.sc_down; dp.actq = actq; dp.F = F; dp.nu = NU; dp.E = E;
                dp.y = trace ? yexp : nullptr; dp.X = X; dp.inj = injf; dp.HC = HC;
                dp.ysh = shx ? ysh : nullptr; dp.sg = shx && L.gate_inp_s.data ? sgraw : nullptr; dp.sgp = rks;
                if (br) cudaStreamWaitEvent(stream, ev_join, 0);
                if (!down_launch(L.down.type, dim3(E / 4), NU * WS, dp, "experts down")) return false;
                if (trace) {
                    cudaStreamSynchronize(stream);
                    std::vector<float> a((size_t) E, 0.0f), b((size_t) E);
                    float g = 0.0f;
                    cudaMemcpy(b.data(), yexp, (size_t) E * 4, cudaMemcpyDeviceToHost);
                    if (shx) cudaMemcpy(a.data(), ysh, (size_t) E * 4, cudaMemcpyDeviceToHost);
                    if (shx && L.gate_inp_s.data) { float gp[4] = {}; cudaMemcpy(gp, sgraw, (size_t) rks * 4, cudaMemcpyDeviceToHost); for (int q = 0; q < rks; ++q) g += gp[q]; }
                    const float gs = shx && L.gate_inp_s.data ? 1.0f / (1.0f + expf(-g)) : 1.0f;
                    for (int i = 0; i < E; ++i) a[(size_t) i] = a[(size_t) i] * gs + b[(size_t) i];
                    cudaMemcpy(tbuf, a.data(), (size_t) E * 4, cudaMemcpyHostToDevice);
                    tr("ffn_out", li, tbuf, E);
                }
            }
            tr("res", li, X, (int64_t) HC * E);
        }
        // ---- the last mixer and the head ----
        ggml_tlm_mixer last{};
        last.norm = m.out_norm; last.down = m.out_down; last.up = m.out_up;
        if (!mixer(last, false, "last mixer")) return false;
        tr("final", -1, h, E);
        if (!products({{m.head, seg(m.head, EPI_STORE, logits, 1.0f, 0, m.n_vocab)}}, hq, h, E, "output head")) return false;
        cudaMemcpyAsync(h_logits, logits, (size_t) m.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (m.n_qsa > 0) cudaMemcpyAsync(h_idx, idxk, (size_t) m.n_qsa * m.qsa_dim * sizeof(float), cudaMemcpyDeviceToHost, stream);
        return check("step");
    }

    bool create(int dev, const ggml_tlm_model & mm) {
        device = dev;
        m = mm;
        layers.assign(mm.layers, mm.layers + mm.n_layer);
        m.layers = layers.data();
        ggml_cuda_set_device(device);
        const char * ge = getenv("TIERLM_ENGINE_GRAPH");
        graphs = !(ge && !strcmp(ge, "0"));
        trace = getenv("TIERLM_ENGINE_TRACE") != nullptr;
        if (trace) graphs = false;
        const int E = m.n_embd, HC = m.hc, S = m.ssm_state, Hk = m.ssm_k_heads, Hv = m.ssm_v_heads, hd = m.head_dim;
        // ---- what this engine handles ----
        if (HC < 1 || HC > 8) return fail("hyper-connection copies other than 1 to 8");
        if (E % 256) return fail("a width that isn't a multiple of 256");
        if (m.hc_rank % 32 || m.hc_rank > 4096) return fail("a mixer rank that isn't a multiple of 32 (up to 4096)");
        if (S != 128) return fail("DeltaNet heads other than 128 wide");
        if (Hk <= 0 || Hv % Hk) return fail("DeltaNet value heads that aren't a multiple of the key heads");
        if (m.ssm_conv < 1 || m.ssm_conv > 8) return fail("an unexpected DeltaNet convolution");
        if (hd != 128 && hd != 256) return fail("attention heads other than 128 or 256 wide");
        if (m.n_head % m.n_head_kv || m.n_head / m.n_head_kv > ATT_GMAX) return fail("more than 16 query heads a key/value head");
        if (m.n_rot > hd || m.n_rot % 2) return fail("an unexpected rotation width");
        if (m.n_qsa > 0 && (m.qsa_dim % 32 || m.qsa_dim > 256 || m.qsa_dim < m.n_rot)) return fail("an unexpected QSA indexer width");
        if (m.hc < 1 || m.hc > 8) return fail("more than 8 stream copies");
        if (m.n_expert > 1024 || m.n_expert_used > 16 || m.n_ff_exp % 32 || m.n_ff_shexp % 32) return fail("unexpected expert sizes");
        if (m.ple_heads > 0 && (m.ple_heads * m.ple_dim) % 32) return fail("unexpected n-gram embedding sizes");
        auto qk_ok = [&](const ggml_tlm_mat & w, int64_t k, const char * what) {
            if (!w.data) return fail(std::string(what) + " is missing");
            if (!qtype_ok(w.type) && !ftype_ok(w.type)) return fail(std::string(what) + ": weight type " + ggml_type_name((ggml_type) w.type) + " isn't read by the engine");
            if (w.ne0 != k) return fail(std::string(what) + ": unexpected input width");
            if (!ftype_ok(w.type) && k % ggml_blck_size((ggml_type) w.type)) return fail(std::string(what) + ": width not whole blocks");
            return true;
        };
        for (int li = 0; li < m.n_layer; ++li) {
            const ggml_tlm_layer & L = layers[li];
            for (const ggml_tlm_mixer * mx : {&L.mix_attn, &L.mix_ffn}) {
                if (!mx->norm) return fail("a mixer's norm is missing");
                if (mx->di.data) { if (!qk_ok(mx->di, (int64_t) HC * E, "mixer down/inject")) return false; }
                else if (!qk_ok(mx->down, (int64_t) HC * E, "mixer down") || !qk_ok(mx->inj, (int64_t) HC * E, "mixer inject")) return false;
                if (!qk_ok(mx->up, m.hc_rank, "mixer up") || !qtype_ok(mx->up.type)) return fail("a mixer's up weights aren't a block type");
            }
            if (L.kind == GGML_TLM_DELTANET) {
                if (L.qkvz.data ? !qk_ok(L.qkvz, E, "DeltaNet qkvz") : (!qk_ok(L.qkv, E, "DeltaNet qkv") || !qk_ok(L.z, E, "DeltaNet gate"))) return false;
                if (L.ba.data ? !qk_ok(L.ba, E, "DeltaNet beta/alpha") : (!qk_ok(L.beta, E, "DeltaNet beta") || !qk_ok(L.alpha, E, "DeltaNet alpha"))) return false;
                if (!qk_ok(L.ssm_out, S * Hv, "DeltaNet out")) return false;
                if (!qtype_ok(L.ssm_out.type)) return fail("DeltaNet's out weights aren't a block type");
                if (!L.conv_w || !L.dt || !L.a || !L.ssm_norm || !L.conv_state || !L.ssm_state) return fail("a DeltaNet tensor is missing");
            } else {
                if (!qk_ok(L.wq, E, "attn_q") || !qk_ok(L.wk, E, "attn_k") || !qk_ok(L.wv, E, "attn_v") || !qk_ok(L.wo, hd * m.n_head, "attn_output")) return false;
                if (!qtype_ok(L.wo.type)) return fail("attn_output isn't a block type");
                if (!L.q_norm || !L.k_norm || !L.k_cache || !L.v_cache) return fail("an attention tensor is missing");
                if (L.qsa_ratio && (!qk_ok(L.idx_q, E, "indexer q") || !qk_ok(L.idx_k, E, "indexer k") || !L.idx_q_norm || !L.idx_k_norm || !L.kc)) return false;
            }
            if (!qk_ok(L.router, E, "router")) return false;
            const ggml_tlm_exp & gx = L.gate_up.data ? L.gate_up : L.gate;
            if (!gx.data || !L.down.data) return fail("the experts are missing");
            if (!qtype_ok(gx.type) || !qtype_ok(L.down.type) || (!L.gate_up.data && (!L.up.data || L.up.type != L.gate.type)))
                return fail("expert weights of a type the engine doesn't read");
            if (!qk_ok(L.gate_s, E, "shared gate") || !qk_ok(L.up_s, E, "shared up") || !qk_ok(L.down_s, m.n_ff_shexp, "shared down")) return false;
            if (L.gate_s.type != L.up_s.type || !qtype_ok(L.gate_s.type) || !qtype_ok(L.down_s.type)) return fail("shared expert weights of a type the engine doesn't read");
            if (L.gate_inp_s.data && !qk_ok(L.gate_inp_s, E, "shared expert gate")) return false;
            if (L.ple_key.data && (!qk_ok(L.ple_key, m.ple_heads * m.ple_dim, "PLE key") || !qk_ok(L.ple_value, m.ple_heads * m.ple_dim, "PLE value") ||
                                   !L.ple_norm_key || !L.ple_norm_query || !L.ple_norm_conv || (!L.ple_conv && !L.ple_conv_raw) || !L.ple_state)) return false;
        }
        if (!m.out_norm || !qk_ok(m.out_down, (int64_t) HC * E, "last mixer down") || !qk_ok(m.out_up, m.hc_rank, "last mixer up") || !qk_ok(m.head, E, "output head"))
            return false;
        if (!qtype_ok(m.out_up.type) || !qtype_ok(m.out_down.type) && !ftype_ok(m.out_down.type)) return fail("the last mixer's weights aren't a block type");
        if (m.head.ne1 < m.n_vocab) return fail("the output head has fewer rows than the vocabulary");
        // ---- working memory ----
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) != cudaSuccess)
            return fail("couldn't make a CUDA stream");
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        {
            int major = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
            const char * e = getenv("TIERLM_ENGINE_PDL");
            pdl = major >= 9 && !(e && e[0] == '0');
        }
#endif
        const int CD = 2 * S * Hk + S * Hv;
        const int64_t projn = std::max<int64_t>((int64_t) CD + S * Hv, 1);
        const int nq = m.n_head * hd;
        const int on_n = std::max(S * Hv, nq);
        bool ok = dalloc(X, (size_t) HC * E * 4) && dalloc(tbuf, (size_t) HC * E * 4) && dalloc(gmix, (size_t) HC * E * 4) && dalloc(mixcnt, (size_t) (E / 32) * 4) && dalloc(xn, (size_t) HC * E * 4) && dalloc(xq, (size_t) HC * E / QK8_1 * sizeof(block_q8_1)) &&
                  dalloc(sd, (size_t) m.hc_rank * 8 * 4) && dalloc(inj, 64 * 4) && dalloc(injf, 64) && dalloc(h, (size_t) E * 4) && dalloc(hq, (size_t) E / QK8_1 * sizeof(block_q8_1)) &&
                  dalloc(proj, (size_t) projn * 4) && dalloc(dno, (size_t) S * Hv * 4) && dalloc(ba, (size_t) 2 * Hv * 4) && dalloc(dq, (size_t) S * Hk * 4) && dalloc(dk, (size_t) S * Hk * 4) &&
                  dalloc(dv, (size_t) S * Hv * 4) && dalloc(beta, (size_t) Hv * 4) && dalloc(dec, (size_t) Hv * 4) && dalloc(dcv, (size_t) CD * 4) && dalloc(dncnt, (size_t) Hv * 4) &&
                  dalloc(oq, (size_t) on_n / QK8_1 * sizeof(block_q8_1)) &&
                  dalloc(qg, (size_t) 2 * nq * 4) && dalloc(kk, (size_t) m.n_head_kv * hd * 4) && dalloc(vv, (size_t) m.n_head_kv * hd * 4) &&
                  dalloc(qbuf, (size_t) nq * 4) && dalloc(iq, (size_t) std::max(1, m.qsa_heads * m.qsa_dim) * 4) && dalloc(ik, (size_t) std::max(1, m.qsa_dim) * 4) &&
                  dalloc(iqbuf, (size_t) std::max(1, m.qsa_heads * m.qsa_dim) * 4) &&
                  dalloc(score, (size_t) (m.ctx + 16) * 4) &&
                  dalloc(qsel, (size_t) std::max(1, m.qsa_budget) * 4) && dalloc(qinfo, 16) &&
                  dalloc(part_o, (size_t) m.n_head * ATT_SPLIT * hd * 4) && dalloc(part_m, (size_t) m.n_head * ATT_SPLIT * 4) &&
                  dalloc(part_l, (size_t) m.n_head * ATT_SPLIT * 4) &&
                  dalloc(rlog, (size_t) m.n_expert * 4 * 4) && dalloc(shg, (size_t) m.n_ff_shexp * 4) && dalloc(shu, (size_t) m.n_ff_shexp * 4) && dalloc(sgraw, 16) && dalloc(sel, 64) && dalloc(wsel, 64) && dalloc(yexp, (size_t) E * 4) && dalloc(ysh, (size_t) E * 4) &&
                  dalloc(actq, (size_t) m.n_expert_used * m.n_ff_exp / QK8_1 * sizeof(block_q8_1)) &&
                  dalloc(shq, (size_t) m.n_ff_shexp / QK8_1 * sizeof(block_q8_1)) &&
                  dalloc(logits, (size_t) m.n_vocab * 4) && dalloc(embd, (size_t) E * 4) &&
                  dalloc(ple, (size_t) std::max(1, m.ple_heads * m.ple_dim) * 4) && dalloc(pkey, (size_t) HC * E * 4) && dalloc(pval, (size_t) E * 4) &&
                  dalloc(idxk, (size_t) std::max(1, m.n_qsa * m.qsa_dim) * 4) && dalloc(d_step, sizeof(StepIn)) &&
                  halloc(h_step, sizeof(StepIn)) && halloc(h_embd, (size_t) E * 4) && halloc(h_ple, (size_t) std::max(1, m.ple_heads * m.ple_dim) * 4) &&
                  halloc(h_logits, (size_t) m.n_vocab * 4) && halloc(h_idx, (size_t) std::max(1, m.n_qsa * m.qsa_dim) * 4);
        if (!ok) return false;
        // n-gram convolution taps kept in 16 bits: F32 copies (K x HC E numbers a layer)
        for (ggml_tlm_layer & L : layers) {
            if (!L.ple_key.data || L.ple_conv) continue;
            const int64_t n = (int64_t) m.ple_kernel * HC * E;
            float * f = nullptr;
            if (!dalloc(f, (size_t) n * 4)) return false;
            if (L.ple_conv_type == GGML_TYPE_F16) k_to_f32<half><<<(n + 255) / 256, 256, 0, stream>>>((const half *) L.ple_conv_raw, f, n);
            else if (L.ple_conv_type == GGML_TYPE_BF16) k_to_f32<nv_bfloat16><<<(n + 255) / 256, 256, 0, stream>>>((const nv_bfloat16 *) L.ple_conv_raw, f, n);
            else return fail("an n-gram convolution of an unexpected type");
            if (!check("n-gram convolution")) return false;
            L.ple_conv = f;
        }
        cudaStreamSynchronize(stream);
        return true;
    }

    int step(const float * e, const float * pl, int pos, float * out_logits, float * out_idx) {
        ggml_cuda_set_device(device);
        if (pos < 0 || pos >= m.ctx) { err = "position " + std::to_string(pos) + " is past the context"; return 1; }
        h_step->pos = pos;
        memcpy(h_embd, e, (size_t) m.n_embd * 4);
        if (m.ple_heads > 0 && pl) memcpy(h_ple, pl, (size_t) m.ple_heads * m.ple_dim * 4);
        if (graphs && steps >= 1) {
            if (!exec) {
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) { err = "graph capture failed to start"; return 1; }
                const bool ok = record();
                if (cudaStreamEndCapture(stream, &g) != cudaSuccess || !ok) { if (g) cudaGraphDestroy(g); (void) cudaGetLastError(); if (err.empty()) err = "graph capture failed"; return 1; }
                if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) != cudaSuccess) { cudaGraphDestroy(g); (void) cudaGetLastError(); err = "graph instantiate failed"; return 1; }
                cudaGraphDestroy(g);
            }
            if (cudaGraphLaunch(exec, stream) != cudaSuccess) { (void) cudaGetLastError(); err = "graph launch failed"; return 1; }
        } else if (!record()) return 1;
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        const cudaError_t se = cudaStreamSynchronize(stream);
        if (se != cudaSuccess) { err = std::string("the step failed: ") + cudaGetErrorString(se); return 1; }
        const auto t1 = clk::now();
        ++steps;
        memcpy(out_logits, h_logits, (size_t) m.n_vocab * 4);
        if (out_idx && m.n_qsa > 0) memcpy(out_idx, h_idx, (size_t) m.n_qsa * m.qsa_dim * 4);
        static const bool prof = getenv("TIERLM_PROFILE") != nullptr;   // (the wait for the card, and the logits' copy)
        if (prof) {
            static double w = 0, c = 0; static int n = 0;
            w += std::chrono::duration<double, std::milli>(t1 - t0).count();
            c += std::chrono::duration<double, std::milli>(clk::now() - t1).count();
            if (++n == 64) { fprintf(stderr, "profile: engine step: waiting %.3f ms, logits copy %.3f ms\n", w / n, c / n); w = c = 0; n = 0; }
        }
        return 0;
    }
};

} // namespace tlm

// ---- the entry points (see ggml-tlm.h; tierlm finds them by name on the CUDA/ROCm backend) ----
extern "C" {

void * ggml_tlm_create(int device, const ggml_tlm_model * m, char * err, size_t err_len) {
    auto * e = new tlm::Engine();
    if (!e->create(device, *m)) {
        if (err && err_len) snprintf(err, err_len, "%s", e->err.c_str());
        delete e;
        return nullptr;
    }
    return e;
}

int ggml_tlm_step(void * e, const float * embd, const float * ple, int pos, float * logits, float * idx_keys) {
    return ((tlm::Engine *) e)->step(embd, ple, pos, logits, idx_keys);
}

const char * ggml_tlm_error(void * e) { return ((tlm::Engine *) e)->err.c_str(); }

void ggml_tlm_free(void * e) { delete (tlm::Engine *) e; }

}
