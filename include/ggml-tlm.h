// tierlm's token engine (CUDA and ROCm): one reply's step for a whole model, written for that model's maths instead of
// as a graph of general operations. The weights stay where tierlm loaded them, in the GGUF file's own formats; the
// engine reads them in place and keeps only its own small working memory. tierlm reaches these functions through
// ggml_backend_reg_get_proc_address on the CUDA (or ROCm) backend:
//   "ggml_tlm_create" (ggml_tlm_create_t), "ggml_tlm_step" (ggml_tlm_step_t), "ggml_tlm_free" (ggml_tlm_free_t).
//
// First model: the Qwen hybrids with hyper-connections (Qwen4-35B-A3B, "qwen4exp"): Gated DeltaNet layers, gated
// attention layers with QSA's indexer (sparse attention past its budget), a mixture of experts with a shared expert,
// and HC copies of the residual stream mixed before every block.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// A 2D weight: ne0 numbers a row (the input width), ne1 rows, nb1 bytes from one row to the next. type: ggml_type.
struct ggml_tlm_mat {
    const void * data;
    int          type;
    int64_t      ne0, ne1;
    size_t       nb1;
};

// Experts: ne2 matrices of ne1 rows of ne0, nb2 bytes from one expert to the next.
struct ggml_tlm_exp {
    const void * data;
    int          type;
    int64_t      ne0, ne1, ne2;
    size_t       nb1, nb2;
};

enum { GGML_TLM_DELTANET = 0, GGML_TLM_ATTENTION = 1 };

// The stream mixer before a block (Hugging Face's Qwen4ExpTextGatedResidual): norm [HC * E] (F32), then down and
// inject as one matrix di [HC * E -> rank + HC] or two (down [HC * E -> rank], inj [HC * E -> HC]), and up
// [rank -> HC * E].
struct ggml_tlm_mixer {
    const float *        norm;
    struct ggml_tlm_mat  di, down, inj, up;
};

struct ggml_tlm_layer {
    int kind;                                // GGML_TLM_DELTANET or GGML_TLM_ATTENTION
    struct ggml_tlm_mixer mix_attn, mix_ffn;
    // ---- Gated DeltaNet ----
    // qkvz: [E -> conv_dim + S * Hv] (q, k, v, then the gate z); ba: [E -> 2 Hv] (beta, then alpha). conv_w [KC, conv_dim]
    // (F32), dt [Hv], a [Hv] (-exp(A_log)), ssm_norm [S], out [S * Hv -> E]. conv_state [KC - 1, conv_dim] and
    // ssm_state [S, S, Hv] (F32, in VRAM): tierlm's own, read and written in place.
    struct ggml_tlm_mat qkvz, ba, ssm_out;
    struct ggml_tlm_mat qkv, z, beta, alpha;  // (files that keep them apart: qkv [E -> conv_dim], z, beta [E -> Hv], alpha)
    const float * conv_w;
    const float * dt;
    const float * a;
    const float * ssm_norm;
    float *       conv_state;
    float *       ssm_state;
    // ---- gated attention ----
    // wq: [E -> 2 hd n_head] (each head's query, then its output gate), wk, wv: [E -> hd n_head_kv], wo: [hd n_head -> E].
    // q_norm, k_norm [hd]. k_cache, v_cache: F16 [hd, n_head_kv, ctx], row (position) p at p * kv_row bytes.
    struct ggml_tlm_mat wq, wk, wv, wo;
    const float * q_norm;
    const float * k_norm;
    void *        k_cache;
    void *        v_cache;
    size_t        k_row, v_row;
    // QSA's indexer: idx_q [E -> qsa_heads qsa_dim], idx_k [E -> qsa_dim], their norms [qsa_dim]; kc: F16 [qsa_dim, ctx]
    // every position's raw indexer key, a whole block's last row holding the block's key instead.
    struct ggml_tlm_mat idx_q, idx_k;
    const float * idx_q_norm;
    const float * idx_k_norm;
    void *        kc;
    int           qsa_ratio;                 // 0: no indexer
    int           qsa_slot;                  // where this layer's raw indexer key goes in step()'s idx_keys out
    // ---- mixture of experts ----
    // router [E -> n_expert] (F32); gate_up [E -> 2 F] x n_expert (gate rows, then up rows) or gate and up apart;
    // down [F -> E] x n_expert. sc_gu / sc_gate / sc_up: each expert's output scale (NVFP4 files; may be null).
    // Shared expert: gate_s, up_s [E -> Fs], down_s [Fs -> E], gate_inp_s [E -> 1] (sigmoid gate; may be absent).
    struct ggml_tlm_mat router;
    struct ggml_tlm_exp gate_up, gate, up, down;
    const float * sc_gu;
    const float * sc_gate;
    const float * sc_up;
    const float * sc_down;                   // each expert's own output scale (times its routing weight; may be null)
    struct ggml_tlm_mat gate_s, up_s, down_s, gate_inp_s;
    // ---- the per-layer n-gram embedding (PLE; null ple_key: none on this layer) ----
    // ple_key [heads ple_dim -> HC E], ple_value [heads ple_dim -> E], their norms (F32: key and query [HC E], conv [HC E]),
    // ple_conv [kernel, HC E] (F32), ple_state [HC E, (kernel - 1) ngram] (F32, in VRAM, tierlm's own).
    struct ggml_tlm_mat ple_key, ple_value;
    const float * ple_norm_key;
    const float * ple_norm_query;
    const float * ple_norm_conv;
    const float * ple_conv;
    float *       ple_state;
    const void *  ple_conv_raw;              // (ple_conv not F32: its F16/BF16 numbers, made F32 by the engine; ple_conv null)
    int           ple_conv_type;
};

struct ggml_tlm_model {
    int     n_layer;
    int     n_embd;                          // E
    int     hc;                              // HC (copies of the residual stream)
    int     hc_rank;                         // the mixers' low rank
    int     hc_prescaled;                    // the mixers' norm weights already hold 1/HC (tierlm's hc_pre_)
    float   rms_eps;
    // DeltaNet
    int     ssm_state, ssm_k_heads, ssm_v_heads, ssm_conv;   // S, Hk, Hv, KC
    int     dn_sigmoid_gate;                 // the DeltaNet output gate: sigmoid (1) or silu (0)
    // attention
    int     n_head, n_head_kv, head_dim, n_rot;
    float   rope_base, rope_scale, rope_attn_factor;
    float   kq_scale;
    int     qsa_heads, qsa_dim, qsa_budget, n_qsa;
    int     ctx;                             // rows the caches have
    // experts
    int     n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int     expert_renorm;
    float   expert_scale;                    // 0 or 1: as is
    // PLE: the token's n-gram rows (ple_heads x ple_dim numbers, step()'s ple argument), the convolution's taps and
    // their spacing (ngram size)
    int     ple_dim, ple_heads, ple_kernel, ple_dil;
    const struct ggml_tlm_layer * layers;
    // the last mixer (no inject) and the output head [E -> n_vocab rows (ne1 may be more: padding)]
    const float *        out_norm;
    struct ggml_tlm_mat  out_down, out_up;
    struct ggml_tlm_mat  head;
    int     n_vocab;
};

// Returns the engine, or null with the reason in err. device: the CUDA/ROCm device number.
typedef void * (*ggml_tlm_create_t)(int device, const struct ggml_tlm_model * m, char * err, size_t err_len);
// One token: its embedding row (n_embd floats), its n-gram rows, its position (cache row). Writes the logits (n_vocab floats) and, for
// each indexed layer, its raw indexer key (n_qsa x qsa_dim floats, by qsa_slot) to host memory. Returns 0, or a
// nonzero code (the reason in the engine's last error, see ggml_tlm_error).
// ple: the token's n-gram rows (ple_heads x ple_dim floats; null without PLE).
typedef int    (*ggml_tlm_step_t)(void * e, const float * embd, const float * ple, int pos, float * logits, float * idx_keys);
typedef const char * (*ggml_tlm_error_t)(void * e);
typedef void   (*ggml_tlm_free_t)(void * e);

#ifdef __cplusplus
}
#endif
