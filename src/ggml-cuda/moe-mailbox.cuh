#include "common.cuh"
#include "ggml.h"

// The MoE host mailbox (see ggml.h): POST copies the experts' input, picks and weights to pinned host memory and bumps
// `posted`; WAIT spins until the CPU worker's `done` matches, then copies its result in.
void ggml_cuda_op_moe_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_moe_wait(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Pinned host memory for a mailbox, readable and writable by the GPU as the CPU writes it (mapped, and coherent on HIP)
void * ggml_cuda_moe_mailbox_alloc(size_t size);
void   ggml_cuda_moe_mailbox_free(void * p);
