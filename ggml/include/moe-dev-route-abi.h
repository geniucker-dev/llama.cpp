#pragma once

#include <cstdint>

// Shared POD contract between libllama (llama-moe-cache.cpp) and libggml-hip (ggml-cuda.cu).
// Enables zero-split device-side MoE cache routing + mapped host CPU miss worker inside HIP graphs.

static constexpr uint32_t QWEN4_MOE_DEV_ROUTE_MAGIC = 0x51345254u; // "Q4RT"
static constexpr uint32_t QWEN4_MOE_DEV_MERGE_MAGIC = 0x51344D47u; // "Q4MG"
static constexpr int32_t  QWEN4_MOE_DEV_MAX_LAYERS  = 64;
static constexpr int32_t  QWEN4_MOE_DEV_MAX_ROWS    = 8;
static constexpr int32_t  QWEN4_MOE_DEV_TOP_K       = 8;
static constexpr int32_t  QWEN4_MOE_DEV_MAX_SLOTS   = QWEN4_MOE_DEV_MAX_ROWS * QWEN4_MOE_DEV_TOP_K; // 64
static constexpr int32_t  QWEN4_MOE_DEV_MAX_EMBD    = 2048;

struct alignas(64) qwen4_moe_dev_layer_slot {
    // GPU writes before bumping req_seq (with __threadfence_system); CPU reads after ACQUIRE load of req_seq.
    // 64-bit monotonic miss generation (incremented ONLY on miss) decouples miss RPC from route_seq stats.
    volatile uint64_t req_seq;
    volatile uint32_t n_rows;            // 1 .. 8
    volatile uint32_t n_unique_miss;     // 0 .. 64
    volatile uint32_t n_embd;            // <= 2048
    int32_t  route_ids[QWEN4_MOE_DEV_MAX_SLOTS];         // raw selected expert IDs [row*8 + k]
    int32_t  miss_expert[QWEN4_MOE_DEV_MAX_SLOTS];       // unique missed expert IDs [0..n_unique_miss-1]
    uint32_t miss_row_mask[QWEN4_MOE_DEV_MAX_SLOTS];     // bit r = row r
    int32_t  miss_out_idx[QWEN4_MOE_DEV_MAX_SLOTS][QWEN4_MOE_DEV_MAX_ROWS]; // output slot idx 0..63 or -1
    int32_t  slot_to_out[QWEN4_MOE_DEV_MAX_SLOTS];       // for each (row*8+k): output idx 0..63, or -1 if GPU hit
    alignas(64) float act[QWEN4_MOE_DEV_MAX_ROWS * QWEN4_MOE_DEV_MAX_EMBD]; // F32 input [row * n_embd + j]

    // CPU writes cpu_out before RELEASE store of done_seq; GPU reads after observing done_seq == target.
    alignas(64) volatile uint64_t done_seq;
    alignas(64) float cpu_out[QWEN4_MOE_DEV_MAX_SLOTS * QWEN4_MOE_DEV_MAX_EMBD]; // F32 output [out_idx * n_embd + j]
};

struct alignas(64) qwen4_moe_dev_shared {
    // Compact cache-line-friendly mirror of req_seq + route_seq for fast CPU scanning across all layers.
    volatile uint64_t req_seqs[QWEN4_MOE_DEV_MAX_LAYERS];    // 64-bit miss generation, bumped ONLY when n_unique_miss > 0
    volatile uint32_t route_seqs[QWEN4_MOE_DEV_MAX_LAYERS];  // bumped on EVERY execution (for post-step LRU/CRF)
    volatile uint32_t route_nrows[QWEN4_MOE_DEV_MAX_LAYERS]; // n_rows of last execution
    volatile uint32_t abort_flag;                            // set non-zero on worker shutdown to unblock merge wait
    qwen4_moe_dev_layer_slot layers[QWEN4_MOE_DEV_MAX_LAYERS];
};

// Passed via op_params (pointer to a fixed device-side descriptor array element per layer).
struct qwen4_moe_dev_layer_gpu_desc {
    uint64_t *               d_miss_seq;     // device uint64_t incremented ONLY on miss
    uint32_t *               d_route_seq;    // device uint32_t incremented by route kernel each replay
    uint32_t *               d_last_n_miss;  // device uint32_t written by route kernel, read by merge kernel (0 PCIe on hit!)
    qwen4_moe_dev_shared *   d_shared;       // device-mapped pointer to qwen4_moe_dev_shared
    int32_t                  layer_idx;      // 0..63
    int32_t                  n_slots;        // first zero-slot index in cache bank
    int32_t                  n_zero;         // >= 8
    int32_t                  n_expert;       // <= 256
};

// Proc addresses exported by libggml-hip.so.1 via ggml_backend_reg_get_proc_address:
//   "qwen4_moe_dev_alloc_v2": int (*)(int device, size_t shared_bytes, void ** host_ptr, void ** dev_ptr,
//                                     int n_layers, uint64_t ** d_miss_seqs_out, uint32_t ** d_route_seqs_out,
//                                     uint32_t ** d_last_n_miss_out)
//   "qwen4_moe_dev_free_v2":  void (*)(void * host_ptr, uint64_t * d_miss_seqs, uint32_t * d_route_seqs,
//                                      uint32_t * d_last_n_miss)
using qwen4_moe_dev_alloc_v2_t = int (*)(int device, size_t shared_bytes, void ** host_ptr, void ** dev_ptr,
                                         int n_layers, uint64_t ** d_miss_seqs_out, uint32_t ** d_route_seqs_out,
                                         uint32_t ** d_last_n_miss_out);
using qwen4_moe_dev_free_v2_t  = void (*)(void * host_ptr, uint64_t * d_miss_seqs, uint32_t * d_route_seqs,
                                          uint32_t * d_last_n_miss);
