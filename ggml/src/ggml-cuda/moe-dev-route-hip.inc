// Included inside ggml-cuda.cu for zero-split device-side MoE cache routing + mapped CPU miss merge.
#include <cstring>
#include "moe-dev-route-abi.h"

#ifdef GGML_USE_HIP

static int qwen4_moe_dev_alloc_v1(int device, size_t shared_bytes, void ** host_ptr, void ** dev_ptr,
        int n_layers, uint32_t ** d_seqs_out, uint32_t ** d_last_n_miss_out) {
    if (!host_ptr || !dev_ptr || !d_seqs_out || !d_last_n_miss_out ||
            shared_bytes < sizeof(qwen4_moe_dev_shared) || n_layers <= 0 || n_layers > QWEN4_MOE_DEV_MAX_LAYERS) {
        return 1;
    }
    *host_ptr = nullptr;
    *dev_ptr = nullptr;
    *d_seqs_out = nullptr;
    *d_last_n_miss_out = nullptr;
    if (hipSetDevice(device) != hipSuccess) {
        return 2;
    }
    void * h = nullptr;
    void * d = nullptr;
    if (hipHostMalloc(&h, shared_bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        return 3;
    }
    if (hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
        (void) hipHostFree(h);
        return 4;
    }
    memset(h, 0, shared_bytes);

    uint32_t * d_seqs = nullptr;
    uint32_t * d_nmiss = nullptr;
    const size_t arr_bytes = (size_t) n_layers * sizeof(uint32_t);
    if (hipMalloc(&d_seqs, arr_bytes) != hipSuccess) {
        (void) hipHostFree(h);
        return 5;
    }
    if (hipMalloc(&d_nmiss, arr_bytes) != hipSuccess) {
        (void) hipFree(d_seqs);
        (void) hipHostFree(h);
        return 6;
    }
    if (hipMemset(d_seqs, 0, arr_bytes) != hipSuccess || hipMemset(d_nmiss, 0, arr_bytes) != hipSuccess) {
        (void) hipFree(d_nmiss);
        (void) hipFree(d_seqs);
        (void) hipHostFree(h);
        return 7;
    }
    *host_ptr = h;
    *dev_ptr = d;
    *d_seqs_out = d_seqs;
    *d_last_n_miss_out = d_nmiss;
    return 0;
}

static void qwen4_moe_dev_free_v1(void * host_ptr, uint32_t * d_seqs, uint32_t * d_last_n_miss) {
    if (d_last_n_miss) {
        (void) hipFree(d_last_n_miss);
    }
    if (d_seqs) {
        (void) hipFree(d_seqs);
    }
    if (host_ptr) {
        (void) hipHostFree(host_ptr);
    }
}

__global__ void qwen4_moe_dev_route_kernel(
        const int32_t * __restrict__ d_slot_map,
        const int32_t * __restrict__ d_ids,
        const float   * __restrict__ d_cur,
        int32_t       * __restrict__ d_out_slots,
        uint32_t      * __restrict__ d_seq,
        uint32_t      * __restrict__ d_last_n_miss,
        qwen4_moe_dev_shared *       d_shared,
        int32_t layer_idx,
        int32_t n_slots,
        int32_t n_expert,
        int32_t n_rows,
        int32_t n_embd) {
    const int tid = threadIdx.x;
    qwen4_moe_dev_layer_slot * slot = &d_shared->layers[layer_idx];

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_n_unique;
    __shared__ int32_t  s_u_exp[QWEN4_MOE_DEV_MAX_SLOTS];
    __shared__ uint32_t s_u_mask[QWEN4_MOE_DEV_MAX_SLOTS];
    __shared__ int32_t  s_u_out[QWEN4_MOE_DEV_MAX_SLOTS][QWEN4_MOE_DEV_MAX_ROWS];

    if (tid == 0) {
        const uint32_t seq = ++(*d_seq);
        s_seq = seq;

        int32_t n_unique = 0;
        int32_t n_out    = 0;

        const int32_t total = n_rows * QWEN4_MOE_DEV_TOP_K;
        for (int32_t idx = 0; idx < total; ++idx) {
            const int32_t row = idx >> 3;
            const int32_t k   = idx & 7;
            const int32_t e   = d_ids[idx];
            slot->route_ids[idx] = e;

            const int32_t s = (e >= 0 && e < n_expert) ? d_slot_map[e] : -1;
            if (s >= 0 && s < n_slots) {
                d_out_slots[idx] = s;
                slot->slot_to_out[idx] = -1;
            } else {
                // Skip missed expert on GPU (id = -1 per upstream #33618: zero HBM reads; CPU merge fills result).
                d_out_slots[idx] = -1;
                const int32_t out_i = n_out++;
                slot->slot_to_out[idx] = out_i;

                int32_t found = -1;
                for (int32_t u = 0; u < n_unique; ++u) {
                    if (s_u_exp[u] == e) {
                        found = u;
                        break;
                    }
                }
                if (found >= 0) {
                    s_u_mask[found] |= (1u << row);
                    s_u_out[found][row] = out_i;
                } else {
                    const int32_t u = n_unique++;
                    s_u_exp[u] = e;
                    s_u_mask[u] = (1u << row);
                    for (int32_t rr = 0; rr < n_rows; ++rr) {
                        s_u_out[u][rr] = -1;
                    }
                    s_u_out[u][row] = out_i;
                }
            }
        }

        for (int32_t u = 0; u < n_unique; ++u) {
            slot->miss_expert[u]     = s_u_exp[u];
            slot->miss_row_mask[u]   = s_u_mask[u];
            for (int32_t rr = 0; rr < n_rows; ++rr) {
                slot->miss_out_idx[u][rr] = s_u_out[u][rr];
            }
        }
        slot->n_rows        = (uint32_t) n_rows;
        slot->n_embd        = (uint32_t) n_embd;
        slot->n_unique_miss = (uint32_t) n_unique;

        *d_last_n_miss = (uint32_t) n_unique;
        s_n_unique = (uint32_t) n_unique;

        // Record route sequence for post-step host frequency tracking (no fence needed before GPU sync).
        d_shared->route_nrows[layer_idx] = (uint32_t) n_rows;
        d_shared->route_seqs[layer_idx]  = seq;
    }
    __syncthreads();

    if (s_n_unique > 0) {
        const int32_t total_f = n_rows * n_embd;
        for (int32_t j = tid; j < total_f; j += blockDim.x) {
            slot->act[j] = d_cur[j];
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            __hip_atomic_store((uint32_t *) &slot->req_seq, s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store((uint32_t *) &d_shared->req_seqs[layer_idx], s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ void qwen4_moe_dev_merge_kernel(
        float * __restrict__               d_experts,
        const uint32_t * __restrict__      d_seq,
        const uint32_t * __restrict__      d_last_n_miss,
        qwen4_moe_dev_shared *             d_shared,
        int32_t layer_idx,
        int32_t n_embd) {
    // Fast path: L2-cached GPU VRAM check — zero PCIe reads on 0-miss layers!
    if (*d_last_n_miss == 0) {
        return;
    }
    const int32_t slot_idx = blockIdx.x;
    qwen4_moe_dev_layer_slot * slot = &d_shared->layers[layer_idx];
    const int32_t out_i = slot->slot_to_out[slot_idx];
    if (out_i < 0) {
        return;
    }
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t target = *d_seq;
        while (__hip_atomic_load((uint32_t *) &slot->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != target) {
        }
        __threadfence_system();
    }
    __syncthreads();

    const float * src = &slot->cpu_out[out_i * n_embd];
    float * dst = &d_experts[slot_idx * n_embd];
    for (int32_t j = tid; j < n_embd; j += blockDim.x) {
        dst[j] = src[j];
    }
}

static bool ggml_cuda_try_qwen4_moe_dev_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if ((uint32_t) ggml_get_op_params_i32(dst, 0) != QWEN4_MOE_DEV_ROUTE_MAGIC) {
        return false;
    }
    qwen4_moe_dev_layer_gpu_desc * desc = nullptr;
    memcpy(&desc, (const char *) dst->op_params + 16, sizeof(desc));
    GGML_ASSERT(desc != nullptr);
    const ggml_tensor * src_map = dst->src[0];
    const ggml_tensor * src_ids = dst->src[1];
    const ggml_tensor * src_cur = dst->src[2];
    GGML_ASSERT(src_map && src_ids && src_cur);
    const int32_t n_total = (int32_t) ggml_nelements(src_ids);
    const int32_t n_rows = n_total / QWEN4_MOE_DEV_TOP_K;
    GGML_ASSERT((n_total % QWEN4_MOE_DEV_TOP_K) == 0 && n_rows >= 1 && n_rows <= QWEN4_MOE_DEV_MAX_ROWS);
    const int32_t n_embd = (int32_t) src_cur->ne[0];
    GGML_ASSERT(n_embd <= QWEN4_MOE_DEV_MAX_EMBD);

    qwen4_moe_dev_route_kernel<<<1, 256, 0, ctx.stream()>>>(
        (const int32_t *) src_map->data,
        (const int32_t *) src_ids->data,
        (const float   *) src_cur->data,
        (int32_t       *) dst->data,
        desc->d_seq,
        desc->d_last_n_miss,
        desc->d_shared,
        desc->layer_idx,
        desc->n_slots,
        desc->n_expert,
        n_rows,
        n_embd);
    return true;
}

static bool ggml_cuda_try_qwen4_moe_dev_merge(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if ((uint32_t) ggml_get_op_params_i32(dst, 2) != QWEN4_MOE_DEV_MERGE_MAGIC) {
        return false;
    }
    qwen4_moe_dev_layer_gpu_desc * desc = nullptr;
    memcpy(&desc, (const char *) dst->op_params + 16, sizeof(desc));
    GGML_ASSERT(desc != nullptr);
    const int32_t n_embd = (int32_t) dst->ne[0];
    const int32_t n_slots_out = (int32_t) (dst->ne[1] * dst->ne[2]); // 8 .. 64
    GGML_ASSERT(n_embd <= QWEN4_MOE_DEV_MAX_EMBD && (n_slots_out % QWEN4_MOE_DEV_TOP_K) == 0 &&
            n_slots_out >= QWEN4_MOE_DEV_TOP_K && n_slots_out <= QWEN4_MOE_DEV_MAX_SLOTS);

    qwen4_moe_dev_merge_kernel<<<n_slots_out, 256, 0, ctx.stream()>>>(
        (float *) dst->data,
        desc->d_seq,
        desc->d_last_n_miss,
        desc->d_shared,
        desc->layer_idx,
        n_embd);
    return true;
}

#endif // GGML_USE_HIP
