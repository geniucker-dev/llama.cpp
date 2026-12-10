// Included inside ggml-cuda.cu for zero-split device-side MoE cache routing + mapped CPU miss merge.
#include <cstring>
#include "moe-dev-route-abi.h"

#ifdef GGML_USE_HIP

static int qwen4_moe_dev_alloc_v2(int device, size_t shared_bytes, void ** host_ptr, void ** dev_ptr,
        int n_layers, uint64_t ** d_miss_seqs_out, uint32_t ** d_route_seqs_out, uint32_t ** d_last_n_miss_out) {
    if (!host_ptr || !dev_ptr || !d_miss_seqs_out || !d_route_seqs_out || !d_last_n_miss_out ||
            shared_bytes < sizeof(qwen4_moe_dev_shared) || n_layers <= 0 || n_layers > QWEN4_MOE_DEV_MAX_LAYERS) {
        return 1;
    }
    *host_ptr = nullptr;
    *dev_ptr = nullptr;
    *d_miss_seqs_out = nullptr;
    *d_route_seqs_out = nullptr;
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

    uint64_t * d_miss_seqs = nullptr;
    uint32_t * d_route_seqs = nullptr;
    uint32_t * d_nmiss = nullptr;
    const size_t miss_bytes  = (size_t) n_layers * sizeof(uint64_t);
    const size_t arr32_bytes = (size_t) n_layers * sizeof(uint32_t);
    if (hipMalloc(&d_miss_seqs, miss_bytes) != hipSuccess) {
        (void) hipHostFree(h);
        return 5;
    }
    if (hipMalloc(&d_route_seqs, arr32_bytes) != hipSuccess) {
        (void) hipFree(d_miss_seqs);
        (void) hipHostFree(h);
        return 6;
    }
    if (hipMalloc(&d_nmiss, arr32_bytes) != hipSuccess) {
        (void) hipFree(d_route_seqs);
        (void) hipFree(d_miss_seqs);
        (void) hipHostFree(h);
        return 7;
    }
    if (hipMemset(d_miss_seqs, 0, miss_bytes) != hipSuccess ||
            hipMemset(d_route_seqs, 0, arr32_bytes) != hipSuccess ||
            hipMemset(d_nmiss, 0, arr32_bytes) != hipSuccess) {
        (void) hipFree(d_nmiss);
        (void) hipFree(d_route_seqs);
        (void) hipFree(d_miss_seqs);
        (void) hipHostFree(h);
        return 8;
    }
    *host_ptr = h;
    *dev_ptr = d;
    *d_miss_seqs_out = d_miss_seqs;
    *d_route_seqs_out = d_route_seqs;
    *d_last_n_miss_out = d_nmiss;
    return 0;
}

static void qwen4_moe_dev_free_v2(void * host_ptr, uint64_t * d_miss_seqs, uint32_t * d_route_seqs, uint32_t * d_last_n_miss) {
    if (d_last_n_miss) {
        (void) hipFree(d_last_n_miss);
    }
    if (d_route_seqs) {
        (void) hipFree(d_route_seqs);
    }
    if (d_miss_seqs) {
        (void) hipFree(d_miss_seqs);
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
        uint64_t      * __restrict__ d_miss_seq,
        uint32_t      * __restrict__ d_route_seq,
        uint32_t      * __restrict__ d_last_n_miss,
        qwen4_moe_dev_shared *       d_shared,
        int32_t layer_idx,
        int32_t n_slots,
        int32_t n_expert,
        int32_t n_rows,
        int32_t n_embd) {
    const int tid = threadIdx.x;
    qwen4_moe_dev_layer_slot * slot = &d_shared->layers[layer_idx];

    __shared__ uint64_t s_miss_mask;
    __shared__ uint32_t s_miss_lo;
    __shared__ uint32_t s_miss_hi;
    __shared__ uint64_t s_miss_seq;
    __shared__ uint32_t s_n_unique;
    __shared__ int32_t  s_ids[QWEN4_MOE_DEV_MAX_SLOTS];
    __shared__ int32_t  s_slot_to_out[QWEN4_MOE_DEV_MAX_SLOTS];
    __shared__ int32_t  s_u_exp[QWEN4_MOE_DEV_MAX_SLOTS];
    __shared__ uint32_t s_u_mask[QWEN4_MOE_DEV_MAX_SLOTS];
    __shared__ int32_t  s_u_out[QWEN4_MOE_DEV_MAX_SLOTS][QWEN4_MOE_DEV_MAX_ROWS];

    const int32_t total = n_rows * QWEN4_MOE_DEV_TOP_K; // <= 64 (1 wave on wave64, 2 waves on wave32)
    if (tid < 64) {
        bool is_miss = false;
        if (tid < total) {
            const int32_t e = d_ids[tid];
            s_ids[tid] = e;
            const int32_t s = (e >= 0 && e < n_expert) ? d_slot_map[e] : -1;
            if (s >= 0 && s < n_slots) {
                d_out_slots[tid] = s;
            } else {
                // Skip missed/invalid expert on GPU (id = -1 per upstream #33618: zero HBM reads; CPU merge fills valid misses).
                d_out_slots[tid] = -1;
                if (e >= 0 && e < n_expert) {
                    is_miss = true;
                }
            }
            // Coalesced parallel PCIe write of route_ids (1 transaction instead of 16 serial)
            slot->route_ids[tid] = e;
        }
        if constexpr (ggml_cuda_get_physical_warp_size() == 64) {
            const uint64_t miss_mask = __ballot(is_miss);
            if (tid == 0) {
                const uint32_t rseq = ++(*d_route_seq);
                s_miss_mask = miss_mask;
                d_shared->route_nrows[layer_idx] = (uint32_t) n_rows;
                d_shared->route_seqs[layer_idx]  = rseq;
                if (miss_mask == 0ull) {
                    *d_last_n_miss = 0u;
                } else {
                    s_miss_seq = ++(*d_miss_seq);
                }
            }
        } else {
            const uint32_t wmask = (uint32_t) __ballot(is_miss);
            if (tid == 0)  s_miss_lo = wmask;
            if (tid == 32) s_miss_hi = wmask;
        }
    }
    __syncthreads();
    if constexpr (ggml_cuda_get_physical_warp_size() != 64) {
        if (tid == 0) {
            const uint64_t miss_mask = (uint64_t) s_miss_lo | ((uint64_t) s_miss_hi << 32);
            const uint32_t rseq = ++(*d_route_seq);
            s_miss_mask = miss_mask;
            d_shared->route_nrows[layer_idx] = (uint32_t) n_rows;
            d_shared->route_seqs[layer_idx]  = rseq;
            if (miss_mask == 0ull) {
                *d_last_n_miss = 0u;
            } else {
                s_miss_seq = ++(*d_miss_seq);
            }
        }
        __syncthreads();
    }

    if (s_miss_mask == 0ull) {
        return;
    }

    // Overlap: threads 64..255 (192 threads) copy act[total_f] while thread 0 builds miss tables.
    if (tid >= 64) {
        const int32_t total_f = n_rows * n_embd;
        if ((total_f & 3) == 0 && ((uintptr_t) d_cur & 15) == 0 && ((uintptr_t) slot->act & 15) == 0) {
            const int32_t total_f4 = total_f >> 2;
            const float4 * __restrict__ src4 = reinterpret_cast<const float4 *>(d_cur);
            float4 * __restrict__ dst4 = reinterpret_cast<float4 *>(slot->act);
            for (int32_t j = tid - 64; j < total_f4; j += 192) {
                dst4[j] = src4[j];
            }
        } else {
            for (int32_t j = tid - 64; j < total_f; j += 192) {
                slot->act[j] = d_cur[j];
            }
        }
    } else if (tid == 0) {
        for (int32_t idx = 0; idx < total; ++idx) {
            s_slot_to_out[idx] = -1;
        }
        int32_t n_unique = 0;
        int32_t n_out    = 0;
        uint64_t m = s_miss_mask;
        while (m) {
            const int32_t idx = __ffsll((long long) m) - 1;
            m &= (m - 1ull);
            const int32_t row = idx >> 3;
            const int32_t e   = s_ids[idx];
            const int32_t out_i = n_out++;
            s_slot_to_out[idx] = out_i;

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
        s_n_unique = (uint32_t) n_unique;
        *d_last_n_miss = (uint32_t) n_unique;
        slot->n_rows        = (uint32_t) n_rows;
        slot->n_embd        = (uint32_t) n_embd;
        slot->n_unique_miss = (uint32_t) n_unique;
    }
    __syncthreads();

    if (tid < total) {
        slot->slot_to_out[tid] = s_slot_to_out[tid];
    }
    if (tid < (int) s_n_unique) {
        slot->miss_expert[tid]   = s_u_exp[tid];
        slot->miss_row_mask[tid] = s_u_mask[tid];
        for (int32_t rr = 0; rr < n_rows; ++rr) {
            slot->miss_out_idx[tid][rr] = s_u_out[tid][rr];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store((uint64_t *) &slot->req_seq, s_miss_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store((uint64_t *) &d_shared->req_seqs[layer_idx], s_miss_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void qwen4_moe_dev_merge_kernel(
        float * __restrict__               d_experts,
        const uint64_t * __restrict__      d_miss_seq,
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
    __shared__ uint32_t s_aborted;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_aborted = 0u;
        const uint64_t target = *d_miss_seq;
        while (__hip_atomic_load((uint64_t *) &slot->done_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != target) {
            if (__hip_atomic_load((uint32_t *) &d_shared->abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                s_aborted = 1u;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    if (s_aborted != 0u) {
        return;
    }

    const float * __restrict__ src = &slot->cpu_out[out_i * n_embd];
    float * __restrict__ dst = &d_experts[slot_idx * n_embd];
    if ((n_embd & 3) == 0 && ((uintptr_t) src & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        const float4 * __restrict__ src4 = reinterpret_cast<const float4 *>(src);
        float4 * __restrict__ dst4 = reinterpret_cast<float4 *>(dst);
        const int32_t n_f4 = n_embd >> 2;
        for (int32_t j = tid; j < n_f4; j += blockDim.x) {
            dst4[j] = src4[j];
        }
    } else {
        for (int32_t j = tid; j < n_embd; j += blockDim.x) {
            dst[j] = src[j];
        }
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
        desc->d_miss_seq,
        desc->d_route_seq,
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
        desc->d_miss_seq,
        desc->d_last_n_miss,
        desc->d_shared,
        desc->layer_idx,
        n_embd);
    return true;
}

#endif // GGML_USE_HIP
