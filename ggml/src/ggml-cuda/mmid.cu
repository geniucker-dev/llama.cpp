#include "common.cuh"
#include "mmid.cuh"
#include <mutex>

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_experts(
        mm_ids_helper_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found < expert;
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_helper_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Helper function for mul_mat_id, converts ids to a more convenient format and zeroes the dst rows of the skipped slots.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The first (n_tokens*n_expert_used + J - 1) / tile_width elements of tile_spec contain the specication for
//   matrix multiplication tiles at token positions which are exactly divided by tile_width.
// Additionally the following n_expert elements of tile_spec may contain additional tiles that fall between these seams.
static __device__ __forceinline__ int mm_ids_sanitize(const int id, const int n_experts) {
    return ((uint32_t) id < (uint32_t) n_experts) ? id : -1;
}

template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse, const int ne_store,
        float * __restrict__ dst, const int n_experts, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    // The blocks after the expert blocks zero the dst rows of the skipped/out-of-range slots, the tokens are dealt out to them in turn.
    if (int(blockIdx.x) > n_experts) {
        const int nblocks = gridDim.x - n_experts - 1;
        for (int it = blockIdx.x - n_experts - 1; it < n_tokens; it += nblocks) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if ((uint32_t) ids[it*si1 + iex] < (uint32_t) n_experts) {
                    continue;
                }
                float * dst_row = dst + it*stride_col_dst + iex*stride_channel_dst;
                for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                    dst_row[i] = 0.0f;
                }
            }
        }
        return;
    }

    // The expert this CUDA block handles, the block after the last expert takes the skipped slots so that they have valid indices.
    const int expert = int(blockIdx.x) == n_experts ? -1 : int(blockIdx.x);

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    // Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
    // Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to increment nex_prev.
    // Step 2:   Dump the stored values using nex_prev to get the correct output indices.
    // Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the output and re-do.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? mm_ids_sanitize(ids[it*si1 + iex], n_experts) : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? mm_ids_sanitize(ids[it*si1 + iex], n_experts) : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? mm_ids_sanitize(ids[it*si1 + iex], n_experts) : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll*warp_size <= ne_store; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    mm_ids_sanitize(ids[it*si1 + iex], n_experts) : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    mm_ids_sanitize(ids[it*si1 + iex], n_experts) : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    mm_ids_sanitize(ids[it*si1 + iex], n_experts) : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    // The tiles of the skipped slots are empty, no matrix multiplication is done for them.
    while (col_high > fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width)]
            = {expert, col_low, expert < 0 ? col_low : col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    if (expert < 0) {
        return;
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(n_tokens*n_expert_used + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    // at most one zeroing block per SM, beyond that a block takes several tokens
    const int nblocks_zero = std::min(n_tokens, ggml_cuda_info().devices[id].nsm);
    const dim3 num_blocks(n_experts + 1 + nblocks_zero, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store), n_tokens * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_helper_store);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, ne_store,
         dst, n_experts, nrows, stride_channel_dst, stride_col_dst);
}

#if defined(GGML_USE_HIP)
// O(n_tokens * n_expert_used) counting-sort mm_ids_helper for MI50/gfx906 Prefill.
// Stock mm_ids_helper is O(n_experts * n_tokens * n_expert_used) with 32 KB LDS/block (~1.83 ms at 8192 tokens).
static constexpr int MM_IDS_FAST_MAX_BUCKETS = 1024; // supports up to 1022 experts (+ bucket 0 for id<0 + slot for neg_count)

static __global__ void __launch_bounds__(256) mm_ids_fast_count_kernel(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ d_counts,
        const int n_tokens, const int n_expert_used, const int si1, const int n_buckets) {
    extern __shared__ int32_t s_cnt[];
    const int tid = threadIdx.x;
    for (int b = tid; b < n_buckets; b += 256) {
        s_cnt[b] = 0;
    }
    __syncthreads();

    const int total = n_tokens * n_expert_used;
    const int n_experts = n_buckets - 1;
    const int stride = gridDim.x * 256;
    for (int idx = blockIdx.x * 256 + tid; idx < total; idx += stride) {
        const int it  = idx / n_expert_used;
        const int iex = idx - it * n_expert_used;
        const int id  = ids[it * si1 + iex];
        const int b   = ((uint32_t) id < (uint32_t) n_experts) ? (id + 1) : 0;
        atomicAdd(&s_cnt[b], 1);
    }
    __syncthreads();

    for (int b = tid; b < n_buckets; b += 256) {
        const int c = s_cnt[b];
        if (c > 0) {
            atomicAdd(&d_counts[b], c);
        }
    }
}

static __global__ void __launch_bounds__(256) mm_ids_fast_prefix_tiles_kernel(
        int32_t * __restrict__ d_counts,
        int32_t * __restrict__ d_cursors,
        int32_t * __restrict__ d_neg_count_out,
        ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const uint3 tile_width) {
    __shared__ int32_t s_cnt[MM_IDS_FAST_MAX_BUCKETS];
    __shared__ int32_t s_off[MM_IDS_FAST_MAX_BUCKETS];
    const int n_buckets = n_experts + 1;
    const int tid = threadIdx.x;

    for (int b = tid; b < n_buckets; b += 256) {
        s_cnt[b] = d_counts[b];
    }
    __syncthreads();

    // Exclusive prefix sum over <= 1024 buckets on thread 0
    if (tid == 0) {
        int acc = 0;
        for (int b = 0; b < n_buckets; ++b) {
            s_off[b] = acc;
            acc += s_cnt[b];
        }
        d_cursors[n_buckets] = s_cnt[0]; // save neg_count for scatter kernel
        if (d_neg_count_out != nullptr) {
            *d_neg_count_out = s_cnt[0];
        }
    }
    __syncthreads();

    const int n_seam_tiles = fastdiv(n_tokens * n_expert_used + int(tile_width.z) - 1, tile_width);
    for (int b = tid; b < n_buckets; b += 256) {
        const int nex_prev = s_off[b];
        const int n_dumped = s_cnt[b];
        d_cursors[b] = nex_prev;

        const int expert = (b == 0) ? -1 : (b - 1);
        int col_low  = nex_prev;
        int col_high = nex_prev + min(int(tile_width.z), n_dumped);

        while (col_high > fastdiv(col_low + int(tile_width.z) - 1, tile_width) * int(tile_width.z)) {
            tile_spec[fastdiv(col_low + int(tile_width.z) - 1, tile_width)]
                = { expert, col_low, expert < 0 ? col_low : col_high, 0 };
            col_low  = col_high;
            col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
        }
        if (expert >= 0) {
            tile_spec[n_seam_tiles + expert] = { expert, col_low, col_high, 0 };
        }
    }
}

static __global__ void __launch_bounds__(256) mm_ids_fast_scatter_kernel(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ d_cursors,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y,
        const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    const int tid = threadIdx.x;
    const int total = n_tokens * n_expert_used;
    const int stride = gridDim.x * 256;

    for (int idx = blockIdx.x * 256 + tid; idx < total; idx += stride) {
        const int it  = idx / n_expert_used;
        const int iex = idx - it * n_expert_used;
        const int id  = ids[it * si1 + iex];
        const int b   = ((uint32_t) id < (uint32_t) n_experts) ? (id + 1) : 0;
        const int pos = atomicAdd(&d_cursors[b], 1);
        ids_dst[pos] = idx;
        if (write_inverse) {
            ids_src1[idx] = pos;
        } else {
            ids_src1[pos] = it * sis1 + iex % nchannels_y;
        }
    }

    if (d_cursors[n_experts + 1] > 0) {
        for (int it = blockIdx.x; it < n_tokens; it += gridDim.x) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if ((uint32_t) ids[it * si1 + iex] < (uint32_t) n_experts) {
                    continue;
                }
                float * dst_row = dst + it * stride_col_dst + iex * stride_channel_dst;
                for (int i = tid; i < nrows; i += 256) {
                    dst_row[i] = 0.0f;
                }
            }
        }
    }
}

static __global__ void __launch_bounds__(256) mm_ids_zero_skipped_kernel(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ d_neg_count,
        float * __restrict__ dst, const int n_experts, const int n_tokens, const int n_expert_used,
        const int si1, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    if (d_neg_count != nullptr && *d_neg_count == 0) {
        return;
    }
    const int tid = threadIdx.x;
    for (int it = blockIdx.x; it < n_tokens; it += gridDim.x) {
        for (int iex = 0; iex < n_expert_used; ++iex) {
            if ((uint32_t) ids[it * si1 + iex] < (uint32_t) n_experts) {
                continue;
            }
            float * dst_row = dst + it * stride_col_dst + iex * stride_channel_dst;
            for (int i = tid; i < nrows; i += 256) {
                dst_row[i] = 0.0f;
            }
        }
    }
}
#endif

void ggml_cuda_mm_ids_zero_skipped(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ d_neg_count,
        float * __restrict__ dst, const int n_experts, const int n_tokens, const int n_expert_used,
        const int si1, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    const int dev = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[dev].nsm;
    const int nblocks = std::min(nsm * 2, std::max(1, n_tokens));
    mm_ids_zero_skipped_kernel<<<nblocks, 256, 0, stream>>>(
        ids, d_neg_count, dst, n_experts, n_tokens, n_expert_used, si1, nrows, stride_channel_dst, stride_col_dst);
#else
    GGML_UNUSED_VARS(ids, d_neg_count, dst, n_experts, n_tokens, n_expert_used, si1, nrows, stride_channel_dst, stride_col_dst, stream);
#endif
}

bool ggml_cuda_mm_ids_fast_eligible(int n_experts, int n_tokens) {
#if defined(GGML_USE_HIP)
    static const bool fast_ids = [] {
        const char * v = std::getenv("MI50_FAST_MM_IDS");
        return !v || v[0] != '0';
    }();
    return fast_ids && n_tokens >= 256 && n_experts > 0 && n_experts <= MM_IDS_FAST_MAX_BUCKETS - 2;
#else
    GGML_UNUSED_VARS(n_experts, n_tokens);
    return false;
#endif
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream,
        ggml_cuda_pool * pool, int32_t * d_neg_count_out) {
#if defined(GGML_USE_HIP)
    if (pool != nullptr && ggml_cuda_mm_ids_fast_eligible(n_experts, n_tokens)) {
        const int dev = ggml_cuda_get_device();
        const int nsm = ggml_cuda_info().devices[dev].nsm;
        const int n_buckets = n_experts + 1;
        ggml_cuda_pool_alloc<int32_t> scratch(*pool, 2 * MM_IDS_FAST_MAX_BUCKETS);
        int32_t * d_counts  = scratch.get();
        int32_t * d_cursors = scratch.get() + MM_IDS_FAST_MAX_BUCKETS;
        CUDA_CHECK(cudaMemsetAsync(d_counts, 0, (size_t) n_buckets * sizeof(int32_t), stream));
        const int nblocks = std::min(nsm * 2, (n_tokens * n_expert_used + 255) / 256);
        const uint3 tile_width_fd = init_fastdiv_values(tile_width);
        mm_ids_fast_count_kernel<<<nblocks, 256, n_buckets * sizeof(int32_t), stream>>>(
            ids, d_counts, n_tokens, n_expert_used, si1, n_buckets);
        mm_ids_fast_prefix_tiles_kernel<<<1, 256, 0, stream>>>(
            d_counts, d_cursors, d_neg_count_out, tile_spec, n_experts, n_tokens, n_expert_used, tile_width_fd);
        mm_ids_fast_scatter_kernel<<<nblocks, 256, 0, stream>>>(
            ids, d_cursors, ids_src1, ids_dst, n_experts, n_tokens, n_expert_used, nchannels_y,
            si1, sis1, write_inverse, dst, nrows, stride_channel_dst, stride_col_dst);
        return;
    }
#else
    GGML_UNUSED_VARS(pool, d_neg_count_out);
#endif
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse,
                dst, nrows, stride_channel_dst, stride_col_dst, stream);
            break;
    }
}
