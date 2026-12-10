#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "topk-moe.cuh"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                selection_wt[max_expert / warp_size] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                wt[max_expert / warp_size] = -INFINITY;
            }
        }

        if ((k & (warp_size - 1)) == threadIdx.x) {
            output_weights[k / warp_size] = max_val;
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

#if defined(GGML_USE_HIP)
#if defined(__gfx906__)
template <int control, int row_mask = 0xf>
static __device__ __forceinline__ float topk_moe_max_dpp(float value) {
    const int bits = __float_as_int(value);
    const int other = __builtin_amdgcn_update_dpp(bits, bits, control, row_mask, 0xf, false);
    return fmaxf(value, __int_as_float(other));
}

static __device__ __forceinline__ float topk_moe_q1_wave_max(float value) {
    value = topk_moe_max_dpp<0x0b1>(value);  // quad_perm [1,0,3,2]
    value = topk_moe_max_dpp<0x04e>(value);  // quad_perm [2,3,0,1]
    value = topk_moe_max_dpp<0x141>(value);  // row_half_mirror
    value = topk_moe_max_dpp<0x128>(value);  // row_ror:8
    value = topk_moe_max_dpp<0x142, 0xa>(value);  // row_bcast:15 into odd rows
    value = topk_moe_max_dpp<0x143, 0x8>(value);  // row_bcast:31 into the last row
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(value), 63));
}
#endif // defined(__gfx906__)

// Keep the generic kernel intact for nonmatching calls and same-carrier control.
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * 64, 1)
static __global__ void topk_moe_q12_gfx906(const float * logits, float * weights, int32_t * ids,
                                         int32_t weights_stride, int32_t ids_stride,
                                         float clamp_val, float norm_bias, float scale_val) {
#if defined(__gfx906__)
    const int row = blockIdx.x;
    logits  += row * 256;
    weights += row * weights_stride;
    ids     += row * ids_stride;
    const bool active_row = threadIdx.y == 0;
    constexpr int warp_size = 64;
    constexpr int experts_per_thread = 4;
    constexpr int selected = 8;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    float wt[experts_per_thread];
    if (active_row) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            wt[i] = logits[lane + i * warp_size];
        }
    }
    __syncthreads();
    if (!active_row) {
        return;
    }
    softmax_warp_inplace<experts_per_thread, false>(wt, warp_size * experts_per_thread, lane);
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }
    float wt_sum = 0.0f;
    float output_weight = 0.0f;
    ggml_cuda_pdl_lc();
#pragma unroll 1
    for (int k = 0; k < selected; ++k) {
        float local_val = wt[0];
        int local_group = 0;
#pragma unroll
        for (int i = 1; i < experts_per_thread; ++i) {
            if (wt[i] > local_val) {
                local_val = wt[i];
                local_group = i;
            }
        }
        const float global_max = topk_moe_q1_wave_max(local_val);
        const uint64_t matches = __ballot(local_val == global_max);
        const uint64_t high_bits = __ballot((local_group & 2) != 0);
        const uint64_t low_bits = __ballot((local_group & 1) != 0);
        const uint64_t low_half = matches & ~high_bits;
        const uint64_t half = low_half ? low_half : matches;
        const uint64_t low_quarter = half & ~low_bits;
        const uint64_t winners = low_quarter ? low_quarter : half;
        const int owner = __ffsll(static_cast<unsigned long long>(winners)) - 1;
        const int group = (low_half == 0 ? 2 : 0) | (low_quarter == 0 ? 1 : 0);
        const float max_val = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(local_val), owner));
        if (lane == owner) {
            wt[group] = -INFINITY;
        }
        if (lane == k) {
            output_weight = max_val;
        }
        if (lane == owner) {
            ids[k] = group * warp_size + owner;
            wt_sum += max_val;
        }
    }
    wt_sum = warp_reduce_sum<warp_size>(wt_sum);
    wt_sum = max(wt_sum, clamp_val) + norm_bias;
    const float inv_sum = 1.0f / wt_sum;
    output_weight *= inv_sum;
    if (lane < selected) {
        weights[lane] = output_weight * scale_val;
    }
#else
    NO_DEVICE_CODE;
#endif
}

__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * 64, 1)
static __global__ void topk_moe_q1_gfx906(const float * logits, float * weights, int32_t * ids,
                                        float clamp_val, float norm_bias, float scale_val) {
#if defined(__gfx906__)
    const bool active_row = threadIdx.y == 0;
    constexpr int warp_size = 64;
    constexpr int experts_per_thread = 4;
    constexpr int selected = 8;
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
    float wt[experts_per_thread];
    if (active_row) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; ++i) {
            wt[i] = logits[lane + i * warp_size];
        }
    }

    // Logits may alias either output. Even inactive waves reach this barrier.
    __syncthreads();
    if (!active_row) {
        return;
    }

    softmax_warp_inplace<experts_per_thread, false>(wt, warp_size * experts_per_thread, lane);
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    float wt_sum = 0.0f;
    float output_weight = 0.0f;
    ggml_cuda_pdl_lc();
#pragma unroll 1
    for (int k = 0; k < selected; ++k) {
        float local_val = wt[0];
        int local_group = 0;
#pragma unroll
        for (int i = 1; i < experts_per_thread; ++i) {
            if (wt[i] > local_val) {
                local_val = wt[i];
                local_group = i;
            }
        }

        const float global_max = topk_moe_q1_wave_max(local_val);
        const uint64_t matches = __ballot(local_val == global_max);
        const uint64_t high_bits = __ballot((local_group & 2) != 0);
        const uint64_t low_bits = __ballot((local_group & 1) != 0);
        const uint64_t low_half = matches & ~high_bits;
        const uint64_t half = low_half ? low_half : matches;
        const uint64_t low_quarter = half & ~low_bits;
        const uint64_t winners = low_quarter ? low_quarter : half;
        const int owner = __ffsll(static_cast<unsigned long long>(winners)) - 1;
        const int group = (low_half == 0 ? 2 : 0) | (low_quarter == 0 ? 1 : 0);

        // Use the selected expert's original bits, including the sign of zero.
        const float max_val = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(local_val), owner));
        if (lane == owner) {
            wt[group] = -INFINITY;
        }
        if (lane == k) {
            output_weight = max_val;
        }
        if (lane == owner) {
            ids[k] = group * warp_size + owner;
            wt_sum += max_val;
        }
    }

    wt_sum = warp_reduce_sum<warp_size>(wt_sum);
    wt_sum = max(wt_sum, clamp_val) + norm_bias;
    const float inv_sum = 1.0f / wt_sum;
    output_weight *= inv_sum;
    if (lane < selected) {
        weights[lane] = output_weight * scale_val;
    }
#else
    NO_DEVICE_CODE;
#endif // defined(__gfx906__)
}
#endif // defined(GGML_USE_HIP)

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;

#if defined(GGML_USE_HIP)
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (!bias && args.softmax && !config.use_sigmoid && !config.use_sqrt_softplus &&
            config.with_norm && !config.delayed_softmax && config.n_groups == 0 && config.n_group_used == 0 &&
            denom->op == GGML_OP_CLAMP && ggml_get_op_params_f32(denom, 1) == INFINITY &&
            clamp_val == 0x1p-14f && config.norm_bias == 0.0f && !std::signbit(config.norm_bias) && scale_val == 1.0f &&
            device.cc == GGML_CUDA_CC_VEGA20 && device.warp_size == 64 &&
            n_rows == 1 && n_experts == 256 && n_expert_used == 8 &&
            logits->ne[2] == 1 && logits->ne[3] == 1 && ggml_is_contiguous(logits) &&
            weights->ne[0] == 1 && weights->ne[2] == 1 && weights->ne[3] == 1 && ggml_is_contiguous(weights) &&
            ids->ne[0] == 8 && ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
            ids->nb[0] == sizeof(int32_t) && ids->nb[1] == 256 * sizeof(int32_t)) {
        static const bool enabled = [] {
            const char * flag = std::getenv("MI50_QWEN4_ROUTER_TOP8");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        if (enabled) {
            const auto launch_params = ggml_cuda_kernel_launch_params(
                dim3(1, 1, 1), dim3(64, TOPK_MOE_ROWS_PER_BLOCK, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(topk_moe_q1_gfx906, launch_params,
                logits_d, weights_d, ids_d, clamp_val, config.norm_bias, scale_val);
            // A graph replay does not execute this host dispatch again.
            static std::atomic<unsigned long long> host_launches{0};
            const auto ordinal = 1 + host_launches.fetch_add(1, std::memory_order_relaxed);
            if (ordinal != 0 && (ordinal & (ordinal - 1)) == 0) {
                GGML_LOG_INFO("ggml_cuda: Qwen4 router top8 gfx906 active host_launch=%llu\n", ordinal);
            }
            return;
        }
    } else if (!bias && args.softmax && !config.use_sigmoid && !config.use_sqrt_softplus &&
            config.with_norm && !config.delayed_softmax && config.n_groups == 0 && config.n_group_used == 0 &&
            denom->op == GGML_OP_CLAMP && ggml_get_op_params_f32(denom, 1) == INFINITY &&
            clamp_val == 0x1p-14f && config.norm_bias == 0.0f && !std::signbit(config.norm_bias) && scale_val == 1.0f &&
            device.cc == GGML_CUDA_CC_VEGA20 && device.warp_size == 64 &&
            n_rows >= 2 && n_rows <= 8 && n_experts == 256 && n_expert_used == 8 &&
            logits->ne[2] == 1 && logits->ne[3] == 1 && ggml_is_contiguous(logits) &&
            weights->ne[0] == 1 && weights->ne[1] == 8 && weights->ne[2] == n_rows && weights->ne[3] == 1 && ggml_is_contiguous(weights) &&
            ids->ne[0] == 8 && ids->ne[1] == n_rows && ids->ne[2] == 1 && ids->ne[3] == 1 &&
            ids->nb[0] == sizeof(int32_t) && ids->nb[1] == 256 * sizeof(int32_t)) {
        static const bool enabled2 = [] {
            const char * flag = std::getenv("MI50_QWEN4_ROUTER_TOP8");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        // topk_moe_q12_gfx906 launches one block per row; reject any cross-tensor memory aliasing
        // that the single-block generic fusion check allows and fall back to the generic kernel.
        const auto ranges_overlap = [](uintptr_t a_lo, uintptr_t a_hi, uintptr_t b_lo, uintptr_t b_hi) {
            return a_lo < b_hi && b_lo < a_hi;
        };
        const uintptr_t logits_lo  = (uintptr_t) logits_d;
        const uintptr_t logits_hi  = logits_lo  + (size_t) n_rows * 256 * sizeof(float);
        const uintptr_t weights_lo = (uintptr_t) weights_d;
        const uintptr_t weights_hi = weights_lo + (size_t) n_rows * 8 * sizeof(float);
        const uintptr_t ids_lo     = (uintptr_t) ids_d;
        const uintptr_t ids_hi     = ids_lo     + (size_t) ((n_rows - 1) * 256 + 8) * sizeof(int32_t);
        const bool no_alias = !ranges_overlap(logits_lo, logits_hi, weights_lo, weights_hi) &&
                              !ranges_overlap(logits_lo, logits_hi, ids_lo, ids_hi) &&
                              !ranges_overlap(weights_lo, weights_hi, ids_lo, ids_hi);
        if (enabled2 && no_alias) {
            const auto launch_params = ggml_cuda_kernel_launch_params(
                dim3(n_rows, 1, 1), dim3(64, TOPK_MOE_ROWS_PER_BLOCK, 1), 0, ctx.stream());
            ggml_cuda_kernel_launch(topk_moe_q12_gfx906, launch_params,
                logits_d, weights_d, ids_d, 8, 256, clamp_val, config.norm_bias, scale_val);
            static const bool logged2 = [] {
                GGML_LOG_INFO("ggml_cuda: Qwen4 router top8 multi-row (2..8) gfx906 active\n");
                return true;
            }();
            GGML_UNUSED(logged2);
            return;
        }
    }
#endif // defined(GGML_USE_HIP)

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
