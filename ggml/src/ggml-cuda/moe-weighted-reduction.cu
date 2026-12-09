#include "moe-weighted-reduction.cuh"

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

#ifdef GGML_USE_HIP
template<bool scaled>
static __global__ void moe_weighted_reduction_vec4(const float4 * experts, const float * scales,
                                                  const float * weights, float4 * dst, int width) {
    const int col = blockIdx.x*blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    const int first = token*8;
    const float w0 = weights[first];
    const float s0 = scaled ? scales[first] : 1.0f;
    const float4 v0 = experts[int64_t(first)*width + col];
    float4 sum = make_float4((v0.x*s0)*w0, (v0.y*s0)*w0, (v0.z*s0)*w0, (v0.w*s0)*w0);
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float4 v = experts[int64_t(first + i)*width + col];
        const float s = scaled ? scales[first + i] : 1.0f;
        const float w = weights[first + i];
        // Keep the original scalar loop's rounding for the first term and its ordered FMAs.
        sum.x = fmaf(v.x*s, w, sum.x);
        sum.y = fmaf(v.y*s, w, sum.y);
        sum.z = fmaf(v.z*s, w, sum.z);
        sum.w = fmaf(v.w*s, w, sum.w);
    }
    dst[int64_t(token)*width + col] = sum;
}
#endif

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

#ifdef GGML_USE_HIP
    static const bool vectorized = [] {
        const char * value = getenv("GGML_CUDA_QWEN4_REDUCE");
        return value && strcmp(value, "1") == 0;
    }();
    if (vectorized && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VEGA20 &&
            n_expert_used == 8 && n_tokens >= 128 && n_tokens <= 65535 &&
            n_embd % 512 == 0 && n_embd <= INT32_MAX &&
            (uintptr_t(experts->data) | uintptr_t(dst->data)) % alignof(float4) == 0) {
        const dim3 grid(n_embd/512, n_tokens, 1);
        const auto * in = (const float4 *)experts->data;
        const auto * w = (const float *)weights->data;
        auto * out = (float4 *)dst->data;
        if (expert_scale) {
            moe_weighted_reduction_vec4<true><<<grid, 128, 0, ctx.stream()>>>(
                    in, (const float *)expert_scale->data, w, out, n_embd/4);
        } else {
            moe_weighted_reduction_vec4<false><<<grid, 128, 0, ctx.stream()>>>(in, nullptr, w, out, n_embd/4);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
