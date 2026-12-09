#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

#ifdef GGML_USE_HIP
#include "prepare.cuh"
#include "token-service-contract.h"
#endif

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// the arithmetic of ssm_conv_f32<true, ...>, column k of [window | x] is read from where it is stored
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state args, const float * w_ptr, const int src1_nb1,
                                          float * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // the store can write the columns of the window, read them first
    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
        win[j] = s_seq[jc * args.state_sj];
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st];
    };

    const float b = 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && n_t <= 32 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

#ifdef GGML_USE_HIP
extern "C" {
GGML_BACKEND_API void ggml_hip_qwen4_ple_conv_v1();
void ggml_hip_qwen4_ple_conv_v1() {}
}

template <bool apply_silu>
static __global__ void qwen4_ple_conv_dilated(
        const float * __restrict__ src, const float * __restrict__ weight, float * __restrict__ dst,
        int tokens, size_t src_channel_stride, size_t src_seq_stride, size_t dst_token_stride, size_t dst_seq_stride) {
    constexpr int tile = 32;
    constexpr int threads = 256;
    __shared__ float sums[tile][tile + 1];

    const int token_base = blockIdx.x*tile;
    const int channel_base = blockIdx.y*tile;
    src += blockIdx.z*src_seq_stride;
    dst += blockIdx.z*dst_seq_stride;

    for (int idx = threadIdx.x; idx < tile*tile; idx += threads) {
        const int channel = channel_base + idx/tile;
        const int token = token_base + idx%tile;
        if (token < tokens) {
            const float * tap = src + channel*src_channel_stride + token;
            const float * w = weight + channel*4;
            const float s0 = fmaf(tap[0], w[0], 0.0f);
            const float s1 = fmaf(tap[3], w[1], s0);
            const float s2 = fmaf(tap[6], w[2], s1);
            const float s3 = fmaf(tap[9], w[3], s2);
            sums[idx/tile][idx%tile] = s3;
        }
    }

    __syncthreads();
    for (int idx = threadIdx.x; idx < tile*tile; idx += threads) {
        const int token = token_base + idx/tile;
        if (token < tokens) {
            const float sum = sums[idx%tile][idx/tile];
            dst[token*dst_token_stride + channel_base + idx%tile] = apply_silu ? ggml_cuda_op_silu_single(sum) : sum;
        }
    }
}
extern "C" {
GGML_BACKEND_API void ggml_hip_qwen4_gdn_conv_v1();
void ggml_hip_qwen4_gdn_conv_v1() {}
}

template <bool apply_silu>
static __global__ void qwen4_gdn_conv_direct(
        const float * __restrict__ past, const float * __restrict__ qkv, const float * __restrict__ weight,
        float * __restrict__ dst, int tokens, size_t qkv_stride, size_t dst_stride) {
    constexpr int token_block = 16;
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = blockIdx.y * token_block;
    const int last = min(first + token_block, tokens);
    const float4 w = reinterpret_cast<const float4 *>(weight)[channel];
    const auto load = [&](int t) {
        return t < 0 ? past[channel*3 + t + 3] : qkv[t*qkv_stride + channel];
    };

    float x0 = load(first - 3);
    float x1 = load(first - 2);
    float x2 = load(first - 1);
    for (int t = first; t < last; ++t) {
        const float x3 = qkv[t*qkv_stride + channel];
        float sum = fmaf(x0, w.x, 0.0f);
        sum = fmaf(x1, w.y, sum);
        sum = fmaf(x2, w.z, sum);
        sum = fmaf(x3, w.w, sum);
        sum += 0.0f;
        dst[t*dst_stride + channel] = apply_silu ? ggml_cuda_op_silu_single(sum) : sum;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}
#endif

#ifdef GGML_USE_HIP
extern "C" {
GGML_BACKEND_API void ggml_hip_qwen4_gdn_token_prepare_v1();
void ggml_hip_qwen4_gdn_token_prepare_v1() {}
}

static void qwen4_launch_token_gdn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    namespace gdn = qwen4_token_gdn_service;
    static_assert(gdn::head_dim == token_gdn::head_dim && gdn::qk_heads == token_gdn::qk_heads &&
            gdn::v_heads == token_gdn::v_heads && gdn::channels == token_gdn::input_channels);
    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VEGA20);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->ne[0] == gdn::packed_values &&
                ggml_nelements(dst) == gdn::packed_values && ggml_is_contiguous(dst));
    const auto * past = dst->src[0];
    const auto * conv = dst->src[1];
    const auto * qkv = dst->src[2];
    const auto * ba = dst->src[3];
    const auto * bias = dst->src[4];
    const auto * decay = dst->src[5];
    for (auto * src : {past, conv, qkv, ba, bias, decay}) {
        GGML_ASSERT(src && src->data && src->type == GGML_TYPE_F32);
    }
    GGML_ASSERT(past->ne[0] == 3 && past->ne[1] == gdn::channels && ggml_is_contiguous(past) &&
                ggml_nelements(past) == gdn::history_values);
    GGML_ASSERT(conv->ne[0] == 4 && conv->ne[1] == gdn::channels && ggml_is_contiguous(conv) &&
                ggml_nelements(conv) == 4*gdn::channels);
    GGML_ASSERT(qkv->ne[0] == gdn::channels && ggml_nelements(qkv) == gdn::channels &&
                qkv->nb[0] == sizeof(float) && (qkv->nb[1] == gdn::channels*sizeof(float) ||
                    qkv->nb[1] == gdn::packed_qkv_stride*sizeof(float)));
    GGML_ASSERT(ggml_nelements(ba) == 2*gdn::v_heads && ggml_is_contiguous(ba) &&
                ggml_nelements(bias) == gdn::v_heads && ggml_is_contiguous(bias) &&
                ggml_nelements(decay) == gdn::v_heads && ggml_is_contiguous(decay));
    GGML_ASSERT(reinterpret_cast<uintptr_t>(conv->data) % alignof(float4) == 0 &&
                reinterpret_cast<uintptr_t>(dst->data) % alignof(float4) == 0);

    auto * values = static_cast<float *>(dst->data);
    token_gdn::inputs in{static_cast<const float *>(qkv->data), static_cast<const float *>(past->data),
        static_cast<const float *>(conv->data), static_cast<const float *>(ba->data),
        static_cast<const float *>(bias->data), static_cast<const float *>(decay->data), gdn::head_dim,
        ggml_get_op_params_f32(dst, gdn::rms_eps_slot), ggml_get_op_params_f32(dst, gdn::l2_scale_slot)};
    token_gdn::outputs out{values + gdn::history_offset, values, values + gdn::qk_values,
        values + 2*gdn::qk_values, values + gdn::beta_offset, values + gdn::gate_offset};
    const auto launch = ggml_cuda_kernel_launch_params(token_gdn::head_blocks + 1, 32, 0, ctx.stream());
    ggml_cuda_kernel_launch(token_gdn::prepare, launch, in, out);
    static const bool logged = [] {
        GGML_LOG_INFO("ggml_cuda: Qwen4 GDN token preparation active\n");
        return true;
    }();
    GGML_UNUSED(logged);
}
#endif

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
#ifdef GGML_USE_HIP
    if (ggml_get_op_params_i32(dst, 0) == qwen4_token_gdn_service::op_tag) {
        GGML_ASSERT(!bias_add_node && !silu_dst);
        qwen4_launch_token_gdn(ctx, dst);
        return;
    }
#endif
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);

#ifdef GGML_USE_HIP
    if (ggml_get_op_params_i32(dst, 0) == 4) {
        const auto * qkv = dst->src[2];
        GGML_ASSERT(qkv && qkv->type == GGML_TYPE_F32 && qkv->ne[0] == nr && qkv->ne[1] == n_t);
        GGML_ASSERT(src0->ne[0] == 3 && nc == 4 && nr == 8192 && n_t >= 64 && n_s == 1 && !fuse_bias);
        GGML_ASSERT(qkv->nb[0] == sizeof(float) && qkv->nb[1] % sizeof(float) == 0 && out->nb[0] == sizeof(float));
        GGML_ASSERT(src1->type == GGML_TYPE_F32 && src1->nb[1] == sizeof(float4) &&
                reinterpret_cast<uintptr_t>(src1->data) % alignof(float4) == 0);
        const auto launch = ggml_cuda_kernel_launch_params(dim3(nr/256, (n_t + 15)/16, 1), 256, 0, stream);
        static const bool logged = [] {
            GGML_LOG_INFO("ggml_cuda: Qwen4 GDN direct convolution active\n");
            return true;
        }();
        GGML_UNUSED(logged);
        const auto * qkv_data = static_cast<const float *>(qkv->data);
        if (fuse_silu) {
            ggml_cuda_kernel_launch(qwen4_gdn_conv_direct<true>, launch, src0_d, qkv_data, src1_d, dst_d,
                    int(n_t), qkv->nb[1]/sizeof(float), out->nb[1]/sizeof(float));
        } else {
            ggml_cuda_kernel_launch(qwen4_gdn_conv_direct<false>, launch, src0_d, qkv_data, src1_d, dst_d,
                    int(n_t), qkv->nb[1]/sizeof(float), out->nb[1]/sizeof(float));
        }
        return;
    }
    if (ggml_get_op_params_i32(dst, 0) == 3) {
        GGML_ASSERT(nc == 4 && nr == 8192 && src0->ne[0] == n_t + 9 && src1->type == GGML_TYPE_F32);
        GGML_ASSERT(src1->nb[1] == 4*sizeof(float) && out->nb[0] == sizeof(float) && !fuse_bias);
        const dim3 blocks((n_t + 31)/32, nr/32, n_s);
        const auto launch = ggml_cuda_kernel_launch_params(blocks, 256, 0, stream);
        static const bool logged = [] {
            GGML_LOG_INFO("ggml_cuda: Qwen4 PLE dilated conv active\n");
            return true;
        }();
        GGML_UNUSED(logged);
        if (fuse_silu) {
            ggml_cuda_kernel_launch(qwen4_ple_conv_dilated<true>, launch, src0_d, src1_d, dst_d, int(n_t),
                    src0->nb[1]/sizeof(float), src0->nb[2]/sizeof(float), out->nb[1]/sizeof(float), out->nb[2]/sizeof(float));
        } else {
            ggml_cuda_kernel_launch(qwen4_ple_conv_dilated<false>, launch, src0_d, src1_d, dst_d, int(n_t),
                    src0->nb[1]/sizeof(float), src0->nb[2]/sizeof(float), out->nb[1]/sizeof(float), out->nb[2]/sizeof(float));
        }
        return;
    }
#endif
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}
