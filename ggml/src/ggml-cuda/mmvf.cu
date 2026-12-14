#include "ggml.h"
#include "common.cuh"
#include "unary.cuh"
#include "mmvf.cuh"
#include "mmf.cuh"
#include "convert.cuh"

static __device__ __forceinline__ float2 mmvf_load_fp8x2(const ggml_fp8_e4m3_t * x, const int col2) {
#if defined(FP8_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return ggml_cuda_cast<float2>(reinterpret_cast<const __nv_fp8x2_e4m3 *>(x)[col2]);
#else
    return make_float2(ggml_cuda_cast<float>(x[2*col2]), ggml_cuda_cast<float>(x[2*col2 + 1]));
#endif
}

template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion = false, bool is_multi_token_id = false,
    typename T_y = float>
static __global__ void mul_mat_vec_f(
        const T * x_ptr, const T_y * y_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const int ncols2, const uint3 nchannels_y, const int stride_row, const int stride_col_y2, const int stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride) {
    static_assert(std::is_same_v<T_y, float> || (std::is_same_v<T_y, nv_bfloat16> &&
        (std::is_same_v<T, nv_bfloat16> || std::is_same_v<T, ggml_fp8_e4m3_t>)), "a BF16 src1 needs BF16 or FP8 weights");
    using T_y2 = std::conditional_t<std::is_same_v<T_y, nv_bfloat16>, nv_bfloat162, float2>; // a pair of src1 values

    const T       * GGML_CUDA_RESTRICT x   = x_ptr;
    const T_y     * GGML_CUDA_RESTRICT y   = y_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;
    const int row         = blockIdx.x;
    // for MUL_MAT_ID - blockIdx.y = n_expert_used, blockIdx.z = ncols_dst (tokens)
    const int channel_dst = blockIdx.y;
    const int tid         = threadIdx.x;

    int token_idx;
    int channel_x;
    int channel_y;
    int sample_dst;

    ggml_cuda_pdl_sync();
    if constexpr (is_multi_token_id) {
        // Multi-token MUL_MAT_ID path, adding these in the normal path causes a perf regression for n_tokens=1 case
        token_idx  = blockIdx.z;
        channel_x  = ids[channel_dst + token_idx * ids_stride];
        channel_y  = fastmodulo(channel_dst, nchannels_y);
        sample_dst = 0;
    } else {
        token_idx  = ids ? blockIdx.z                                          : 0;
        channel_x  = ids ? ids[blockIdx.y + token_idx * ids_stride]            : fastdiv((uint32_t) channel_dst, channel_ratio);
        channel_y  = ids ? fastmodulo(blockIdx.y, nchannels_y)                 : channel_dst;
        sample_dst = ids ? 0                                                   : blockIdx.z;
    }

    const int sample_x    = fastdiv((uint32_t) sample_dst, sample_ratio);
    const int sample_y    = sample_dst;

    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();

    x   += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    y   += int64_t(sample_y)  *stride_sample_y   + int64_t(channel_y)  *stride_channel_y;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    if constexpr (is_multi_token_id) {
        y   += token_idx*stride_col_y2*2;
        dst += token_idx*stride_col_dst;
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    ggml_glu_op glu_op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
    float glu_limit = 0.0f;
    const T * gate_x = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;

    if constexpr (has_fusion) {
        use_gate = fusion.gate != nullptr;
        use_bias = fusion.x_bias != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr;
        if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            use_scale = fusion.x_scale != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
        }
        glu_op = fusion.glu_op;
        glu_limit = fusion.glu_limit;

        if (use_gate) {
            gate_x = static_cast<const T *>(fusion.gate);
        }
        if (use_bias) {
            x_bias = static_cast<const float *>(fusion.x_bias);
        }
        if (use_gate_bias) {
            gate_bias = static_cast<const float *>(fusion.gate_bias);
            use_gate_bias = use_gate;
        } else {
            use_gate_bias = false;
        }
        if (use_scale) {
            x_scale = static_cast<const float *>(fusion.x_scale);
        }
        if (use_gate_scale) {
            gate_scale = static_cast<const float *>(fusion.gate_scale);
        }
    }

    if (use_gate) {
        gate_x += int64_t(sample_x)  *stride_sample_x   + int64_t(channel_x)  *stride_channel_x   + int64_t(row)*stride_row;
    }

    if constexpr (has_fusion) {
        const int channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
        if (use_gate_bias) {
            gate_bias += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_bias)*stride_channel_dst;
        }
    }

    extern __shared__ char data_mmv[];
    float * buf_iw = (float *) data_mmv;
    [[maybe_unused]] float * buf_iw_gate = nullptr;
    if constexpr (has_fusion) {
        buf_iw_gate = (float *) (data_mmv + warp_size*sizeof(float));
    }

    if (block_size > warp_size) {
        if (tid < warp_size) {
            buf_iw[tid] = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    buf_iw_gate[tid] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

    float sumf[ncols_dst] = {0.0f};
    float sumf_gate[ncols_dst];
    if constexpr (has_fusion) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf_gate[j] = 0.0f;
        }
    }

    if (channel_x >= 0) {
        if constexpr (std::is_same_v<T, float>) {
            const float2 * y2 = (const float2 *) y;
            const float2 * x2 = (const float2 *) x;
            [[maybe_unused]] const float2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const float2 *) gate_x;
                }
            }

            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = x2[col2];
                float2 tmpx_gate = make_float2(0.0f, 0.0f);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = y2[j*stride_col_y2 + col2];
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            const float2 * y2 = (const float2 *) y;
            const half2 * x2 = (const half2 *) x;
            [[maybe_unused]] const half2 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const half2 *) gate_x;
                }
            }

            if (std::is_same_v<type_acc, float>) {
                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const float2 tmpx = __half22float2(x2[col2]);
                    float2 tmpx_gate = make_float2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = __half22float2(gate_x2[col2]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                        ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                                ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                            }
                        }
                    }
                }
            } else {
#ifdef FP16_AVAILABLE
                half2 sumh2[ncols_dst] = {{0.0f, 0.0f}};
                half2 sumh2_gate[ncols_dst] = {{0.0f, 0.0f}};

                for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                    const half2 tmpx = x2[col2];
                    half2 tmpx_gate = make_half2(0.0f, 0.0f);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmpx_gate = gate_x2[col2];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const float2 tmpy = y2[j*stride_col_y2 + col2];
                        sumh2[j] += tmpx * make_half2(tmpy.x, tmpy.y);

                        if constexpr (has_fusion) {
                            if (use_gate) {
                                sumh2_gate[j] += tmpx_gate * make_half2(tmpy.x, tmpy.y);
                            }
                        }
                    }
                }

#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sumf[j] = __low2float(sumh2[j]) + __high2float(sumh2[j]);
                }

                if constexpr (has_fusion) {
                    if (use_gate) {
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            sumf_gate[j] = __low2float(sumh2_gate[j]) + __high2float(sumh2_gate[j]);
                        }
                    }
                }
#else
                NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
            }
        } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
            const T_y2 * y2 = (const T_y2 *) y;
//TODO: add support for ggml_cuda_mad for hip_bfloat162
#if defined(GGML_USE_HIP)
            const int * x2 = (const int *) x;
            const int * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const int *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const int tmpx = x2[col2];
                int tmpx_gate = 0;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    const float tmpx0 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[0]);
                    const float tmpx1 = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx)[1]);
                    ggml_cuda_mad(sumf[j], tmpx0, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx1, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            const float tmpx0_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[0]);
                            const float tmpx1_gate = ggml_cuda_cast<float>(reinterpret_cast<const nv_bfloat16 *>(&tmpx_gate)[1]);
                            ggml_cuda_mad(sumf_gate[j], tmpx0_gate, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx1_gate, tmpy.y);
                        }
                    }
                }
            }
#else
            const nv_bfloat162 * x2 = (const nv_bfloat162 *) x;
            [[maybe_unused]] const nv_bfloat162 * gate_x2 = nullptr;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_x2 = (const nv_bfloat162 *) gate_x;
                }
            }
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const nv_bfloat162 tmpx = x2[col2];
                [[maybe_unused]] nv_bfloat162 tmpx_gate;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = gate_x2[col2];
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx.x, tmpy.x);
                    ggml_cuda_mad(sumf[j], tmpx.y, tmpy.y);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.x, tmpy.x);
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate.y, tmpy.y);
                        }
                    }
                }
            }
#endif
        } else if constexpr (std::is_same_v<T, ggml_fp8_e4m3_t>) {
            const T_y2 * y2 = (const T_y2 *) y;
            for (int col2 = tid; col2 < ncols2; col2 += block_size) {
                const float2 tmpx = mmvf_load_fp8x2(x, col2);
                float2 tmpx_gate = {};
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmpx_gate = mmvf_load_fp8x2(gate_x, col2);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float2 tmpy = ggml_cuda_cast<float2>(y2[j*stride_col_y2 + col2]);
                    ggml_cuda_mad(sumf[j], tmpx, tmpy);

                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_mad(sumf_gate[j], tmpx_gate, tmpy);
                        }
                    }
                }
            }
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }

    ggml_cuda_pdl_lc();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf[j]);

        if constexpr (has_fusion) {
            if (use_gate) {
                sumf_gate[j] = warp_reduce_sum<warp_size, (block_size > warp_size || ncols_dst == 1)>(sumf_gate[j]);
            }
        }

        if (block_size > warp_size) {
            // one write per warp
            if (tid % warp_size == 0) {
                buf_iw[tid/warp_size] = sumf[j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        buf_iw_gate[tid/warp_size] = sumf_gate[j];
                    }
                }
            }
            __syncthreads();
            if (tid < warp_size) {
                sumf[j] = buf_iw[tid];
                sumf[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf[j]);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        sumf_gate[j] = buf_iw_gate[tid];
                        sumf_gate[j] = warp_reduce_sum<warp_size, ncols_dst == 1>(sumf_gate[j]);
                    }
                }
            }

            if (j < ncols_dst) {
                __syncthreads();
            }
        }
    }

    if (tid >= ncols_dst) {
        return;
    }

    float value = sumf[tid];

    if constexpr (has_fusion) {
        if (ids && channel_x < 0) {
            dst[tid*stride_col_dst + row] = 0.0f;
            return;
        }
        if (use_scale) {
            value *= x_scale[ids ? channel_x : 0];
        }
        if (use_bias) {
            value += x_bias[tid*stride_col_dst + row];
        }

        if (use_gate) {
            float gate_value = sumf_gate[tid];
            if (use_gate_scale) {
                gate_value *= gate_scale[ids ? channel_x : 0];
            }
            if (use_gate_bias) {
                gate_value += gate_bias[tid*stride_col_dst + row];
            }
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                    value *= ggml_cuda_op_silu_single(gate_value);
                    break;
                case GGML_GLU_OP_GEGLU:
                    value *= ggml_cuda_op_gelu_single(gate_value);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI: {
                    value = ggml_cuda_op_swiglu_oai_single(gate_value, value);
                    break;
                }
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    value = ggml_cuda_op_swiglu_clamp_single(gate_value, value, glu_limit);
                    break;
                default:
                    break;
            }
        }
    }

    dst[tid*stride_col_dst + row] = value;

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, glu_op, glu_limit, gate_x, x_bias, gate_bias,
            x_scale, gate_scale, sumf_gate);
    }
    if constexpr (!std::is_same_v<T, ggml_fp8_e4m3_t>) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale);
    }
}

#if defined(GGML_USE_HIP)
template <int ncols_dst, int rows_per_wave>
static __global__ void __launch_bounds__(256) mmvf_bf16_gfx906_wave(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows, const int stride_row, const int stride_col_y, const int stride_col_dst) {
    constexpr int wave = 64;
    constexpr int warps_per_block = 4;
    const int lane = threadIdx.x & (wave - 1);
    const int warp = threadIdx.x >> 6;
    const int row0 = (blockIdx.x * warps_per_block + warp) * rows_per_wave;
    if (row0 >= nrows) {
        return;
    }

    float sum[rows_per_wave][ncols_dst];
#pragma unroll
    for (int r = 0; r < rows_per_wave; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sum[r][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < ncols; k0 += wave * 4) {
        float4 yv[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            yv[j] = reinterpret_cast<const float4 *>(y + int64_t(j) * stride_col_y + k0)[lane];
        }
#pragma unroll
        for (int r = 0; r < rows_per_wave; ++r) {
            const int row = row0 + r;
            if (row < nrows) {
                const uint2 w = reinterpret_cast<const uint2 *>(x + int64_t(row) * stride_row + k0)[lane];
                const float w0 = __uint_as_float(w.x << 16);
                const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
                const float w2 = __uint_as_float(w.y << 16);
                const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    sum[r][j] = fmaf(w0, yv[j].x, sum[r][j]);
                    sum[r][j] = fmaf(w1, yv[j].y, sum[r][j]);
                    sum[r][j] = fmaf(w2, yv[j].z, sum[r][j]);
                    sum[r][j] = fmaf(w3, yv[j].w, sum[r][j]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_wave; ++r) {
        const int row = row0 + r;
        if (row < nrows) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float total = warp_reduce_sum<wave, true>(sum[r][j]);
                if (lane == 0) {
                    dst[int64_t(j) * stride_col_dst + row] = total;
                }
            }
        }
    }
}

template <int ncols_dst>
static __global__ void __launch_bounds__(256) mmvf_bf16_gfx906_wave_vec8(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows, const int stride_row, const int stride_col_y, const int stride_col_dst) {
    constexpr int wave = 64;
    constexpr int warps_per_block = 4;
    const int lane = threadIdx.x & (wave - 1);
    const int warp = threadIdx.x >> 6;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= nrows) {
        return;
    }

    const nv_bfloat16 * __restrict__ x_row = x + int64_t(row) * stride_row;
    float sum[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sum[j] = 0.0f;
    }

    for (int k0 = 0; k0 < ncols; k0 += wave * 8) {
        const uint4 w = reinterpret_cast<const uint4 *>(x_row + k0)[lane];
        const float w0 = __uint_as_float(w.x << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(w.y << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(w.z << 16);
        const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(w.w << 16);
        const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(y + int64_t(j) * stride_col_y + k0);
            const float4 ya = y4[2 * lane];
            const float4 yb = y4[2 * lane + 1];
            sum[j] = fmaf(w0, ya.x, sum[j]);
            sum[j] = fmaf(w1, ya.y, sum[j]);
            sum[j] = fmaf(w2, ya.z, sum[j]);
            sum[j] = fmaf(w3, ya.w, sum[j]);
            sum[j] = fmaf(w4, yb.x, sum[j]);
            sum[j] = fmaf(w5, yb.y, sum[j]);
            sum[j] = fmaf(w6, yb.z, sum[j]);
            sum[j] = fmaf(w7, yb.w, sum[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float total = warp_reduce_sum<wave, true>(sum[j]);
        if (lane == 0) {
            dst[int64_t(j) * stride_col_dst + row] = total;
        }
    }
}

template <int ncols_dst, int nwarps>
static __global__ void __launch_bounds__(nwarps * 64) mmvf_bf16_gfx906_vec8(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int stride_row, const int stride_col_y, const int stride_col_dst) {
    constexpr int wave = 64;
    constexpr int nthreads = nwarps * wave;
    const int tid = threadIdx.x;
    const int lane = tid & (wave - 1);
    const int warp = tid >> 6;
    const int row = blockIdx.x;

    const nv_bfloat16 * __restrict__ x_row = x + int64_t(row) * stride_row;
    float sum[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sum[j] = 0.0f;
    }

    for (int k0 = 0; k0 < ncols; k0 += nthreads * 8) {
        const uint4 w = reinterpret_cast<const uint4 *>(x_row + k0)[tid];
        const float w0 = __uint_as_float(w.x << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(w.y << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(w.z << 16);
        const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(w.w << 16);
        const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(y + int64_t(j) * stride_col_y + k0);
            const float4 ya = y4[2 * tid];
            const float4 yb = y4[2 * tid + 1];
            sum[j] = fmaf(w0, ya.x, sum[j]);
            sum[j] = fmaf(w1, ya.y, sum[j]);
            sum[j] = fmaf(w2, ya.z, sum[j]);
            sum[j] = fmaf(w3, ya.w, sum[j]);
            sum[j] = fmaf(w4, yb.x, sum[j]);
            sum[j] = fmaf(w5, yb.y, sum[j]);
            sum[j] = fmaf(w6, yb.z, sum[j]);
            sum[j] = fmaf(w7, yb.w, sum[j]);
        }
    }

    __shared__ float smem[nwarps][ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float wsum = warp_reduce_sum<wave, true>(sum[j]);
        if (lane == 0) {
            smem[warp][j] = wsum;
        }
    }
    __syncthreads();

    if (tid < ncols_dst) {
        float total = smem[0][tid];
#pragma unroll
        for (int w = 1; w < nwarps; ++w) {
            total += smem[w][tid];
        }
        dst[int64_t(tid) * stride_col_dst + row] = total;
    }
}

template <int ncols_dst, int nwarps>
static __global__ void __launch_bounds__(nwarps * 64) mmvf_f32_gfx906_vec4(
        const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int stride_row, const int stride_col_y, const int stride_col_dst) {
    constexpr int wave = 64;
    constexpr int nthreads = nwarps * wave;
    const int tid = threadIdx.x;
    const int lane = tid & (wave - 1);
    const int warp = tid >> 6;
    const int row = blockIdx.x;

    const float * __restrict__ x_row = x + int64_t(row) * stride_row;
    float sum[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sum[j] = 0.0f;
    }

    for (int k0 = 0; k0 < ncols; k0 += nthreads * 4) {
        const float4 w = reinterpret_cast<const float4 *>(x_row + k0)[tid];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 yv = reinterpret_cast<const float4 *>(y + int64_t(j) * stride_col_y + k0)[tid];
            sum[j] = fmaf(w.x, yv.x, sum[j]);
            sum[j] = fmaf(w.y, yv.y, sum[j]);
            sum[j] = fmaf(w.z, yv.z, sum[j]);
            sum[j] = fmaf(w.w, yv.w, sum[j]);
        }
    }

    __shared__ float smem[nwarps][ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float wsum = warp_reduce_sum<wave, true>(sum[j]);
        if (lane == 0) {
            smem[warp][j] = wsum;
        }
    }
    __syncthreads();

    if (tid < ncols_dst) {
        float total = smem[0][tid];
#pragma unroll
        for (int w = 1; w < nwarps; ++w) {
            total += smem[w][tid];
        }
        dst[int64_t(tid) * stride_col_dst + row] = total;
    }
}

static constexpr int hc_up_rows = 8192;
static constexpr int hc_up_cols = 256;
static constexpr int hc_up_wave = 64;
static constexpr int hc_up_rows_per_block = 4;

static __global__ void mmvf_qwen4_hc_up_wave(
        const nv_bfloat16 * __restrict__ weights, const float * __restrict__ input, float * __restrict__ dst) {
    const int lane = threadIdx.x % hc_up_wave;
    const int row = blockIdx.x * hc_up_rows_per_block + threadIdx.x / hc_up_wave;
    const int * weight_pairs = reinterpret_cast<const int *>(weights) + row * (hc_up_cols / 2);
    const float2 * input_pairs = reinterpret_cast<const float2 *>(input);
    float sum[2] = {0.0f, 0.0f};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int col = half * hc_up_wave + lane;
        const int packed = weight_pairs[col];
        const float2 activation = input_pairs[col];
        const nv_bfloat16 * w = reinterpret_cast<const nv_bfloat16 *>(&packed);
        ggml_cuda_mad(sum[half], ggml_cuda_cast<float>(w[0]), activation.x);
        ggml_cuda_mad(sum[half], ggml_cuda_cast<float>(w[1]), activation.y);
    }

    const float low = warp_reduce_sum<hc_up_wave, true>(sum[0]);
    const float high = warp_reduce_sum<hc_up_wave>(sum[1]);
    // Recreate the original LDS contents and tree, including the zero lanes.
    const float partial = lane == 0 ? low : (lane == 1 ? high : 0.0f);
    const float value = warp_reduce_sum<hc_up_wave, true>(partial);
    if (lane == 0) {
        dst[row] = value;
    }
}

// Qwen4 HC down/inject. Keep the 128-lane dot partition and its two wave64 reductions.
static __global__ void mmvf_qwen4_hc_down_pipeline(const nv_bfloat16 * weights, const float * input, float * dst) {
    constexpr int threads = 128;
    constexpr int wave = 64;
    constexpr int pairs = 8192 / 2;
    constexpr int depth = 8;
    const int tid = threadIdx.x;
    const int * row = reinterpret_cast<const int *>(weights) + blockIdx.x * pairs;
    const float2 * input_pairs = reinterpret_cast<const float2 *>(input);
    extern __shared__ char data_mmv[];
    float * partials = reinterpret_cast<float *>(data_mmv);

    ggml_cuda_pdl_sync();
    if (tid < wave) {
        partials[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
#pragma unroll 1
    for (int start = 0; start < pairs; start += depth * threads) {
        int weight_pair[depth];
        float2 activation[depth];
#pragma unroll
        for (int i = 0; i < depth; ++i) {
            const int col = start + i * threads + tid;
            weight_pair[i] = row[col];
            activation[i] = input_pairs[col];
        }
#pragma unroll
        for (int i = 0; i < depth; ++i) {
            const nv_bfloat16 * w = reinterpret_cast<const nv_bfloat16 *>(&weight_pair[i]);
            ggml_cuda_mad(sum, ggml_cuda_cast<float>(w[0]), activation[i].x);
            ggml_cuda_mad(sum, ggml_cuda_cast<float>(w[1]), activation[i].y);
        }
    }

    ggml_cuda_pdl_lc();
    sum = warp_reduce_sum<wave, true>(sum);
    if (tid % wave == 0) {
        partials[tid / wave] = sum;
    }
    __syncthreads();
    if (tid < wave) {
        sum = warp_reduce_sum<wave, true>(partials[tid]);
    }
    __syncthreads();
    if (tid == 0) {
        dst[blockIdx.x] = sum;
    }
}
#endif

template<typename T, typename type_acc, int ncols_dst, int block_size, bool is_multi_token_id = false, typename T_y = float>
static void mul_mat_vec_f_switch_fusion(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const uint3 nchannels_y,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const uint3 channel_ratio, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const uint3 sample_ratio, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const dim3 & block_dims, const dim3 & block_nums, const int nbytes_shared, const int ids_stride, const cudaStream_t stream) {

    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, nbytes_shared, stream};

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
        fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, true, is_multi_token_id, T_y>, launch_params,
                x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
       }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

#if defined(GGML_USE_HIP)
    if constexpr (std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float> && std::is_same_v<type_acc, float> &&
                  ncols_dst == 1 && block_size == 128 && !is_multi_token_id) {
        static const bool hc_up = [] {
            const char * v = std::getenv("GGML_CUDA_QWEN4_HC_UP_WAVE");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (hc_up && !ids && ncols == hc_up_cols / 2 && stride_row == hc_up_cols &&
                stride_col_y == hc_up_cols / 2 && stride_col_dst == hc_up_rows &&
                block_nums.x == hc_up_rows && block_nums.y == 1 && block_nums.z == 1 &&
                uintptr_t(x) % alignof(int) == 0 && uintptr_t(y) % alignof(float2) == 0 &&
                ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_VEGA20) {
            static_assert(hc_up_rows % hc_up_rows_per_block == 0);
            const ggml_cuda_kernel_launch_params hc_up_launch = {
                dim3(hc_up_rows / hc_up_rows_per_block), dim3(hc_up_wave * hc_up_rows_per_block), 0, stream};
            ggml_cuda_kernel_launch(mmvf_qwen4_hc_up_wave, hc_up_launch, x, y, dst);
            return;
        }

        static const bool pipeline = [] {
            const char * v = std::getenv("GGML_CUDA_QWEN4_HC_PIPELINE");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        // This switch receives ncols in pairs. Multiple channels/samples and routed/fused operations use the generic path.
        if (pipeline && !ids && ncols == 4096 && stride_row == 8192 && block_nums.x == 260 &&
                block_nums.y == 1 && block_nums.z == 1 && ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_VEGA20) {
            ggml_cuda_kernel_launch(mmvf_qwen4_hc_down_pipeline, launch_params, x, y, dst);
            return;
        }
    }
#endif

    ggml_cuda_kernel_launch(mul_mat_vec_f<T, type_acc, ncols_dst, block_size, false, is_multi_token_id, T_y>, launch_params,
        x, y, ids, fusion, dst, ncols, nchannels_y, stride_row, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);

}

template <typename T, typename type_acc, int ncols_dst, bool is_multi_token_id = false, typename T_y = float>
void launch_mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t nsamples_or_ntokens, const int64_t ids_stride, cudaStream_t stream) {
    GGML_ASSERT(ncols        % 2 == 0);
    GGML_ASSERT(stride_row   % 2 == 0);
    GGML_ASSERT(stride_col_y % 2 == 0);
    GGML_ASSERT(ids || nchannels_dst % nchannels_x == 0);
    GGML_ASSERT(       nsamples_dst  % nsamples_x  == 0);
    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    int64_t block_size_best = warp_size;
    int64_t niter_best      = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_block_size  = 256;
    if(ggml_cuda_info().devices[device].cc > GGML_CUDA_CC_OFFSET_AMD && ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_RDNA1) {
        max_block_size = 128;
    }
    for (int64_t block_size = 2*warp_size; block_size <= max_block_size; block_size += warp_size) {
        const int64_t niter = (ncols + 2*block_size - 1) / (2*block_size);
        if (niter < niter_best) {
            niter_best      = niter;
            block_size_best = block_size;
        }
    }

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;

#if defined(GGML_USE_HIP)
    if constexpr (std::is_same_v<T, nv_bfloat16> && std::is_same_v<T_y, float> && std::is_same_v<type_acc, float> &&
                  !is_multi_token_id && ncols_dst >= 1 && ncols_dst <= 8) {
        static const bool bf16_v2 = [] {
            const char * v = std::getenv("MI50_BF16_GEMV_V2");
            return !v || v[0] != '0';
        }();
        if (bf16_v2 && !ids && !has_fusion && nchannels_dst == 1 && nsamples_or_ntokens == 1 &&
                ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VEGA20) {
            if (ncols % 2048 == 0 && stride_row % 8 == 0 && stride_col_y % 4 == 0 &&
                    uintptr_t(x) % alignof(uint4) == 0 && uintptr_t(y) % alignof(float4) == 0) {
                if (ncols == 2048 && nrows >= 256) {
                    const int nblocks = int((nrows + 3) / 4);
                    const ggml_cuda_kernel_launch_params lp = { dim3(nblocks), dim3(256), 0, stream };
                    ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_vec8<ncols_dst>, lp,
                            x, y, dst, int(ncols), int(nrows), int(stride_row), int(stride_col_y), int(stride_col_dst));
                    return;
                }
                static const bool logged = [] {
                    GGML_LOG_INFO("ggml_cuda: MI50 BF16 vec8 multi-row GEMV active\n");
                    return true;
                }();
                GGML_UNUSED(logged);
                const ggml_cuda_kernel_launch_params lp = { dim3(nrows), dim3(256), 0, stream };
                ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8<ncols_dst, 4>, lp,
                        x, y, dst, int(ncols), int(stride_row), int(stride_col_y), int(stride_col_dst));
                return;
            }
            if (ncols % 256 == 0 && ncols <= 1024 && stride_row % 4 == 0 && stride_col_y % 4 == 0 &&
                    uintptr_t(x) % alignof(uint2) == 0 && uintptr_t(y) % alignof(float4) == 0) {
                static const bool logged = [] {
                    GGML_LOG_INFO("ggml_cuda: MI50 BF16 wave multi-row GEMV active\n");
                    return true;
                }();
                GGML_UNUSED(logged);
                constexpr int rpw = ncols_dst <= 4 ? 4 : 2;
                constexpr int rows_per_block = 4 * rpw;
                const int nblocks = int((nrows + rows_per_block - 1) / rows_per_block);
                const ggml_cuda_kernel_launch_params lp = { dim3(nblocks), dim3(256), 0, stream };
                ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave<ncols_dst, rpw>, lp,
                        x, y, dst, int(ncols), int(nrows), int(stride_row), int(stride_col_y), int(stride_col_dst));
                return;
            }
        }
    }
    if constexpr (std::is_same_v<T, float> && std::is_same_v<T_y, float> && std::is_same_v<type_acc, float> &&
                  !is_multi_token_id && ncols_dst >= 1 && ncols_dst <= 8) {
        static const bool f32_v2 = [] {
            const char * v = std::getenv("MI50_F32_GEMV_V2");
            return !v || v[0] != '0';
        }();
        if (f32_v2 && !ids && !has_fusion && nchannels_dst == 1 && nsamples_or_ntokens == 1 &&
                ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VEGA20 &&
                nrows >= 32 && ncols % 1024 == 0 && stride_row % 4 == 0 && stride_col_y % 4 == 0 &&
                uintptr_t(x) % alignof(float4) == 0 && uintptr_t(y) % alignof(float4) == 0) {
            static const bool logged = [] {
                GGML_LOG_INFO("ggml_cuda: MI50 F32 vec4 multi-row GEMV active\n");
                return true;
            }();
            GGML_UNUSED(logged);
            const ggml_cuda_kernel_launch_params lp = { dim3(nrows), dim3(256), 0, stream };
            ggml_cuda_kernel_launch(mmvf_f32_gfx906_vec4<ncols_dst, 4>, lp,
                    x, y, dst, int(ncols), int(stride_row), int(stride_col_y), int(stride_col_dst));
            return;
        }
    }
#endif

    const int nbytes_shared = warp_size*sizeof(float) + (has_fusion ? warp_size*sizeof(float) : 0);
    const dim3 block_nums(nrows, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(block_size_best, 1, 1);
    switch (block_size_best) {
        case   32: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 32, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   64: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 64, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case   96: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 96, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  128: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 128, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  160: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 160, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  192: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 192, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  224: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 224, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        case  256: {
            mul_mat_vec_f_switch_fusion<T, type_acc, ncols_dst, 256, is_multi_token_id>
                (x, y, ids, fusion, dst, ncols/2, nchannels_y_fd, stride_row, stride_col_y/2, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, block_dims, block_nums, nbytes_shared, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T, typename type_acc, typename T_y>
static void mul_mat_vec_f_cuda_switch_ncols_dst(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, cudaStream_t stream) {

    const bool has_ids = ids != nullptr;

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path only - single-token goes through regular path below
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst, true>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    if (has_ids) {
        // Single-token MUL_MAT_ID path
        constexpr int c_ncols_dst = 1;
        launch_mul_mat_vec_f_cuda<T, type_acc, c_ncols_dst>
            (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
             nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
             stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
             ncols_dst, ids_stride, stream);
        return;
    }

    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_f_cuda<T, type_acc, 1>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 2:
            launch_mul_mat_vec_f_cuda<T, type_acc, 2>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 3:
            launch_mul_mat_vec_f_cuda<T, type_acc, 3>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 4:
            launch_mul_mat_vec_f_cuda<T, type_acc, 4>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 5:
            launch_mul_mat_vec_f_cuda<T, type_acc, 5>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 6:
            launch_mul_mat_vec_f_cuda<T, type_acc, 6>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 7:
            launch_mul_mat_vec_f_cuda<T, type_acc, 7>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        case 8:
            launch_mul_mat_vec_f_cuda<T, type_acc, 8>
                (x, y, ids, fusion, dst, ncols, nrows, stride_row, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                 stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                 nsamples_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template<typename T, typename T_y>
static void mul_mat_vec_f_cuda(
        const T * x, const T_y * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t stride_channel_x, const int64_t stride_channel_y, const int64_t stride_channel_dst, const int64_t nsamples_x,
        const int64_t nsamples_dst, const int64_t stride_sample_x, const int64_t stride_sample_y, const int64_t stride_sample_dst,
        const int64_t ids_stride, enum ggml_prec prec, cudaStream_t stream) {

    if constexpr(std::is_same_v<T, half>) {
        if (prec == GGML_PREC_UNDEFINED) {
            mul_mat_vec_f_cuda_switch_ncols_dst<T, half>
                (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
                stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            return;
        }
    }
    mul_mat_vec_f_cuda_switch_ncols_dst<T, float>
        (x, y, ids, fusion, dst, ncols, nrows, ncols_dst, stride_row, stride_col_y, stride_col_dst,
        nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y,
        stride_channel_dst, nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion) {
    // a BF16 src1 only for BF16 and FP8 weights
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 ||
                       (src1->type == GGML_TYPE_BF16 && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F8_E4M3)));
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(!ids || ne12 <= MMVF_MAX_BATCH_SIZE);
    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) src0->data % alignof(uint16_t) == 0);

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // the fused GLU path gets the GLU node as dst, which carries no matmul precision, so it accumulates in F32
    const enum ggml_prec prec = fast_fp16_available(cc) && !(fusion && fusion->gate) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_F8_E4M3);
        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            GGML_ASSERT(src0->type != GGML_TYPE_F8_E4M3 || (uintptr_t) fusion->gate->data % alignof(uint16_t) == 0);
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0->data;
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,                 ids_stride, prec, ctx.stream());
        } break;
        case GGML_TYPE_F8_E4M3: {
            const ggml_fp8_e4m3_t * src0_d = (const ggml_fp8_e4m3_t *) src0->data;
            if (src1->type == GGML_TYPE_BF16) {
                mul_mat_vec_f_cuda(src0_d, (const nv_bfloat16 *) src1->data, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                    ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream());
                break;
            }
            mul_mat_vec_f_cuda(src0_d, src1_d, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03, s13, s3, ids_stride, prec, ctx.stream());
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_mul_mat_vec_f(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne0  =  dst->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const enum ggml_prec prec = fast_fp16_available(cc) ? ggml_prec_get_acc(dst) : GGML_PREC_F32;

    // ggml_cuda_op provides single, contiguous matrices
    const int64_t stride_row         = ne00;
    const int64_t stride_col_y       = ne10;
    const int64_t stride_col_dst     = id == ctx.device ? ne0 : row_diff; // main device has larger memory buffer
    const int64_t nchannels_x        = 1;
    const int64_t nchannels_y        = 1;
    const int64_t nchannels_dst      = 1;
    const int64_t stride_channel_x   = 0;
    const int64_t stride_channel_y   = 0;
    const int64_t stride_channel_dst = 0;
    const int64_t nsamples_x         = 1;
    const int64_t nsamples_dst       = 1;
    const int64_t stride_sample_x    = 0;
    const int64_t stride_sample_y    = 0;
    const int64_t stride_sample_dst  = 0;

    ggml_cuda_mm_fusion_args_device empty{};
    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_F16: {
            const half * src0_d = (const half *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * src0_d = (const nv_bfloat16 *) src0_dd_i;
            mul_mat_vec_f_cuda(src0_d, src1_ddf_i, nullptr, empty, dst_dd_i, ne00, row_diff, src1_ncols, stride_row, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, 0, prec, stream);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }

    GGML_UNUSED_VARS(ctx, src1, dst, src1_ddq_i, src1_ncols, src1_padded_row_size);
}

bool ggml_cuda_should_use_mmvf(const ggml_tensor * src0, ggml_type type_src1, int cc, int warp_size, int64_t ne11, bool mul_mat_id) {
    const ggml_type type_src0 = src0->type;
    const int64_t * src0_ne = src0->ne;
    const size_t * src0_nb = src0->nb;

    if (src0_ne[0] % 2 != 0) {
        return false;
    }

    const size_t ts = ggml_type_size(type_src0);
    if (src0_nb[0] != ts) {
        return false;
    }

    if (!ggml_cuda_is_aligned(src0, 2*ts)) {
        return false;
    }

    // MMVF reads a BF16 src1 only for BF16 and FP8 weights
    if (type_src1 == GGML_TYPE_BF16 && type_src0 != GGML_TYPE_BF16 && type_src0 != GGML_TYPE_F8_E4M3) {
        return false;
    }

    if (mul_mat_id) {
        // FP8 experts on all GPUs, F32/F16/BF16 experts on AMD, and BF16 experts with a BF16 src1, which MMF can not read
        // (with an F32 src1 NVIDIA takes MMF where it supports the experts, otherwise the sorted fallback)
        switch (type_src0) {
            case GGML_TYPE_F32:
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
                return ne11 <= MMVF_MAX_BATCH_SIZE && (GGML_CUDA_CC_IS_AMD(cc) || type_src1 == GGML_TYPE_BF16);
            case GGML_TYPE_F8_E4M3:
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            default:
                return false;
        }
    }

    switch (type_src0) {
        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    return ne11 <= 4;
                }
                return ne11 <= 3;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (fp32_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (fp16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (fp16_mma_hardware_available(cc)) {
                    if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
                        return ne11 <= 3;
                    }
                    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                        return ne11 <= 5;
                    }
                    return ne11 <= 2;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_BF16:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                const bool src0_small = (src0_ne[1] <= 512 || src0_ne[2]*src0_ne[3] == 1);
                // MMF needs full row tiles, for other row counts MMVF still beats cuBLAS at small batch size
                if (src0_small && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                // MMF tiles 32 rows per block, so a matrix of few rows leaves most SMs idle while MMVF runs a block
                // per row: with a long enough K, MMVF wins for the small batches of speculative decoding as long as
                // its work (rows x batch) stays small relative to the SM count, with a budget that grows with K
                if (src0_small && src0_ne[0] >= 1024) {
                    const bool    blackwell = cc >= GGML_CUDA_CC_BLACKWELL;
                    const int     nsm       = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
                    const int64_t max_ncols = blackwell ? MMVF_MAX_BATCH_SIZE : 5;
                    const int64_t max_k     = blackwell ? 6144 : 4096;
                    if (ne11 <= max_ncols && src0_ne[1]*ne11*256 <= nsm*std::min(src0_ne[0], max_k)) {
                        return true;
                    }
                }
                if (ampere_mma_available(cc)) {
                    return src0_small && ne11 == 1;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    return src0_small && ne11 <= 4;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return src0_small && ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            } else if (GGML_CUDA_CC_IS_AMD(cc)) {
                if (GGML_CUDA_CC_IS_RDNA(cc) && !ggml_cuda_should_use_mmf(type_src0, cc, warp_size, src0_ne, src0_nb, ne11, /*mul_mat_id =*/ false)) {
                    return ne11 <= MMVF_MAX_BATCH_SIZE;
                }
                if (bf16_mma_hardware_available(cc)) {
                    return ne11 <= 3;
                }
                return ne11 <= MMVF_MAX_BATCH_SIZE;
            }
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        case GGML_TYPE_F8_E4M3:
            return ne11 <= MMVF_MAX_BATCH_SIZE;
        default:
            return false;
    }
}

#if defined(GGML_USE_HIP)
template <int ncols_dst, int nwarps>
static __global__ void __launch_bounds__(nwarps * 64) mmvf_bf16_gfx906_vec8_scale_silu_2r(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y,
        float * __restrict__ dst_scale, float * __restrict__ dst_silu,
        const int ncols, const int nrows, const int n_lo, const int stride_row, const int stride_col_y,
        const int stride_col_scale, const int stride_col_silu, const float scale) {
    constexpr int wave = 64;
    constexpr int nthreads = nwarps * wave;
    const int tid = threadIdx.x;
    const int lane = tid & (wave - 1);
    const int warp = tid >> 6;
    const int row0 = blockIdx.x * 2;
    const int row1 = row0 + 1;
    const bool has_row1 = row1 < nrows;

    const nv_bfloat16 * __restrict__ x_row0 = x + int64_t(row0) * stride_row;
    const nv_bfloat16 * __restrict__ x_row1 = has_row1 ? (x + int64_t(row1) * stride_row) : x_row0;
    float sum0[ncols_dst];
    float sum1[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sum0[j] = 0.0f;
        sum1[j] = 0.0f;
    }

    for (int k0 = 0; k0 < ncols; k0 += nthreads * 8) {
        const uint4 w0 = reinterpret_cast<const uint4 *>(x_row0 + k0)[tid];
        const uint4 w1 = reinterpret_cast<const uint4 *>(x_row1 + k0)[tid];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(y + int64_t(j) * stride_col_y + k0);
            const float4 ya = y4[2 * tid];
            const float4 yb = y4[2 * tid + 1];
            sum0[j] = fmaf(__uint_as_float(w0.x << 16),          ya.x, sum0[j]);
            sum0[j] = fmaf(__uint_as_float(w0.x & 0xFFFF0000u),  ya.y, sum0[j]);
            sum0[j] = fmaf(__uint_as_float(w0.y << 16),          ya.z, sum0[j]);
            sum0[j] = fmaf(__uint_as_float(w0.y & 0xFFFF0000u),  ya.w, sum0[j]);
            sum0[j] = fmaf(__uint_as_float(w0.z << 16),          yb.x, sum0[j]);
            sum0[j] = fmaf(__uint_as_float(w0.z & 0xFFFF0000u),  yb.y, sum0[j]);
            sum0[j] = fmaf(__uint_as_float(w0.w << 16),          yb.z, sum0[j]);
            sum0[j] = fmaf(__uint_as_float(w0.w & 0xFFFF0000u),  yb.w, sum0[j]);
            sum1[j] = fmaf(__uint_as_float(w1.x << 16),          ya.x, sum1[j]);
            sum1[j] = fmaf(__uint_as_float(w1.x & 0xFFFF0000u),  ya.y, sum1[j]);
            sum1[j] = fmaf(__uint_as_float(w1.y << 16),          ya.z, sum1[j]);
            sum1[j] = fmaf(__uint_as_float(w1.y & 0xFFFF0000u),  ya.w, sum1[j]);
            sum1[j] = fmaf(__uint_as_float(w1.z << 16),          yb.x, sum1[j]);
            sum1[j] = fmaf(__uint_as_float(w1.z & 0xFFFF0000u),  yb.y, sum1[j]);
            sum1[j] = fmaf(__uint_as_float(w1.w << 16),          yb.z, sum1[j]);
            sum1[j] = fmaf(__uint_as_float(w1.w & 0xFFFF0000u),  yb.w, sum1[j]);
        }
    }

    __shared__ float smem[2][nwarps][ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float wsum0 = warp_reduce_sum<wave, true>(sum0[j]);
        const float wsum1 = warp_reduce_sum<wave, true>(sum1[j]);
        if (lane == 0) {
            smem[0][warp][j] = wsum0;
            smem[1][warp][j] = wsum1;
        }
    }
    __syncthreads();

    if (tid < ncols_dst) {
        float total0 = smem[0][0][tid];
        float total1 = smem[1][0][tid];
#pragma unroll
        for (int w = 1; w < nwarps; ++w) {
            total0 += smem[0][w][tid];
            total1 += smem[1][w][tid];
        }
        const float s0 = total0 * scale;
        if (dst_scale != nullptr) {
            dst_scale[int64_t(tid) * stride_col_scale + row0] = s0;
        }
        if (row0 < n_lo) {
            dst_silu[int64_t(tid) * stride_col_silu + row0] = s0 / (1.0f + expf(-s0));
        }
        if (has_row1) {
            const float s1 = total1 * scale;
            if (dst_scale != nullptr) {
                dst_scale[int64_t(tid) * stride_col_scale + row1] = s1;
            }
            if (row1 < n_lo) {
                dst_silu[int64_t(tid) * stride_col_silu + row1] = s1 / (1.0f + expf(-s1));
            }
        }
    }
}

template <int ncols_dst>
static __global__ void __launch_bounds__(256) mmvf_bf16_gfx906_wave32_hc_pre_256(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y,
        const float * __restrict__ xn, float * __restrict__ dst,
        const int n_embd, const int stride_row, const int stride_col_y,
        const int sx1, const int sx2, const int stride_col_dst, const float hc_scale) {
    constexpr int wave = 64;
    constexpr int warps_per_block = 4;
    constexpr int hc = 4;
    const int lane   = threadIdx.x & (wave - 1);
    const int lane32 = lane & 31;
    const int half   = lane >> 5;
    const int warp   = threadIdx.x >> 6;
    const int i0     = (blockIdx.x * warps_per_block + warp) * 2 + half;
    if (i0 >= n_embd) {
        return;
    }

    float acc[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        acc[j] = 0.0f;
    }

#pragma unroll
    for (int ih = 0; ih < hc; ++ih) {
        const int row = ih * n_embd + i0;
        const uint4 w = reinterpret_cast<const uint4 *>(x + int64_t(row) * stride_row)[lane32];
        const float w0 = __uint_as_float(w.x << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(w.y << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(w.z << 16);
        const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(w.w << 16);
        const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 * __restrict__ y4 = reinterpret_cast<const float4 *>(y + int64_t(j) * stride_col_y);
            const float4 ya = y4[2 * lane32];
            const float4 yb = y4[2 * lane32 + 1];
            float s = fmaf(w0, ya.x, 0.0f);
            s = fmaf(w1, ya.y, s);
            s = fmaf(w2, ya.z, s);
            s = fmaf(w3, ya.w, s);
            s = fmaf(w4, yb.x, s);
            s = fmaf(w5, yb.y, s);
            s = fmaf(w6, yb.z, s);
            s = fmaf(w7, yb.w, s);
            const float gv = warp_reduce_sum<32, true>(s);
            if (lane32 == 0) {
                const float xv = xn[int64_t(j) * sx2 + int64_t(ih) * sx1 + i0];
                acc[j] += xv / (1.0f + expf(-gv));
            }
        }
    }

    if (lane32 == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[int64_t(j) * stride_col_dst + i0] = hc_scale * acc[j];
        }
    }
}

template <int ncols_dst>
static __global__ void __launch_bounds__(256) mmvf_bf16_gfx906_wave_hc_pre(
        const nv_bfloat16 * __restrict__ x, const float * __restrict__ y,
        const float * __restrict__ xn, float * __restrict__ dst,
        const int ncols, const int n_embd, const int stride_row, const int stride_col_y,
        const int sx1, const int sx2, const int stride_col_dst, const float hc_scale) {
    constexpr int wave = 64;
    constexpr int warps_per_block = 4;
    constexpr int hc = 4;
    const int lane = threadIdx.x & (wave - 1);
    const int warp = threadIdx.x >> 6;
    const int i0 = blockIdx.x * warps_per_block + warp;
    if (i0 >= n_embd) {
        return;
    }

    float sum[hc][ncols_dst];
#pragma unroll
    for (int ih = 0; ih < hc; ++ih) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sum[ih][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < ncols; k0 += wave * 4) {
        float4 yv[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            yv[j] = reinterpret_cast<const float4 *>(y + int64_t(j) * stride_col_y + k0)[lane];
        }
#pragma unroll
        for (int ih = 0; ih < hc; ++ih) {
            const int row = ih * n_embd + i0;
            const uint2 w = reinterpret_cast<const uint2 *>(x + int64_t(row) * stride_row + k0)[lane];
            const float w0 = __uint_as_float(w.x << 16);
            const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(w.y << 16);
            const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sum[ih][j] = fmaf(w0, yv[j].x, sum[ih][j]);
                sum[ih][j] = fmaf(w1, yv[j].y, sum[ih][j]);
                sum[ih][j] = fmaf(w2, yv[j].z, sum[ih][j]);
                sum[ih][j] = fmaf(w3, yv[j].w, sum[ih][j]);
            }
        }
    }

    float acc[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        acc[j] = 0.0f;
    }
#pragma unroll
    for (int ih = 0; ih < hc; ++ih) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float gv = warp_reduce_sum<wave, true>(sum[ih][j]);
            if (lane == 0) {
                const float xv = xn[int64_t(j) * sx2 + int64_t(ih) * sx1 + i0];
                const float wv = 1.0f / (1.0f + expf(-gv));
                acc[j] += xv * wv;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[int64_t(j) * stride_col_dst + i0] = hc_scale * acc[j];
        }
    }
}

bool ggml_cuda_mmvf_bf16_hc_down_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * xn,
        ggml_tensor * dst_scale, ggml_tensor * dst_silu,
        float scale) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA20) {
        return false;
    }
    if (w->type != GGML_TYPE_BF16 || xn->type != GGML_TYPE_F32 || dst_silu->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst_scale && dst_scale->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols     = w->ne[0];
    const int64_t nrows     = w->ne[1];
    const int64_t ncols_dst = xn->ne[1];
    const int64_t n_lo      = dst_silu->ne[0];
    if (ncols_dst < 1 || ncols_dst > 8 || ncols % 2048 != 0 || nrows < n_lo ||
        w->ne[2] != 1 || w->ne[3] != 1 || xn->ne[2] != 1 || xn->ne[3] != 1) {
        return false;
    }
    const int64_t stride_row       = w->nb[1] / sizeof(nv_bfloat16);
    const int64_t stride_col_y     = xn->nb[1] / sizeof(float);
    const int64_t stride_col_scale = dst_scale ? dst_scale->nb[1] / sizeof(float) : 0;
    const int64_t stride_col_silu  = dst_silu->nb[1] / sizeof(float);
    if (stride_row % 8 != 0 || stride_col_y % 4 != 0 ||
        uintptr_t(w->data) % alignof(uint4) != 0 || uintptr_t(xn->data) % alignof(float4) != 0) {
        return false;
    }
    const int nblocks = int((nrows + 1) / 2);
    const ggml_cuda_kernel_launch_params lp = { dim3(nblocks), dim3(256), 0, ctx.stream() };
    const auto * x_d = (const nv_bfloat16 *) w->data;
    const auto * y_d = (const float *) xn->data;
    auto * ds_d = dst_scale ? (float *) dst_scale->data : nullptr;
    auto * dl_d = (float *) dst_silu->data;
    switch (ncols_dst) {
        case 1: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<1, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        case 2: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<2, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        case 3: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<3, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        case 4: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<4, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        case 5: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<5, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        case 6: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<6, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        case 7: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<7, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        case 8: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_vec8_scale_silu_2r<8, 4>, lp, x_d, y_d, ds_d, dl_d, int(ncols), int(nrows), int(n_lo), int(stride_row), int(stride_col_y), int(stride_col_scale), int(stride_col_silu), scale); break;
        default: return false;
    }
    return true;
}

bool ggml_cuda_mmvf_bf16_hc_up_pre(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up, const ggml_tensor * lo,
        const ggml_tensor * xn_3d, ggml_tensor * dst_mixed,
        float hc_scale) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA20) {
        return false;
    }
    if (w_up->type != GGML_TYPE_BF16 || lo->type != GGML_TYPE_F32 ||
        xn_3d->type != GGML_TYPE_F32 || dst_mixed->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols     = w_up->ne[0];
    const int64_t nrows     = w_up->ne[1];
    const int64_t n_embd    = dst_mixed->ne[0];
    const int64_t ncols_dst = dst_mixed->ne[1];
    if (ncols_dst < 1 || ncols_dst > 8 || ncols % 256 != 0 || ncols > 1024 ||
        xn_3d->ne[0] != n_embd || xn_3d->ne[1] != 4 || xn_3d->ne[2] != ncols_dst ||
        nrows != n_embd * 4 || lo->ne[0] != ncols || lo->ne[1] != ncols_dst ||
        w_up->ne[2] != 1 || w_up->ne[3] != 1 || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        !ggml_is_contiguous(w_up) || !ggml_is_contiguous(lo) ||
        !ggml_is_contiguous(xn_3d) || !ggml_is_contiguous(dst_mixed)) {
        return false;
    }
    const int64_t stride_row     = w_up->nb[1] / sizeof(nv_bfloat16);
    const int64_t stride_col_y   = lo->nb[1] / sizeof(float);
    const int64_t sx1            = xn_3d->nb[1] / sizeof(float);
    const int64_t sx2            = xn_3d->nb[2] / sizeof(float);
    const int64_t stride_col_dst = dst_mixed->nb[1] / sizeof(float);
    if (stride_row % 4 != 0 || stride_col_y % 4 != 0 ||
        uintptr_t(w_up->data) % alignof(uint2) != 0 || uintptr_t(lo->data) % alignof(float4) != 0) {
        return false;
    }
    if (ncols == 256 && stride_row % 8 == 0 && uintptr_t(w_up->data) % alignof(uint4) == 0) {
        const int nblocks32 = int((n_embd + 7) / 8);
        const ggml_cuda_kernel_launch_params lp32 = { dim3(nblocks32), dim3(256), 0, ctx.stream() };
        const auto * x_d  = (const nv_bfloat16 *) w_up->data;
        const auto * y_d  = (const float *) lo->data;
        const auto * xn_d = (const float *) xn_3d->data;
        auto * dst_d      = (float *) dst_mixed->data;
        switch (ncols_dst) {
            case 1: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<1>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            case 2: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<2>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            case 3: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<3>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            case 4: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<4>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            case 5: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<5>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            case 6: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<6>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            case 7: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<7>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            case 8: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave32_hc_pre_256<8>, lp32, x_d, y_d, xn_d, dst_d, int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
            default: return false;
        }
        return true;
    }
    const int nblocks = int((n_embd + 3) / 4);
    const ggml_cuda_kernel_launch_params lp = { dim3(nblocks), dim3(256), 0, ctx.stream() };
    const auto * x_d  = (const nv_bfloat16 *) w_up->data;
    const auto * y_d  = (const float *) lo->data;
    const auto * xn_d = (const float *) xn_3d->data;
    auto * dst_d      = (float *) dst_mixed->data;
    switch (ncols_dst) {
        case 1: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<1>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        case 2: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<2>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        case 3: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<3>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        case 4: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<4>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        case 5: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<5>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        case 6: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<6>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        case 7: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<7>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        case 8: ggml_cuda_kernel_launch(mmvf_bf16_gfx906_wave_hc_pre<8>, lp, x_d, y_d, xn_d, dst_d, int(ncols), int(n_embd), int(stride_row), int(stride_col_y), int(sx1), int(sx2), int(stride_col_dst), hc_scale); break;
        default: return false;
    }
    return true;
}

static __global__ void __launch_bounds__(512) qwen4_shexp_gate_mul_add_f32(
        const float * __restrict__ w_gate,
        const float * __restrict__ cur,
        const float * ffn_shexp,
        const float * moe_out,
        float * dst,
        const int n_embd,
        const int stride_cur,
        const int stride_shexp,
        const int stride_moe,
        const int stride_dst) {
    constexpr int wave = 64;
    constexpr int nwarps = 8;
    const int tid = threadIdx.x;
    const int lane = tid & (wave - 1);
    const int warp = tid >> 6;
    const int t = blockIdx.x;
    const int n_f4 = n_embd >> 2;

    const float4 * __restrict__ w4 = reinterpret_cast<const float4 *>(w_gate);
    const float4 * __restrict__ c4 = reinterpret_cast<const float4 *>(cur + int64_t(t) * stride_cur);
    float sum = 0.0f;
    for (int j = tid; j < n_f4; j += 512) {
        const float4 w = w4[j];
        const float4 c = c4[j];
        sum = fmaf(w.x, c.x, sum);
        sum = fmaf(w.y, c.y, sum);
        sum = fmaf(w.z, c.z, sum);
        sum = fmaf(w.w, c.w, sum);
    }

    __shared__ float smem[nwarps];
    const float wsum = warp_reduce_sum<wave, true>(sum);
    if (lane == 0) {
        smem[warp] = wsum;
    }
    __syncthreads();
    if (tid == 0) {
        float total = smem[0];
#pragma unroll
        for (int w = 1; w < nwarps; ++w) {
            total += smem[w];
        }
        smem[0] = 1.0f / (1.0f + expf(-total));
    }
    __syncthreads();

    const float g = smem[0];
    const float4 * s4 = reinterpret_cast<const float4 *>(ffn_shexp + int64_t(t) * stride_shexp);
    const float4 * m4 = reinterpret_cast<const float4 *>(moe_out + int64_t(t) * stride_moe);
    float4 * d4 = reinterpret_cast<float4 *>(dst + int64_t(t) * stride_dst);
    for (int j = tid; j < n_f4; j += 512) {
        const float4 s = s4[j];
        const float4 m = m4[j];
        float4 o;
        o.x = fmaf(s.x, g, m.x);
        o.y = fmaf(s.y, g, m.y);
        o.z = fmaf(s.z, g, m.z);
        o.w = fmaf(s.w, g, m.w);
        d4[j] = o;
    }
}

bool ggml_cuda_qwen4_shexp_gate_mul_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate,
        const ggml_tensor * cur,
        const ggml_tensor * ffn_shexp,
        const ggml_tensor * moe_out,
        ggml_tensor * dst) {
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA20) {
        return false;
    }
    if (w_gate->type != GGML_TYPE_F32 || cur->type != GGML_TYPE_F32 ||
        ffn_shexp->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_embd = cur->ne[0];
    const int64_t nt     = cur->ne[1];
    if (nt < 1 || nt > 8 || (n_embd & 3) != 0 ||
        w_gate->ne[0] != n_embd || w_gate->ne[1] != 1 || w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
        !ggml_is_contiguous(w_gate) || !ggml_is_contiguous(cur) ||
        !ggml_is_contiguous(ffn_shexp) || !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (uintptr_t(w_gate->data) % alignof(float4) != 0 || uintptr_t(cur->data) % alignof(float4) != 0 ||
        uintptr_t(ffn_shexp->data) % alignof(float4) != 0 || uintptr_t(moe_out->data) % alignof(float4) != 0 ||
        uintptr_t(dst->data) % alignof(float4) != 0) {
        return false;
    }
    const int stride_cur   = int(cur->nb[1] / sizeof(float));
    const int stride_shexp = int(ffn_shexp->nb[1] / sizeof(float));
    const int stride_moe   = int(moe_out->nb[1] / sizeof(float));
    const int stride_dst   = int(dst->nb[1] / sizeof(float));
    if ((stride_cur & 3) != 0 || (stride_shexp & 3) != 0 || (stride_moe & 3) != 0 || (stride_dst & 3) != 0) {
        return false;
    }
    const ggml_cuda_kernel_launch_params lp = { dim3(int(nt)), dim3(512), 0, ctx.stream() };
    ggml_cuda_kernel_launch(qwen4_shexp_gate_mul_add_f32, lp,
        (const float *) w_gate->data, (const float *) cur->data,
        (const float *) ffn_shexp->data, (const float *) moe_out->data,
        (float *) dst->data, int(n_embd), stride_cur, stride_shexp, stride_moe, stride_dst);
    return true;
}
#endif
