#pragma once

#include "common.cuh"
#include "unary.cuh"

namespace token_gdn {

constexpr int head_dim = 128;
constexpr int qk_heads = 16;
constexpr int v_heads = 32;
constexpr int qk_channels = qk_heads * head_dim;
constexpr int input_channels = (2*qk_heads + v_heads) * head_dim;
constexpr int head_blocks = 2*qk_heads + v_heads;

struct inputs {
    const float * qkv;
    const float * previous;
    const float * conv;
    const float * beta_alpha;
    const float * bias;
    const float * decay;
    int ncols;
    float rms_eps;
    float l2_scale;
};

struct outputs {
    float * next;
    float * q;
    float * k;
    float * v;
    float * beta;
    float * gate;
};

static __global__ void prepare(inputs in, outputs out) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    if (head == head_blocks) {
        const float x = in.beta_alpha[v_heads + lane] + in.bias[lane];
        const float softplus = x > 20.0f ? x : log1pf(expf(x));
        out.gate[lane] = softplus * in.decay[lane];
        out.beta[lane] = 1.0f / (1.0f + expf(-in.beta_alpha[lane]));
        return;
    }

    const int channel = head*head_dim + lane*4;
    float values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = channel + i;
        const float * past = in.previous + 3*c;
        const float h0 = past[0];
        const float h1 = past[1];
        const float h2 = past[2];
        const float current = in.qkv[c];
        const float4 weight = reinterpret_cast<const float4 *>(in.conv)[c];
        float sum = fmaf(h0, weight.x, 0.0f);
        sum = fmaf(h1, weight.y, sum);
        sum = fmaf(h2, weight.z, sum);
        sum = fmaf(current, weight.w, sum);
        sum += 0.0f;
        values[i] = ggml_cuda_op_silu_single(sum);

        // No other lane reads these channels, including for an in-place history shift.
        float * tail = out.next + 3*c;
        tail[0] = h1;
        tail[1] = h2;
        tail[2] = current;
    }

    float4 x = make_float4(values[0], values[1], values[2], values[3]);
    if (head < 2*qk_heads) {
        float sum = 0.0f;
        sum += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
        sum = block_reduce<block_reduce_method::SUM, 32>(sum, static_cast<float *>(nullptr));
        const float rms = rsqrtf(sum / in.ncols + in.rms_eps);
        x = make_float4(rms*x.x, rms*x.y, rms*x.z, rms*x.w);
        x.x *= in.l2_scale;
        x.y *= in.l2_scale;
        x.z *= in.l2_scale;
        x.w *= in.l2_scale;
        float * dst = head < qk_heads ? out.q + channel : out.k + channel - qk_channels;
        *reinterpret_cast<float4 *>(dst) = x;
    } else {
        *reinterpret_cast<float4 *>(out.v + channel - 2*qk_channels) = x;
    }
}

} // namespace token_gdn
