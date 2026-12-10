#pragma once

struct ggml_cuda_pool;

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

bool ggml_cuda_mm_ids_fast_eligible(int n_experts, int n_tokens);

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream,
        ggml_cuda_pool * pool = nullptr, int32_t * d_neg_count_out = nullptr);

void ggml_cuda_mm_ids_zero_skipped(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ d_neg_count,
        float * __restrict__ dst, const int n_experts, const int n_tokens, const int n_expert_used,
        const int si1, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream);
