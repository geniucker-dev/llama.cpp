#pragma once

static inline bool qwen4_fa_selected_valid(const ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const auto * rows = dst->src[8];
    return rows && q && k && v && mask &&
        !dst->src[4] && !dst->src[5] && !dst->src[6] && !dst->src[7] &&
        q->type == GGML_TYPE_F32 && q->ne[0] == 256 && q->ne[1] >= 64 && q->ne[2] == 16 && q->ne[3] == 1 &&
        k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
        k->ne[0] == 256 && v->ne[0] == 256 && k->ne[2] == 2 && v->ne[2] == 2 &&
        k->ne[3] == 1 && v->ne[3] == 1 && k->ne[1] == v->ne[1] &&
        k->ne[1]/8 > 2051 && k->ne[1] <= 221184 && k->ne[1] % FATTN_KQ_STRIDE == 0 &&
        mask->type == GGML_TYPE_F16 && mask->ne[0] == k->ne[1] && ggml_is_vector(mask) &&
        rows->type == GGML_TYPE_I32 && ggml_is_vector(rows) && rows->ne[0] == 2052*q->ne[1] &&
        ggml_get_op_params_i32(dst, 4) == 2051 &&
        ggml_get_op_params_f32(dst, 1) == 0.f && ggml_get_op_params_f32(dst, 2) == 0.f;
}

