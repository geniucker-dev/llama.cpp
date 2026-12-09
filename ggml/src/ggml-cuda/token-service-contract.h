#pragma once

namespace qwen4_token_gdn_service {

// SSM_CONV parameters select the token plan and carry its two RMS scalars.
constexpr int op_tag = 5;
constexpr int rms_eps_slot = 1;
constexpr int l2_scale_slot = 2;
constexpr int head_dim = 128;
constexpr int qk_heads = 16;
constexpr int v_heads = 32;
constexpr int qk_values = qk_heads*head_dim;
constexpr int v_values = v_heads*head_dim;
constexpr int channels = 2*qk_values + v_values;
constexpr int packed_qkv_stride = channels + v_values;
constexpr int history_values = 3*channels;
constexpr int beta_offset = channels;
constexpr int gate_offset = beta_offset + v_heads;
constexpr int history_offset = gate_offset + v_heads;
constexpr int packed_values = history_offset + history_values;

} // namespace qwen4_token_gdn_service
