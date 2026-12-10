#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "dense-planar-q4.cuh"
#include "dense-output-planar.cuh"
#include "dense-qple-planar.cuh"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace {
static inline size_t qwen4_mmq_tensor_span_bytes(const ggml_tensor * t) {
    if (!t || ggml_is_empty(t)) return 0;
    const int64_t blck = ggml_blck_size(t->type);
    const int64_t n0_blocks = (t->ne[0] + blck - 1) / blck;
    size_t max_off = n0_blocks > 1 ? (size_t) (n0_blocks - 1) * t->nb[0] : 0;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            max_off += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return max_off + ggml_type_size(t->type);
}

struct qwen4_mmq_dense_q8_cache {
    using key_t = std::array<int64_t, 14>;
    bool                                        valid   = false;
    key_t                                       key     = {};
    uintptr_t                                   data_lo = 0;
    uintptr_t                                   data_hi = 0;
    std::unique_ptr<ggml_cuda_pool_alloc<char>> alloc;

    char * find(const key_t & k) const {
        return (valid && key == k) ? alloc->get() : nullptr;
    }
    void clear() {
        valid   = false;
        data_lo = 0;
        data_hi = 0;
        alloc.reset();
    }
    void invalidate_range(uintptr_t lo, uintptr_t hi) {
        if (valid && data_lo < hi && lo < data_hi) {
            clear();
        }
    }
    void store(const key_t & k, uintptr_t lo, uintptr_t hi, std::unique_ptr<ggml_cuda_pool_alloc<char>> a) {
        key     = k;
        data_lo = lo;
        data_hi = hi;
        alloc   = std::move(a);
        valid   = true;
    }
};

// Indivisible routed Prefill bundle: ids_dst, tile_spec, neg_count, and scattered src1_q8_1
// are always produced together and reused together so atomicAdd bucket ordering is 100% consistent.
struct qwen4_mmq_moe_bundle_cache {
    using key_t = std::array<int64_t, 17>;
    bool      valid   = false;
    key_t     key     = {};
    uintptr_t src1_lo = 0;
    uintptr_t src1_hi = 0;
    uintptr_t ids_lo  = 0;
    uintptr_t ids_hi  = 0;
    std::unique_ptr<ggml_cuda_pool_alloc<int32_t>>                  ids_dst;
    std::unique_ptr<ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec>> tile_spec;
    std::unique_ptr<ggml_cuda_pool_alloc<int32_t>>                  neg_count;
    std::unique_ptr<ggml_cuda_pool_alloc<char>>                     src1_q8_1;

    bool matches(const key_t & k) const {
        return valid && key == k;
    }
    void clear() {
        valid   = false;
        src1_lo = src1_hi = ids_lo = ids_hi = 0;
        src1_q8_1.reset();
        neg_count.reset();
        tile_spec.reset();
        ids_dst.reset();
    }
    void invalidate_range(uintptr_t lo, uintptr_t hi) {
        if (!valid) return;
        if ((src1_lo < hi && lo < src1_hi) || (ids_lo < hi && lo < ids_hi)) {
            clear();
        }
    }
    void store(const key_t & k, uintptr_t s_lo, uintptr_t s_hi, uintptr_t i_lo, uintptr_t i_hi,
            std::unique_ptr<ggml_cuda_pool_alloc<int32_t>>                  a_ids_dst,
            std::unique_ptr<ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec>> a_tile_spec,
            std::unique_ptr<ggml_cuda_pool_alloc<int32_t>>                  a_neg_count,
            std::unique_ptr<ggml_cuda_pool_alloc<char>>                     a_src1_q8_1) {
        clear();
        key       = k;
        src1_lo   = s_lo;
        src1_hi   = s_hi;
        ids_lo    = i_lo;
        ids_hi    = i_hi;
        ids_dst   = std::move(a_ids_dst);
        tile_spec = std::move(a_tile_spec);
        neg_count = std::move(a_neg_count);
        src1_q8_1 = std::move(a_src1_q8_1);
        valid     = true;
    }
};

std::mutex g_mmq_q8_mu;
std::unordered_map<const ggml_backend_cuda_context *, qwen4_mmq_dense_q8_cache>   g_mmq_dense_q8_caches;
std::unordered_map<const ggml_backend_cuda_context *, qwen4_mmq_moe_bundle_cache> g_mmq_moe_q8_caches;

static bool qwen4_mmq_q8_cache_disabled() {
#if defined(GGML_USE_VMM)
    // VMM pool enforces strict LIFO free order; skip cross-op pool caching on VMM builds.
    return true;
#else
    static const bool off = [] {
        const char * e = std::getenv("MI50_QWEN4_NO_MMQ_Q8_CACHE");
        return e && strcmp(e, "1") == 0;
    }();
    return off;
#endif
}

static inline const ggml_tensor * qwen4_mmq_view_root(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}
} // namespace

void qwen4_mmq_q8_1_cache_clear(const ggml_backend_cuda_context * ctx, bool erase_entry) {
    std::lock_guard<std::mutex> lk(g_mmq_q8_mu);
    {
        auto it = g_mmq_dense_q8_caches.find(ctx);
        if (it != g_mmq_dense_q8_caches.end()) {
            it->second.clear();
            if (erase_entry) g_mmq_dense_q8_caches.erase(it);
        }
    }
    {
        auto it = g_mmq_moe_q8_caches.find(ctx);
        if (it != g_mmq_moe_q8_caches.end()) {
            it->second.clear();
            if (erase_entry) g_mmq_moe_q8_caches.erase(it);
        }
    }
}

void qwen4_mmq_q8_1_cache_invalidate_range(const ggml_backend_cuda_context * ctx, const void * ptr, size_t nbytes) {
    if (qwen4_mmq_q8_cache_disabled() || !ctx || !ptr || nbytes == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) ptr;
    const uintptr_t hi = lo + nbytes;
    std::lock_guard<std::mutex> lk(g_mmq_q8_mu);
    {
        auto it = g_mmq_dense_q8_caches.find(ctx);
        if (it != g_mmq_dense_q8_caches.end()) {
            it->second.invalidate_range(lo, hi);
        }
    }
    {
        auto it = g_mmq_moe_q8_caches.find(ctx);
        if (it != g_mmq_moe_q8_caches.end()) {
            it->second.invalidate_range(lo, hi);
        }
    }
}

#ifdef GGML_USE_HIP
template <ggml_type type>
static __global__ __launch_bounds__(ggml_cuda_mmq_get_nthreads(type, 64, false, GGML_PREC_Q8), 2)
void mul_mat_q_gfx906_routed_fine_tail(mmq_args args) {
#if defined(__gfx906__)
    constexpr int J = 64;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8);

    const auto tile = args.tile_spec[blockIdx.y];
    const int live = tile.col_high - tile.col_low;
    if (live == 0) {
        return;
    }

    extern __shared__ int ids[];
    if (threadIdx.y == 0 && threadIdx.x < live) {
        ids[threadIdx.x] = args.ids_dst[tile.col_low + threadIdx.x];
    }
    // The barrier before the first dot product also publishes the output IDs.
    const int row = blockIdx.x * I;
    const int offset_x = tile.expert * args.stride_channel_x + row * args.stride_row_x;
    const int * y = args.y + size_t(tile.col_low) * (sizeof(block_q8_1_mmq)/sizeof(int));
    auto process = [&](auto cols) {
        mul_mat_q_process_tile<type, J, false, false, GGML_PREC_Q8, false, decltype(cols)::value>(
            args.x, nullptr, offset_x, y, ids, args.dst + row, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0,
            nullptr, nullptr, args.stride_row_x, args.ncols_y, args.nrows_dst, I - 1, live, 0, args.ncols_x/QK_K);
    };

    switch ((live - 1)/8) {
        case 0: process(std::integral_constant<int, 8>{}); break;
        case 1: process(std::integral_constant<int, 16>{}); break;
        case 2: process(std::integral_constant<int, 24>{}); break;
        case 3: process(std::integral_constant<int, 32>{}); break;
        case 4: process(std::integral_constant<int, 40>{}); break;
        case 5: process(std::integral_constant<int, 48>{}); break;
        case 6: process(std::integral_constant<int, 56>{}); break;
        default: process(std::integral_constant<int, 64>{}); break;
    }
#else
    GGML_UNUSED(args);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type>
static void launch_gfx906_routed_fine_tail(const mmq_args & args, const ggml_cuda_mmq_config & config, cudaStream_t stream) {
    static const bool trace = [] {
        const char * value = getenv("MI50_QWEN4_MMQ_TRACE");
        return value && strcmp(value, "1") == 0;
    }();
    if (trace) {
        static const bool marked = [&] {
            GGML_LOG_INFO("gfx906 routed fine tail: weight=%s activation=q8_1 I=%d J=%d threads=%d\n",
                ggml_type_name(type), config.I, config.J, config.nthreads);
            return true;
        }();
        GGML_UNUSED(marked);
    }
    const dim3 grid(args.nrows_x / config.I, args.ntj);
    const dim3 block(64, config.nthreads / 64);
    const size_t shared = mmq_get_nbytes_shared(config, GGML_CUDA_CC_VEGA20);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_gfx906_routed_fine_tail<type>), shared);
    mul_mat_q_gfx906_routed_fine_tail<type><<<grid, block, shared, stream>>>(args);
}

namespace dense_planar_q4_any {
static __global__ __launch_bounds__(dense_planar_q4::threads, 2) void mmq_any(
        const char * packed, const int * y, float * dst, const int cols) {
#if defined(__gfx906__)
    constexpr int j = dense_planar_q4::j;
    constexpr int i = ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K, j, false, GGML_PREC_Q8);
    extern __shared__ int ids[];
    if (threadIdx.y == 0) {
        ids[threadIdx.x] = threadIdx.x;
    }
    __syncthreads();
    const int y0 = blockIdx.x * j;
    const int x0 = blockIdx.y * i;
    const int live = min(j, cols - y0);
    mul_mat_q_process_tile<GGML_TYPE_Q4_K, j, false, false, GGML_PREC_Q8, false, j, dense_planar_q4::stage>(
        packed, nullptr, x0 * planar::blocks, y + size_t(y0) * (sizeof(block_q8_1_mmq) / sizeof(int)), ids,
        dst + size_t(y0) * planar::rows + x0, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0, nullptr, nullptr,
        planar::blocks, cols, planar::rows, i - 1, live, 0, planar::blocks);
#else
    GGML_UNUSED_VARS(packed, y, dst, cols);
    NO_DEVICE_CODE;
#endif
}

static bool enabled(const ggml_tensor * weight, const ggml_tensor * input, const ggml_tensor * dst, int device) {
    static const bool opt_in = [] {
        const char * flag = getenv("MI50_QWEN4_DENSE_Q4_PLANAR");
        return flag && strcmp(flag, "1") == 0;
    }();
    return opt_in && ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VEGA20 &&
        weight->buffer && !weight->view_src &&
        ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_get_type(weight->buffer) == ggml_backend_cuda_buffer_type(device) &&
        weight->type == GGML_TYPE_Q4_K && weight->ne[0] == planar::width && weight->ne[1] == planar::rows &&
        ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
        reinterpret_cast<uintptr_t>(weight->data) % alignof(uint4) == 0 &&
        input->type == GGML_TYPE_F32 && input->ne[0] == planar::width &&
        input->ne[1] >= 1024 &&
        ggml_is_matrix(input) && ggml_is_contiguous(input) && ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

static void launch(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    constexpr int blocks = planar::rows * planar::blocks / (dense_planar_q4::threads / 8);
    ggml_cuda_pool_alloc<char> packed(ctx.pool(), dense_planar_q4::packed_bytes);
    dense_planar_q4::pack<<<blocks, dense_planar_q4::threads, 0, stream>>>(
        reinterpret_cast<const block_q4_K *>(args.x), packed.get());
    const auto config = ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K, dense_planar_q4::j, false, GGML_CUDA_CC_VEGA20, GGML_PREC_Q8);
    const size_t lds = mmq_get_nbytes_shared(config, GGML_CUDA_CC_VEGA20);
    mmq_any<<<dim3(args.ntj, planar::rows / config.I), dim3(64, 4), lds, stream>>>(
        packed.get(), args.y, args.dst, args.ncols_dst);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace dense_planar_q4_any
#endif // GGML_USE_HIP

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12_in = src1->nb[2] / ts_src1;
        const int64_t s13_in = src1->nb[3] / ts_src1;
        const bool can_cache_dense = !use_native_fp4 && !qwen4_mmq_q8_cache_disabled() && nbytes_src1_q8_1 <= (32u << 20);
        const qwen4_mmq_dense_q8_cache::key_t dkey = {
            (int64_t) (uintptr_t) qwen4_mmq_view_root(src1), (int64_t) (uintptr_t) src1->data, (int64_t) src1->type,
            (int64_t) mmq_get_q8_1_ds_layout(src0->type),
            ne10, ne11, ne12, ne13, s11, s12_in, s13_in, ne10_padded, (int64_t) nbytes_src1_q8_1,
            (int64_t) (uintptr_t) stream
        };
        std::unique_ptr<ggml_cuda_pool_alloc<char>> src1_q8_1_owned;
        char * src1_q8_1_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_mmq_q8_mu);
            if (can_cache_dense) {
                src1_q8_1_ptr = g_mmq_dense_q8_caches[&ctx].find(dkey);
            }
            if (!src1_q8_1_ptr) {
                g_mmq_dense_q8_caches[&ctx].clear();
            }
        }
        // Allocate src1_q8_1 before src1_scale so destruction is strictly reverse-order (LIFO/VMM safe).
        if (!src1_q8_1_ptr) {
            src1_q8_1_owned = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes_src1_q8_1);
            src1_q8_1_ptr = src1_q8_1_owned->get();
        }
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        if (src1_q8_1_owned) {
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1_ptr, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12_in, s13_in, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1_ptr, src0->type, ne10, s11, s12_in, s13_in, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            if (can_cache_dense) {
                const uintptr_t lo = (uintptr_t) src1->data;
                const uintptr_t hi = lo + qwen4_mmq_tensor_span_bytes(src1);
                std::lock_guard<std::mutex> lk(g_mmq_q8_mu);
                g_mmq_dense_q8_caches[&ctx].store(dkey, lo, hi, std::move(src1_q8_1_owned));
            }
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1_ptr, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
#if defined(GGML_USE_HIP)
        if (!fusion && !fallback && J_best == dense_planar_q4::j && prec_src1 == GGML_PREC_Q8 &&
                dense_planar_q4::enabled(src0, src1, dst, id)) {
            dense_planar_q4::launch(ctx, args, stream);
            return;
        }
        if (!fusion && !fallback && J_best == dense_planar_q4::j && prec_src1 == GGML_PREC_Q8 &&
                dense_planar_q4_any::enabled(src0, src1, dst, id)) {
            dense_planar_q4_any::launch(ctx, args, stream);
            return;
        }
        if (!fusion && !fallback && J_best == dense_output_planar_q4::j && prec_src1 == GGML_PREC_Q8 &&
                dense_output_planar_q4::enabled(src0, src1, dst, id)) {
            dense_output_planar_q4::launch(ctx, args, stream);
            return;
        }
        if (!fusion && !fallback && J_best == dense_qple_planar_q4::j && prec_src1 == GGML_PREC_Q8 &&
                dense_qple_planar_q4::enabled(src0, src1, dst, id)) {
            dense_qple_planar_q4::launch(ctx, args, stream);
            return;
        }
#endif
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
    const int si1  = ids->nb[1] / ggml_element_size(ids);
    const int sis1 = nb12 / nb11;

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    const int64_t s11_in = src1->nb[1] / ts_src1;
    const int64_t s12_in = src1->nb[2] / ts_src1;
    const int64_t s13_in = src1->nb[3] / ts_src1;

    const bool can_cache_moe = dedup_bcast && !use_native_fp4 && !qwen4_mmq_q8_cache_disabled() &&
        ggml_cuda_mm_ids_fast_eligible(ne02, ne12);
    const qwen4_mmq_moe_bundle_cache::key_t mkey = {
        (int64_t) (uintptr_t) qwen4_mmq_view_root(src1), (int64_t) (uintptr_t) src1->data,
        (int64_t) (uintptr_t) qwen4_mmq_view_root(ids),  (int64_t) (uintptr_t) ids->data,
        (int64_t) si1, (int64_t) sis1,
        (int64_t) src1->type, (int64_t) mmq_get_q8_1_ds_layout(src0->type),
        ne02, ne10, ne12, n_expert_used, s12_in, ne10_padded, (int64_t) J_best, (int64_t) nbytes_src1_q8_1,
        (int64_t) (uintptr_t) stream
    };

    int32_t *                  ids_dst_ptr   = nullptr;
    ggml_cuda_mm_id_tile_spec * tile_spec_ptr = nullptr;
    const int32_t *            neg_count_ptr = nullptr;
    char *                     src1_q8_1_ptr = nullptr;
    bool                       moe_cache_hit = false;

    {
        std::lock_guard<std::mutex> lk(g_mmq_q8_mu);
        auto & mc = g_mmq_moe_q8_caches[&ctx];
        if (can_cache_moe && mc.matches(mkey)) {
            ids_dst_ptr   = mc.ids_dst->get();
            tile_spec_ptr = mc.tile_spec->get();
            neg_count_ptr = mc.neg_count->get();
            src1_q8_1_ptr = mc.src1_q8_1->get();
            moe_cache_hit = true;
        } else {
            mc.clear();
        }
    }

    std::unique_ptr<ggml_cuda_pool_alloc<int32_t>>                  ids_dst_owned;
    std::unique_ptr<ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec>> tile_spec_owned;
    std::unique_ptr<ggml_cuda_pool_alloc<int32_t>>                  neg_count_owned;
    std::unique_ptr<ggml_cuda_pool_alloc<char>>                     src1_q8_1_owned;
    ggml_cuda_pool_alloc<float>                                     src1_scale(ctx.pool());

    if (moe_cache_hit) {
        // Reuse the exact (ids_dst, tile_spec, src1_q8_1) bundle together; only zero skipped (-1) dst rows if any exist.
        ggml_cuda_mm_ids_zero_skipped((const int32_t *) ids->data, neg_count_ptr, dst_d,
            ne02, ne12, n_expert_used, si1, ne0, s1, s2, stream);
        CUDA_CHECK(cudaGetLastError());
    } else {
        ids_dst_owned   = std::make_unique<ggml_cuda_pool_alloc<int32_t>>(ctx.pool(), ne_get_rows + J_best - 1);
        tile_spec_owned = std::make_unique<ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec>>(ctx.pool(), ntj);
        if (can_cache_moe) {
            neg_count_owned = std::make_unique<ggml_cuda_pool_alloc<int32_t>>(ctx.pool(), 1);
        }
        src1_q8_1_owned = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), nbytes_src1_q8_1);
        ids_dst_ptr   = ids_dst_owned->get();
        tile_spec_ptr = tile_spec_owned->get();
        src1_q8_1_ptr = src1_q8_1_owned->get();
        int32_t * neg_count_wr = neg_count_owned ? neg_count_owned->get() : nullptr;

        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne12*n_expert_used + J_best - 1); // Needs to be padded for unconditional memory access.
        }

        {
            ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
            ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst_ptr, tile_spec_ptr,
                ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast,
                dst_d, ne0, s1, s2, stream, &ctx.pool(), neg_count_wr);
            CUDA_CHECK(cudaGetLastError());

            const int64_t ne11_flat = ne12*n_expert_used;
            const int64_t ne12_flat = 1;
            const int64_t ne13_flat = 1;

            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                if (dedup_bcast) {
                    quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_ptr, src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                            /*stride_token=*/s12_in, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
                } else {
                    quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_ptr, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11_in, s12_in, s13_in,
                                            ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
                }
            } else if (dedup_bcast) {
                quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_ptr, src0->type, ne10,
                                        /*stride_token=*/s12_in, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1_ptr, src0->type, ne10, s11_in, s12_in, s13_in,
                                       ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        if (can_cache_moe) {
            const uintptr_t s_lo = (uintptr_t) src1->data;
            const uintptr_t s_hi = s_lo + qwen4_mmq_tensor_span_bytes(src1);
            const uintptr_t i_lo = (uintptr_t) ids->data;
            const uintptr_t i_hi = i_lo + qwen4_mmq_tensor_span_bytes(ids);
            std::lock_guard<std::mutex> lk(g_mmq_q8_mu);
            g_mmq_moe_q8_caches[&ctx].store(mkey, s_lo, s_hi, i_lo, i_hi,
                std::move(ids_dst_owned), std::move(tile_spec_owned), std::move(neg_count_owned), std::move(src1_q8_1_owned));
        }
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1_ptr, ids_dst_ptr, tile_spec_ptr, dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

#ifdef GGML_USE_HIP
    if (cc == GGML_CUDA_CC_VEGA20 && J_best == 64 && !fallback && !fusion && ne12 >= 1024 &&
            ne03 == 1 && ne13 == 1 && s2 == n_expert_used*s1 && prec_src1 == GGML_PREC_Q8 &&
            (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K)) {
        static const bool enabled = [] {
            const char * value = getenv("MI50_QWEN4_MMQ_FINE_TAIL");
            return value && strcmp(value, "1") == 0;
        }();
        if (enabled) {
            const auto config = ggml_cuda_mmq_get_config(src0->type, J_best, false, cc, prec_src1);
            // This many tiles also selects the original full-K tiled path.
            const int min_tiles = 2 * ggml_cuda_info().devices[id].nsm * config.occupancy;
            if (ne01 % config.I == 0 && ntj <= 65535 && ne01/config.I * ntj >= min_tiles) {
                if (src0->type == GGML_TYPE_Q4_K) {
                    launch_gfx906_routed_fine_tail<GGML_TYPE_Q4_K>(args, config, stream);
                } else {
                    launch_gfx906_routed_fine_tail<GGML_TYPE_Q6_K>(args, config, stream);
                }
                return;
            }
        }
    }
#endif // GGML_USE_HIP
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
