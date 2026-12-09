#include "internal-ops.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

#ifdef GGML_USE_HIP
extern "C" {
GGML_BACKEND_API void ggml_hip_qsa_selected_v1();
void ggml_hip_qsa_selected_v1() {}
}

static bool qwen4_selected_rows_supported(const ggml_tensor * dst) {
    const auto * top = dst->src[0];
    const auto * score = dst->src[1];
    const auto * pool = dst->src[2];
    const auto * tail = dst->src[3];
    const auto * seed = dst->src[4];
    if (!top || !score || !pool || !tail || !seed) {
        return false;
    }
    return top->type == GGML_TYPE_I32 && top->ne[0] == 512 &&
        score->type == GGML_TYPE_F32 && score->ne[1] == top->ne[1] &&
        pool->type == GGML_TYPE_I32 && pool->ne[0] == 4 && pool->ne[1] == score->ne[0] &&
        tail->type == GGML_TYPE_I32 && tail->ne[0] == 3 && tail->ne[1] == top->ne[1] &&
        seed->type == GGML_TYPE_F16 && seed->ne[0] > 16408 && seed->ne[0] <= 221184 &&
        dst->type == GGML_TYPE_I32 && ggml_nelements(dst) == (4*top->ne[0] + 4)*top->ne[1] &&
        ggml_is_contiguous(top) && ggml_is_contiguous(score) && ggml_is_contiguous(pool) &&
        ggml_is_contiguous(tail) && ggml_is_contiguous(dst);
}

static __device__ __forceinline__ void qwen4_selected_mark(uint32_t * bits, int row, int n_kv) {
    if (row >= 0 && row < n_kv) {
        atomicOr(bits + row/32, 1u << (row%32));
    }
}

static __global__ void qwen4_selected_rows(
        const int32_t * top, const float * score, const int32_t * pool, const int32_t * tail,
        int32_t * rows, int32_t * counts, int n_pool, int n_kv, int n_words) {
    constexpr int threads = 256;
    constexpr int wave_width = 64;
    constexpr int capacity = 2051;
    const int query = blockIdx.x;
    const int lane = threadIdx.x % wave_width;
    const int wave = threadIdx.x / wave_width;
    extern __shared__ uint32_t bits[];
    __shared__ int wave_sums[threads/wave_width];

    for (int i = threadIdx.x; i < n_words; i += threads) {
        bits[i] = 0;
    }
    __syncthreads();

    for (int pick = threadIdx.x; pick < 512; pick += threads) {
        const int p = top[query*512 + pick];
        if (p >= 0 && p < n_pool && score[int64_t(query)*n_pool + p] > -INFINITY) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                qwen4_selected_mark(bits, pool[p*4 + k], n_kv);
            }
        }
    }
    if (threadIdx.x < 3) {
        qwen4_selected_mark(bits, tail[query*3 + threadIdx.x], n_kv);
    }
    __syncthreads();

    // Odd local segment width avoids aligned LDS bank conflicts between lanes.
    const int words_per_thread = ((n_words + threads - 1)/threads) | 1;
    const int first = threadIdx.x*words_per_thread;
    const int last = min(first + words_per_thread, n_words);
    int local_count = 0;
    for (int i = first; i < last; ++i) {
        local_count += __popc(bits[i]);
    }
    int prefix = local_count;
    for (int delta = 1; delta < wave_width; delta *= 2) {
        const int previous = ggml_cuda_shfl_up(prefix, delta, wave_width);
        if (lane >= delta) {
            prefix += previous;
        }
    }
    if (lane == wave_width - 1) {
        wave_sums[wave] = prefix;
    }
    __syncthreads();

    int offset = prefix - local_count;
    for (int w = 0; w < wave; ++w) {
        offset += wave_sums[w];
    }

    auto * output = rows + int64_t(query)*capacity;
    for (int i = first; i < last; ++i) {
        uint32_t word = bits[i];
        while (word) {
            output[offset++] = i*32 + __ffs(int(word)) - 1;
            word &= word - 1;
        }
    }
    const int count = wave_sums[0] + wave_sums[1] + wave_sums[2] + wave_sums[3];
    if (threadIdx.x == 0) {
        counts[query] = count;
    }
    for (int i = count + threadIdx.x; i < capacity; i += threads) {
        output[i] = -1;
    }
}

static void qwen4_selected_rows_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(qwen4_selected_rows_supported(dst));
    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VEGA20);
    const auto * top = dst->src[0];
    const auto * score = dst->src[1];
    const auto * pool = dst->src[2];
    const auto * tail = dst->src[3];
    const auto * seed = dst->src[4];
    const int queries = top->ne[1];
    const int n_kv = seed->ne[0];
    const int n_words = (n_kv + 31)/32;
    auto * rows = static_cast<int32_t *>(dst->data);
    static const bool logged = [] {
        GGML_LOG_INFO("ggml_cuda: Qwen4 selected rows active\n");
        return true;
    }();
    GGML_UNUSED(logged);
    const auto launch = ggml_cuda_kernel_launch_params(dim3(queries), dim3(256), n_words*sizeof(uint32_t), ctx.stream());
    ggml_cuda_kernel_launch(qwen4_selected_rows, launch,
            static_cast<const int32_t *>(top->data), static_cast<const float *>(score->data),
            static_cast<const int32_t *>(pool->data), static_cast<const int32_t *>(tail->data),
            rows, rows + int64_t(queries)*2051, int(score->ne[0]), n_kv, n_words);
}
#endif

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
#ifdef GGML_USE_HIP
    { "qwen4_selected_rows", qwen4_selected_rows_supported, qwen4_selected_rows_forward },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
