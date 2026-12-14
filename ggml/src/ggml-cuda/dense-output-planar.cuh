#pragma once
#if defined(GGML_USE_HIP)
namespace dense_output_planar_q4 {
namespace layout {

constexpr int width = 4096;
constexpr int rows = 2048;
constexpr int qk = 256;
constexpr int blocks = width / qk;
constexpr int subblocks = width / 32;
constexpr int nsp = subblocks + 1;
constexpr int low_stride = nsp * 16;
constexpr int high_stride = nsp * 8;
constexpr int scale_stride = (nsp * 2 + 3) & ~3;
constexpr size_t low_size = size_t(rows) * low_stride;
constexpr size_t high_size = size_t(rows) * high_stride;
constexpr size_t scale_size = size_t(rows) * scale_stride;

}

constexpr int j = 64;
constexpr int threads = 256;
constexpr size_t packed_bytes = layout::low_size + layout::scale_size + layout::rows*layout::blocks*sizeof(half2);

static __global__ __launch_bounds__(threads) void pack(const block_q4_K * __restrict__ raw, char * __restrict__ dest) {
#if defined(__gfx906__)
    constexpr int nrow = layout::rows;
    constexpr int kblocks = layout::blocks;
    const int local = threadIdx.x % 8;
    const int index = blockIdx.x*(threads/8) + threadIdx.x/8;
    const int r = index / kblocks;
    const int b = index % kblocks;
    static_assert((nrow*kblocks) % (threads/8) == 0);
    static_assert(sizeof(block_q4_K) % alignof(uint4) == 0 && offsetof(block_q4_K, qs) % alignof(uint4) == 0);

    const auto & src = raw[index];
    auto * q = reinterpret_cast<uint4 *>(dest + r*layout::low_stride + b*128);
    q[local] = reinterpret_cast<const uint4 *>(src.qs)[local];
    if (local == 0) {
        auto * d = reinterpret_cast<half2 *>(dest + layout::low_size + layout::scale_size);
        d[index] = src.dm;
    }
    if (local < 4) {
        auto * sc = reinterpret_cast<int *>(dest + layout::low_size + r*layout::scale_stride + b*16);
        sc[local] = unpack_scales_q45_K(reinterpret_cast<const int *>(src.scales), local);
    }
#else
    GGML_UNUSED_VARS(raw, dest);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void stage(const char * __restrict__ x, const char *, int * __restrict__ tile,
                                            int kbx, int, int) {
    constexpr int i = ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K, j, false, GGML_PREC_Q8);
    constexpr auto sizes = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_K, i);
    const int tid = threadIdx.y*64 + threadIdx.x;
    const int row = kbx / layout::blocks;
    const int k = kbx % layout::blocks;
    const int chunk = tid % 8;
#pragma unroll
    for (int base = 0; base < i; base += threads/8) {
        const int r = base + tid/8;
        const auto * q = reinterpret_cast<const int4 *>(x + (row + r)*layout::low_stride + k*128);
        const auto values = q[chunk];
        int * positions = tile + r*(MMQ_TILE_NE_K + 1) + 4*chunk;
        positions[0] = values.x;
        positions[1] = values.y;
        positions[2] = values.z;
        positions[3] = values.w;
    }
    if (tid < i) {
        const auto * d = reinterpret_cast<const half2 *>(x + layout::low_size + layout::scale_size);
        reinterpret_cast<half2 *>(tile + sizes.qs)[tid] = d[(row + tid)*layout::blocks + k];
    }
    int * sc = tile + sizes.qs + sizes.dm;
#pragma unroll
    for (int base = 0; base < 4*i; base += threads) {
        const int r = (base + tid)/4;
        const int s = tid % 4;
        const auto * scale = reinterpret_cast<const int *>(x + layout::low_size + (row + r)*layout::scale_stride + k*16);
        sc[r*(MMQ_TILE_NE_K/8) + r/8 + s] = scale[s];
    }
}

template <int cols>
static __global__ __launch_bounds__(threads, 2) void mmq_projection(const char * packed, const int * y, float * dst) {
#if defined(__gfx906__)
    static_assert(cols == 8192 || cols == 8188);
    constexpr int i = ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K, j, false, GGML_PREC_Q8);
    extern __shared__ int ids[];
    if (threadIdx.y == 0) {
        ids[threadIdx.x] = threadIdx.x;
    }
    __syncthreads();
    const int y0 = blockIdx.x*j;
    const int x0 = blockIdx.y*i;
    // The stock activation staging provides tail padding. The output bound remains the real N.
    const int live = cols % j == 0 ? j : min(j, cols - y0);
    mul_mat_q_process_tile<GGML_TYPE_Q4_K, j, false, false, GGML_PREC_Q8, false, j, stage>(
        packed, nullptr, x0*layout::blocks, y + y0*(sizeof(block_q8_1_mmq)/sizeof(int)), ids,
        dst + y0*layout::rows + x0, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0, nullptr, nullptr,
        layout::blocks, cols, layout::rows, i - 1, live, 0, layout::blocks);
#else
    GGML_UNUSED_VARS(packed, y, dst);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(threads, 2) void mmq_projection_any(const char * packed, const int * y, float * dst, const int cols) {
#if defined(__gfx906__)
    constexpr int i = ggml_cuda_mmq_get_I(GGML_TYPE_Q4_K, j, false, GGML_PREC_Q8);
    extern __shared__ int ids[];
    if (threadIdx.y == 0) {
        ids[threadIdx.x] = threadIdx.x;
    }
    __syncthreads();
    const int y0 = blockIdx.x*j;
    const int x0 = blockIdx.y*i;
    const int live = min(j, cols - y0);
    mul_mat_q_process_tile<GGML_TYPE_Q4_K, j, false, false, GGML_PREC_Q8, false, j, stage>(
        packed, nullptr, x0*layout::blocks, y + size_t(y0)*(sizeof(block_q8_1_mmq)/sizeof(int)), ids,
        dst + size_t(y0)*layout::rows + x0, nullptr, nullptr, GGML_GLU_OP_SWIGLU, 0, nullptr, nullptr,
        layout::blocks, cols, layout::rows, i - 1, live, 0, layout::blocks);
#else
    GGML_UNUSED_VARS(packed, y, dst, cols);
    NO_DEVICE_CODE;
#endif
}

static bool enabled(const ggml_tensor * weight, const ggml_tensor * input, const ggml_tensor * dst, int device) {
    static const bool opt_in = [] {
        const char * flag = getenv("MI50_QWEN4_DENSE_OUTPUT_PLANAR");
        return flag && strcmp(flag, "1") == 0;
    }();
    return opt_in && ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VEGA20 &&
        weight->buffer && !weight->view_src &&
        ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_get_type(weight->buffer) == ggml_backend_cuda_buffer_type(device) &&
        weight->type == GGML_TYPE_Q4_K && weight->ne[0] == layout::width && weight->ne[1] == layout::rows &&
        ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
        reinterpret_cast<uintptr_t>(weight->data) % alignof(uint4) == 0 &&
        input->type == GGML_TYPE_F32 && input->ne[0] == layout::width &&
        input->ne[1] >= 1024 &&
        ggml_is_matrix(input) && ggml_is_contiguous(input) && ggml_is_matrix(dst) && ggml_is_contiguous(dst);
}

static void launch(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    constexpr int pack_blocks = layout::rows*layout::blocks/(threads/8);
    ggml_cuda_pool_alloc<char> packed(ctx.pool(), packed_bytes);
    pack<<<pack_blocks, threads, 0, stream>>>(reinterpret_cast<const block_q4_K *>(args.x), packed.get());
    CUDA_CHECK(cudaGetLastError());
    const auto config = ggml_cuda_mmq_get_config(GGML_TYPE_Q4_K, j, false, GGML_CUDA_CC_VEGA20, GGML_PREC_Q8);
    const size_t lds = mmq_get_nbytes_shared(config, GGML_CUDA_CC_VEGA20);
    const dim3 grid(args.ntj, layout::rows/config.I);
    if (args.ncols_dst == 8192) {
        mmq_projection<8192><<<grid, dim3(64, 4), lds, stream>>>(packed.get(), args.y, args.dst);
    } else if (args.ncols_dst == 8188) {
        mmq_projection<8188><<<grid, dim3(64, 4), lds, stream>>>(packed.get(), args.y, args.dst);
    } else {
        mmq_projection_any<<<grid, dim3(64, 4), lds, stream>>>(packed.get(), args.y, args.dst, args.ncols_dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace dense_output_planar_q4
#endif
