#include "common.cuh"

#if defined(GGML_USE_HIP)
void ggml_cuda_qwen4_pool_score(ggml_backend_cuda_context & ctx, const ggml_tensor * pooled,
        const ggml_tensor * cells, float weight, ggml_tensor * score);
#endif

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
