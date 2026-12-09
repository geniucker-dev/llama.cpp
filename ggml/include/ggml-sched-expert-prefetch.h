#pragma once

#include "ggml-backend.h"

// Uses the active, fully synchronized host-weight callback's one-token prefetch.
// A successful claim is consumed without modifying the next split's normal prefetch.
extern "C" {
GGML_API bool ggml_backend_sched_take_prefetched_expert_ids(
        ggml_backend_t backend, const struct ggml_cgraph * graph,
        const struct ggml_tensor * source, int32_t * ids);
}
