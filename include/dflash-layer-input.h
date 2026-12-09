#pragma once

#include "llama.h"

// Internal selector carried through the existing llama_context member API.
constexpr uint32_t LLAMA_DFLASH_ATTN_MIX_LAYER = uint32_t{1} << 31;

extern "C" LLAMA_API void llama_set_embeddings_layer_inp_for_draft(
        llama_context * ctx, uint32_t lid, llama_dflash_variant variant);
