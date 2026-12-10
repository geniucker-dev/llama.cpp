# llama.cpp — AMD `gfx906` / MI50 Fork

**High-performance `llama.cpp` fork for AMD Vega 20 (`gfx906`: Radeon Instinct MI50 / MI60 / Radeon VII)**, deeply optimized for **Qwen4-35B-A3B** while delivering broad speedups across other GGUF and MoE models.

## Best Measured Speeds — Qwen4-35B-A3B (`Q4_K_M` + Slim MTP)

Tested with [dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) (**`Q4_K_M`** target + **`Q4_K_M`** Slim MTP `n_max=1` + **`Q8_0`** KV Cache, `221K` context, `--parallel 2`) on a single **MI50 16GB @ 140 W** + **i5-13500** + **32 GB DDR5-6400** (`≤ 15.48 GiB` peak VRAM, `0` host swap, 100% bit-exact parity):

| Workload (Prompt / Output) | Prefill | Decode | Peak VRAM / Notes |
|---|---:|---:|---|
| **Short (`472` / `256`–`512` tok)** | **`273.99 tok/s`** | **`95.88 tok/s`** median / **`98.00 tok/s`** peak (greedy)<br>**`91.73 tok/s`** (daily sampling) | `15.34 GiB`, warm decode (`472`-tok prefill amortizes MoE streaming over a small prompt) |
| **16K (`16,384` / `1,024` tok)** | **`1,239.78 tok/s`** | **`69.64 tok/s`** (greedy) / **`58.32 tok/s`** (daily) | `15.38 GiB` |
| **80K Long Thinking (`82,392` / `4,096` tok)** | **`1,056.23 tok/s`** | **`71.62 tok/s`** (daily thinking) | `15.34 GiB` |
| **205K Vision + Text (`205,001` / `512` tok)** | **`974.35 tok/s`** | **`55.16 tok/s`** | `15.48 GiB`, `mmproj-BF16` on CPU |
| **Concurrent `C=2` (`--parallel 2`, `2 × 256` tok)** | **`~1,012 tok/s`** (`4K+4K`) | **`125.63 tok/s`** agg (same-topic)<br>**`112.58 tok/s`** agg greedy / **`110.01 tok/s`** daily (diverse)<br>**`107.18 tok/s`** agg (`4K+4K` diverse) | `15.18 GiB`, `53–64 tok/s` per stream (`C=1` greedy token parity verified on tested short + 16K prompts on AVX2/AVX-VNNI x86_64 builds) |

## Test Hardware & Setup

| Item | Specification / Configuration |
|---|---|
| **GPU** | AMD Radeon Instinct **MI50 16GB** (`gfx906` / Vega 20, 60 CU, 16 GiB HBM2 @ 1000 MHz, PCIe 4.0 x16) |
| **Power Cap** | Locked at **140 W** (sustained low-noise / thermal-constrained operation) |
| **CPU** | Intel Core **i5-13500** (14 cores / 20 threads: 6 P-cores + 8 E-cores) |
| **System Memory** | **32 GB DDR5-6400 MT/s** (dual-channel 2 × 16 GB, configured at `6400 MT/s`) |
| **Software Stack** | Linux `6.12` / ROCm `6.3.4` (`AMDGPU_TARGETS=gfx906`), rebased on upstream `llama.cpp` (`3a4d304`) |
| **Model & Quantization** | [dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF): target **`Q4_K_M`** (`35 GB`) + Slim MTP **`Q4_K_M`** (`1.3 GB`, `n_max=1`) + vision `mmproj` **`BF16`** (`861 MB`, CPU-side) + **`Q8_0`** KV Cache |
| **Key Server Flags** | `--ctx-size 221184` (`--cache-type-k q8_0 --cache-type-v q8_0`), `--moe-cache-mib 6700` (~36% experts resident in HBM2), `--parallel 2 --kv-unified`, `--flash-attn on`, `--batch-size 8192 --ubatch-size 8192` |

## Key Optimizations

- **`gfx906` GEMM / GEMV Kernels**: Arbitrary-chunk `Q4_K/Q6_K` planar prefill (`dense_planar_q4_any`), half-wave zero-idle-lane `K=512` `MMVQ`, vectorized BF16/F32 `MMVF`, and opt-in `v_pk_fma_f16` BF16 prefill (`MI50_BF16_PREFILL_HB=1`) for validated workloads.
- **`Q8_1` Activation Caching & Operator Fusion**: Cross-projection `src1_q8_1` reuse in `MMVQ` and `MMQ` (including bundled routed MoE caching), fused `Q8_1` emission directly from `rms_norm_mul` and `unary_gated` (SwiGLU/GeGLU), 6-in-1 Gate+Up+SwiGLU fusion across `--moe-cache` views, and 4-in-1 shared-expert gate-mul-add fusion.
- **16 GiB MoE Overflow & Heterogeneous CPU/GPU Scheduling**: `O(N·K)` counting-sort `mm_ids_helper`, device-side MoE routing (`MI50_QWEN4_MOE_DEV_ROUTE=1`), runtime-dispatched AVX-VNNI / AVX2 multi-token fused `Q4_K`/`Q6_K` CPU miss kernels with fused Phase 1+3 quantization (cpuset/topology-aware, 13 physical cores on i5-13500), and concurrent-only miss-driven adaptive async swap DMA (`8`-slot / `16.09 MiB` initial `ROCm_Host` pinned staging covering expert weights and dirty slot maps, falling back to direct uploads if unavailable, lazily expanding to `64` slots / `128.31 MiB` on the first eligible elevated concurrent `C>=2` swap whose planned stageable swaps exceed remaining available staging slots while keeping the existing staging buffer if expansion fails; `C=1` retains synchronous modulo swaps).
- **Multi-Shape ROCm HIP Graphs & Slim MTP Speculative Decoding**: Graph caching keyed by topology and representative tensor shapes (avoiding ROCm `hipGraphExecUpdate` crashes under dynamic shapes), deferred MTP state commit, rolling draft KV trimming, single-step accepted KV cell retention, and unified mixed-length (`2+1`) draft batching with zero-layer recurrent caches (`split_simple`).
- **Hybrid Architecture Kernels**: Vectorized Gated DeltaNet (GDN) linear attention with register RMSNorm, 4-stream Hyper-Connections (`dsv4_hc_pre`/`post` and fused paths), and QSA sparse attention / Lightning Indexer.

## Applicability to Other Models

Although tuned first for Qwen4-35B-A3B, **more than half of the underlying optimizations benefit other models as well**. All `gfx906`-specific kernels are guarded by `GGML_CUDA_CC_VEGA20` and safely fall back to upstream paths on NVIDIA or other AMD GPUs while keeping backend-agnostic improvements active:

| Scope | Optimizations That Apply | Representative Models |
|---|---|---|
| **Nearly All GGUF Models (General Layer)** | `MMVQ`/`MMQ` `Q8_1` activation caches, fused `unary_gated` `Q8_1` output, `dense_planar_q4_any` long prefill, vectorized BF16/F32 `MMVF`, multi-shape HIP Graph caching & ROCm stability | Llama 3, Qwen2.5 / Qwen3 Dense, Mistral, Gemma (largest gains on `Q4_K` / `Q6_K` / `BF16`) |
| **All MoE & Speculative Decoding Models** | `O(N·K)` counting-sort `mm_ids_helper`, routed `MMQ` bundled `q8_1` cache, 6-in-1 fusion across `--moe-cache`, 4-in-1 shared-expert fusion, device-side MoE routing (single-GPU `ROCm0`, `1–8`-token ubatches, host-resident MoE experts cached via `--moe-cache-mib` with `--moe-cache-cpu-share > 0` and `≥ 8` zero slots, `≤ 64` layers, `≤ 256` experts, `n_embd ≤ 2048`, `n_ff ≤ 1024`, separate `gate`/`up`/`down` tensors with matching `gate`/`up` CPU dot type and quantized dot-input row sizes `≤ 8192 B` for `gate`/`up` and `≤ 2048 B` for `down`, backend-supported top-8 `MUL_MAT_ID`, unclamped SwiGLU, default/`F32` precision without expert biases/scales/LoRA/Hadamard/`weight_before_ffn`/`cb_eval`; unsupported ubatches, layers, or models fall back to the stock MoE cache when eligible, or otherwise directly to uncached expert weights) + heterogeneous CPU fallback, `K=512` fine-grained half-wave `MMVQ`, deferred MTP & rolling draft KV | Qwen3-30B-A3B / Qwen3-235B-A22B, DeepSeek-V2 / V3 / R1, Mixtral, GLM-4.5 MoE |
| **Next-Gen Hybrid Architectures** | Gated DeltaNet (GDN) kernels, 4-stream Hyper-Connections (HC), `DKQ=DV=256` sparse QSA / Lightning Indexer | Qwen3-Next / Qwen3.5 (GDN), DeepSeek-V4-class models (HC / sparse attention) |
| **Qwen4-Specific Only** | `qwen4exp.cpp` graph cropping & PLE wiring, `MI50_QWEN4_MOE_HOT_ADMISSION` / `PINNED_FILL` (gated to `LLM_ARCH_QWEN4EXP`), `top-8` router kernel | Qwen4-35B-A3B |

## Quick Build & Launch (ROCm / `gfx906`)

### Build

```bash
cmake -B build/rocm-mi50 -G Ninja \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx906 \
  -DGGML_HIP_ROCWMMA_FATTN=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/rocm-mi50 --target llama-server llama-cli -j
```

### Launch Command (Qwen4-35B-A3B on MI50 16GB)

Exact environment variables and `llama-server` flags used for the benchmarks above:

```bash
ROCBLAS_DEFAULT_ATOMICS_MODE=0 \
MI50_BF16_PREFILL_HB=1 \
GGML_CUDA_QSA_SPARSE_VEC=1 \
MI50_QWEN4_MMQ_FINE_TAIL=1 \
GGML_CUDA_QWEN4_TRANSPOSE=1 \
GGML_CUDA_QWEN4_REDUCE=1 \
GGML_CUDA_QWEN4_FA_K64=0 \
GGML_CUDA_QSA_PARALLEL_COMPACT=1 \
GGML_CUDA_QWEN4_FA_MIN_WAVES_1=1 \
GGML_CUDA_QWEN4_HC_PIPELINE=1 \
MI50_QWEN4_PLE_CONV=1 \
GGML_CUDA_QWEN4_HC_UP_WAVE=1 \
MI50_QWEN4_QSA_CHUNK=1 \
MI50_QWEN4_QSA_SELECTED=1 \
MI50_QWEN4_POOL_BOUNDS=1 \
GGML_CUDA_QWEN4_POOL_SCORE=1 \
MI50_QWEN4_GDN_DIRECT=1 \
MI50_QWEN4_DENSE_Q4_PLANAR=1 \
MI50_QWEN4_MOE_HOT_ADMISSION=0 \
MI50_QWEN4_MOE_FULL_BANK=1 \
MI50_QWEN4_MOE_FULL_PIPE=1 \
GGML_CUDA_QWEN4_HC_POST_GATE=1 \
GGML_SCHED_QWEN4_MOE_PREFETCH_IDS=1 \
MI50_QWEN4_GDN_TOKEN_PREP=0 \
MI50_QWEN4_DENSE_OUTPUT_PLANAR=1 \
MI50_QWEN4_DENSE_QPLE_PLANAR=1 \
MI50_QWEN4_ROUTER_TOP8=1 \
MI50_QWEN4_MOE_PINNED_FILL=1 \
GGML_CPU_QWEN4_VERIFY_QUEUE=1 \
GGML_CUDA_QSA_TWO_ROW=1 \
MI50_QWEN4_MOE_DEV_ROUTE=1 \
MI50_QWEN4_MOE_SWAP_CAP=10 \
MI50_QWEN4_MOE_SWAP_PERIOD=16 \
MI50_QWEN4_MTP_STATE_ONLY=1 \
MI50_QWEN4_MTP_SHARE_HEAD=1 \
MI50_QWEN4_MTP_HOST_H_NEXTN=1 \
MI50_QWEN4_MTP_CTX=32768 \
MI50_QWEN4_MTP_TAIL_ONLY=1 \
MI50_QWEN4_MTP_TAIL_MAX=4096 \
./build/rocm-mi50/bin/llama-server \
  --model ./models/Qwen4-35B-A3B-Q4_K_M.gguf --alias qwen4 \
  --load-mode dio --lazy-mode on --no-host --fit off --n-gpu-layers all \
  --n-cpu-moe 0 --override-tensor '^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$=CPU' \
  --ctx-size 221184 --batch-size 8192 --ubatch-size 8192 --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 --threads 14 --threads-batch 20 \
  --cache-ram 0 --ctx-checkpoints 4 --host 127.0.0.1 --port 8080 --jinja --no-repack \
  --parallel 2 --kv-unified --moe-cache-mib 6700 --moe-cache-cpu-share 1 \
  --spec-type draft-mtp --spec-draft-model ./models/mtp-Qwen4-35B-A3B-Q4_K_M.gguf \
  --spec-draft-n-max 1 --spec-draft-n-ubatch 256 --spec-draft-ngl all \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 --spec-draft-p-min 0.0 \
  --backend-sampling --no-mmproj
```

> Notes:
> - **Vision**: replace `--no-mmproj` with `--mmproj ./models/mmproj-Qwen4-35B-A3B-BF16.gguf --no-mmproj-offload`.
> - **Other CPUs / GPUs**: tune `--threads` / `--threads-batch` to your CPU core/thread count. On a **32 GB MI50**, you can drop the `--override-tensor` / `--moe-cache-*` flags and keep all MoE experts directly in VRAM.
> - **Other Models**: general optimizations (`Q8_1` caches, `MMQ` cache, multi-shape HIP Graphs, `dense_planar_q4_any`, counting-sort `mm_ids`, 6-in-1 fusion) are enabled by default without needing the Qwen4-specific flags above. For other large MoE models overflowing 16 GB VRAM that meet the dev-route eligibility criteria in the applicability table above, you can opt into `MI50_QWEN4_MOE_DEV_ROUTE=1` alongside `--moe-cache-mib` and `--moe-cache-cpu-share 1` (unsupported ubatches, layers, or models fall back to the stock MoE cache when eligible, or otherwise directly to uncached expert weights).

---

# llama.cpp (Upstream)

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
