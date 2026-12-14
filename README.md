# llama.cpp — AMD `gfx906` / MI50 Fork

**High-performance `llama.cpp` fork for AMD Vega 20 (`gfx906`: Radeon Instinct MI50 / MI60 / Radeon VII)**, deeply optimized for **Qwen4-35B-A3B** while also accelerating other GGUF and MoE models.

## Benchmarks — Qwen4-35B-A3B (`Q4_K_M` + Slim MTP)

Measured on a single **MI50 16GB @ 140 W** + **i5-13500** + **32 GB DDR5-6400** running [dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) (**`Q4_K_M`** target + **`Q4_K_M`** Slim MTP `n_max=1` + **`Q8_0`** KV cache, `221K` unified context, `--parallel 2 --kv-unified`). All runs stayed at **`≤ 15.43 GiB` VRAM** with **`0` host swap**.

*Sampling terms: **greedy** = `temp=0`; **daily** = `temp=0.6, top_p=0.95, top_k=20`.*

### Single-Stream (`C=1`)

| Workload (Prompt / Output) | Prefill | Decode | Peak VRAM | Notes |
|---|---:|---:|---:|---|
| **Short** (`472` / `256`–`512` tok) | **`294.4 tok/s`** | **`100.3 tok/s`** greedy (`102.2` peak) / **`91.7`** daily | `14.62 GiB` | `100.3` cold & `99.9–101.1` warm greedy (`18.6 ms/rd`) |
| **16K** (`16,384` / `1,024` tok) | **`1,259.9 tok/s`** | **`86.7 tok/s`** greedy / **`92.0`** daily | `15.37 GiB` | `1,265.7` prefill / `80.7` decode on 16K thinking |
| **80K Long Thinking** (`82,136` / `4,096` tok) | **`1,110.8 tok/s`** | **`77.0 tok/s`** daily | `15.43 GiB` | `127.1 s` total (`73.9 s` prefill + `53.2 s` decode) |
| **128K Cold** (`131,072` / `512`–`4,096` tok) | **`1,103.6 tok/s`** | **`72.0 tok/s`** greedy / **`75.3–77.1`** daily | `15.43 GiB` | `75.3` (`512` tok) / `77.1` (`4,096` tok, `173.8 s` total) |
| **128K Cached Follow-Up** (`131K` cached / `1,024` out) | `— (cached)` | **`72.1 tok/s`** daily | `15.43 GiB` | `1.06 s` TTFT reusing cached `131K` KV (`15.3 s` total) |
| **205K Vision + Text** (`205,001` / `512` tok) | **`983.9 tok/s`** | **`63.0 tok/s`** | `15.42 GiB` | `mmproj-BF16` on CPU (`49` image tokens, `216.5 s` total) |

### Concurrent Dual-Stream (`C=2`, `--parallel 2 --kv-unified`)

Both slots share the `221K` unified KV pool. Pairs that fit within `221K` combined run in parallel; pairs that exceed `221K` (such as two simultaneous `128K` requests) automatically queue until a slot finishes instead of erroring.

| Concurrent Sessions (Output per Stream) | Prefill | Total Decode (Per Stream) | Peak VRAM |
|---|---:|---:|---:|
| **Short, same topic** (`2 × 256` tok, greedy) | `—` | **`114.6 tok/s`** (`57–58` each) | `15.17 GiB` |
| **Short, different topics** (`2 × 256` tok) | `—` | **`118.1 tok/s`** greedy / **`118.1`** daily (`58–60` each; `129.3` peak) | `15.17 GiB` |
| **Two `4K` prompts** (`5K + 4K` / `2 × 256` tok, greedy) | **`1,197.4 tok/s`** | **`110.0 tok/s`** (`54.3 + 55.7`) | `15.17 GiB` |
| **Two `64K` sessions** (`128K` combined KV / `2 × 512` tok, daily) | **`1,116.5 tok/s`** | **`90.8 tok/s`** (`44.9 + 45.9`) | `15.43 GiB` |
| **One `128K` + one `16K` session** (`147K` combined KV / `2 × 512` tok, daily) | `— (cached)` | **`92.5 tok/s`** (`44.6 + 47.9`) | `15.43 GiB` |
| **One `128K` + one `64K` session** (`197K` combined KV / `2 × 512` tok, daily) | `— (cached)` | **`89.3 tok/s`** (`43.5 + 45.8`) | `15.43 GiB` |

## Test Hardware & Setup

| Item | Specification / Configuration |
|---|---|
| **GPU** | AMD Radeon Instinct **MI50 16GB** (`gfx906` / Vega 20, 60 CU, 16 GiB HBM2 @ 1000 MHz, PCIe 4.0 x16) |
| **Power Cap** | Locked at **140 W** (low-noise / thermal-constrained operation) |
| **CPU** | Intel Core **i5-13500** (14 cores / 20 threads: 6 P-cores + 8 E-cores) |
| **System Memory** | **32 GB DDR5-6400 MT/s** (dual-channel 2 × 16 GB) |
| **Software Stack** | Linux `6.12` / ROCm `6.3.4` (`AMDGPU_TARGETS=gfx906`), rebased on upstream `llama.cpp` (`3a4d304`) |
| **Model & Quantization** | [dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF): target **`Q4_K_M`** (`35 GB`) + Slim MTP **`Q4_K_M`** (`1.3 GB`, `n_max=1`) + vision `mmproj` **`BF16`** (`861 MB`, CPU-side) + **`Q8_0`** KV Cache |
| **Key Server Flags** | `--ctx-size 221184` (`q8_0` K/V), `--moe-cache-mib 6700` (~36% experts resident in HBM2), `--parallel 2 --kv-unified`, `--flash-attn on`, `--batch-size 8192 --ubatch-size 8192` |

## Key Optimizations

- **`gfx906` GEMM / GEMV Kernels**: Planar `Q4_K`/`Q6_K` prefill generalized to arbitrary chunks `>= 1024` (`dense_planar_q4_any`, `dense_output_planar`, `dense_qple_planar`), half-wave `K=512` `MMVQ`, `wave32` + 2-row-per-block vectorized BF16/F32 `MMVF`, parallel-suffix + single-block fused radix `top_k`, and opt-in `v_pk_fma_f16` BF16 prefill/MTP down to `ne11 > 8` (`MI50_BF16_PREFILL_HB=1`).
- **`Q8_1` Activation Caching & Fusion**: Cross-projection `src1_q8_1` reuse in `MMVQ`/`MMQ`, fused `Q8_1` output from `rms_norm_mul` and SwiGLU/GeGLU (`unary_gated`), 6-in-1 Gate+Up+SwiGLU MoE fusion, and 4-in-1 shared-expert gate-mul-add fusion.
- **16 GiB MoE Overflow & CPU/GPU Scheduling**: `O(N·K)` counting-sort `mm_ids_helper`, device-side MoE routing (`MI50_QWEN4_MOE_DEV_ROUTE=1`), runtime AVX-VNNI/AVX2 fused `Q4_K`/`Q6_K` CPU miss kernels (topology/cpuset-aware), and miss-driven adaptive async DMA staging (`>= 22%` miss rate on both `C=1` and `C>=2`, expanding pinned staging from `16 MiB` to `128 MiB` with 8-thread parallel staging copies).
- **Multi-Shape HIP Graphs, Slim MTP & Unified-KV Queueing**: Topology/shape-keyed HIP graph caching (avoiding ROCm `hipGraphExecUpdate` crashes), deferred MTP state commit, rolling draft KV trimming, mixed-length (`2+1`) draft batching, and automatic queueing in `--kv-unified` mode when incoming concurrent requests would exceed total KV capacity.
- **Hybrid Architecture Kernels**: Vectorized Gated DeltaNet (GDN) linear attention, 4-stream Hyper-Connections (`dsv4_hc`), and QSA sparse attention / Lightning Indexer (sparse VEC decode active from `8K` KV).

## Applicability to Other Models

More than half of these optimizations benefit other GGUF and MoE models. All `gfx906`-specific kernels are guarded by `GGML_CUDA_CC_VEGA20` and safely fall back to upstream paths on other GPUs:

| Scope | Optimizations That Apply | Representative Models |
|---|---|---|
| **General GGUF Models** | `MMVQ`/`MMQ` `Q8_1` activation caches, fused `unary_gated` `Q8_1` output, `dense_planar_q4_any` prefill, vectorized BF16/F32 `MMVF`, multi-shape HIP Graph caching, unified-KV admission queueing | Llama 3, Qwen2.5 / Qwen3 Dense, Mistral, Gemma (largest gains on `Q4_K` / `Q6_K` / `BF16`) |
| **MoE & Speculative Models** | Counting-sort `mm_ids_helper`, routed `MMQ` `q8_1` cache, 6-in-1 MoE & 4-in-1 shared-expert fusion, `K=512` `MMVQ`, deferred MTP & rolling draft KV, plus opt-in device-side MoE routing with heterogeneous CPU fallback (automatically falls back to stock MoE cache on unsupported shapes/models) | Qwen3-30B-A3B / Qwen3-235B-A22B, DeepSeek-V2 / V3 / R1, Mixtral, GLM-4.5 MoE |
| **Hybrid Architectures** | Gated DeltaNet (GDN) kernels, 4-stream Hyper-Connections (HC), sparse QSA / Lightning Indexer | Qwen3-Next / Qwen3.5 (GDN), DeepSeek-V4-class models |
| **Qwen4-Specific** | `qwen4exp.cpp` graph cropping & PLE wiring, `MI50_QWEN4_MOE_HOT_ADMISSION` / `PINNED_FILL`, `top-8` router kernel | Qwen4-35B-A3B |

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
> - **Other CPUs / GPUs**: tune `--threads` / `--threads-batch` to your CPU. On a **32 GB MI50**, drop `--override-tensor` and `--moe-cache-*` to keep all MoE experts directly in VRAM.
> - **Other Models**: general optimizations (`Q8_1` caches, `MMQ` cache, multi-shape HIP Graphs, `dense_planar_q4_any`, counting-sort `mm_ids`, 6-in-1 fusion) are enabled by default. For large MoE models overflowing 16 GB VRAM (single-GPU `ROCm0`, `≤ 64` layers, `≤ 256` experts, top-8 SwiGLU), you can opt into `MI50_QWEN4_MOE_DEV_ROUTE=1` alongside `--moe-cache-mib` and `--moe-cache-cpu-share 1` (unsupported layers/models fall back automatically).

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
