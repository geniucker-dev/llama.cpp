// Persistent mapped-memory CPU miss worker pool for llama_moe_cache (included inside llama-moe-cache.cpp).
#include "moe-dev-route-abi.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>
#include <unordered_set>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

namespace {

static inline void qwen4_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if (defined(__clang__) && __clang_major__ >= 12) || (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11)
#define QWEN4_HAVE_AVXVNNI_INTRIN 1
#else
#define QWEN4_HAVE_AVXVNNI_INTRIN 0
#endif

static constexpr size_t QWEN4_Q4K_BYTES = 144;
static constexpr size_t QWEN4_Q6K_BYTES = 210;
static constexpr size_t QWEN4_Q8K_BYTES = 292;

static constexpr uint8_t k_qwen4_k4_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
};

static constexpr uint8_t k_qwen4_k6_shuffle[128] = {
     0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15
};

#define QWEN4_DEFINE_Q4K_MULTI(FN_NAME, TARGET_ATTR, DPWSSD_EXPR) \
template <int K> \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(int nb, float * __restrict__ out, const void * __restrict__ vx, const void * const * __restrict__ vys) { \
    const uint8_t * __restrict__ xb = (const uint8_t *) vx; \
    const uint8_t * yb[K]; \
    __m256 acc[K]; \
    __m128 acc_m[K]; \
    for (int t = 0; t < K; ++t) { \
        yb[t]    = (const uint8_t *) vys[t]; \
        acc[t]   = _mm256_setzero_ps(); \
        acc_m[t] = _mm_setzero_ps(); \
    } \
    const __m256i m4 = _mm256_set1_epi8(0x0F); \
    static constexpr uint32_t kmask1 = 0x3f3f3f3fu; \
    static constexpr uint32_t kmask2 = 0x0f0f0f0fu; \
    static constexpr uint32_t kmask3 = 0x03030303u; \
    for (int i = 0; i < nb; ++i) { \
        const uint8_t * __restrict__ xi = xb + (size_t) i * QWEN4_Q4K_BYTES; \
        uint16_t d_raw = 0, dmin_raw = 0; \
        std::memcpy(&d_raw,    xi + 0, 2); \
        std::memcpy(&dmin_raw, xi + 2, 2); \
        const float xd    = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) d_raw))); \
        const float xdmin = -_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) dmin_raw))); \
        uint32_t utmp[4]; \
        std::memcpy(utmp, xi + 4, 12); \
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4); \
        const uint32_t uaux = utmp[1] & kmask1; \
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4); \
        utmp[2] = uaux; \
        utmp[0] &= kmask1; \
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0])); \
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1); \
        const __m128i sc128   = _mm256_extracti128_si256(mins_and_scales, 0); \
        const __m256i scales  = _mm256_inserti128_si256(_mm256_castsi128_si256(sc128), sc128, 1); \
        float yd[K]; \
        __m256i sumi[K]; \
        for (int t = 0; t < K; ++t) { \
            const uint8_t * yi = yb[t] + (size_t) i * QWEN4_Q8K_BYTES; \
            std::memcpy(&yd[t], yi, sizeof(float)); \
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) (yi + 260)); \
            const __m128i q8s    = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1)); \
            const __m128i prod   = _mm_madd_epi16(mins128, q8s); \
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(yd[t] * xdmin), _mm_cvtepi32_ps(prod), acc_m[t]); \
            sumi[t]  = _mm256_setzero_si256(); \
        } \
        const uint8_t * __restrict__ q4 = xi + 16; \
        for (int j = 0; j < 4; ++j) { \
            const __m256i scale_l = _mm256_shuffle_epi8(scales, _mm256_loadu_si256((const __m256i *) (k_qwen4_k4_shuffle + (2*j + 0) * 32))); \
            const __m256i scale_h = _mm256_shuffle_epi8(scales, _mm256_loadu_si256((const __m256i *) (k_qwen4_k4_shuffle + (2*j + 1) * 32))); \
            const __m256i q4bits  = _mm256_loadu_si256((const __m256i *) (q4 + j * 32)); \
            const __m256i q4l     = _mm256_and_si256(q4bits, m4); \
            const __m256i q4h     = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4); \
            for (int t = 0; t < K; ++t) { \
                const uint8_t * __restrict__ q8 = yb[t] + (size_t) i * QWEN4_Q8K_BYTES + 4 + j * 64; \
                const __m256i q8l  = _mm256_loadu_si256((const __m256i *) q8); \
                const __m256i q8h  = _mm256_loadu_si256((const __m256i *) (q8 + 32)); \
                const __m256i p16l = _mm256_maddubs_epi16(q4l, q8l); \
                const __m256i p16h = _mm256_maddubs_epi16(q4h, q8h); \
                DPWSSD_EXPR(sumi[t], scale_l, p16l, scale_h, p16h); \
            } \
        } \
        for (int t = 0; t < K; ++t) { \
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd[t] * xd), _mm256_cvtepi32_ps(sumi[t]), acc[t]); \
        } \
    } \
    for (int t = 0; t < K; ++t) { \
        __m128 res = _mm256_extractf128_ps(acc[t], 1); \
        res = _mm_add_ps(res, _mm256_castps256_ps128(acc[t])); \
        res = _mm_add_ps(res, _mm_movehl_ps(res, res)); \
        res = _mm_add_ss(res, _mm_movehdup_ps(res)); \
        __m128 am = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t])); \
        am = _mm_add_ss(am, _mm_movehdup_ps(am)); \
        out[t] = _mm_cvtss_f32(res) + _mm_cvtss_f32(am); \
    } \
}

#define QWEN4_DEFINE_Q6K_MULTI(FN_NAME, TARGET_ATTR, DPWSSD4_EXPR) \
template <int K> \
__attribute__((target(TARGET_ATTR))) \
static void FN_NAME(int nb, float * __restrict__ out, const void * __restrict__ vx, const void * const * __restrict__ vys) { \
    const uint8_t * __restrict__ xb = (const uint8_t *) vx; \
    const uint8_t * yb[K]; \
    __m256 acc[K]; \
    for (int t = 0; t < K; ++t) { \
        yb[t]  = (const uint8_t *) vys[t]; \
        acc[t] = _mm256_setzero_ps(); \
    } \
    const __m256i m3  = _mm256_set1_epi8(3); \
    const __m256i m12 = _mm256_set1_epi8(12); \
    const __m256i m48 = _mm256_set1_epi8(48); \
    const __m256i m64 = _mm256_set1_epi8(-64); \
    const __m256i m15 = _mm256_set1_epi8(15); \
    for (int i = 0; i < nb; ++i) { \
        const uint8_t * __restrict__ xi = xb + (size_t) i * QWEN4_Q6K_BYTES; \
        uint16_t d_raw = 0; \
        std::memcpy(&d_raw, xi + 208, 2); \
        const float xd = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) d_raw))); \
        const __m128i scales    = _mm_loadu_si128((const __m128i *) (xi + 192)); \
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales); \
        float yd[K]; \
        __m256i q8sclsub[K]; \
        __m256i sumi[K]; \
        for (int t = 0; t < K; ++t) { \
            const uint8_t * yi = yb[t] + (size_t) i * QWEN4_Q8K_BYTES; \
            std::memcpy(&yd[t], yi, sizeof(float)); \
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) (yi + 260)); \
            q8sclsub[t] = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5); \
            sumi[t]     = _mm256_setzero_si256(); \
        } \
        const uint8_t * __restrict__ q4 = xi + 0; \
        const uint8_t * __restrict__ qh = xi + 128; \
        for (int j = 0; j < 2; ++j) { \
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i *) (q4 + j * 64)); \
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i *) (q4 + j * 64 + 32)); \
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i *) (qh + j * 32)); \
            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4); \
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2); \
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48); \
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m64), 2); \
            const __m256i q4_0  = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0); \
            const __m256i q4_1  = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1); \
            const __m256i q4_2  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2); \
            const __m256i q4_3  = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3); \
            const int is = j * 4; \
            const __m256i sc_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) (k_qwen4_k6_shuffle + (is + 0) * 16)))); \
            const __m256i sc_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) (k_qwen4_k6_shuffle + (is + 1) * 16)))); \
            const __m256i sc_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) (k_qwen4_k6_shuffle + (is + 2) * 16)))); \
            const __m256i sc_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *) (k_qwen4_k6_shuffle + (is + 3) * 16)))); \
            for (int t = 0; t < K; ++t) { \
                const uint8_t * __restrict__ q8 = yb[t] + (size_t) i * QWEN4_Q8K_BYTES + 4 + j * 128; \
                const __m256i p16_0 = _mm256_maddubs_epi16(q4_0, _mm256_loadu_si256((const __m256i *) (q8 +  0))); \
                const __m256i p16_1 = _mm256_maddubs_epi16(q4_1, _mm256_loadu_si256((const __m256i *) (q8 + 32))); \
                const __m256i p16_2 = _mm256_maddubs_epi16(q4_2, _mm256_loadu_si256((const __m256i *) (q8 + 64))); \
                const __m256i p16_3 = _mm256_maddubs_epi16(q4_3, _mm256_loadu_si256((const __m256i *) (q8 + 96))); \
                DPWSSD4_EXPR(sumi[t], sc_0, p16_0, sc_1, p16_1, sc_2, p16_2, sc_3, p16_3); \
            } \
        } \
        for (int t = 0; t < K; ++t) { \
            const __m256i diff = _mm256_sub_epi32(sumi[t], q8sclsub[t]); \
            const float d = yd[t] * xd; \
            acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(diff), acc[t]); \
        } \
    } \
    for (int t = 0; t < K; ++t) { \
        __m128 res = _mm256_extractf128_ps(acc[t], 1); \
        res = _mm_add_ps(res, _mm256_castps256_ps128(acc[t])); \
        res = _mm_add_ps(res, _mm_movehl_ps(res, res)); \
        res = _mm_add_ss(res, _mm_movehdup_ps(res)); \
        out[t] = _mm_cvtss_f32(res); \
    } \
}

#define QWEN4_ACC2_AVX2(S, A0, B0, A1, B1) \
    do { \
        const __m256i s1 = _mm256_madd_epi16((A0), (B0)); \
        const __m256i s2 = _mm256_madd_epi16((A1), (B1)); \
        (S) = _mm256_add_epi32((S), _mm256_add_epi32(s1, s2)); \
    } while (0)

#define QWEN4_ACC4_AVX2(S, A0, B0, A1, B1, A2, B2, A3, B3) \
    do { \
        const __m256i s0 = _mm256_madd_epi16((A0), (B0)); \
        const __m256i s1 = _mm256_madd_epi16((A1), (B1)); \
        const __m256i s2 = _mm256_madd_epi16((A2), (B2)); \
        const __m256i s3 = _mm256_madd_epi16((A3), (B3)); \
        (S) = _mm256_add_epi32((S), _mm256_add_epi32(s0, s1)); \
        (S) = _mm256_add_epi32((S), _mm256_add_epi32(s2, s3)); \
    } while (0)

QWEN4_DEFINE_Q4K_MULTI(qwen4_vdot_q4k_avx2, "avx2,fma,f16c", QWEN4_ACC2_AVX2)
QWEN4_DEFINE_Q6K_MULTI(qwen4_vdot_q6k_avx2, "avx2,fma,f16c", QWEN4_ACC4_AVX2)

#if QWEN4_HAVE_AVXVNNI_INTRIN
#define QWEN4_ACC2_VNNI(S, A0, B0, A1, B1) \
    do { \
        (S) = _mm256_dpwssd_avx_epi32((S), (A0), (B0)); \
        (S) = _mm256_dpwssd_avx_epi32((S), (A1), (B1)); \
    } while (0)

#define QWEN4_ACC4_VNNI(S, A0, B0, A1, B1, A2, B2, A3, B3) \
    do { \
        (S) = _mm256_dpwssd_avx_epi32((S), (A0), (B0)); \
        (S) = _mm256_dpwssd_avx_epi32((S), (A1), (B1)); \
        (S) = _mm256_dpwssd_avx_epi32((S), (A2), (B2)); \
        (S) = _mm256_dpwssd_avx_epi32((S), (A3), (B3)); \
    } while (0)

QWEN4_DEFINE_Q4K_MULTI(qwen4_vdot_q4k_vnni, "avx2,fma,f16c,avxvnni", QWEN4_ACC2_VNNI)
QWEN4_DEFINE_Q6K_MULTI(qwen4_vdot_q6k_vnni, "avx2,fma,f16c,avxvnni", QWEN4_ACC4_VNNI)
#endif
#endif

struct qwen4_dev_layer_weights {
    bool          valid     = false;
    int32_t       n_embd    = 0;
    int32_t       n_ff      = 0;
    int32_t       n_expert  = 0;
    // gate (0), up (1), down (2) host tensors (pointer + strides + quant traits)
    const uint8_t * data[3] = {};
    size_t          nb1[3]  = {};
    size_t          nb2[3]  = {};
    ggml_type       type[3] = {};
    bool            fast_q8k[3] = {};
    ggml_vec_dot_t  vdot[3] = {};
    ggml_from_float_t qfn[3] = {};
    size_t          qrow_bytes[3] = {};
};

struct qwen4_cpu_set_guard {
    cpu_set_t * ptr = nullptr;
    size_t      sz  = 0;

    explicit qwen4_cpu_set_guard(int n_bits) noexcept : ptr(CPU_ALLOC(n_bits)), sz(CPU_ALLOC_SIZE(n_bits)) {}
    ~qwen4_cpu_set_guard() {
        if (ptr) {
            CPU_FREE(ptr);
        }
    }
    qwen4_cpu_set_guard(const qwen4_cpu_set_guard &) = delete;
    qwen4_cpu_set_guard & operator=(const qwen4_cpu_set_guard &) = delete;
};

static std::vector<int> qwen4_get_affinity_cpus() {
    std::vector<int> cpus;
    for (int n_bits = 1024; n_bits <= 65536; n_bits *= 2) {
        qwen4_cpu_set_guard set(n_bits);
        if (!set.ptr) {
            break;
        }
        CPU_ZERO_S(set.sz, set.ptr);
        if (sched_getaffinity(0, set.sz, set.ptr) == 0) {
            cpus.reserve((size_t) CPU_COUNT_S(set.sz, set.ptr));
            for (int c = 0; c < n_bits; ++c) {
                if (CPU_ISSET_S(c, set.sz, set.ptr)) {
                    cpus.push_back(c);
                }
            }
            return cpus;
        }
        if (errno != EINVAL) {
            break;
        }
    }
    return cpus;
}

static std::unordered_set<int> qwen4_parse_cpu_list(const char * path) {
    std::unordered_set<int> res;
    std::ifstream f(path);
    std::string line;
    if (!f || !std::getline(f, line)) {
        return res;
    }
    size_t pos = 0;
    while (pos < line.size()) {
        while (pos < line.size() && (line[pos] == ',' || line[pos] == ' ' || line[pos] == '\t' || line[pos] == '\n' || line[pos] == '\r')) {
            ++pos;
        }
        if (pos >= line.size()) {
            break;
        }
        char * end1 = nullptr;
        const long a = std::strtol(line.c_str() + pos, &end1, 10);
        if (end1 == line.c_str() + pos || a < 0 || a > 65535) {
            break;
        }
        pos = (size_t) (end1 - line.c_str());
        long b = a;
        if (pos < line.size() && line[pos] == '-') {
            ++pos;
            char * end2 = nullptr;
            b = std::strtol(line.c_str() + pos, &end2, 10);
            if (end2 == line.c_str() + pos || b < a || b > 65535) {
                break;
            }
            pos = (size_t) (end2 - line.c_str());
        }
        for (long c = a; c <= b; ++c) {
            res.insert((int) c);
        }
    }
    return res;
}

static int qwen4_thread_sibling_rep(int cpu) {
    const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list";
    const auto sibs = qwen4_parse_cpu_list(path.c_str());
    if (sibs.empty()) {
        return cpu;
    }
    int rep = cpu;
    for (int s : sibs) {
        if (s < rep) {
            rep = s;
        }
    }
    return rep;
}

struct qwen4_moe_dev_cpu_pool {
    using traits_cpu_fn_t = const ggml_type_traits_cpu * (*)(enum ggml_type);

    static constexpr int MAX_WORKERS = 20;
    static constexpr int MAX_FF      = 1024;
    static constexpr size_t MAX_QROW = 8192; // plenty for 2048 floats in Q8_K (~2336 B) or F32 (8192 B)
    static constexpr size_t MAX_QHID = 2048; // plenty for <=1024 floats in Q8_K (~1168 B)

    qwen4_moe_dev_shared * shared = nullptr;
    int n_layers = 0;
    int n_workers = 13;
    int worker_cpu[MAX_WORKERS] = {};
    std::unordered_set<int> pcore_set;
    bool has_avx2 = false;
    bool has_avxvnni = false;
    qwen4_dev_layer_weights layers[QWEN4_MOE_DEV_MAX_LAYERS];
    uint64_t last_req[QWEN4_MOE_DEV_MAX_LAYERS] = {};

    // Current job state shared between dispatcher (worker 0) and helpers (workers 1..W-1)
    int32_t  job_il       = 0;
    int32_t  job_n_unique = 0;
    int32_t  job_n_embd   = 0;
    int32_t  job_n_ff     = 0;
    int32_t  job_phase    = 0; // 1 = gate+up+swiglu (+inline q_hid quant), 2 = down
    int32_t  job_exp[QWEN4_MOE_DEV_MAX_SLOTS] = {};
    uint32_t job_mask[QWEN4_MOE_DEV_MAX_SLOTS] = {};
    int32_t  job_out[QWEN4_MOE_DEV_MAX_SLOTS][QWEN4_MOE_DEV_MAX_ROWS] = {};
    std::atomic<int> exp_rem[QWEN4_MOE_DEV_MAX_SLOTS];

    alignas(64) uint8_t q_act[QWEN4_MOE_DEV_MAX_ROWS][MAX_QROW];
    alignas(64) float   hidden[QWEN4_MOE_DEV_MAX_SLOTS][MAX_FF];
    alignas(64) uint8_t q_hid[QWEN4_MOE_DEV_MAX_SLOTS][MAX_QHID];

    alignas(64) std::atomic<uint64_t> job_gen{0};
    alignas(64) std::atomic<int>      phase_done{0};
    alignas(64) std::atomic<int>      next_item{0};
    alignas(64) std::atomic<bool>     in_flight{false};
    alignas(64) std::atomic<bool>     active{false};
    alignas(64) std::atomic<bool>     stop{false};

    std::mutex              mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;

    // Telemetry
    std::atomic<uint64_t> stat_jobs{0};
    std::atomic<uint64_t> stat_unique_experts{0};

    traits_cpu_fn_t get_traits_cpu = nullptr;

    bool trace = false;

    bool init(qwen4_moe_dev_shared * shared_ptr, int num_layers) {
        if (const char * tr = std::getenv("MI50_QWEN4_MOE_DEV_TRACE"); tr && std::strcmp(tr, "1") == 0) {
            trace = true;
        }
        get_traits_cpu = reinterpret_cast<traits_cpu_fn_t>(dlsym(RTLD_DEFAULT, "ggml_get_type_traits_cpu"));
        if (!get_traits_cpu || !shared_ptr || num_layers <= 0 || num_layers > QWEN4_MOE_DEV_MAX_LAYERS) {
            return false;
        }
        shared   = shared_ptr;
        n_layers = num_layers;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        {
            unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
            const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
            if (max_leaf >= 7 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
                const bool osxsave = (ecx & (1u << 27)) != 0;
                const bool avx     = (ecx & (1u << 28)) != 0;
                const bool fma     = (ecx & (1u << 12)) != 0;
                const bool f16c    = (ecx & (1u << 29)) != 0;
                bool ymm_enabled = false;
                if (osxsave) {
                    uint32_t xcr0_lo = 0, xcr0_hi = 0;
                    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
                    ymm_enabled = (xcr0_lo & 0x6u) == 0x6u;
                }
                if (ymm_enabled && avx && fma && f16c) {
                    unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
                    __get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7);
                    has_avx2 = (ebx7 & (1u << 5)) != 0;
#if QWEN4_HAVE_AVXVNNI_INTRIN
                    if (has_avx2 && eax7 >= 1) {
                        unsigned int eax71 = 0, ebx71 = 0, ecx71 = 0, edx71 = 0;
                        __get_cpuid_count(7, 1, &eax71, &ebx71, &ecx71, &edx71);
                        has_avxvnni = (eax71 & (1u << 4)) != 0;
                    }
#endif
                }
            }
        }
#endif

        int req_threads = 13;
        if (const char * env = std::getenv("MI50_QWEN4_MOE_DEV_THREADS")) {
            const int v = std::atoi(env);
            if (v >= 1 && v <= MAX_WORKERS) {
                req_threads = v;
            }
        }
        const int hw = (int) std::thread::hardware_concurrency();
        if (hw > 0 && req_threads > hw) {
            req_threads = hw;
        }
        for (int w = 0; w < MAX_WORKERS; ++w) {
            worker_cpu[w] = -1;
        }
        pcore_set.clear();
        const std::vector<int> avail_cpus = qwen4_get_affinity_cpus();
        if (!avail_cpus.empty() && req_threads > (int) avail_cpus.size()) {
            req_threads = (int) avail_cpus.size();
        }
        n_workers = std::max(1, std::min(req_threads, MAX_WORKERS));

        pcore_set = qwen4_parse_cpu_list("/sys/devices/cpu_core/cpus");
        const auto ecore_set = qwen4_parse_cpu_list("/sys/devices/cpu_atom/cpus");
        if (!avail_cpus.empty()) {
            std::vector<int> order;
            order.reserve(avail_cpus.size());
            if (!pcore_set.empty() && !ecore_set.empty()) {
                std::vector<int> p_primary;
                std::vector<int> p_smt;
                std::vector<int> e_cpus;
                std::vector<int> other_cpus;
                std::unordered_set<int> seen_p_rep;
                int reserve_rep = -1;
                if (std::find(avail_cpus.begin(), avail_cpus.end(), 0) != avail_cpus.end() && pcore_set.count(0) > 0) {
                    reserve_rep = qwen4_thread_sibling_rep(0);
                }
                std::vector<int> p_reserved;
                for (int c : avail_cpus) {
                    if (pcore_set.count(c) > 0) {
                        const int rep = qwen4_thread_sibling_rep(c);
                        if (reserve_rep >= 0 && rep == reserve_rep) {
                            p_reserved.push_back(c);
                        } else if (seen_p_rep.insert(rep).second) {
                            p_primary.push_back(c);
                        } else {
                            p_smt.push_back(c);
                        }
                    } else if (ecore_set.count(c) > 0) {
                        e_cpus.push_back(c);
                    } else {
                        other_cpus.push_back(c);
                    }
                }
                std::reverse(p_reserved.begin(), p_reserved.end());
                order.insert(order.end(), p_primary.begin(), p_primary.end());
                order.insert(order.end(), e_cpus.begin(), e_cpus.end());
                order.insert(order.end(), p_smt.begin(), p_smt.end());
                order.insert(order.end(), other_cpus.begin(), other_cpus.end());
                order.insert(order.end(), p_reserved.begin(), p_reserved.end());
            } else {
                order = avail_cpus;
            }
            for (int w = 0; w < n_workers && (size_t) w < order.size(); ++w) {
                worker_cpu[w] = order[w];
            }
        }
        return true;
    }

    bool bind_layer(int il, const ggml_tensor * w_gate, const ggml_tensor * w_up, const ggml_tensor * w_down) {
        if (!get_traits_cpu || il < 0 || il >= n_layers || !w_gate || !w_up || !w_down) {
            return false;
        }
        const ggml_tensor * ws[3] = { w_gate, w_up, w_down };
        const int64_t n_embd   = w_gate->ne[0];
        const int64_t n_ff     = w_gate->ne[1];
        const int64_t n_expert = w_gate->ne[2];
        if (n_embd <= 0 || n_embd > QWEN4_MOE_DEV_MAX_EMBD ||
                n_ff <= 0 || n_ff > MAX_FF ||
                n_expert <= 0 || n_expert > 256 ||
                w_gate->ne[3] != 1) {
            return false;
        }
        if (w_up->ne[0] != n_embd || w_up->ne[1] != n_ff || w_up->ne[2] != n_expert || w_up->ne[3] != 1 ||
                w_down->ne[0] != n_ff || w_down->ne[1] != n_embd || w_down->ne[2] != n_expert || w_down->ne[3] != 1) {
            return false;
        }
        qwen4_dev_layer_weights lw{};
        lw.n_embd   = (int32_t) n_embd;
        lw.n_ff     = (int32_t) n_ff;
        lw.n_expert = (int32_t) n_expert;
        ggml_type dot_types[3] = { GGML_TYPE_COUNT, GGML_TYPE_COUNT, GGML_TYPE_COUNT };
        for (int p = 0; p < 3; ++p) {
            const auto * ct = get_traits_cpu(ws[p]->type);
            if (!ct || !ct->vec_dot) {
                return false;
            }
            const auto * qt = get_traits_cpu(ct->vec_dot_type);
            if (!qt || !qt->from_float) {
                return false;
            }
            const int64_t k = ws[p]->ne[0];
            const size_t qbytes = ggml_row_size(ct->vec_dot_type, k);
            const size_t max_q  = (p == 2) ? MAX_QHID : MAX_QROW;
            if (qbytes > max_q || !ws[p]->data) {
                return false;
            }
            dot_types[p]     = ct->vec_dot_type;
            lw.data[p]       = static_cast<const uint8_t *>(ws[p]->data);
            lw.nb1[p]        = ws[p]->nb[1];
            lw.nb2[p]        = ws[p]->nb[2];
            lw.type[p]       = ws[p]->type;
            lw.fast_q8k[p]   = (ct->vec_dot_type == GGML_TYPE_Q8_K &&
                                (ws[p]->type == GGML_TYPE_Q4_K || ws[p]->type == GGML_TYPE_Q6_K));
            lw.vdot[p]       = ct->vec_dot;
            lw.qfn[p]        = qt->from_float;
            lw.qrow_bytes[p] = qbytes;
        }
        // gate and up share a single quantized input activation buffer q_act[rr] produced via qfn[0]
        if (dot_types[0] != dot_types[1]) {
            return false;
        }
        lw.valid = true;
        layers[il] = lw;
        return true;
    }

    bool pin_and_classify_thread(int wid) const noexcept {
        bool pinned = false;
        int confirmed_cpu = -1;
        if (wid >= 0 && wid < MAX_WORKERS && worker_cpu[wid] >= 0) {
            const int cpu = worker_cpu[wid];
            const int n_bits = std::max(1024, ((cpu / 64) + 1) * 64);
            qwen4_cpu_set_guard set(n_bits);
            if (set.ptr) {
                CPU_ZERO_S(set.sz, set.ptr);
                CPU_SET_S(cpu, set.sz, set.ptr);
                if (pthread_setaffinity_np(pthread_self(), set.sz, set.ptr) == 0) {
                    pinned = true;
                    confirmed_cpu = cpu;
                }
            }
        }
        if (pcore_set.empty()) {
            return false;
        }
        if (pinned) {
            return pcore_set.count(confirmed_cpu) > 0;
        }
        // Fallback: if pinning failed or was skipped, classify directly from the thread's effective
        // affinity mask without heap vector allocations so worker startup never throws.
        for (int n_bits = 1024; n_bits <= 65536; n_bits *= 2) {
            qwen4_cpu_set_guard set(n_bits);
            if (!set.ptr) {
                return false;
            }
            CPU_ZERO_S(set.sz, set.ptr);
            const int rc = pthread_getaffinity_np(pthread_self(), set.sz, set.ptr);
            if (rc == 0) {
                bool any_cpu = false;
                for (int c = 0; c < n_bits; ++c) {
                    if (CPU_ISSET_S(c, set.sz, set.ptr)) {
                        any_cpu = true;
                        if (pcore_set.count(c) == 0) {
                            return false;
                        }
                    }
                }
                return any_cpu;
            }
            if (rc != EINVAL) {
                return false;
            }
        }
        return false;
    }

    void start() {
        if (!threads.empty()) {
            return;
        }
        stop.store(false, std::memory_order_relaxed);
        threads.reserve(n_workers);
        threads.emplace_back([this]() { dispatcher_loop(); });
        for (int w = 1; w < n_workers; ++w) {
            threads.emplace_back([this, w]() { helper_loop(w); });
        }
    }

    void begin_step() {
        in_flight.store(true, std::memory_order_seq_cst);
        if (!active.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            active.store(true, std::memory_order_seq_cst);
            cv.notify_all();
        }
        if (trace) {
            fprintf(stderr, "[dev-route] begin_step active=%d in_flight=%d\n",
                (int) active.load(), (int) in_flight.load());
        }
    }

    void end_step() {
        {
            std::lock_guard<std::mutex> lk(mu);
            in_flight.store(false, std::memory_order_seq_cst);
            active.store(false, std::memory_order_seq_cst);
        }
        if (trace) {
            fprintf(stderr, "[dev-route] end_step jobs=%llu\n", (unsigned long long) stat_jobs.load());
        }
    }

    void sleep_now() {
        std::lock_guard<std::mutex> lk(mu);
        in_flight.store(false, std::memory_order_seq_cst);
        active.store(false, std::memory_order_seq_cst);
        if (trace) {
            fprintf(stderr, "[dev-route] sleep_now\n");
        }
    }

    bool is_running() const noexcept {
        return !threads.empty() && !stop.load(std::memory_order_acquire);
    }

    void shutdown() {
        if (shared != nullptr) {
            __atomic_store_n(&shared->abort_flag, 1u, __ATOMIC_RELEASE);
        }
        if (!threads.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop.store(true, std::memory_order_release);
                active.store(true, std::memory_order_release);
            }
            cv.notify_all();
            for (auto & t : threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
            threads.clear();
        }
        // Detach before dev_mem frees the mapped shared region so a second shutdown() in ~pool() never UAFs.
        shared = nullptr;
    }

    ~qwen4_moe_dev_cpu_pool() {
        shutdown();
    }

    inline void eval_vdot_multi(const qwen4_dev_layer_weights & lw, int p, int n, const uint8_t * w,
                                const void * const * ys, int k, float * out) const {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (has_avx2 && lw.fast_q8k[p] && (n & 255) == 0 && lw.qrow_bytes[p] == (size_t) (n >> 8) * QWEN4_Q8K_BYTES) {
            const int nb = n >> 8;
            if (lw.type[p] == GGML_TYPE_Q4_K) {
#if QWEN4_HAVE_AVXVNNI_INTRIN
                if (has_avxvnni) {
                    switch (k) {
                        case 1: qwen4_vdot_q4k_vnni<1>(nb, out, w, ys); return;
                        case 2: qwen4_vdot_q4k_vnni<2>(nb, out, w, ys); return;
                        case 3: qwen4_vdot_q4k_vnni<3>(nb, out, w, ys); return;
                        case 4: qwen4_vdot_q4k_vnni<4>(nb, out, w, ys); return;
                        default: break;
                    }
                } else
#endif
                {
                    switch (k) {
                        case 1: qwen4_vdot_q4k_avx2<1>(nb, out, w, ys); return;
                        case 2: qwen4_vdot_q4k_avx2<2>(nb, out, w, ys); return;
                        case 3: qwen4_vdot_q4k_avx2<3>(nb, out, w, ys); return;
                        case 4: qwen4_vdot_q4k_avx2<4>(nb, out, w, ys); return;
                        default: break;
                    }
                }
            } else if (lw.type[p] == GGML_TYPE_Q6_K) {
#if QWEN4_HAVE_AVXVNNI_INTRIN
                if (has_avxvnni) {
                    switch (k) {
                        case 1: qwen4_vdot_q6k_vnni<1>(nb, out, w, ys); return;
                        case 2: qwen4_vdot_q6k_vnni<2>(nb, out, w, ys); return;
                        case 3: qwen4_vdot_q6k_vnni<3>(nb, out, w, ys); return;
                        case 4: qwen4_vdot_q6k_vnni<4>(nb, out, w, ys); return;
                        default: break;
                    }
                } else
#endif
                {
                    switch (k) {
                        case 1: qwen4_vdot_q6k_avx2<1>(nb, out, w, ys); return;
                        case 2: qwen4_vdot_q6k_avx2<2>(nb, out, w, ys); return;
                        case 3: qwen4_vdot_q6k_avx2<3>(nb, out, w, ys); return;
                        case 4: qwen4_vdot_q6k_avx2<4>(nb, out, w, ys); return;
                        default: break;
                    }
                }
            }
        }
#endif
        for (int t = 0; t < k; ++t) {
            lw.vdot[p](n, &out[t], 0, w, 0, ys[t], 0, 1);
        }
    }

    void run_slice(bool is_pcore) {
        const auto & lw = layers[job_il];
        const int nu = job_n_unique;
        if (job_phase == 1) {
            const int total = nu * job_n_ff;
            const int n_embd = job_n_embd;
            const int n_ff   = job_n_ff;
            const int tail_at = (total * 2) / 3;
            const int big_chunk = is_pcore ? 16 : 8;
            for (;;) {
                const int cur = next_item.load(std::memory_order_relaxed);
                if (cur >= total) {
                    break;
                }
                const int chunk = (cur < tail_at) ? big_chunk : 4;
                const int r0 = next_item.fetch_add(chunk, std::memory_order_relaxed);
                if (r0 >= total) {
                    break;
                }
                const int r1 = (r0 + chunk < total) ? (r0 + chunk) : total;
                int pos = r0;
                while (pos < r1) {
                    const int u = pos / n_ff;
                    const int r_start = pos % n_ff;
                    const int seg_end = std::min(r1, (u + 1) * n_ff);
                    const int seg_len = seg_end - pos;
                    const int e = job_exp[u];
                    const uint32_t mask = job_mask[u];
                    const void * ys[QWEN4_MOE_DEV_MAX_ROWS];
                    int ois[QWEN4_MOE_DEV_MAX_ROWS];
                    int k = 0;
                    for (uint32_t m = mask; m; m &= m - 1) {
                        const int rr = __builtin_ctz(m);
                        ys[k]  = q_act[rr];
                        ois[k] = job_out[u][rr];
                        ++k;
                    }
                    const uint8_t * wg_base = lw.data[0] + (size_t) e * lw.nb2[0] + (size_t) r_start * lw.nb1[0];
                    const uint8_t * wu_base = lw.data[1] + (size_t) e * lw.nb2[1] + (size_t) r_start * lw.nb1[1];
                    for (int s = 0; s < seg_len; ++s) {
                        const int r = r_start + s;
                        const uint8_t * wg = wg_base + (size_t) s * lw.nb1[0];
                        const uint8_t * wu = wu_base + (size_t) s * lw.nb1[1];
#if defined(__x86_64__) || defined(_M_X64)
                        if (s + 1 < seg_len) {
                            const uint8_t * wg_n = wg + lw.nb1[0];
                            const uint8_t * wu_n = wu + lw.nb1[1];
                            _mm_prefetch((const char *) wg_n, _MM_HINT_T0);
                            if (lw.nb1[0] > 256) _mm_prefetch((const char *) (wg_n + 256), _MM_HINT_T0);
                            if (lw.nb1[0] > 512) _mm_prefetch((const char *) (wg_n + 512), _MM_HINT_T0);
                            _mm_prefetch((const char *) wu_n, _MM_HINT_T0);
                            if (lw.nb1[1] > 256) _mm_prefetch((const char *) (wu_n + 256), _MM_HINT_T0);
                            if (lw.nb1[1] > 512) _mm_prefetch((const char *) (wu_n + 512), _MM_HINT_T0);
                        }
#endif
                        float gs[QWEN4_MOE_DEV_MAX_ROWS];
                        float ups[QWEN4_MOE_DEV_MAX_ROWS];
                        eval_vdot_multi(lw, 0, n_embd, wg, ys, k, gs);
                        eval_vdot_multi(lw, 1, n_embd, wu, ys, k, ups);
                        for (int t = 0; t < k; ++t) {
                            const float g = gs[t];
                            hidden[ois[t]][r] = (g / (1.0f + std::exp(-g))) * ups[t];
                        }
                    }
                    // Last thread to finish expert u immediately quantizes its q_hid[oi] (eliminates phase 3 barrier!)
                    if (exp_rem[u].fetch_sub(seg_len, std::memory_order_acq_rel) == seg_len) {
                        for (int t = 0; t < k; ++t) {
                            const int oi = ois[t];
                            lw.qfn[2](hidden[oi], q_hid[oi], n_ff);
                        }
                    }
                    pos = seg_end;
                }
            }
        } else if (job_phase == 2) {
            const int total = nu * job_n_embd;
            const int n_embd = job_n_embd;
            const int n_ff   = job_n_ff;
            float * cpu_out = shared->layers[job_il].cpu_out;
            const int tail_at = (total * 2) / 3;
            const int big_chunk = is_pcore ? 32 : 16;
            alignas(64) float local_out[QWEN4_MOE_DEV_MAX_ROWS][32];
            for (;;) {
                const int cur = next_item.load(std::memory_order_relaxed);
                if (cur >= total) {
                    break;
                }
                const int chunk = (cur < tail_at) ? big_chunk : 8;
                const int r0 = next_item.fetch_add(chunk, std::memory_order_relaxed);
                if (r0 >= total) {
                    break;
                }
                const int r1 = (r0 + chunk < total) ? (r0 + chunk) : total;
                int pos = r0;
                while (pos < r1) {
                    const int u = pos / n_embd;
                    const int r_start = pos % n_embd;
                    const int seg_end = std::min(r1, (u + 1) * n_embd);
                    const int seg_len = seg_end - pos;
                    const int e = job_exp[u];
                    const uint32_t mask = job_mask[u];
                    const void * ys[QWEN4_MOE_DEV_MAX_ROWS];
                    int ois[QWEN4_MOE_DEV_MAX_ROWS];
                    int k = 0;
                    for (uint32_t m = mask; m; m &= m - 1) {
                        const int rr = __builtin_ctz(m);
                        const int oi = job_out[u][rr];
                        ys[k]  = q_hid[oi];
                        ois[k] = oi;
                        ++k;
                    }
                    const uint8_t * wd_base = lw.data[2] + (size_t) e * lw.nb2[2] + (size_t) r_start * lw.nb1[2];
                    for (int s = 0; s < seg_len; ++s) {
                        const uint8_t * wd = wd_base + (size_t) s * lw.nb1[2];
#if defined(__x86_64__) || defined(_M_X64)
                        if (s + 2 < seg_len) {
                            const uint8_t * wd_n = wd + 2 * lw.nb1[2];
                            _mm_prefetch((const char *) wd_n, _MM_HINT_T0);
                            if (lw.nb1[2] > 256) _mm_prefetch((const char *) (wd_n + 256), _MM_HINT_T0);
                        }
#endif
                        float vals[QWEN4_MOE_DEV_MAX_ROWS];
                        eval_vdot_multi(lw, 2, n_ff, wd, ys, k, vals);
                        for (int t = 0; t < k; ++t) {
                            local_out[t][s] = vals[t];
                        }
                    }
                    // Burst contiguous memcpy to coherent mapped cpu_out (eliminates scattered 4B WC/UC writes)
                    for (int t = 0; t < k; ++t) {
                        std::memcpy(&cpu_out[(size_t) ois[t] * n_embd + r_start], local_out[t], (size_t) seg_len * sizeof(float));
                    }
                    pos = seg_end;
                }
            }
        }
    }

    void helper_loop(int wid) {
        const bool is_pcore = pin_and_classify_thread(wid);
        uint64_t seen = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g != seen) {
                seen = g;
                run_slice(is_pcore);
                phase_done.fetch_add(1, std::memory_order_acq_rel);
                continue;
            }
            if (!active.load(std::memory_order_acquire) && !in_flight.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this, seen]() {
                    return job_gen.load(std::memory_order_seq_cst) != seen ||
                           active.load(std::memory_order_seq_cst) ||
                           in_flight.load(std::memory_order_seq_cst) ||
                           stop.load(std::memory_order_acquire);
                });
                continue;
            }
            qwen4_cpu_pause();
        }
    }

    void dispatch_phase(int phase, bool is_pcore) {
        job_phase = phase;
        next_item.store(0, std::memory_order_relaxed);
        phase_done.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_seq_cst);
        if (n_workers > 1 && !active.load(std::memory_order_seq_cst) && !in_flight.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
        run_slice(is_pcore);
        if (n_workers > 1) {
            const int need = n_workers - 1;
            while (phase_done.load(std::memory_order_acquire) < need) {
                if (stop.load(std::memory_order_acquire)) {
                    return;
                }
                qwen4_cpu_pause();
            }
        }
    }

    void dispatcher_loop() {
        const bool is_pcore = pin_and_classify_thread(0);
        int cursor = 0;
        auto last_work = std::chrono::steady_clock::now();
        uint32_t idle_spins = 0;

        while (!stop.load(std::memory_order_acquire)) {
            if (!active.load(std::memory_order_acquire) && !in_flight.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this]() {
                    return active.load(std::memory_order_acquire) ||
                           in_flight.load(std::memory_order_acquire) ||
                           stop.load(std::memory_order_acquire);
                });
                if (stop.load(std::memory_order_acquire)) {
                    break;
                }
                last_work = std::chrono::steady_clock::now();
                idle_spins = 0;
            }

            int found_il = -1;
            uint64_t found_seq = 0;
            for (int off = 0; off < n_layers; ++off) {
                const int il = (cursor + off) % n_layers;
                const uint64_t req = __atomic_load_n(&shared->req_seqs[il], __ATOMIC_ACQUIRE);
                if (req != last_req[il]) {
                    found_il  = il;
                    found_seq = req;
                    cursor = (il + 1) % n_layers;
                    break;
                }
            }

            if (found_il < 0) {
                qwen4_cpu_pause();
                if ((++idle_spins & 0x3fffu) == 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (in_flight.load(std::memory_order_seq_cst)) {
                        last_work = now;
                    } else if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_work).count() > 50) {
                        std::lock_guard<std::mutex> lk(mu);
                        if (!in_flight.load(std::memory_order_seq_cst)) {
                            active.store(false, std::memory_order_seq_cst);
                        }
                    }
                }
                continue;
            }

            if (found_il >= 0 && trace && (found_il == 0 || found_il == 39)) {
                fprintf(stderr, "[dev-route] cpu got il=%d seq=%llu nu=%u\n",
                    found_il, (unsigned long long) found_seq, (unsigned) shared->layers[found_il].n_unique_miss);
            }
            idle_spins = 0;
            auto & slot = shared->layers[found_il];
            const auto & lw = layers[found_il];
            const int raw_nu = (int) std::min<uint32_t>((uint32_t) slot.n_unique_miss, (uint32_t) QWEN4_MOE_DEV_MAX_SLOTS);

            if (raw_nu > 0 && lw.valid) {
                const int nr = (int) std::min<uint32_t>((uint32_t) slot.n_rows, (uint32_t) QWEN4_MOE_DEV_MAX_ROWS);
                const uint32_t row_valid_mask = nr >= 32 ? ~0u : (nr > 0 ? ((1u << nr) - 1u) : 0u);
                int nu = 0;
                uint32_t union_mask = 0;
                for (int u = 0; u < raw_nu; ++u) {
                    const int32_t exp = slot.miss_expert[u];
                    const uint32_t raw_mask = slot.miss_row_mask[u] & row_valid_mask;
                    if (exp < 0 || exp >= lw.n_expert || raw_mask == 0) {
                        continue;
                    }
                    uint32_t valid_mask = 0;
                    for (uint32_t m = raw_mask; m; m &= m - 1) {
                        const int rr = __builtin_ctz(m);
                        const int32_t oi = slot.miss_out_idx[u][rr];
                        if (oi >= 0 && oi < QWEN4_MOE_DEV_MAX_SLOTS) {
                            job_out[nu][rr] = oi;
                            valid_mask |= (1u << rr);
                        }
                    }
                    if (valid_mask == 0) {
                        continue;
                    }
                    job_exp[nu]  = exp;
                    job_mask[nu] = valid_mask;
                    exp_rem[nu].store(lw.n_ff, std::memory_order_relaxed);
                    union_mask  |= valid_mask;
                    ++nu;
                }
                if (nu > 0) {
                    job_il       = found_il;
                    job_n_unique = nu;
                    job_n_embd   = lw.n_embd;
                    job_n_ff     = lw.n_ff;

                    alignas(64) float act_tmp[QWEN4_MOE_DEV_MAX_EMBD];
                    for (uint32_t m = union_mask; m; m &= m - 1) {
                        const int rr = __builtin_ctz(m);
                        std::memcpy(act_tmp, slot.act + (size_t) rr * lw.n_embd, (size_t) lw.n_embd * sizeof(float));
                        lw.qfn[0](act_tmp, q_act[rr], lw.n_embd);
                    }

                    dispatch_phase(1, is_pcore);
                    if (stop.load(std::memory_order_acquire)) {
                        break;
                    }
                    dispatch_phase(2, is_pcore);
                    if (stop.load(std::memory_order_acquire)) {
                        break;
                    }

                    stat_jobs.fetch_add(1, std::memory_order_relaxed);
                    stat_unique_experts.fetch_add((uint64_t) nu, std::memory_order_relaxed);
                }
            }

            __atomic_store_n(&slot.done_seq, found_seq, __ATOMIC_RELEASE);
            last_req[found_il] = found_seq;
            last_work = std::chrono::steady_clock::now();
        }
        if (shared != nullptr) {
            __atomic_store_n(&shared->abort_flag, 1u, __ATOMIC_RELEASE);
        }
    }
};

} // namespace
