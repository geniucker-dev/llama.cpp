// Persistent mapped-memory CPU miss worker pool for llama_moe_cache (included inside llama-moe-cache.cpp).
#include "moe-dev-route-abi.h"
#include "ggml-cpu.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <dlfcn.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

static inline void qwen4_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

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
    ggml_vec_dot_t  vdot[3] = {};
    ggml_from_float_t qfn[3] = {};
    size_t          qrow_bytes[3] = {};
};

struct qwen4_moe_dev_cpu_pool {
    using traits_cpu_fn_t = const ggml_type_traits_cpu * (*)(enum ggml_type);

    static constexpr int MAX_WORKERS = 16;
    static constexpr int MAX_FF      = 1024;
    static constexpr size_t MAX_QROW = 8192; // plenty for 2048 floats in Q8_K (~2336 B) or F32 (8192 B)
    static constexpr size_t MAX_QHID = 2048; // plenty for <=1024 floats in Q8_K (~1168 B)

    qwen4_moe_dev_shared * shared = nullptr;
    int n_layers = 0;
    int n_workers = 12;
    qwen4_dev_layer_weights layers[QWEN4_MOE_DEV_MAX_LAYERS];
    uint32_t last_req[QWEN4_MOE_DEV_MAX_LAYERS] = {};

    // Current job state shared between dispatcher (worker 0) and helpers (workers 1..W-1)
    int32_t  job_il       = 0;
    int32_t  job_n_unique = 0;
    int32_t  job_n_embd   = 0;
    int32_t  job_n_ff     = 0;
    int32_t  job_phase    = 0; // 1 = gate+up+swiglu, 2 = down, 3 = parallel q_hid quant
    int32_t  job_n_out    = 0;
    int32_t  job_oi_list[QWEN4_MOE_DEV_MAX_SLOTS] = {};
    int32_t  job_exp[QWEN4_MOE_DEV_MAX_SLOTS] = {};
    uint32_t job_mask[QWEN4_MOE_DEV_MAX_SLOTS] = {};
    int32_t  job_out[QWEN4_MOE_DEV_MAX_SLOTS][QWEN4_MOE_DEV_MAX_ROWS] = {};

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

        int req_threads = 12;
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
        n_workers = req_threads;
        return true;
    }

    bool bind_layer(int il, const ggml_tensor * w_gate, const ggml_tensor * w_up, const ggml_tensor * w_down) {
        if (!get_traits_cpu || il < 0 || il >= n_layers || !w_gate || !w_up || !w_down) {
            return false;
        }
        const ggml_tensor * ws[3] = { w_gate, w_up, w_down };
        qwen4_dev_layer_weights lw{};
        lw.n_embd   = (int32_t) w_gate->ne[0];
        lw.n_ff     = (int32_t) w_gate->ne[1];
        lw.n_expert = (int32_t) w_gate->ne[2];
        if (lw.n_embd <= 0 || lw.n_embd > QWEN4_MOE_DEV_MAX_EMBD || lw.n_ff <= 0 || lw.n_ff > MAX_FF) {
            return false;
        }
        if (w_up->ne[0] != lw.n_embd || w_up->ne[1] != lw.n_ff || w_down->ne[0] != lw.n_ff || w_down->ne[1] != lw.n_embd) {
            return false;
        }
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
            if (qbytes > MAX_QROW || !ws[p]->data) {
                return false;
            }
            lw.data[p]       = static_cast<const uint8_t *>(ws[p]->data);
            lw.nb1[p]        = ws[p]->nb[1];
            lw.nb2[p]        = ws[p]->nb[2];
            lw.type[p]       = ws[p]->type;
            lw.vdot[p]       = ct->vec_dot;
            lw.qfn[p]        = qt->from_float;
            lw.qrow_bytes[p] = qbytes;
        }
        lw.valid = true;
        layers[il] = lw;
        return true;
    }

    void pin_thread(int wid) const {
        // i5-13500 topology (20 logical CPUs): leave P-core 0 (0,1) free for main thread (sampler/HIP/draft).
        // Pin workers to P-cores 1..5 (2,4,6,8,10) + E-cores (12..19).
        static constexpr int kCoreOrder[16] = { 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 3, 5, 7 };
        const int hw = (int) std::thread::hardware_concurrency();
        if (hw >= 16 && wid < 16) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(kCoreOrder[wid], &set);
            (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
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
            {
                std::lock_guard<std::mutex> lk(mu);
                active.store(true, std::memory_order_seq_cst);
            }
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

    void shutdown() {
        if (threads.empty()) {
            return;
        }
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

    ~qwen4_moe_dev_cpu_pool() {
        shutdown();
    }

    void run_slice(int wid) {
        const auto & lw = layers[job_il];
        const int nu = job_n_unique;
        const bool is_pcore = (wid < 5);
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
                for (int item = r0; item < r1; ++item) {
                    const int u = item / n_ff;
                    const int r = item % n_ff;
                    const int e = job_exp[u];
                    const uint32_t mask = job_mask[u];
                    const uint8_t * wg = lw.data[0] + (size_t) e * lw.nb2[0] + (size_t) r * lw.nb1[0];
                    const uint8_t * wu = lw.data[1] + (size_t) e * lw.nb2[1] + (size_t) r * lw.nb1[1];
#if defined(__x86_64__) || defined(_M_X64)
                    if (item + 1 < r1 && r + 1 < n_ff) {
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
                    for (uint32_t m = mask; m; m &= m - 1) {
                        const int rr = __builtin_ctz(m);
                        float g = 0.0f, up = 0.0f;
                        lw.vdot[0](n_embd, &g,  0, wg, 0, q_act[rr], 0, 1);
                        lw.vdot[1](n_embd, &up, 0, wu, 0, q_act[rr], 0, 1);
                        hidden[job_out[u][rr]][r] = (g / (1.0f + std::exp(-g))) * up;
                    }
                }
            }
        } else if (job_phase == 3) {
            const int n_out = job_n_out;
            const int n_ff  = job_n_ff;
            for (;;) {
                const int idx = next_item.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_out) {
                    break;
                }
                const int oi = job_oi_list[idx];
                lw.qfn[2](hidden[oi], q_hid[oi], n_ff);
            }
        } else if (job_phase == 2) {
            const int total = nu * job_n_embd;
            const int n_embd = job_n_embd;
            const int n_ff   = job_n_ff;
            float * cpu_out = shared->layers[job_il].cpu_out;
            const int tail_at = (total * 2) / 3;
            const int big_chunk = is_pcore ? 32 : 16;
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
                for (int item = r0; item < r1; ++item) {
                    const int u = item / n_embd;
                    const int r = item % n_embd;
                    const int e = job_exp[u];
                    const uint32_t mask = job_mask[u];
                    const uint8_t * wd = lw.data[2] + (size_t) e * lw.nb2[2] + (size_t) r * lw.nb1[2];
#if defined(__x86_64__) || defined(_M_X64)
                    if (item + 2 < r1 && r + 2 < n_embd) {
                        const uint8_t * wd_n = wd + 2 * lw.nb1[2];
                        _mm_prefetch((const char *) wd_n, _MM_HINT_T0);
                        if (lw.nb1[2] > 256) _mm_prefetch((const char *) (wd_n + 256), _MM_HINT_T0);
                    }
#endif
                    for (uint32_t m = mask; m; m &= m - 1) {
                        const int rr = __builtin_ctz(m);
                        float val = 0.0f;
                        const int oi = job_out[u][rr];
                        lw.vdot[2](n_ff, &val, 0, wd, 0, q_hid[oi], 0, 1);
                        cpu_out[(size_t) oi * n_embd + r] = val;
                    }
                }
            }
        }
    }

    void helper_loop(int wid) {
        pin_thread(wid);
        uint64_t seen = 0;
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g != seen) {
                seen = g;
                run_slice(wid);
                phase_done.fetch_add(1, std::memory_order_acq_rel);
                continue;
            }
            if (!active.load(std::memory_order_acquire) && !in_flight.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this, seen]() {
                    return job_gen.load(std::memory_order_acquire) != seen ||
                           active.load(std::memory_order_acquire) ||
                           in_flight.load(std::memory_order_acquire) ||
                           stop.load(std::memory_order_acquire);
                });
                continue;
            }
            qwen4_cpu_pause();
        }
    }

    void dispatch_phase(int phase) {
        job_phase = phase;
        next_item.store(0, std::memory_order_relaxed);
        phase_done.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);
        run_slice(0);
        if (n_workers > 1) {
            const int need = n_workers - 1;
            while (phase_done.load(std::memory_order_acquire) < need) {
                qwen4_cpu_pause();
            }
        }
    }

    void dispatcher_loop() {
        pin_thread(0);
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
            uint32_t found_seq = 0;
            for (int off = 0; off < n_layers; ++off) {
                const int il = (cursor + off) % n_layers;
                const uint32_t req = __atomic_load_n(&shared->req_seqs[il], __ATOMIC_ACQUIRE);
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
                fprintf(stderr, "[dev-route] cpu got il=%d seq=%u nu=%u\n",
                    found_il, found_seq, (unsigned) shared->layers[found_il].n_unique_miss);
            }
            idle_spins = 0;
            auto & slot = shared->layers[found_il];
            const auto & lw = layers[found_il];
            const int nu = (int) slot.n_unique_miss;

            if (nu > 0 && lw.valid) {
                job_il       = found_il;
                job_n_unique = nu;
                job_n_embd   = lw.n_embd;
                job_n_ff     = lw.n_ff;

                uint32_t union_mask = 0;
                int n_out_cnt = 0;
                const int nr = std::min((int) slot.n_rows, QWEN4_MOE_DEV_MAX_ROWS);
                for (int u = 0; u < nu; ++u) {
                    job_exp[u]    = slot.miss_expert[u];
                    job_mask[u]   = slot.miss_row_mask[u];
                    for (int rr = 0; rr < nr; ++rr) {
                        job_out[u][rr] = slot.miss_out_idx[u][rr];
                    }
                    for (uint32_t m = job_mask[u]; m; m &= m - 1) {
                        const int rr = __builtin_ctz(m);
                        if (n_out_cnt < QWEN4_MOE_DEV_MAX_SLOTS) {
                            job_oi_list[n_out_cnt++] = job_out[u][rr];
                        }
                    }
                    union_mask   |= job_mask[u];
                }
                job_n_out = n_out_cnt;
                for (uint32_t m = union_mask; m; m &= m - 1) {
                    const int rr = __builtin_ctz(m);
                    lw.qfn[0](slot.act + (size_t) rr * lw.n_embd, q_act[rr], lw.n_embd);
                }

                dispatch_phase(1);

                if (job_n_out >= 3 && n_workers > 1) {
                    dispatch_phase(3);
                } else {
                    for (int idx = 0; idx < job_n_out; ++idx) {
                        const int oi = job_oi_list[idx];
                        lw.qfn[2](hidden[oi], q_hid[oi], lw.n_ff);
                    }
                }

                dispatch_phase(2);

                stat_jobs.fetch_add(1, std::memory_order_relaxed);
                stat_unique_experts.fetch_add((uint64_t) nu, std::memory_order_relaxed);
            }

            __atomic_store_n(&slot.done_seq, found_seq, __ATOMIC_RELEASE);
            last_req[found_il] = found_seq;
            last_work = std::chrono::steady_clock::now();
        }
    }
};

} // namespace
