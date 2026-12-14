#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-sched-expert-prefetch.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <fstream>
#include "moe-dev-route-cpu.inc"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__) && TARGET_OS_IOS
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key] * decay(clock[il] - last_use[key]);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool hot_admission = false,
            std::vector<int32_t> * evicted_layers = nullptr) {
        fills.clear();
        cpu.clear();
        if (evicted_layers != nullptr) {
            evicted_layers->clear();
        }
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        uniq.reserve(n_ids);
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }
        // Pre-reserve all temporary and output buffers before mutating CRF / LRU / slot_map state.
        misses.clear();
        misses.reserve(uniq.size());
        token_zero.reserve((size_t) n_tokens);
        cpu.reserve(uniq.size());
        fills.reserve(uniq.size());
        if (evicted_layers != nullptr) {
            evicted_layers->reserve(uniq.size());
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        int32_t admission_slot = -1;
        if (hot_admission && n_tokens == 1 && n_used == 8 && n_zero >= n_used) {
            // Pay for an upload only when the current expert has demonstrated reuse.
            // All decisions depend only on selections observed through this step.
            n_c = misses.size();
            if (!misses.empty() && (clock[il] + il) % 4 == 0) {
                float best = 0.0f;
                for (int32_t e : misses) {
                    best = std::max(best, crf[make_key(il, e)]);
                }
                if (best >= 1.95f) {
                    if (n_filled < n_slots) {
                        admission_slot = victim(il);
                    } else {
                        float coldest = best - 1.0f;
                        for (int32_t slot = 0; slot < n_slots; ++slot) {
                            const int32_t key = key_of[slot];
                            if (is_selected(il, key)) {
                                continue;
                            }
                            const float score = decayed_crf(key_layer(key), key);
                            if (score <= coldest) {
                                coldest = score;
                                admission_slot = slot;
                            }
                        }
                    }
                    if (admission_slot >= 0) {
                        // The stock CPU-miss sort retains the highest-frequency miss for upload.
                        --n_c;
                    }
                }
            }
        }
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            cpu.reserve(n_c);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        fills.reserve(misses.size());
        if (evicted_layers != nullptr) {
            evicted_layers->reserve(misses.size());
        }
        for (int32_t e : misses) {
            const int32_t s = admission_slot >= 0 ? admission_slot : victim(il);
            if (key_of[s] >= 0) {
                const int32_t ev_il = key_layer(key_of[s]);
                slot_map[ev_il][key_expert(key_of[s])] = empty;
                if (evicted_layers != nullptr && ev_il != il &&
                        std::find(evicted_layers->begin(), evicted_layers->end(), ev_il) == evicted_layers->end()) {
                    evicted_layers->push_back(ev_il);
                }
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__) && TARGET_OS_IOS
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__) && TARGET_OS_IOS
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__) && TARGET_OS_IOS
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads; prepare pieces/state before dispatching any work
        // so an allocation failure cleanly falls back to mmap uploads without leaving partial state.
        bool direct_ready = true;
        try {
            pieces.clear();
            for (const range & r : ranges) {
                const file * f = find(r.src, r.size);
                if (f == nullptr) {
                    continue;
                }
                for (size_t done = 0; done < r.size; ) {
                    const size_t offs   = (r.src - f->addr) + done;
                    const size_t skew   = offs & (f->align - 1);
                    const size_t n      = std::min(r.size - done, slot_size - skew);
                    const size_t n_read = GGML_PAD(skew + n, f->align);
                    const size_t start  = offs - skew;
                    pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                    done += n;
                }
            }
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        } catch (const std::bad_alloc &) {
            pieces.clear();
            direct_ready = false;
        }
        if (!direct_ready) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        for (const range & r : ranges) {
            if (find(r.src, r.size) == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        bool read_failed = false;
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    ok = false;
                    read_failed = true;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
        if (read_failed) {
            LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
        }
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

static bool qwen4_expert_ids_prefetch_requested(bool verify) {
    static const bool reuse_prefetch = [] {
        const char * env = std::getenv("GGML_SCHED_QWEN4_MOE_PREFETCH_IDS");
        return env && std::strcmp(env, "1") == 0;
    }();
    static const bool verify_prefetch = [] {
        const char * env = std::getenv("GGML_SCHED_QWEN4_MOE_PREFETCH_VERIFY");
        return env && std::strcmp(env, "1") == 0;
    }();
    return verify ? verify_prefetch : reuse_prefetch;
}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map    = nullptr; // I32 [1, n_expert] in host memory, if cpu_share > 0
        ggml_tensor * d_slot_map = nullptr; // I32 [1, n_expert] in device memory for dev-route
        bool          dev_bound  = false;
        qwen4_moe_dev_layer_gpu_desc dev_desc = {};
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;
    static constexpr size_t fill_q4_bytes = 589824;
    static constexpr size_t fill_q6_bytes = 860160;
    static constexpr size_t fill_map_bytes = 256 * sizeof(int32_t);
    static constexpr size_t fill_map_offset = 2 * fill_q4_bytes + fill_q6_bytes;
    static constexpr size_t fill_packet_bytes = fill_map_offset + fill_map_bytes;
    static_assert(fill_packet_bytes <= 2 * 1024 * 1024);

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t  n_expert_used;
    uint32_t n_layer_main = 0;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    size_t reused_prefetched_ids = 0;
    size_t fallback_prefetched_ids = 0;
    size_t divergent_prefetched_ids = 0;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    // The owning context drains its scheduler before destroying any buffers.
    // Each write here also follows the full synchronization that authorizes staged IDs.
    ggml_backend_buffer_ptr pinned_fill_packet;
    bool pinned_fill_enabled = false;
    bool pinned_fill_attempted = false;
    size_t pinned_fill_q4 = 0;
    size_t pinned_fill_q6 = 0;
    size_t pinned_fill_with_cpu = 0;

    struct dev_mapped_mem {
        qwen4_moe_dev_shared *  host          = nullptr;
        qwen4_moe_dev_shared *  dev           = nullptr;
        uint64_t *              d_miss_seqs   = nullptr;
        uint32_t *              d_route_seqs  = nullptr;
        uint32_t *              d_last_n_miss = nullptr;
        size_t                  host_bytes    = 0;
        size_t                  dev_bytes     = 0;
        qwen4_moe_dev_free_v2_t free_fn       = nullptr;

        dev_mapped_mem() = default;
        dev_mapped_mem(const dev_mapped_mem &) = delete;
        dev_mapped_mem & operator=(const dev_mapped_mem &) = delete;

        void reset() noexcept {
            if (free_fn && (host || d_miss_seqs || d_route_seqs || d_last_n_miss)) {
                free_fn(host, d_miss_seqs, d_route_seqs, d_last_n_miss);
            }
            host          = nullptr;
            dev           = nullptr;
            d_miss_seqs   = nullptr;
            d_route_seqs  = nullptr;
            d_last_n_miss = nullptr;
            host_bytes    = 0;
            dev_bytes     = 0;
            free_fn       = nullptr;
        }

        ~dev_mapped_mem() {
            reset();
        }
    };

    struct dev_staged_layer {
        int32_t il     = -1;
        int32_t n_rows = 0;
        int32_t ids[QWEN4_MOE_DEV_MAX_SLOTS]    = {};
        uint8_t is_hit[QWEN4_MOE_DEV_MAX_SLOTS] = {};
    };

    struct dev_swap_cand {
        float   score;
        int32_t il;
        int32_t e;
    };

    struct dev_swap_vic {
        float   score;
        int32_t s;
    };

    struct dev_planned_swap {
        size_t  ig;
        int32_t slot;
        int32_t old_il;
        int32_t old_e;
        int32_t new_il;
        int32_t new_e;
        bool    staged;
        float   cand_score;
        float   gain_ratio;
    };

    struct file_closer {
        void operator()(FILE * f) const noexcept {
            if (f) {
                std::fclose(f);
            }
        }
    };

    static constexpr size_t dev_dma_stride           = 2 * 1024 * 1024 + 4096;
    static constexpr size_t dev_dma_map_stride       = 256 * sizeof(int32_t);
    static constexpr size_t dev_dma_map_bytes        = (size_t) QWEN4_MOE_DEV_MAX_LAYERS * dev_dma_map_stride;
    static constexpr size_t dev_dma_slots_initial    = 8;
    static constexpr size_t dev_dma_slots_concurrent = 64;

    bool     hot_admission = false;
    bool     dev_route_enabled = false;
    // Declared before dev_cpu_pool so worker threads always join before mapped host memory is freed.
    dev_mapped_mem          dev_mem;
    qwen4_moe_dev_cpu_pool  dev_cpu_pool;
    uint32_t dev_last_route_seq[QWEN4_MOE_DEV_MAX_LAYERS] = {};
    std::vector<std::vector<float>> dev_score; // [n_layer][n_expert]
    std::vector<std::vector<uint8_t>> dev_recent_miss; // [n_layer][n_expert]
    std::vector<dev_staged_layer> dev_staged;
    std::vector<uint8_t> dev_dirty;
    std::vector<int32_t> evicted_layers;
    // Pre-reserved swap scratch buffers so dev_post_sync() never allocates after warm fills.
    std::vector<dev_swap_cand>    dev_swap_cands;
    std::vector<dev_swap_cand>    dev_swap_deferred;
    std::vector<dev_swap_vic>     dev_swap_vics;
    std::vector<dev_planned_swap> dev_swap_planned;
    std::vector<size_t>           dev_full_groups;
    ggml_backend_buffer_ptr dev_dma_buf;
    size_t   dev_dma_slots = 0;
    bool     dev_dma_expand_attempted = false;
    size_t   dev_step_count = 0;
    size_t   dev_win_hits = 0;
    size_t   dev_win_misses = 0;
    bool     dev_step_multi_seq = false;
    bool     dev_c1_swap_deferred = false;
    size_t   dev_last_swap_step = 0;
    size_t   dev_stat_hits = 0;
    size_t   dev_stat_misses = 0;
    size_t   dev_stat_zero_miss_layers = 0;
    size_t   dev_stat_total_layers = 0;
    size_t   dev_stat_fills = 0;
    size_t   dev_stat_swaps = 0;
    size_t   dev_stat_upload_bytes = 0;
    int      dev_swap_period = 24;
    int      dev_swap_cap = 6;
    int      dev_swap_adaptive_cap = 64;
    bool     dev_logged_active = false;
    bool     dev_step_pending = false;
    bool     dev_compute_dma_pending = false;
    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    std::unique_ptr<FILE, file_closer> trace;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), n_layer_main(model.hparams.n_layer()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        const char * opt = getenv("MI50_QWEN4_MOE_HOT_ADMISSION");
        hot_admission = opt && std::strcmp(opt, "1") == 0 && model.arch == LLM_ARCH_QWEN4EXP &&
                this->cpu_share == 1.0f && devices.size() == 1 &&
                std::strcmp(ggml_backend_name(devices.front().backend), "ROCm0") == 0 &&
                std::strstr(ggml_backend_dev_description(ggml_backend_get_device(devices.front().backend)), "MI50/MI60");
        const char * pinned_fill = std::getenv("MI50_QWEN4_MOE_PINNED_FILL");
        pinned_fill_enabled = !no_alloc && hot_admission && pinned_fill && std::strcmp(pinned_fill, "1") == 0;
        const char * dev_env = std::getenv("MI50_QWEN4_MOE_DEV_ROUTE");
        dev_route_enabled = !no_alloc && dev_env && std::strcmp(dev_env, "1") == 0 &&
                this->cpu_share > 0.0f && devices.size() == 1 &&
                model.layers.size() <= (size_t) QWEN4_MOE_DEV_MAX_LAYERS &&
                model.hparams.n_expert <= 256 &&
                std::strcmp(ggml_backend_name(devices.front().backend), "ROCm0") == 0;
        if (const char * sp = std::getenv("MI50_QWEN4_MOE_SWAP_PERIOD")) {
            const int v = std::atoi(sp); if (v >= 1 && v <= 64) dev_swap_period = v;
        }
        if (const char * sc = std::getenv("MI50_QWEN4_MOE_SWAP_CAP")) {
            const int v = std::atoi(sc); if (v >= 0 && v <= 512) dev_swap_cap = v;
        }
        if (const char * sac = std::getenv("MI50_QWEN4_MOE_SWAP_ADAPTIVE_CAP")) {
            const int v = std::atoi(sac); if (v >= 0 && v <= 512) dev_swap_adaptive_cap = v;
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            if (dev_route_enabled) {
                res += g.layers.size() * GGML_PAD((size_t) g.ref[0]->ne[2] * sizeof(int32_t), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace.reset(fopen(path, "wb"));
            if (!trace) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with a CPU share (the CPU needs the misses)
        // or Hadamard-folded experts, and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        const bool in_graph = n_zero == 0 && trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + (dev_route_enabled ? g.layers.size() : 0);
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                if (dev_route_enabled) {
                    l.d_slot_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.d_slot_map, "moe_cache.d_slot_map-%d", il);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
            if (dev_route_enabled) {
                ggml_backend_t gpu_be = devices.front().backend;
                ggml_backend_dev_t gpu_dev = ggml_backend_get_device(gpu_be);
                ggml_backend_reg_t gpu_reg = ggml_backend_dev_backend_reg(gpu_dev);
                auto alloc_fn = reinterpret_cast<qwen4_moe_dev_alloc_v2_t>(
                    ggml_backend_reg_get_proc_address(gpu_reg, "qwen4_moe_dev_alloc_v2"));
                auto free_fn = reinterpret_cast<qwen4_moe_dev_free_v2_t>(
                    ggml_backend_reg_get_proc_address(gpu_reg, "qwen4_moe_dev_free_v2"));
                void * h_ptr = nullptr;
                void * d_ptr = nullptr;
                uint64_t * d_miss_seqs = nullptr;
                uint32_t * d_route_seqs = nullptr;
                uint32_t * d_last_n_miss = nullptr;
                if (!alloc_fn || !free_fn ||
                        alloc_fn(0, sizeof(qwen4_moe_dev_shared), &h_ptr, &d_ptr,
                                 (int) model.layers.size(), &d_miss_seqs, &d_route_seqs, &d_last_n_miss) != 0) {
                    LLAMA_LOG_WARN("qwen4 dev-route: HIP mapped allocation unavailable, falling back to stock MoE cache\n");
                    dev_route_enabled = false;
                } else {
                    dev_mem.host          = static_cast<qwen4_moe_dev_shared *>(h_ptr);
                    dev_mem.dev           = static_cast<qwen4_moe_dev_shared *>(d_ptr);
                    dev_mem.d_miss_seqs   = d_miss_seqs;
                    dev_mem.d_route_seqs  = d_route_seqs;
                    dev_mem.d_last_n_miss = d_last_n_miss;
                    dev_mem.host_bytes    = sizeof(qwen4_moe_dev_shared);
                    dev_mem.dev_bytes     = model.layers.size() * (sizeof(uint64_t) + 2 * sizeof(uint32_t));
                    dev_mem.free_fn       = free_fn;
                    if (!dev_cpu_pool.init(dev_mem.host, (int) model.layers.size())) {
                        LLAMA_LOG_WARN("qwen4 dev-route: CPU traits unavailable, disabling dev-route\n");
                        dev_route_enabled = false;
                        dev_cpu_pool.shutdown();
                        dev_mem.reset();
                    } else {
                        dev_score.resize(model.layers.size());
                        dev_recent_miss.resize(model.layers.size());
                        dev_dirty.assign(model.layers.size(), 0);
                        evicted_layers.reserve(model.layers.size());
                        int n_bound = 0;
                        for (group & g : groups) {
                            const bool group_has_scales = g.n_scalar > 0 ||
                                std::any_of(g.scale_rows.begin(), g.scale_rows.end(),
                                            [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; });
                            for (int32_t il : g.layers) {
                                layer & l = layers[il];
                                if (l.d_slot_map) {
                                    ggml_backend_tensor_set(l.d_slot_map, l.slot_map->data, 0, ggml_nbytes(l.d_slot_map));
                                }
                                if (g.lru.n_expert > 0) {
                                    dev_score[il].assign((size_t) g.lru.n_expert, 0.0f);
                                    dev_recent_miss[il].assign((size_t) g.lru.n_expert, 0);
                                }
                                if (!group_has_scales && l.d_slot_map != nullptr &&
                                        g.lru.n_expert > 0 && g.lru.n_expert <= 256 &&
                                        l.experts.size() == 3 &&
                                        l.experts[0] == model.layers[il].ffn_gate_exps &&
                                        l.experts[1] == model.layers[il].ffn_up_exps &&
                                        l.experts[2] == model.layers[il].ffn_down_exps &&
                                        l.experts[0]->ne[2] == g.lru.n_expert &&
                                        dev_cpu_pool.bind_layer(il, l.experts[0], l.experts[1], l.experts[2])) {
                                    l.dev_bound = true;
                                    l.dev_desc.d_miss_seq    = dev_mem.d_miss_seqs + il;
                                    l.dev_desc.d_route_seq   = dev_mem.d_route_seqs + il;
                                    l.dev_desc.d_last_n_miss = dev_mem.d_last_n_miss + il;
                                    l.dev_desc.d_shared      = dev_mem.dev;
                                    l.dev_desc.layer_idx     = il;
                                    l.dev_desc.n_slots       = g.n_slots;
                                    l.dev_desc.n_zero        = n_zero;
                                    l.dev_desc.n_expert      = g.lru.n_expert;
                                    ++n_bound;
                                }
                            }
                        }
                        if (n_bound == 0) {
                            dev_route_enabled = false;
                            dev_cpu_pool.shutdown();
                            dev_mem.reset();
                        } else {
                            dev_staged.reserve((size_t) n_bound);
                            size_t max_group_cands = 0;
                            size_t total_cands     = 0;
                            size_t max_group_slots = 0;
                            size_t max_planned     = 0;
                            const size_t max_cap_per_group = (size_t) std::max(dev_swap_cap, dev_swap_adaptive_cap);
                            for (const group & g : groups) {
                                const size_t gc = g.layers.size() * (size_t) std::max<int32_t>(0, g.lru.n_expert);
                                max_group_cands = std::max(max_group_cands, gc);
                                total_cands    += gc;
                                max_group_slots = std::max(max_group_slots, (size_t) std::max<int32_t>(0, g.n_slots));
                                max_planned    += std::min<size_t>((size_t) std::max<int32_t>(0, g.n_slots), max_cap_per_group);
                            }
                            dev_swap_cands.reserve(max_group_cands);
                            dev_swap_deferred.reserve(total_cands);
                            dev_swap_vics.reserve(max_group_slots);
                            dev_swap_planned.reserve(max_planned);
                            dev_full_groups.reserve(groups.size());
                            // Allocate initial 8-slot pinned staging buffer (16 MiB) only if at least one bound layer fits
                            // in dev_dma_stride; expanded to 64 slots lazily on concurrent elevated swaps.
                            const bool any_stageable = std::any_of(layers.begin(), layers.end(),
                                [](const layer & l) { return l.dev_bound && dev_layer_uses_dma_staging(l); });
                            dev_dma_buf = any_stageable ? dev_alloc_dma_buf(gpu_dev, dev_dma_slots_initial) : nullptr;
                            dev_dma_slots = dev_dma_buf ? dev_dma_slots_initial : 0;
                            // Optional startup profile prefill (Strata STRP v1 or raw (u16 layer, u16 expert) pairs)
                            if (const char * prof_path = std::getenv("MI50_QWEN4_MOE_PROFILE"); prof_path && *prof_path) {
                                prefill_from_profile(prof_path);
                            }
                            dev_cpu_pool.start();
                            LLAMA_LOG_INFO("qwen4 dev-route initialized: bound_layers=%d cpu_workers=%d swap_period=%d swap_cap=%d\n",
                                           n_bound, dev_cpu_pool.n_workers, dev_swap_period, dev_swap_cap);
                        }
                    }
                }
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (!in_graph || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            device & d = devices[g.id];
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        FILE * f = trace.get();
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, f); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, f); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, f); };
        fwrite("MCT1", 1, 4, f);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        FILE * f = trace.get();
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, f);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
    }

    ~impl() {
        if (dev_step_pending || dev_compute_dma_pending) {
            dev_drain_gpu_and_cpu();
        }
        for (group & g : groups) {
            download(g);
        }
        dev_cpu_pool.shutdown();
        dev_mem.reset();
        log_stats();
        if (reused_prefetched_ids || fallback_prefetched_ids || divergent_prefetched_ids) {
            LLAMA_LOG_INFO("qwen4 expert ID prefetch reused=%zu fallback=%zu divergent=%zu\n",
                    reused_prefetched_ids, fallback_prefetched_ids, divergent_prefetched_ids);
        }
        trace.reset();
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), 4, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                if (ggml_backend_buffer_get_type(w->buffer) != buft_host ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    const uint8_t * stage_single_fill(ggml_backend_t backend, const layer & l, const group & g,
            const ggml_tensor * dst, bool & log_unavail) {
        if (fills.size() != 1 || l.experts.size() != 3 || g.banks.size() != 3 || g.scale_banks.size() != 3 ||
                l.slot_map->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_I32 ||
                ggml_nbytes(l.slot_map) != fill_map_bytes || ggml_nbytes(dst) != fill_map_bytes ||
                !ggml_is_contiguous(l.slot_map) || !ggml_is_contiguous(dst) || !l.slot_map->data) {
            return nullptr;
        }

        const auto fill = fills.front();
        if (fill.expert < 0 || fill.expert >= 256 || fill.slot < 0 || fill.slot >= g.n_slots) {
            return nullptr;
        }
        const bool q6 = l.experts[2]->type == GGML_TYPE_Q6_K;
        for (size_t ip = 0; ip < 3; ++ip) {
            const auto * w = l.experts[ip];
            const auto * bank = g.banks[ip];
            const auto kind = ip == 2 && q6 ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
            const size_t bytes = kind == GGML_TYPE_Q6_K ? fill_q6_bytes : fill_q4_bytes;
            if (w->type != kind || bank->type != kind || w->nb[2] != bytes || bank->nb[2] != bytes ||
                    w->ne[0] != (ip == 2 ? 512 : 2048) || w->ne[1] != (ip == 2 ? 2048 : 512) ||
                    w->ne[2] != 256 || w->ne[3] != 1 ||
                    !ggml_is_contiguous(w) || !w->buffer || !w->data ||
                    ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cpu_buffer_type() ||
                    std::any_of(g.scale_banks[ip].begin(), g.scale_banks[ip].end(),
                                [](const ggml_tensor * scale) { return scale != nullptr; })) {
                return nullptr;
            }
        }

        if (!pinned_fill_attempted) {
            pinned_fill_attempted = true;
            try {
                const auto host_type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
                if (host_type && std::strcmp(ggml_backend_buft_name(host_type), "ROCm_Host") == 0) {
                    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(host_type, fill_packet_bytes));
                    // ROCm may return a CPU buffer after a failed pin allocation.
                    if (buffer && ggml_backend_buffer_get_type(buffer.get()) == host_type &&
                            ggml_backend_buffer_get_size(buffer.get()) >= fill_packet_bytes &&
                            ggml_backend_buffer_get_base(buffer.get())) {
                        pinned_fill_packet = std::move(buffer);
                    }
                }
            } catch (const std::bad_alloc &) {
                pinned_fill_packet.reset();
            }
            if (!pinned_fill_packet) {
                log_unavail = true;
            }
        }
        if (!pinned_fill_packet) {
            return nullptr;
        }

        auto * dst_packet = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pinned_fill_packet.get()));
        size_t offset = 0;
        for (const auto * w : l.experts) {
            std::memcpy(dst_packet + offset, static_cast<const uint8_t *>(w->data) + fill.expert * w->nb[2], w->nb[2]);
            offset += w->nb[2];
        }
        std::memcpy(dst_packet + fill_map_offset, l.slot_map->data, fill_map_bytes);
        return dst_packet;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        if (dev_step_pending && backend == devices.front().backend) {
            // In a mixed small ubatch (both dev-route and copy() layers), drain and snapshot earlier
            // dev-route layers before g.lru.plan() mutates slot_maps, without committing feedback
            // until the ubatch completes; keep workers awake for any later dev-route layers.
            dev_drain_gpu_and_cpu();
            dev_capture_routes();
            dev_step_pending = true;
            dev_cpu_pool.begin_step();
        } else if (dev_compute_dma_pending && backend == devices.front().backend) {
            ggml_backend_synchronize(backend);
            dev_compute_dma_pending = false;
        }

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        const auto download = [&](int32_t * dst_ids) {
            ggml_backend_tensor_get_async(backend, sel, dst_ids, 0, ggml_nbytes(sel));
            ggml_backend_synchronize(backend);
        };
        const bool eligible = qwen4_expert_ids_prefetch_requested(false) && hot_admission && has_cpu && n_tokens == 1 && n_used == 8 &&
                g.lru.n_expert == 256;
        bool reused = eligible && ggml_backend_sched_take_prefetched_expert_ids(backend, graph, sel, ids.data());
        bool downloaded = false;
        if (reused) {
            // The top-8 source is the original router output, prior to masking.
            for (auto it_id = ids.begin(); it_id != ids.end(); ++it_id) {
                if (*it_id < 0 || *it_id >= 256 || std::find(ids.begin(), it_id, *it_id) != it_id) {
                    reused = false;
                    ++divergent_prefetched_ids;
                    break;
                }
            }
        }
        if (reused && qwen4_expert_ids_prefetch_requested(true)) {
            std::array<int32_t, 8> original;
            download(original.data());
            downloaded = true;
            if (!std::equal(ids.begin(), ids.end(), original.begin())) {
                std::copy(original.begin(), original.end(), ids.begin());
                reused = false;
                ++divergent_prefetched_ids;
            }
        }
        if (reused) {
            if (reused_prefetched_ids++ == 0) {
                LLAMA_LOG_INFO("qwen4 expert IDs reused synchronized scheduler prefetch\n");
            }
        } else {
            if (eligible) {
                ++fallback_prefetched_ids;
            }
            if (!downloaded) {
                download(ids.data());
            }
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // Pre-reserve all containers touched after g.lru.plan() so no std::bad_alloc can occur once
        // slot_map / key_of have been mutated.
        const size_t max_fills = std::min<size_t>(ids.size(), (size_t) std::max<int32_t>(0, g.n_slots));
        fills.reserve(max_fills);
        cpu.reserve(max_fills);
        if (has_cpu) {
            l.cpu_experts.reserve(max_fills);
        }
        if (dev_route_enabled) {
            evicted_layers.reserve(max_fills);
        }
        uploads.clear();
        if (reader) {
            uploads.reserve(max_fills * l.experts.size());
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit,
                has_cpu && hot_admission, dev_route_enabled ? &evicted_layers : nullptr)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        const bool log_hot_admission = hot_admission && has_cpu && n_tokens == 1 && n_used == 8 && (!fills.empty() || !cpu.empty());
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // The staged ID accessor succeeds only inside the already synchronized ROCm callback.
        bool log_pinned_unavail = false;
        const uint8_t * packet = pinned_fill_enabled && reused ? stage_single_fill(backend, l, g, dst, log_pinned_unavail) : nullptr;
        const uint8_t * staged_expert = packet;
        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                if (staged_expert) {
                    ggml_backend_tensor_set_async(backend, bank, staged_expert, fills[i].slot*expert_size, n*expert_size);
                } else {
                    const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                    if (use_reader) {
                        uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
            if (staged_expert) {
                staged_expert += expert_size;
            }
        }

        struct uploads_cleaner {
            std::vector<moe_cache_reader::range> & v;
            ~uploads_cleaner() { v.clear(); }
        } clear_uploads{ uploads };
        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // The GPU map has an independent snapshot in the packet. The CPU map still
        // uses its original buffer. The next eligible callback cannot repack until full sync.
        const void * map = packet ? packet + fill_map_offset : l.slot_map->data;
        ggml_backend_tensor_set_async(backend, dst, map, 0, ggml_nbytes(l.slot_map));
        if (dev_route_enabled) {
            if (l.dev_bound && l.d_slot_map) {
                ggml_backend_tensor_set_async(backend, l.d_slot_map, map, 0, ggml_nbytes(l.d_slot_map));
                if (!packet) {
                    dev_compute_dma_pending = true;
                }
            }
            // g.lru.plan() can evict experts belonging to other layers in the same group; upload only
            // the actually-evicted dev_bound layers' device slot maps on the same FIFO stream.
            for (int32_t gil : evicted_layers) {
                if (gil != il && gil >= 0 && (size_t) gil < layers.size() && layers[gil].dev_bound && layers[gil].d_slot_map) {
                    ggml_backend_tensor_set_async(backend, layers[gil].d_slot_map, layers[gil].slot_map->data, 0, ggml_nbytes(layers[gil].d_slot_map));
                    dev_compute_dma_pending = true;
                }
            }
        }
        bool log_pinned_active = false;
        if (packet) {
            log_pinned_active = (pinned_fill_q4 + pinned_fill_q6 == 0);
            pinned_fill_q4 += l.experts[2]->type == GGML_TYPE_Q4_K;
            pinned_fill_q6 += l.experts[2]->type == GGML_TYPE_Q6_K;
            pinned_fill_with_cpu += !cpu.empty();
        }
        if (log_hot_admission) {
            static const bool logged = [] {
                LLAMA_LOG_INFO("qwen4 online expert admission active\n");
                return true;
            }();
            GGML_UNUSED(logged);
        }
        if (log_pinned_unavail) {
            LLAMA_LOG_WARN("qwen4 pinned MoE fill unavailable, keeping original upload sources\n");
        }
        if (log_pinned_active) {
            LLAMA_LOG_INFO("qwen4 pinned MoE fill active (ROCm_Host, %zu bytes)\n", fill_packet_bytes);
        }

        return true;
    }


    static ggml_backend_buffer_ptr dev_alloc_dma_buf(ggml_backend_dev_t gpu_dev, size_t n_slots) noexcept {
        const auto host_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
        if (!host_buft || std::strcmp(ggml_backend_buft_name(host_buft), "ROCm_Host") != 0) {
            return nullptr;
        }
        // Layout: [n_slots expert staging packets] + [pinned d_slot_map staging area for up to QWEN4_MOE_DEV_MAX_LAYERS layers]
        // so async slot map H2D transfers never fall back to synchronous pageable hipMemcpyAsync on ROCm.
        const size_t bytes = n_slots * dev_dma_stride + dev_dma_map_bytes;
        try {
            ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(host_buft, bytes));
            // ROCm may fall back to an unpinned CPU buffer when host pinning fails; reject non-ROCm_Host buffers.
            if (!buf || ggml_backend_buffer_get_type(buf.get()) != host_buft ||
                    ggml_backend_buffer_get_size(buf.get()) < bytes ||
                    !ggml_backend_buffer_get_base(buf.get())) {
                return nullptr;
            }
            return buf;
        } catch (...) {
            return nullptr;
        }
    }

    static bool dev_layer_uses_dma_staging(const layer & l) noexcept {
        size_t total_expert_bytes = 0;
        for (const auto * w : l.experts) {
            total_expert_bytes += w->nb[2];
        }
        return total_expert_bytes <= dev_dma_stride;
    }

    void dev_upload_expert(ggml_backend_t backend, const layer & l, const group & g, int32_t expert, int32_t slot,
            size_t & dma_cursor, bool & any_dma) {
        uint8_t * stage_base = dev_dma_buf ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(dev_dma_buf.get())) : nullptr;
        if (stage_base && dev_layer_uses_dma_staging(l)) {
            if (dma_cursor >= dev_dma_slots) {
                ggml_backend_synchronize(backend);
                dma_cursor = 0;
            }
            uint8_t * pkt = stage_base + dma_cursor * dev_dma_stride;
            ++dma_cursor;
            size_t off = 0;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t nb = w->nb[2];
                std::memcpy(pkt + off, static_cast<const uint8_t *>(w->data) + (size_t) expert * nb, nb);
                ggml_backend_tensor_set_async(backend, bank, pkt + off, (size_t) slot * nb, nb);
                off += nb;
                dev_stat_upload_bytes += nb;
                any_dma = true;
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t nb = w->nb[2];
                ggml_backend_tensor_set_async(backend, bank, static_cast<const uint8_t *>(w->data) + (size_t) expert * nb, (size_t) slot * nb, nb);
                dev_stat_upload_bytes += nb;
                any_dma = true;
            }
        }
    }

    void prefill_from_profile(const char * path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            LLAMA_LOG_WARN("qwen4 dev-route: could not open profile %s\n", path);
            return;
        }
        std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<std::pair<int32_t, int32_t>> pairs;
        auto read_u16_le = [](const uint8_t * p) -> uint16_t {
            return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
        };
        auto read_u32_le = [](const uint8_t * p) -> uint32_t {
            return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
        };
        if (buf.size() >= 4 && std::memcmp(buf.data(), "STRP", 4) == 0) {
            // Strata STRP v1 header: magic[4], version(u32), n_layers(u32), n_expert(u32), slots(u32), n_ranked(u32),
            // followed by n_ranked little-endian (u16 layer, u16 expert) pairs.
            if (buf.size() < 24) {
                LLAMA_LOG_WARN("qwen4 dev-route: truncated STRP profile %s\n", path);
                return;
            }
            const uint32_t ver      = read_u32_le(buf.data() + 4);
            const uint32_t nl       = read_u32_le(buf.data() + 8);
            const uint32_t ne       = read_u32_le(buf.data() + 12);
            const uint32_t slots    = read_u32_le(buf.data() + 16);
            const uint32_t n_ranked = read_u32_le(buf.data() + 20);
            const bool nl_ok = nl > 0 && nl <= layers.size() && (nl == n_layer_main || nl == layers.size());
            if (ver != 1 || !nl_ok || ne == 0 || ne > 256 ||
                    n_ranked > slots || (buf.size() - 24) / 4 < (size_t) n_ranked) {
                LLAMA_LOG_WARN("qwen4 dev-route: invalid or incompatible STRP profile %s (ver=%u nl=%u ne=%u slots=%u n_ranked=%u)\n",
                               path, ver, nl, ne, slots, n_ranked);
                return;
            }
            bool ne_match = false;
            for (size_t il = 0; il < (size_t) nl; ++il) {
                if (layers[il].dev_bound && layers[il].ig >= 0) {
                    if (groups[layers[il].ig].lru.n_expert != (int32_t) ne) {
                        LLAMA_LOG_WARN("qwen4 dev-route: STRP profile %s expert count %u mismatches layer %zu (%d)\n",
                                       path, ne, il, groups[layers[il].ig].lru.n_expert);
                        return;
                    }
                    ne_match = true;
                }
            }
            if (!ne_match) {
                return;
            }
            pairs.reserve(n_ranked);
            for (uint32_t i = 0; i < n_ranked; ++i) {
                const uint8_t * p = buf.data() + 24 + (size_t) i * 4;
                const int32_t il = (int32_t) read_u16_le(p);
                const int32_t e  = (int32_t) read_u16_le(p + 2);
                if (il < 0 || (uint32_t) il >= nl || e < 0 || e >= (int32_t) ne) {
                    LLAMA_LOG_WARN("qwen4 dev-route: out-of-range STRP entry %u (%d, %d) in %s\n", i, il, e, path);
                    return;
                }
                pairs.emplace_back(il, e);
            }
        } else if (buf.size() >= 4 && buf.size() % 4 == 0) {
            // Simple raw (u16 layer, u16 expert) list
            const size_t n = buf.size() / 4;
            pairs.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const uint8_t * p = buf.data() + i * 4;
                const uint16_t il = read_u16_le(p);
                const uint16_t e  = read_u16_le(p + 2);
                if (il < layers.size()) {
                    pairs.emplace_back((int32_t) il, (int32_t) e);
                }
            }
        }
        if (pairs.empty()) {
            return;
        }
        ggml_backend_t backend = devices.front().backend;
        size_t dma_cursor = 0;
        bool any_dma = false;
        size_t filled = 0;
        std::fill(dev_dirty.begin(), dev_dirty.end(), 0);
        const float n_p = (float) pairs.size();
        for (size_t idx = 0; idx < pairs.size(); ++idx) {
            const int32_t il = pairs[idx].first;
            const int32_t e  = pairs[idx].second;
            layer & l = layers[il];
            if (l.ig < 0 || !l.dev_bound) {
                continue;
            }
            group & g = groups[l.ig];
            const int32_t n_exp = std::min<int32_t>(g.lru.n_expert, (int32_t) dev_score[il].size());
            if (e < 0 || e >= n_exp) {
                continue;
            }
            if (g.lru.n_filled >= g.n_slots) {
                continue;
            }
            if (g.lru.slot_map[il][e] >= 0 && g.lru.slot_map[il][e] < g.n_slots) {
                continue;
            }
            const int32_t s = g.lru.n_filled++;
            const int32_t key = g.lru.make_key(il, e);
            g.lru.slot_map[il][e] = s;
            g.lru.key_of[s] = key;
            g.lru.use(il, key);
            g.lru.move(s, g.lru.class_of(key));
            dev_score[il][e] = 2.0f * (1.0f - (float) idx / n_p);
            dev_upload_expert(backend, l, g, e, s, dma_cursor, any_dma);
            dev_dirty[il] = 1;
            ++filled;
        }
        bool any_dirty = false;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (dev_dirty[il] && layers[il].d_slot_map) {
                ggml_backend_tensor_set_async(backend, layers[il].d_slot_map, layers[il].slot_map->data, 0, ggml_nbytes(layers[il].d_slot_map));
                any_dirty = true;
            }
        }
        if (any_dma || any_dirty) {
            ggml_backend_synchronize(backend);
        }
        LLAMA_LOG_INFO("qwen4 dev-route: pre-filled %zu slots from %s\n", filled, path);
    }

    void dev_drain_cpu_jobs() {
        if (!dev_mem.host) {
            return;
        }
        const size_t n_layers = layers.size();
        for (size_t il = 0; il < n_layers; ++il) {
            if (!layers[il].dev_bound) {
                continue;
            }
            const uint64_t req = __atomic_load_n(&dev_mem.host->req_seqs[il], __ATOMIC_ACQUIRE);
            while (__atomic_load_n(&dev_mem.host->layers[il].done_seq, __ATOMIC_ACQUIRE) != req) {
                if (__atomic_load_n(&dev_mem.host->abort_flag, __ATOMIC_ACQUIRE) != 0u || !dev_cpu_pool.is_running()) {
                    return;
                }
                qwen4_cpu_pause();
            }
        }
    }

    void dev_drain_gpu_and_cpu() {
        if (dev_step_pending) {
            if (dev_cpu_pool.is_running()) {
                // Keep CPU miss workers active while synchronizing the GPU stream so any in-flight
                // dev_merge kernel waiting on done_seq completes without deadlocking.
                dev_cpu_pool.begin_step();
            } else if (dev_mem.host != nullptr) {
                // Workers are stopped: signal abort_flag before GPU sync so any waiting dev_merge unblocks.
                __atomic_store_n(&dev_mem.host->abort_flag, 1u, __ATOMIC_RELEASE);
            }
        }
        if (!devices.empty()) {
            ggml_backend_synchronize(devices.front().backend);
            dev_compute_dma_pending = false;
        }
        if (dev_step_pending) {
            // Drain any CPU miss jobs published by a route kernel whose merge was not submitted.
            dev_drain_cpu_jobs();
            dev_step_pending = false;
        }
    }

    // Snapshot completed GPU route feedback into dev_staged without mutating cache state or stats.
    // Must only be called when the GPU compute stream is synchronized.
    void dev_capture_routes() {
        if (!dev_mem.host) {
            return;
        }
        const size_t n_layers = layers.size();
        for (size_t il = 0; il < n_layers; ++il) {
            if (!layers[il].dev_bound) {
                continue;
            }
            const uint32_t rseq = __atomic_load_n(&dev_mem.host->route_seqs[il], __ATOMIC_ACQUIRE);
            if (rseq == dev_last_route_seq[il]) {
                continue;
            }
            dev_last_route_seq[il] = rseq;

            const auto & slot = dev_mem.host->layers[il];
            const int32_t n_rows = std::clamp<int32_t>((int32_t) dev_mem.host->route_nrows[il], 0, QWEN4_MOE_DEV_MAX_ROWS);
            const int32_t total = n_rows * QWEN4_MOE_DEV_TOP_K;
            layer & l = layers[il];
            group & g = groups[l.ig];
            const int32_t n_exp = std::min<int32_t>(g.lru.n_expert, (int32_t) dev_score[il].size());

            dev_staged_layer rec;
            rec.il     = (int32_t) il;
            rec.n_rows = n_rows;
            for (int32_t i = 0; i < total; ++i) {
                const int32_t e = slot.route_ids[i];
                rec.ids[i] = e;
                rec.is_hit[i] = (e >= 0 && e < n_exp && g.lru.slot_map[il][e] >= 0 && g.lru.slot_map[il][e] < g.n_slots) ? 1 : 0;
            }
            dev_staged.push_back(rec);
        }
    }

    void dev_pre_step(int64_t n_tokens, bool multi_seq, bool has_dev_route) {
        if (!dev_route_enabled) {
            return;
        }
        if (dev_cpu_pool.trace) {
            fprintf(stderr, "[dev-route] pre_step n_tokens=%lld multi_seq=%d has_dev_route=%d\n",
                (long long) n_tokens, (int) multi_seq, (int) has_dev_route);
        }
        const bool use_dev_route = has_dev_route && n_tokens <= QWEN4_MOE_DEV_MAX_ROWS;
        if (dev_step_pending) {
            // Settle any previous unsynchronized dev-route ubatch before launching the next ubatch so
            // shared route_ids/multi_seq cannot be overwritten (and before a fallback/large ubatch can
            // mutate host slot_maps in copy()). Skip async swaps when transitioning off dev-route.
            dev_drain_gpu_and_cpu();
            dev_post_sync(/*allow_swaps=*/use_dev_route);
        }
        if (use_dev_route) {
            dev_staged.clear();
            dev_step_multi_seq = multi_seq;
            dev_step_pending = true;
            dev_cpu_pool.begin_step();
        } else {
            if (dev_compute_dma_pending && !devices.empty()) {
                ggml_backend_synchronize(devices.front().backend);
                dev_compute_dma_pending = false;
            }
            dev_cpu_pool.sleep_now();
        }
    }

    void dev_abort_step() {
        if (!dev_route_enabled || !dev_mem.host) {
            uploads.clear();
            return;
        }
        dev_step_multi_seq = false;
        dev_staged.clear();
        uploads.clear();
        dev_drain_gpu_and_cpu();
        dev_cpu_pool.end_step();
        // Discard partial route feedback from the aborted step without mutating cache slots or issuing DMAs.
        const size_t n_layers = layers.size();
        for (size_t il = 0; il < n_layers; ++il) {
            if (!layers[il].dev_bound) {
                continue;
            }
            dev_last_route_seq[il] = __atomic_load_n(&dev_mem.host->route_seqs[il], __ATOMIC_ACQUIRE);
        }
    }

    void dev_post_sync(bool allow_swaps = true) {
        if (!dev_route_enabled || !dev_mem.host) {
            return;
        }
        // Called immediately after ggml_backend_sched_synchronize(sched) or dev_drain_gpu_and_cpu(),
        // so all queued GPU ops and any prior async swap DMAs on ctx_tgt's FIFO stream have completed.
        dev_compute_dma_pending = false;
        const bool step_multi_seq = dev_step_multi_seq;
        if (dev_step_pending) {
            dev_drain_cpu_jobs();
        }
        dev_step_pending = false;
        dev_step_multi_seq = false;
        dev_cpu_pool.end_step();

        dev_capture_routes();
        if (dev_staged.empty()) {
            return;
        }

        uint64_t step_hits = 0, step_misses = 0;
        const size_t n_layers = layers.size();
        std::fill(dev_dirty.begin(), dev_dirty.end(), 0);
        ggml_backend_t backend = devices.front().backend;
        size_t dma_cursor = 0;
        bool any_dma = false;
        constexpr int max_warm_fills_per_step = 256;
        int warm_fills = 0;

        for (const auto & rec : dev_staged) {
            const int32_t il = rec.il;
            ++dev_stat_total_layers;

            layer & l = layers[il];
            group & g = groups[l.ig];
            const int32_t n_exp = std::min<int32_t>(g.lru.n_expert, (int32_t) dev_score[il].size());
            const int32_t total = rec.n_rows * QWEN4_MOE_DEV_TOP_K;

            int32_t layer_misses[QWEN4_MOE_DEV_MAX_SLOTS];
            int32_t n_layer_misses = 0;
            for (int32_t i = 0; i < total; ++i) {
                const int32_t e = rec.ids[i];
                if (e < 0 || e >= n_exp) {
                    continue;
                }
                dev_score[il][e] += 1.0f;
                if (rec.is_hit[i]) {
                    ++dev_stat_hits;
                    ++step_hits;
                } else {
                    ++dev_stat_misses;
                    ++step_misses;
                    bool dup = false;
                    for (int32_t m = 0; m < n_layer_misses; ++m) {
                        if (layer_misses[m] == e) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && n_layer_misses < QWEN4_MOE_DEV_MAX_SLOTS) {
                        layer_misses[n_layer_misses++] = e;
                    }
                }
            }
            if (n_layer_misses == 0) {
                ++dev_stat_zero_miss_layers;
            }
            for (int32_t m = 0; m < n_layer_misses; ++m) {
                const int32_t e = layer_misses[m];
                if (g.lru.slot_map[il][e] >= 0 && g.lru.slot_map[il][e] < g.n_slots) {
                    continue;
                }
                if (g.lru.n_filled < g.n_slots && warm_fills < max_warm_fills_per_step) {
                    const int32_t ns = g.lru.n_filled++;
                    const int32_t key = g.lru.make_key(il, e);
                    g.lru.slot_map[il][e] = ns;
                    g.lru.key_of[ns] = key;
                    g.lru.use(il, key);
                    g.lru.move(ns, g.lru.class_of(key));
                    dev_upload_expert(backend, l, g, e, ns, dma_cursor, any_dma);
                    dev_dirty[il] = 1;
                    ++warm_fills;
                    ++dev_stat_fills;
                } else {
                    dev_recent_miss[il][e] = 1;
                }
            }
        }
        dev_staged.clear();

        ++dev_step_count;
        dev_win_hits   += step_hits;
        dev_win_misses += step_misses;

        // Miss-driven adaptive swaps for full groups (concurrent C>=2 or elevated-miss C=1 >=22%):
        // - Warm C=1 decode (miss rate < 22%): preserves exact synchronous modulo swap cadence
        //   (dev_step_count % dev_swap_period == 0) and dev_swap_cap / 0.96 decay / 1.75 threshold.
        // - Concurrent C>=2 or elevated-miss C=1 (>=22% / >=32%): plans swaps first and lazily expands
        //   pinned staging to 64 slots when needed, copying staged weights in parallel across threads.
        const size_t win_tot = dev_win_hits + dev_win_misses;
        const double win_miss_rate = win_tot > 0 ? (double) dev_win_misses / (double) win_tot : 0.0;
        const bool use_concurrent_policy = step_multi_seq || (win_tot >= 128 && win_miss_rate >= 0.22);
        const size_t since_swap = dev_step_count - dev_last_swap_step;
        int eff_period = dev_swap_period;
        int eff_cap    = dev_swap_cap;
        float eff_decay  = 0.96f;
        float eff_thresh = 1.75f;
        bool elevated = false;
        int n_stageable_groups = 0;
        size_t elevated_total_budget = 0;
        auto compute_elevated_budget = [&](size_t avail_slots) -> size_t {
            if (n_stageable_groups <= 0 || dev_swap_adaptive_cap <= 0) {
                return 0;
            }
            const size_t cap_lim = std::min<size_t>((size_t) dev_swap_adaptive_cap, avail_slots);
            if (win_miss_rate >= 0.32) {
                return cap_lim;
            }
            const size_t mid_lim = (size_t) std::max(dev_swap_cap, 24) * (size_t) n_stageable_groups;
            return std::min(cap_lim, mid_lim);
        };
        if (use_concurrent_policy && allow_swaps && dev_swap_cap > 0 && win_tot >= 128 && win_miss_rate >= 0.22) {
            const int cand_period = win_miss_rate >= 0.32 ? std::min(dev_swap_period, 4) : std::min(dev_swap_period, 8);
            if (since_swap >= (size_t) cand_period) {
                for (const group & g : groups) {
                    if (g.lru.n_filled < g.n_slots || g.layers.empty()) {
                        continue;
                    }
                    if (!dev_layer_uses_dma_staging(layers[g.layers.front()])) {
                        continue;
                    }
                    bool group_has_cand = false;
                    for (int32_t il : g.layers) {
                        if (!layers[il].dev_bound) {
                            continue;
                        }
                        const int32_t n_exp = std::min<int32_t>(g.lru.n_expert, (int32_t) dev_score[il].size());
                        for (int32_t e = 0; e < n_exp; ++e) {
                            if (dev_recent_miss[il][e] && (g.lru.slot_map[il][e] < 0 || g.lru.slot_map[il][e] >= g.n_slots)) {
                                group_has_cand = true;
                                break;
                            }
                        }
                        if (group_has_cand) {
                            break;
                        }
                    }
                    if (group_has_cand) {
                        ++n_stageable_groups;
                    }
                }
                const bool can_try_expand = !dev_dma_expand_attempted && dev_dma_slots < dev_dma_slots_concurrent;
                const size_t cur_avail_dma = (dev_dma_buf && dma_cursor < dev_dma_slots) ? (dev_dma_slots - dma_cursor) : 0;
                const size_t max_possible_dma = can_try_expand ? dev_dma_slots_concurrent : cur_avail_dma;
                const size_t max_total_budget = compute_elevated_budget(max_possible_dma);
                if (n_stageable_groups > 0 && max_total_budget > (size_t) dev_swap_cap) {
                    elevated = true;
                    elevated_total_budget = max_total_budget;
                    eff_period = cand_period;
                    // Allow each stageable group to propose up to the full shared budget so global gain_ratio
                    // ranking allocates all available slots across groups without premature per-group truncation.
                    eff_cap    = (int) max_total_budget;
                    eff_decay  = win_miss_rate >= 0.32 ? 0.80f : 0.88f;
                    eff_thresh = win_miss_rate >= 0.32 ? 1.10f : 1.30f;
                }
            }
        }
        bool swap_due = false;
        if (eff_cap > 0) {
            if (use_concurrent_policy) {
                swap_due = allow_swaps && (since_swap >= (size_t) eff_period);
            } else {
                const bool c1_due = (dev_step_count % (size_t) dev_swap_period == 0) || dev_c1_swap_deferred;
                if (c1_due) {
                    if (allow_swaps) {
                        swap_due = true;
                    } else {
                        dev_c1_swap_deferred = true;
                    }
                }
            }
        }
        if (swap_due) {
            // Phase 1: plan all swaps across full groups using pre-reserved scratch buffers before
            // mutating slot_maps/key_of, expanding staging, or issuing DMAs.
            // Returns total stageable swaps planned (before applying any cross-group quota).
            auto plan_swaps = [&](int stageable_cap, float thresh) -> size_t {
                dev_swap_planned.clear();
                dev_swap_deferred.clear();
                dev_full_groups.clear();
                size_t n_planned_staged = 0;
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    group & g = groups[ig];
                    if (g.lru.n_filled < g.n_slots) {
                        continue;
                    }
                    dev_full_groups.push_back(ig);
                    dev_swap_cands.clear();
                    for (int32_t il : g.layers) {
                        if (!layers[il].dev_bound) {
                            continue;
                        }
                        const int32_t n_exp = std::min<int32_t>(g.lru.n_expert, (int32_t) dev_score[il].size());
                        for (int32_t e = 0; e < n_exp; ++e) {
                            if (dev_recent_miss[il][e]) {
                                if (g.lru.slot_map[il][e] < 0 || g.lru.slot_map[il][e] >= g.n_slots) {
                                    dev_swap_cands.push_back({ dev_score[il][e], il, e });
                                }
                            }
                        }
                    }
                    if (!dev_swap_cands.empty()) {
                        const bool group_staged = !g.layers.empty() && dev_layer_uses_dma_staging(layers[g.layers.front()]);
                        const int group_cap = group_staged ? stageable_cap : dev_swap_cap;
                        const size_t k_max = std::min<size_t>(dev_swap_cands.size(), (size_t) group_cap);
                        std::partial_sort(dev_swap_cands.begin(), dev_swap_cands.begin() + k_max, dev_swap_cands.end(),
                            [](const dev_swap_cand & a, const dev_swap_cand & b) { return a.score > b.score; });

                        dev_swap_vics.clear();
                        for (int32_t s = 0; s < g.n_slots; ++s) {
                            const int32_t key = g.lru.key_of[s];
                            if (key >= 0) {
                                const int32_t vil = g.lru.key_layer(key);
                                const int32_t ve  = g.lru.key_expert(key);
                                if (vil >= 0 && (size_t) vil < dev_score.size() && ve >= 0 && (size_t) ve < dev_score[vil].size()) {
                                    dev_swap_vics.push_back({ dev_score[vil][ve], s });
                                }
                            }
                        }
                        const size_t v_max = std::min(k_max, dev_swap_vics.size());
                        if (v_max > 0) {
                            std::partial_sort(dev_swap_vics.begin(), dev_swap_vics.begin() + v_max, dev_swap_vics.end(),
                                [](const dev_swap_vic & a, const dev_swap_vic & b) { return a.score < b.score; });
                            size_t n_accepted = 0;
                            for (size_t i = 0; i < v_max; ++i) {
                                if (dev_swap_cands[i].score <= dev_swap_vics[i].score * thresh) {
                                    break;
                                }
                                const int32_t s = dev_swap_vics[i].s;
                                const int32_t old_key = g.lru.key_of[s];
                                const float denom = std::max(dev_swap_vics[i].score, 1e-6f);
                                dev_swap_planned.push_back({
                                    ig, s,
                                    g.lru.key_layer(old_key), g.lru.key_expert(old_key),
                                    dev_swap_cands[i].il, dev_swap_cands[i].e,
                                    group_staged,
                                    dev_swap_cands[i].score,
                                    dev_swap_cands[i].score / denom
                                });
                                if (group_staged) {
                                    ++n_planned_staged;
                                }
                                ++n_accepted;
                            }
                            // On concurrent adaptive steps, preserve miss feedback for any candidates beyond
                            // group_cap that still exceed the coldest remaining victim slot in this group;
                            // C=1 retains exact baseline swap/decay semantics.
                            if (use_concurrent_policy && n_accepted == v_max &&
                                    dev_swap_cands.size() > v_max && dev_swap_vics.size() > v_max) {
                                float min_rem_vic = dev_swap_vics[v_max].score;
                                for (size_t j = v_max + 1; j < dev_swap_vics.size(); ++j) {
                                    min_rem_vic = std::min(min_rem_vic, dev_swap_vics[j].score);
                                }
                                const float cutoff = min_rem_vic * thresh;
                                for (size_t i = v_max; i < dev_swap_cands.size(); ++i) {
                                    if (dev_swap_cands[i].score > cutoff) {
                                        dev_swap_deferred.push_back(dev_swap_cands[i]);
                                    }
                                }
                            }
                        }
                    }
                }
                return n_planned_staged;
            };

            const bool async_staged_bound = use_concurrent_policy && warm_fills == 0;
            const size_t init_avail_dma = (dev_dma_buf && dma_cursor < dev_dma_slots) ? (dev_dma_slots - dma_cursor) : 0;
            size_t n_planned_staged = plan_swaps(eff_cap, eff_thresh);
            size_t staged_quota = (async_staged_bound && dev_dma_buf) ? init_avail_dma : SIZE_MAX;
            if (elevated) {
                if (n_planned_staged > init_avail_dma && !dev_dma_expand_attempted && dev_dma_slots < dev_dma_slots_concurrent) {
                    dev_dma_expand_attempted = true;
                    if (dma_cursor > 0) {
                        ggml_backend_synchronize(backend);
                        dma_cursor = 0;
                    }
                    if (auto bigger = dev_alloc_dma_buf(ggml_backend_get_device(backend), dev_dma_slots_concurrent)) {
                        dev_dma_buf = std::move(bigger);
                        dev_dma_slots = dev_dma_slots_concurrent;
                    }
                }
                const size_t actual_avail_dma = (dev_dma_buf && dma_cursor < dev_dma_slots) ? (dev_dma_slots - dma_cursor) : 0;
                const size_t actual_total_budget = compute_elevated_budget(actual_avail_dma);
                if (actual_total_budget == 0) {
                    if (since_swap < (size_t) dev_swap_period) {
                        swap_due = false;
                        dev_swap_planned.clear();
                        dev_swap_deferred.clear();
                    } else {
                        eff_cap    = dev_swap_cap;
                        eff_decay  = 0.96f;
                        eff_thresh = 1.75f;
                        n_planned_staged = plan_swaps(eff_cap, eff_thresh);
                        staged_quota = (async_staged_bound && dev_dma_buf) ? actual_avail_dma : SIZE_MAX;
                    }
                } else {
                    staged_quota = std::min(elevated_total_budget, actual_total_budget);
                }
            }

            if (swap_due) {
                // If total stageable swaps across all groups exceed the shared staging quota,
                // fairly allocate slots by highest relative gain across all groups (zero heap alloc)
                // and preserve miss eligibility for any truncated candidates (all scores decay uniformly).
                size_t n_commit = dev_swap_planned.size();
                if (n_planned_staged > staged_quota) {
                    auto staged_begin = std::partition(dev_swap_planned.begin(), dev_swap_planned.end(),
                        [](const dev_planned_swap & sw) { return !sw.staged; });
                    const size_t n_non_staged = (size_t) (staged_begin - dev_swap_planned.begin());
                    const size_t keep_staged = std::min(staged_quota, (size_t) (dev_swap_planned.end() - staged_begin));
                    if (keep_staged < (size_t) (dev_swap_planned.end() - staged_begin)) {
                        std::partial_sort(staged_begin, staged_begin + keep_staged, dev_swap_planned.end(),
                            [](const dev_planned_swap & a, const dev_planned_swap & b) {
                                return a.gain_ratio != b.gain_ratio ? a.gain_ratio > b.gain_ratio : a.cand_score > b.cand_score;
                            });
                    }
                    n_commit = n_non_staged + keep_staged;
                }

                // Phase 2: commit selected swaps, reset recent_miss flags, decay scores uniformly, and
                // retain miss eligibility for any quota-truncated or cap-deferred concurrent candidates.
                dev_last_swap_step = dev_step_count;
                dev_win_hits = 0;
                dev_win_misses = 0;
                dev_c1_swap_deferred = false;
                uint8_t * stage_base = dev_dma_buf ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(dev_dma_buf.get())) : nullptr;
                struct staged_copy {
                    size_t sw_idx;
                    uint8_t * pkt;
                };
                std::vector<staged_copy> staged_copies;
                staged_copies.reserve(n_commit);
                auto flush_staged = [&]() {
                    if (staged_copies.empty()) {
                        return;
                    }
                    auto copy_one = [&](size_t idx) {
                        const auto & job = staged_copies[idx];
                        const auto & sw  = dev_swap_planned[job.sw_idx];
                        const layer & l  = layers[sw.new_il];
                        size_t off = 0;
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            const size_t nb = w->nb[2];
                            std::memcpy(job.pkt + off, static_cast<const uint8_t *>(w->data) + (size_t) sw.new_e * nb, nb);
                            off += nb;
                        }
                    };
                    const size_t n_jobs = staged_copies.size();
                    const size_t n_thr  = n_jobs >= 4 ? std::min<size_t>(n_jobs, 8) : 1;
                    if (n_thr > 1) {
                        std::atomic<size_t> next_job{0};
                        std::vector<std::thread> workers;
                        workers.reserve(n_thr - 1);
                        for (size_t t = 0; t < n_thr - 1; ++t) {
                            workers.emplace_back([&]() {
                                for (;;) {
                                    const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                                    if (idx >= n_jobs) {
                                        break;
                                    }
                                    copy_one(idx);
                                }
                            });
                        }
                        for (;;) {
                            const size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= n_jobs) {
                                break;
                            }
                            copy_one(idx);
                        }
                        for (auto & th : workers) {
                            th.join();
                        }
                    } else {
                        for (size_t idx = 0; idx < n_jobs; ++idx) {
                            copy_one(idx);
                        }
                    }
                    for (const auto & job : staged_copies) {
                        const auto & sw = dev_swap_planned[job.sw_idx];
                        const layer & l = layers[sw.new_il];
                        const group & g = groups[sw.ig];
                        size_t off = 0;
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            ggml_tensor * bank = g.banks[ip];
                            const size_t nb = w->nb[2];
                            ggml_backend_tensor_set_async(backend, bank, job.pkt + off, (size_t) sw.slot * nb, nb);
                            off += nb;
                            dev_stat_upload_bytes += nb;
                            any_dma = true;
                        }
                    }
                    staged_copies.clear();
                };
                for (size_t i = 0; i < n_commit; ++i) {
                    const auto & sw = dev_swap_planned[i];
                    group & g = groups[sw.ig];
                    g.lru.slot_map[sw.old_il][sw.old_e] = g.lru.empty;
                    dev_dirty[sw.old_il] = 1;

                    const int32_t new_key = g.lru.make_key(sw.new_il, sw.new_e);
                    g.lru.slot_map[sw.new_il][sw.new_e] = sw.slot;
                    g.lru.key_of[sw.slot] = new_key;
                    g.lru.use(sw.new_il, new_key);
                    g.lru.move(sw.slot, g.lru.class_of(new_key));
                    dev_dirty[sw.new_il] = 1;
                    ++dev_stat_swaps;

                    if (stage_base && sw.staged) {
                        if (dma_cursor >= dev_dma_slots) {
                            flush_staged();
                            ggml_backend_synchronize(backend);
                            dma_cursor = 0;
                        }
                        staged_copies.push_back({ i, stage_base + dma_cursor * dev_dma_stride });
                        ++dma_cursor;
                    } else {
                        dev_upload_expert(backend, layers[sw.new_il], g, sw.new_e, sw.slot, dma_cursor, any_dma);
                    }
                }
                flush_staged();
                for (size_t ig : dev_full_groups) {
                    group & g = groups[ig];
                    for (int32_t il : g.layers) {
                        const int32_t n_exp = std::min<int32_t>(g.lru.n_expert, (int32_t) dev_score[il].size());
                        for (int32_t e = 0; e < n_exp; ++e) {
                            dev_recent_miss[il][e] = 0;
                            dev_score[il][e] *= eff_decay;
                        }
                    }
                }
                // Retain miss eligibility for quota/cap-truncated concurrent candidates while letting
                // all scores decay uniformly so candidate/victim ratios stay invariant without pinning
                // stale experts from earlier prompts across topic shifts.
                for (size_t i = n_commit; i < dev_swap_planned.size(); ++i) {
                    const auto & sw = dev_swap_planned[i];
                    dev_recent_miss[sw.new_il][sw.new_e] = 1;
                }
                for (const auto & c : dev_swap_deferred) {
                    dev_recent_miss[c.il][c.e] = 1;
                }
            }
        }

        uint8_t * map_stage_base = dev_dma_buf
            ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(dev_dma_buf.get())) + dev_dma_slots * dev_dma_stride
            : nullptr;
        bool any_dirty = false;
        for (size_t il = 0; il < n_layers; ++il) {
            if (dev_dirty[il] && layers[il].d_slot_map) {
                const size_t map_bytes = ggml_nbytes(layers[il].d_slot_map);
                const void * src_map = layers[il].slot_map->data;
                if (map_stage_base && il < (size_t) QWEN4_MOE_DEV_MAX_LAYERS && map_bytes <= dev_dma_map_stride) {
                    uint8_t * dst_map = map_stage_base + il * dev_dma_map_stride;
                    std::memcpy(dst_map, src_map, map_bytes);
                    src_map = dst_map;
                }
                ggml_backend_tensor_set_async(backend, layers[il].d_slot_map, src_map, 0, map_bytes);
                any_dirty = true;
            }
        }
        // Keep warm_fills and pure C=1 modulo swaps synchronized (matching baseline semantics);
        // concurrent C>=2 steady-state swaps stay async on ctx_tgt's FIFO stream so PCIe DMA
        // overlaps with host sampling and ctx_dft drafting on its separate stream.
        const bool keep_async = use_concurrent_policy && warm_fills == 0;
        if (any_dma || any_dirty) {
            if (keep_async) {
                dev_compute_dma_pending = true;
            } else {
                ggml_backend_synchronize(backend);
                dev_compute_dma_pending = false;
            }
        }
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        if (pinned_fill_q4 + pinned_fill_q6 != 0) {
            LLAMA_LOG_INFO("qwen4 pinned MoE fills: q4=%zu q6=%zu with_cpu=%zu\n",
                           pinned_fill_q4, pinned_fill_q6, pinned_fill_with_cpu);
        }
        if (dev_stat_hits + dev_stat_misses > 0) {
            const size_t tot = dev_stat_hits + dev_stat_misses;
            LLAMA_LOG_INFO("qwen4 dev-route: steps=%zu hits=%zu misses=%zu hit_rate=%.2f%% zero_miss_layers=%zu/%zu cpu_jobs=%llu unique_cpu=%llu fills=%zu swaps=%zu uploaded=%.2f MiB\n",
                dev_step_count, dev_stat_hits, dev_stat_misses, 100.0 * dev_stat_hits / tot,
                dev_stat_zero_miss_layers, dev_stat_total_layers,
                (unsigned long long) dev_cpu_pool.stat_jobs.load(),
                (unsigned long long) dev_cpu_pool.stat_unique_experts.load(),
                dev_stat_fills, dev_stat_swaps, dev_stat_upload_bytes / 1024.0 / 1024.0);
        }
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    if (pimpl->dev_route_enabled && cpu_part &&
            g.cparams.cb_eval == nullptr &&
            !layer.biases && !layer.down_bias && layer.silu_unclamped && layer.gate_up_exps == nullptr &&
            g.n_tokens >= 1 && g.n_tokens <= QWEN4_MOE_DEV_MAX_ROWS &&
            il >= 0 && il < (int32_t) pimpl->layers.size() && pimpl->layers[il].dev_bound &&
            selected_experts->type == GGML_TYPE_I32 &&
            selected_experts->ne[0] == QWEN4_MOE_DEV_TOP_K &&
            selected_experts->ne[1] >= 1 && selected_experts->ne[1] <= QWEN4_MOE_DEV_MAX_ROWS &&
            pimpl->n_zero >= QWEN4_MOE_DEV_TOP_K) {
        const auto & bl = pimpl->layers[il];
        bool dev_eligible = bl.experts.size() == 3 &&
            layer.gate_exps == bl.experts[0] &&
            layer.up_exps   == bl.experts[1] &&
            layer.down_exps == bl.experts[2];
        if (dev_eligible) {
            for (ggml_tensor * w : { layer.gate_exps, layer.up_exps, layer.down_exps }) {
                if (g.get_weight_scale(w) != nullptr || g.get_input_scale(w) != nullptr) {
                    dev_eligible = false;
                    break;
                }
                ggml_tensor * experts = pimpl->get_experts(w);
                if (experts == nullptr) {
                    dev_eligible = false;
                    break;
                }
                ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0],
                    w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
                ggml_tensor * probe = ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, nullptr, nullptr);
                if (w->type == GGML_TYPE_NVFP4) {
                    ggml_prec_set_acc(probe, GGML_PREC_BF16);
                }
                g.prec_policy.apply(probe, w);
                const ggml_prec p_acc  = ggml_prec_get_acc(probe);
                const ggml_prec p_src1 = ggml_prec_get_src(probe, 1);
                if ((p_acc != GGML_PREC_UNDEFINED && p_acc != GGML_PREC_F32) ||
                        (p_src1 != GGML_PREC_UNDEFINED && p_src1 != GGML_PREC_F32) ||
                        !ggml_backend_supports_op(pimpl->backend(il), probe)) {
                    dev_eligible = false;
                    break;
                }
            }
        }
        if (dev_eligible) {
            pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
            if (!pimpl->dev_logged_active) {
                pimpl->dev_logged_active = true;
                LLAMA_LOG_INFO("qwen4 dev-route graph path active (zero-split HIP graph)\n");
            }
            // Return selected_experts as sentinel slots with cpu_ids=nullptr; build_experts emits GPU Op A -> Op B -> Op C.
            return { il, selected_experts, nullptr };
        }
    }
    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], il, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], il, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    if (pimpl->dev_route_enabled && lookup.slots == selected_experts && lookup.cpu_ids == nullptr &&
            lookup.il >= 0 && lookup.il < (int32_t) pimpl->layers.size() && pimpl->layers[lookup.il].dev_bound) {
        const int32_t il = lookup.il;
        auto & l = pimpl->layers[il];
        ggml_context * ctx0 = g.ctx0;
        ggml_backend_t be = pimpl->backend(il);

        ggml_tensor * ids = selected_experts;
        if (!ggml_is_contiguous(ids)) {
            ids = ggml_cont(ctx0, ids);
        }
        ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

        ggml_tensor * cur_c = cur;
        if (!ggml_is_contiguous(cur_c)) {
            cur_c = ggml_cont(ctx0, cur_c);
        }

        // Op A: device-side slot lookup + mapped CPU miss dispatch (all GPU inputs -> zero split!)
        ggml_tensor * slots = ggml_get_rows(ctx0, l.d_slot_map, ids);
        slots->src[2] = cur_c;
        slots->op_params[0] = (int32_t) QWEN4_MOE_DEV_ROUTE_MAGIC;
        slots->op_params[1] = il;
        qwen4_moe_dev_layer_gpu_desc * desc_ptr = &l.dev_desc;
        std::memcpy((char *) slots->op_params + 16, &desc_ptr, sizeof(desc_ptr));
        ggml_backend_sched_set_tensor_backend(g.sched, slots, be);
        ggml_build_forward_expand(g.gf, slots);

        ggml_tensor * slots_2d = ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]);

        // Op B: GPU cached MoE experts (runs overlapped with CPU worker on misses!)
        ggml_tensor * experts = build(cur, selected_experts, slots_2d, true, user_data);
        ggml_build_forward_expand(g.gf, experts);

        // Op C: merge mapped CPU miss outputs (0 PCIe reads on 0-miss layers!)
        ggml_tensor * merged = ggml_scale_inplace(ctx0, experts, 1.0f);
        merged->src[1] = slots;
        merged->op_params[2] = (int32_t) QWEN4_MOE_DEV_MERGE_MAGIC;
        merged->op_params[3] = il;
        std::memcpy((char *) merged->op_params + 16, &desc_ptr, sizeof(desc_ptr));
        ggml_backend_sched_set_tensor_backend(g.sched, merged, be);
        if (g.res) {
            g.res->has_moe_dev_route = true;
        }
        return merged;
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    struct uploads_cleaner {
        std::vector<moe_cache_reader::range> & v;
        ~uploads_cleaner() { v.clear(); }
    } clear_uploads{ pimpl->uploads };
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->pinned_fill_packet) {
        res[ggml_backend_buffer_get_type(pimpl->pinned_fill_packet.get())] += ggml_backend_buffer_get_size(pimpl->pinned_fill_packet.get());
    }
    if (pimpl->dev_dma_buf) {
        res[ggml_backend_buffer_get_type(pimpl->dev_dma_buf.get())] += ggml_backend_buffer_get_size(pimpl->dev_dma_buf.get());
    }
    if (!pimpl->devices.empty()) {
        if (pimpl->dev_mem.host_bytes > 0) {
            auto host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(pimpl->devices.front().backend));
            res[host_buft ? host_buft : ggml_backend_cpu_buffer_type()] += pimpl->dev_mem.host_bytes;
        }
        if (pimpl->dev_mem.dev_bytes > 0) {
            res[pimpl->devices.front().buft] += pimpl->dev_mem.dev_bytes;
        }
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

void llama_moe_cache::dev_pre_step(int64_t n_tokens, bool multi_seq, bool has_dev_route) {
    pimpl->dev_pre_step(n_tokens, multi_seq, has_dev_route);
}

void llama_moe_cache::dev_post_sync() {
    pimpl->dev_post_sync();
}

void llama_moe_cache::dev_abort_step() {
    pimpl->dev_abort_step();
}
