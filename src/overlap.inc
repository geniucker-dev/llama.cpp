#include "ggml-alloc.h"

#include <future>
#include <mutex>

namespace {

bool qwen4_overlap_requested() {
    static const bool enabled = [] {
        const char * value = getenv("MI50_QWEN4_MOE_OVERLAP");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool qwen4_full_bank_requested() {
    static const bool enabled = [] {
        const char * value = getenv("MI50_QWEN4_MOE_FULL_BANK");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool qwen4_full_pipeline_requested() {
    static const bool enabled = [] {
        const char * value = getenv("MI50_QWEN4_MOE_FULL_PIPE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool qwen4_overlap_host_bank(const ggml_tensor * bank) {
    return bank && bank->buffer && bank->data &&
        ggml_backend_buffer_get_type(bank->buffer) == ggml_backend_cpu_buffer_type() &&
        (bank->type == GGML_TYPE_Q4_K || bank->type == GGML_TYPE_Q6_K) &&
        bank->ne[2] == 256 && bank->ne[3] == 1 && ggml_is_contiguous(bank);
}

struct qwen4_expert_overlap {
    static constexpr size_t mib = 1024 * 1024;
    static constexpr size_t selective_capacity = 96 * mib;
    static constexpr size_t full_capacity = 210 * mib;
    static constexpr size_t ceiling = 15872 * mib;
    static constexpr size_t selective_reserve = 32 * mib;
    static constexpr size_t full_reserve = (128 + 512) * mib;
    enum class mode { direct, selective, full };

    struct range {
        size_t offset;
        size_t count;
    };

    explicit qwen4_expert_overlap(ggml_backend_t backend, mode upload_mode)
        : owner(backend), capacity(upload_mode == mode::full ? full_capacity :
                                    upload_mode == mode::selective ? selective_capacity : 0) {
        if (!capacity) {
            return;
        }
        auto * device = ggml_backend_get_device(owner);
        if (std::strncmp(ggml_backend_dev_name(device), "ROCm", 4) != 0) {
            return;
        }
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
        const size_t reserved = total_bytes > ceiling ? total_bytes - ceiling : 0;
        const char * hot_adm = std::getenv("MI50_QWEN4_MOE_HOT_ADMISSION");
        const bool hot_adm_on = hot_adm && std::strcmp(hot_adm, "1") == 0;
        const size_t reserve = upload_mode == mode::full
            ? (hot_adm_on ? full_reserve : 128 * mib)
            : selective_reserve;
        if (total_bytes == 0 || free_bytes < reserved + capacity + reserve) {
            LLAMA_LOG_WARN("qwen4 expert overlap: capacity unavailable free=%zu total=%zu\n", free_bytes, total_bytes);
            return;
        }
        ready.reset(ggml_backend_event_new(device));
        consumed.reset(ggml_backend_event_new(device));
        upload.reset(ggml_backend_dev_init(device, nullptr));
        if (!ready || !consumed || !upload) {
            return;
        }
        meta.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        if (!meta) {
            return;
        }
        auto * stage = ggml_new_tensor_1d(meta.get(), GGML_TYPE_I8, capacity);
        buffer.reset(ggml_backend_alloc_ctx_tensors(meta.get(), owner));
        if (!buffer || ggml_backend_buffer_get_size(buffer.get()) > capacity) {
            buffer.reset();
            return;
        }
        image = stage;
        LLAMA_LOG_INFO("qwen4 expert overlap: active capacity=%zu free_before=%zu total=%zu\n",
                capacity, free_bytes, total_bytes);
    }

    ~qwen4_expert_overlap() {
        finish_submission();
        if (full_copies) {
            LLAMA_LOG_INFO("qwen4 full expert-bank upload: copies=%zu bytes=%zu\n", full_copies, full_bytes);
        }
        if (image) {
            ggml_backend_synchronize(upload.get());
            LLAMA_LOG_INFO("qwen4 expert overlap: refills=%zu h2d_bytes=%zu d2d_bytes=%zu discarded=%zu graph_end=%zu\n",
                    refills, input_bytes, refill_bytes, discarded, graph_end_discards);
        }
    }

    void copy_full(const ggml_tensor * src, ggml_tensor * dst) {
        const size_t bytes = ggml_nbytes(src);
        ggml_backend_tensor_set_async(owner, dst, src->data, 0, bytes);
        if (++full_copies == 1) {
            LLAMA_LOG_INFO("qwen4 full expert-bank upload active (%s, %zu bytes)\n", src->name, bytes);
        }
        full_bytes += bytes;
    }

    size_t refill(const ggml_tensor * bank, ggml_tensor * dst, bool same_route) {
        if (!planned) {
            return 0;
        }
        finish_submission();
        const bool hit = planned == bank && same_route;
        planned = nullptr;
        if (!hit) {
            ++discarded;
            return 0;
        }

        ggml_backend_event_record(ready.get(), upload.get());
        ggml_backend_event_wait(owner, ready.get());
        // Both byte views stay inside the already allocated expert destination and stage.
        ggml_tensor stage_bytes = *image;
        stage_bytes.ne[0] = prefix;
        ggml_tensor dst_bytes = stage_bytes;
        dst_bytes.data = dst->data;
        dst_bytes.buffer = dst->buffer;
        ggml_backend_tensor_copy_async(owner, owner, &stage_bytes, &dst_bytes);
        ggml_backend_event_record(consumed.get(), owner);
        has_refill = true;
        if (++refills == 1) {
            if (capacity == full_capacity) {
                LLAMA_LOG_INFO("qwen4 full expert-bank pipeline: first refill %s bytes=%zu\n", bank->name, prefix);
            } else {
                LLAMA_LOG_INFO("qwen4 expert overlap: first refill %s prefix=%zu\n", bank->name, prefix);
            }
        }
        refill_bytes += prefix;
        return prefix;
    }

    void submit(const ggml_tensor * bank, const std::vector<bool> & used) {
        if (!image || !qwen4_overlap_host_bank(bank)) {
            return;
        }

        std::vector<range> ranges;
        size_t staged = 0;
        const size_t stride = bank->nb[2];
        const size_t limit = std::min(capacity, ggml_nbytes(bank));
        for (size_t i = 0; i < used.size() && i * stride < limit;) {
            if (!used[i]) {
                ++i;
                continue;
            }
            const size_t start = i++ * stride;
            while (i < used.size() && used[i]) {
                ++i;
            }
            const size_t padding = i < used.size() ? std::min<size_t>(stride, 512) : 0;
            const size_t end = std::min(i * stride + padding, limit);
            ranges.push_back({ start, end - start });
            staged += end - start;
        }
        if (ranges.empty()) {
            return;
        }

        queue(bank, std::move(ranges), staged);
    }

    void submit_full(const ggml_tensor * bank) {
        if (image && qwen4_overlap_host_bank(bank) && ggml_nbytes(bank) <= capacity) {
            const size_t bytes = ggml_nbytes(bank);
            queue(bank, {{ 0, bytes }}, bytes);
        }
    }

    void finish_graph() {
        if (capacity == full_capacity && planned) {
            finish_submission();
            ggml_backend_synchronize(upload.get());
            planned = nullptr;
            ++discarded;
            ++graph_end_discards;
        }
    }

    void queue(const ggml_tensor * bank, std::vector<range> ranges, size_t staged) {
        GGML_ASSERT(!planned && !ranges.empty());
        prefix = ranges.back().offset + ranges.back().count;
        const auto * data = static_cast<const uint8_t *>(bank->data);
        // Enqueue the cross-stream dependency before the owner can enter HIP graph capture.
        if (has_refill) {
            ggml_backend_event_wait(upload.get(), consumed.get());
        }
        try {
            submission = std::async(std::launch::async,
                [this, data, ranges = std::move(ranges)] {
                    for (const auto & segment : ranges) {
                        ggml_backend_tensor_set_async(upload.get(), image, data + segment.offset, segment.offset, segment.count);
                    }
                });
        } catch (const std::system_error &) {
            return;
        }
        planned = bank;
        input_bytes += staged;
    }

    ggml_backend_t owner;
    const size_t capacity;
    ggml_backend_ptr upload;
    ggml_context_ptr meta;
    ggml_backend_buffer_ptr buffer;
    ggml_backend_event_ptr ready;
    ggml_backend_event_ptr consumed;
    ggml_tensor * image = nullptr;
    const ggml_tensor * planned = nullptr;
    size_t prefix = 0;
    bool has_refill = false;
    size_t refills = 0;
    size_t input_bytes = 0;
    size_t refill_bytes = 0;
    size_t discarded = 0;
    size_t graph_end_discards = 0;
    size_t full_copies = 0;
    size_t full_bytes = 0;

private:
    std::future<void> submission;

    void finish_submission() {
        if (submission.valid()) {
            submission.get();
        }
    }
};

// Keep the experiment out of the context layout so one object can be rebuilt.
std::mutex qwen4_overlap_mutex;
std::unordered_map<llama_context *, std::unique_ptr<qwen4_expert_overlap>> qwen4_overlap_contexts;

qwen4_expert_overlap & qwen4_overlap_for(llama_context * lctx, ggml_backend_t backend, qwen4_expert_overlap::mode mode) {
    std::lock_guard<std::mutex> lock(qwen4_overlap_mutex);
    auto & pipeline = qwen4_overlap_contexts[lctx];
    if (!pipeline) {
        pipeline = std::make_unique<qwen4_expert_overlap>(backend, mode);
    }
    return *pipeline;
}

void qwen4_full_pipeline_finish_graph(llama_context * lctx) {
    qwen4_expert_overlap * pipeline = nullptr;
    {
        std::lock_guard<std::mutex> lock(qwen4_overlap_mutex);
        const auto entry = qwen4_overlap_contexts.find(lctx);
        if (entry != qwen4_overlap_contexts.end()) {
            pipeline = entry->second.get();
        }
    }
    if (pipeline) {
        pipeline->finish_graph();
    }
}

const ggml_tensor * qwen4_full_successor(const llama_model & model, const ggml_tensor * current) {
    const size_t n_layer = model.hparams.n_layer();
    for (size_t i = 0; i < n_layer; ++i) {
        const auto & layer = model.layers[i];
        if (current == layer.ffn_gate_exps) {
            return layer.ffn_up_exps;
        }
        if (current == layer.ffn_up_exps) {
            return layer.ffn_down_exps;
        }
        if (current == layer.ffn_down_exps) {
            for (size_t j = i + 1; j < n_layer; ++j) {
                const auto & next = model.layers[j];
                if (qwen4_overlap_host_bank(next.ffn_gate_exps) && qwen4_overlap_host_bank(next.ffn_up_exps) &&
                        qwen4_overlap_host_bank(next.ffn_down_exps)) {
                    return next.ffn_gate_exps;
                }
            }
            break;
        }
    }
    return nullptr;
}

void qwen4_overlap_release(llama_context * lctx) {
    std::unique_ptr<qwen4_expert_overlap> dropped;
    {
        std::lock_guard<std::mutex> lock(qwen4_overlap_mutex);
        auto it = qwen4_overlap_contexts.find(lctx);
        if (it != qwen4_overlap_contexts.end()) {
            dropped = std::move(it->second);
            qwen4_overlap_contexts.erase(it);
        }
    }
}

} // namespace
