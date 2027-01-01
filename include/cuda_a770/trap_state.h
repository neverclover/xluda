#pragma once
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace a770 {

struct TrapStateSnapshot {
    int64_t trap_flag = 0;
    int64_t trap_return_code = 710;
    bool clear_on_sync = false;
    uint64_t trap_event_count = 0;
    uint64_t context_reset_count = 0;
    uint64_t sync_calls_count = 0;
    std::vector<std::pair<int64_t, int64_t>> thread_last_errors;
};

/* Thread-safe host trap state matching tools/trap_flag_context_model.py slot vs flag lifetimes.
 * A pure USM flag CAS in device code writes trap_flag only; observe_device_flag() mirrors it.
 */
class TrapStateCore {
public:
    TrapStateCore(int64_t trap_return_code = 710, bool clear_on_sync = false)
        : trap_return_code_(trap_return_code), clear_on_sync_(clear_on_sync) {
        if (trap_return_code == 0) {
            throw std::invalid_argument("trap_return_code must be nonzero");
        }
    }

    bool device_trap(int64_t code, int64_t thread_id) {
        if (code == 0) throw std::invalid_argument("trap code must be nonzero");
        std::lock_guard<std::mutex> lk(mu_);
        ++trap_event_count_;
        slots_[thread_id] = trap_return_code_;
        if (trap_flag_ != 0) return false;
        trap_flag_ = code;
        return true;
    }

    void observe_device_flag(int64_t raw_flag) {
        std::lock_guard<std::mutex> lk(mu_);
        trap_flag_ = raw_flag;
    }

    int64_t sync(int64_t thread_id = 0) {
        (void)thread_id;
        std::lock_guard<std::mutex> lk(mu_);
        ++sync_calls_count_;
        if (trap_flag_ == 0) return 0;
        if (clear_on_sync_) trap_flag_ = 0;
        return trap_return_code_;
    }

    int64_t get_last_error(int64_t thread_id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(thread_id);
        if (it == slots_.end()) return 0;
        int64_t v = it->second;
        slots_.erase(it);
        return v;
    }

    int64_t peek_last_error(int64_t thread_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = slots_.find(thread_id);
        return it == slots_.end() ? 0 : it->second;
    }

    void set_last_error(int64_t code, int64_t thread_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (code == 0) slots_.erase(thread_id);
        else slots_[thread_id] = code;
    }

    void reset_context() {
        std::lock_guard<std::mutex> lk(mu_);
        trap_flag_ = 0;
        slots_.clear();
        ++context_reset_count_;
        ++reset_epoch_;
    }

    uint64_t reset_epoch() const {
        std::lock_guard<std::mutex> lk(mu_);
        return reset_epoch_;
    }

    TrapStateSnapshot snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        TrapStateSnapshot s;
        s.trap_flag = trap_flag_;
        s.trap_return_code = trap_return_code_;
        s.clear_on_sync = clear_on_sync_;
        s.trap_event_count = trap_event_count_;
        s.context_reset_count = context_reset_count_;
        s.sync_calls_count = sync_calls_count_;
        for (const auto& kv : slots_) {
            if (kv.second != 0) s.thread_last_errors.emplace_back(kv.first, kv.second);
        }
        return s;
    }

private:
    mutable std::mutex mu_;
    int64_t trap_flag_ = 0;
    int64_t trap_return_code_;
    bool clear_on_sync_;
    uint64_t trap_event_count_ = 0;
    uint64_t context_reset_count_ = 0;
    uint64_t sync_calls_count_ = 0;
    uint64_t reset_epoch_ = 0;
    std::map<int64_t, int64_t> slots_;
};

}  // namespace a770
