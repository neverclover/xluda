#pragma once
#include <cstdint>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace a770 {

/* Bounded LRU with batch eviction matching tools/cache_fingerprint_retry_model.py:
 * - front of list = oldest (LRU), back = MRU.
 * - contains() is pure membership: no promotion, no hit/miss counters.
 * - try_get() promotes on hit and increments hits; on miss increments misses.
 *   Falsey values (e.g. empty string "") are valid hits (key presence decides hit).
 * - put_ptr() with nullptr value is rejected before any state/counter change (None semantics).
 *   Existing-key put never evicts: updates value, moves to MRU, increments puts only.
 *   New key at size >= capacity: increments evictions_events by 1, evicts oldest until
 *   size <= capacity - evict_count, then inserts at MRU and increments puts.
 * - clear() removes entries, preserves cumulative stats and records 0 evictions.
 * Guard externally by one mutex for thread-safety.
 */
template <typename Key, typename Value>
class BoundedLru {
public:
    struct Stats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t puts = 0;
        uint64_t evictions_events = 0;
        uint64_t evicted_entries = 0;
        uint64_t size = 0;
        uint64_t capacity = 0;
        uint64_t evict_count = 0;
    };

    BoundedLru(uint32_t capacity, uint32_t evict_count)
        : capacity_(capacity), evict_count_(evict_count) {
        if (capacity == 0 || evict_count == 0 || evict_count > capacity) {
            throw std::invalid_argument("invalid LRU capacity/evict_count");
        }
    }

    bool contains(const Key& key) const {
        return entries_.find(key) != entries_.end();
    }

    bool try_get(const Key& key, Value* out_val) {
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            ++stats_.misses;
            return false;
        }
        ++stats_.hits;
        order_.splice(order_.end(), order_, it->second.it);
        if (out_val) *out_val = it->second.value;
        return true;
    }

    bool put_ptr(const Key& key, const Value* value) {
        if (!value) return false;
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            it->second.value = *value;
            order_.splice(order_.end(), order_, it->second.it);
            ++stats_.puts;
            return true;
        }
        if (order_.size() >= static_cast<size_t>(capacity_)) {
            ++stats_.evictions_events;
            const size_t target = static_cast<size_t>(capacity_ - evict_count_);
            while (order_.size() > target) {
                auto oldest = order_.begin();
                entries_.erase(*oldest);
                order_.erase(oldest);
                ++stats_.evicted_entries;
            }
        }
        order_.push_back(key);
        Entry e{*value, std::prev(order_.end())};
        entries_.emplace(key, std::move(e));
        ++stats_.puts;
        return true;
    }

    void put(const Key& key, const Value& value) {
        (void)put_ptr(key, &value);
    }

    void clear() {
        entries_.clear();
        order_.clear();
    }

    Stats stats() const {
        Stats s = stats_;
        s.size = static_cast<uint64_t>(order_.size());
        s.capacity = capacity_;
        s.evict_count = evict_count_;
        return s;
    }

    size_t size() const { return order_.size(); }

    bool key_at_mru(size_t index, Key& out_key) const {
        if (index >= order_.size()) return false;
        auto rit = order_.rbegin();
        std::advance(rit, static_cast<typename std::list<Key>::difference_type>(index));
        out_key = *rit;
        return true;
    }

    std::vector<Key> keys_mru_to_lru() const {
        return std::vector<Key>(order_.rbegin(), order_.rend());
    }

private:
    struct Entry {
        Value value;
        typename std::list<Key>::iterator it;
    };
    uint32_t capacity_;
    uint32_t evict_count_;
    Stats stats_{};
    std::list<Key> order_;
    std::unordered_map<Key, Entry> entries_;
};

}  // namespace a770
