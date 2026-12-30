/* SPDX-License-Identifier: MIT */
#pragma once

#include "DirectRenderEngine.hpp"
#include "../MappedCopy.hpp"

#include <dispatch/dispatch.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <mutex>
#include <new>

namespace piano::a830::render {

// Blocks go back to the pool when their command buffer retires. Every command buffer that waits for the GPU holds a block, so a
// backlog leaves more of them than the load after it needs: the pool frees those idle for idle_period, but not the last one,
// which a client that draws once a second takes each time.
class IndexSnapshotPool : public std::enable_shared_from_this<IndexSnapshotPool> {
public:
    static constexpr size_t min_block = 64 * 1024;
    static constexpr size_t max_block = 4 * 1024 * 1024;
    static constexpr auto idle_period = std::chrono::milliseconds(250);

    explicit IndexSnapshotPool(size_t capacity = 16 * 1024 * 1024, bool defer_releases = false)
        : capacity_(capacity), defer_releases_(defer_releases) { idle_.reserve(capacity / min_block); }

    struct Block {
        RenderBuffer buffer;
        bool pooled;
        bool allocated;
    };

    template<class Allocate>
    Block acquire(size_t size, Allocate&& allocate)
    {
        bool pooled;
        {
            std::lock_guard lock(mutex_);
            auto best = idle_.end();
            for (auto it = idle_.end(); it != idle_.begin();) { // the newest that fits, so that the others expire
                --it;
                if (it->buffer.size() >= size && (best == idle_.end() || it->buffer.size() < best->buffer.size()))
                    best = it;
            }
            if (best != idle_.end()) {
                auto buffer = std::move(best->buffer);
                idle_.erase(best);
                return {std::move(buffer), true, false};
            }
            pooled = size >= min_block && size <= max_block && size <= capacity_ - reserved_;
            if (pooled)
                reserved_ += size;
            else
                ++fallbacks_;
        }
        try {
            auto buffer = allocate(size);
            if (pooled) {
                std::lock_guard lock(mutex_);
                high_water_ = std::max(high_water_, reserved_);
            }
            return {std::move(buffer), pooled, true};
        } catch (...) {
            if (pooled) {
                std::lock_guard lock(mutex_);
                reserved_ -= size;
            }
            throw;
        }
    }

    void recycle(std::vector<Block> blocks) noexcept
    {
        size_t spill_bytes = 0;
        {
            std::lock_guard lock(mutex_);
            const auto now = Clock::now();
            for (auto& block : blocks) {
                if (block.pooled)
                    idle_.push_back({std::move(block.buffer), now});
                else
                    spill_bytes = std::min(max_block, spill_bytes + std::min(max_block, size_t(block.buffer.size())));
            }
            if (idle_.size() > 1 && !expiry_armed_)
                arm_expiry_locked(idle_.front().since + idle_period - now);
        }
        // Release spill BOs together. Bound deferred memory and release
        // immediately under sustained pressure, outside the pool lock.
        if (!defer_releases_ || !spill_bytes || spill_bytes >= max_block ||
            releasing_.exchange(true, std::memory_order_acq_rel))
            return;
        auto* spill = new (std::nothrow) Spill{shared_from_this(), std::move(blocks)};
        if (!spill) {
            releasing_.store(false, std::memory_order_release);
            return;
        }
        dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), spill, [](void* work) {
            std::unique_ptr<Spill> pending(static_cast<Spill*>(work));
            pending->blocks.clear();
            pending->pool->releasing_.store(false, std::memory_order_release);
        });
    }

    struct Stats { size_t high_water_bytes, fallbacks; };
    Stats stats() const
    {
        std::lock_guard lock(mutex_);
        return {high_water_, fallbacks_};
    }

private:
    using Clock = std::chrono::steady_clock;
    struct Idle {
        RenderBuffer buffer;
        Clock::time_point since;
    };

    void arm_expiry_locked(Clock::duration delay) noexcept
    {
        auto* pool = new (std::nothrow) std::weak_ptr<IndexSnapshotPool>(weak_from_this());
        if (!pool)
            return; // the next recycle arms it
        expiry_armed_ = true;
        dispatch_after_f(dispatch_time(DISPATCH_TIME_NOW, std::chrono::nanoseconds(delay).count()),
                         dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), pool, [](void* work) {
            const std::unique_ptr<std::weak_ptr<IndexSnapshotPool>> owned(static_cast<std::weak_ptr<IndexSnapshotPool>*>(work));
            if (const auto live = owned->lock())
                live->expire();
        });
    }

    void expire() noexcept
    {
        // One at a time, each freed outside the lock.
        for (;;) {
            RenderBuffer victim;
            std::lock_guard lock(mutex_);
            expiry_armed_ = false;
            if (idle_.size() <= 1)
                return;
            const auto left = idle_.front().since + idle_period - Clock::now();
            if (left > Clock::duration::zero())
                return arm_expiry_locked(left);
            victim = std::move(idle_.front().buffer);
            reserved_ -= victim.size();
            idle_.erase(idle_.begin());
        }
    }

    struct Spill {
        std::shared_ptr<IndexSnapshotPool> pool;
        std::vector<Block> blocks;
    };
    const size_t capacity_;
    const bool defer_releases_;
    std::atomic<bool> releasing_{false};
    mutable std::mutex mutex_;
    std::vector<Idle> idle_; // Oldest first.
    bool expiry_armed_ = false;
    size_t reserved_ = 0, high_water_ = 0, fallbacks_ = 0;
};

// One arena per Metal command buffer. A full block stays put because an
// earlier encoder may have already submitted commands that name its IOVA.
// The shared lease is also carried by RenderCommands independently of the
// Metal object, including queued, unretired and quarantined submissions.
class IndexSnapshots : public std::enable_shared_from_this<IndexSnapshots> {
public:
    static constexpr size_t alignment = 64;

    explicit IndexSnapshots(std::shared_ptr<IndexSnapshotPool> pool) : pool_(std::move(pool)) {}
    ~IndexSnapshots() { pool_->recycle(std::move(blocks_)); }

    static size_t add_hint(size_t hint, size_t bytes)
    {
        constexpr size_t cap = IndexSnapshotPool::max_block;
        return bytes > cap ? std::max(hint, IndexSnapshotPool::min_block) : std::min(cap, hint + aligned(bytes));
    }

    struct Snapshot { BufferView view; };
    struct Stats { size_t bytes, allocations, spills; };
    Stats stats() const
    {
        return {bytes_, size_t(std::ranges::count(blocks_, true, &IndexSnapshotPool::Block::allocated)),
                size_t(std::ranges::count(blocks_, false, &IndexSnapshotPool::Block::pooled))};
    }

    template<class Allocate>
    Snapshot copy(std::span<const std::byte> source, vfd::IndexType type, size_t hint, Allocate&& allocate)
    {
        const auto size = source.size();
        const size_t element = type == vfd::IndexType::UInt16 ? 2 : 4;
        if (!size || size % element)
            throw std::invalid_argument("unaligned Direct index snapshot");
        auto offset = aligned(cursor_);
        if (blocks_.empty() || offset > blocks_.back().buffer.size() ||
            size > blocks_.back().buffer.size() - offset) {
            size_t capacity = size;
            if (size <= IndexSnapshotPool::max_block)
                capacity = std::bit_ceil(std::max({size, next_capacity_,
                                                  std::min(hint, IndexSnapshotPool::max_block)}));
            if (blocks_.size() == blocks_.capacity())
                blocks_.reserve(std::max(size_t(1), blocks_.size() * 2));
            try {
                blocks_.push_back(pool_->acquire(capacity, allocate));
            } catch (const std::exception&) {
                if (capacity == size)
                    throw;
                // The growth hint is optional under aperture/BO pressure.
                // This block can still be safely held until retirement.
                blocks_.push_back(pool_->acquire(size, allocate));
            }
            if (size <= IndexSnapshotPool::max_block)
                next_capacity_ = std::min(capacity, IndexSnapshotPool::max_block / 2) * 2;
            offset = 0;
        }
        auto view = blocks_.back().buffer.suballocate(offset, size, shared_from_this());
        auto bytes = view.contents();
        // The source can be an app pointer or a client surface: copy it with aligned accesses (W-088).
        copy_mapped(bytes.data(), source.data(), size);
        cursor_ = offset + size;
        bytes_ += size;
        return {{std::move(view), 0, size}};
    }

private:
    static size_t aligned(size_t bytes) { return (bytes + alignment - 1) & ~(alignment - 1); }

    std::shared_ptr<IndexSnapshotPool> pool_;
    std::vector<IndexSnapshotPool::Block> blocks_;
    size_t cursor_ = 0, next_capacity_ = IndexSnapshotPool::min_block, bytes_ = 0;
};

} // namespace piano::a830::render
