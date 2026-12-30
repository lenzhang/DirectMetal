// What a display server meets after hours: GPU work that ends while another thread is in a slow kernel call, a large
// readback next to other threads' work, and what the pools keep after a burst.
namespace long_run_tests {

using namespace std::chrono_literals;
using namespace texture_transfer_tests;
using piano::a830::render::detail::Device;
using piano::a830::render::detail::TransientCredit;

// Holds the next call of one method inside the "kernel" until open(). For WaitFence: the next one that may block.
struct GateTransport final : piano::a830::detail::Transport {
    test::GraphicsMock mock{true, {.max_jobs = Device::max_inflight_jobs}};

    void arm(unsigned method)
    {
        std::lock_guard lock(mutex_);
        method_ = method;
        armed_ = true;
        entered_ = open_ = false;
    }
    void await_entry()
    {
        std::unique_lock lock(mutex_);
        require(changed_.wait_for(lock, 10s, [&] { return entered_; }), "the thread reaches the kernel call");
    }
    void open()
    {
        std::lock_guard lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

    IOReturn call(unsigned method, const void* in, size_t size, void* out, size_t* used) override
    {
        const bool blocks = method != NativeAdrenoMethodWaitFence ||
            static_cast<const NativeAdrenoAbiWaitFence*>(in)->timeout_ns;
        if (std::unique_lock lock(mutex_); armed_ && blocks && method == method_) {
            armed_ = false;
            entered_ = true;
            changed_.notify_all();
            changed_.wait(lock, [&] { return open_; });
        }
        return mock.call(method, in, size, out, used);
    }
    IOReturn map_cpu(unsigned token, bool coherent, uintptr_t& address, size_t& bytes) override
    {
        return mock.map_cpu(token, coherent, address, bytes);
    }
    IOReturn unmap_cpu(unsigned token, uintptr_t address) override { return mock.unmap_cpu(token, address); }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    unsigned method_ = 0;
    bool armed_ = false, entered_ = false, open_ = false;
};

std::shared_ptr<RenderCompletion> completion()
{
    return std::make_shared<RenderCompletion>(std::make_shared<piano::a830::detail::timing::EndpointRecords>());
}

// One job of its own in the ring.
void queue_job(DirectRenderEngine& engine, const RenderBuffer& from, const RenderBuffer& to,
               std::shared_ptr<RenderCompletion> done = {})
{
    RenderResidencyScope scope({}, std::move(done));
    queue_reader(engine, from, to);
    engine.submit_queued();
}

// ready() speaks of the jobs issued so far. A command buffer goes to the retirement executor after its submitted point
// (submit_queued), and that waits for a job of it that any thread has in the kernel.
void submitted_point_covers_kernel_call()
{
    auto io = std::make_shared<GateTransport>();
    io->mock.set_deferred_retire(Device::max_inflight_jobs);
    DirectRenderEngine engine(io, render_aperture);
    const auto from = engine.allocate(4096), to = engine.allocate(4096);
    const auto both = completion();
    queue_job(engine, from, to, both);
    require(io->mock.retire_oldest(), "the GPU ends the first pass");
    engine.poll_completed();
    require(both->ready(), "between two passes nothing is issued");
    io->arm(NativeAdrenoMethodSubmitJob);
    auto slow = std::async(std::launch::async, [&] { queue_job(engine, from, to, both); });
    io->await_entry();
    auto submitted = std::async(std::launch::async, [&] {
        engine.submit_queued();
        return both->ready();
    });
    const bool waits = submitted.wait_for(200ms) == std::future_status::timeout;
    io->open();
    slow.get();
    require(!submitted.get() && waits, "the submitted point waits for the second pass, which is pending from there on");
    require(io->mock.retire_oldest(), "the GPU ends the second pass");
    engine.drain();
    require(both->ready() && io->mock.violations().empty(), "both passes retire");
}

void retire_during_kernel_call()
{
    submitted_point_covers_kernel_call();
    for (const auto held : {NativeAdrenoMethodSubmitJob, NativeAdrenoMethodWaitFence})
        for (const bool discarded : {false, true}) {
            const std::string name = std::string(held == NativeAdrenoMethodSubmitJob ? "SubmitJob" : "WaitFence") +
                (discarded ? ", discarded" : "");
            auto io = std::make_shared<GateTransport>();
            io->mock.set_deferred_retire(Device::max_inflight_jobs);
            DirectRenderEngine engine(io, render_aperture);
            const auto from = engine.allocate(4096), to = engine.allocate(4096);
            const auto first = completion(), second = completion();
            queue_job(engine, from, to); // A job that only the engine's own waits report.
            queue_job(engine, from, to, first);
            if (held == NativeAdrenoMethodWaitFence)
                queue_job(engine, from, to, second);

            io->arm(held);
            auto slow = std::async(std::launch::async, [&] {
                if (held == NativeAdrenoMethodSubmitJob)
                    queue_job(engine, from, to, second);
                else
                    engine.drain();
            });
            io->await_entry();
            if (discarded)
                io->mock.discard_pending();
            else
                require(io->mock.retire_oldest() && io->mock.retire_oldest(), "the GPU ends the first two jobs");
            uint64_t observed = 0;
            auto retire = std::async(std::launch::async, [&] { return engine.retire_completion(*first, 1'000'000'000, observed); });
            const bool meanwhile = retire.wait_for(5s) == std::future_status::ready;
            const bool ready = first->ready();
            const bool later = held == NativeAdrenoMethodWaitFence && second->ready();
            io->open();
            retire.get();
            require(meanwhile && ready && observed, name + ": an ended job retires while another thread is in the kernel");
            require(first->discarded == discarded, name + ": the completion has its own outcome");
            require(!later, name + ": a later job is not retired with it");
            bool reported = false;
            try {
                slow.get();
                engine.drain();
            } catch (const std::system_error& error) {
                reported = error.code().value() == NativeAdrenoAbiFenceDiscarded;
                if (!reported)
                    throw;
            }
            // The drain began before the other thread took the jobs: a lost one is still its news.
            require(reported == (discarded && held == NativeAdrenoMethodWaitFence), name + ": a drain reports a lost job once");
            require(io->mock.retire_all() <= 1, "at most the last job was left");
            engine.drain();
            require(second->ready() && !engine.pending_count() && !engine.lost(), name + ": the slow thread's job retires too");
            require(io->mock.violations().empty(), name + ": no memory of a running job is released");
        }
}

// Pages whose first access stops the thread that makes it until release(): a CPU copy of any length.
class StoppedPages {
public:
    explicit StoppedPages(size_t bytes)
        : bytes_((bytes + 16383) & ~size_t(16383)),
          data_(static_cast<std::byte*>(mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0)))
    {
        require(data_ != MAP_FAILED, "pages for the stopped copy");
        struct sigaction action{};
        action.sa_sigaction = [](int signal, siginfo_t* info, void*) {
            auto* pages = current_.load();
            auto* at = static_cast<std::byte*>(info->si_addr);
            if (!pages || at < pages->data_ || at >= pages->data_ + pages->bytes_) {
                ::signal(signal, SIG_DFL);
                return;
            }
            pages->reached_ = true;
            while (!pages->released_)
                usleep(100);
            mprotect(pages->data_, pages->bytes_, PROT_READ | PROT_WRITE);
        };
        action.sa_flags = SA_SIGINFO;
        sigaction(SIGBUS, &action, &old_bus_);
        sigaction(SIGSEGV, &action, &old_segv_);
    }
    ~StoppedPages()
    {
        current_ = nullptr;
        sigaction(SIGBUS, &old_bus_, nullptr);
        sigaction(SIGSEGV, &old_segv_, nullptr);
        munmap(data_, bytes_);
    }
    StoppedPages(const StoppedPages&) = delete;
    StoppedPages& operator=(const StoppedPages&) = delete;

    std::span<std::byte> bytes() const { return {data_, bytes_}; }
    void protect()
    {
        reached_ = released_ = false;
        current_ = this;
        require(!mprotect(data_, bytes_, PROT_NONE), "close the pages");
    }
    void await_access() const
    {
        for (const auto limit = std::chrono::steady_clock::now() + 10s; !reached_; usleep(100))
            require(std::chrono::steady_clock::now() < limit, "the CPU copy reaches the pages");
    }
    void release() { released_ = true; }

private:
    static inline std::atomic<StoppedPages*> current_{nullptr};
    size_t bytes_;
    std::byte* data_;
    std::atomic<bool> reached_{false}, released_{false};
    struct sigaction old_bus_{}, old_segv_{};
};

void readback_outside_order()
{
    Fixture f;
    const auto from = f.engine.allocate(4096), to = f.engine.allocate(4096);
    const auto during = [&](StoppedPages& pages, const std::string& name, auto&& copy) {
        pages.protect();
        auto slow = std::async(std::launch::async, copy);
        pages.await_access();
        auto other = std::async(std::launch::async, [&] { queue_job(f.engine, from, to); });
        const bool meanwhile = other.wait_for(5s) == std::future_status::ready;
        pages.release();
        slow.get();
        other.get();
        require(meanwhile, name + ": another thread submits during the CPU copy");
        f.engine.drain();
        require(f.transport->violations().empty(), name + ": no memory of a running job is released");
    };
    for (const auto mode : {M::ubwc, M::tiled, M::linear}) {
        const std::string name = mode == M::ubwc ? "UBWC readback" : mode == M::tiled ? "tiled readback" : "linear readback";
        const auto t = texture(f.engine, {.format = F::bgra8_unorm, .mode = mode, .width = 258, .height = 131}, 7);
        const auto region = transfer(t.layout, {});
        std::vector<std::byte> expected(region.size);
        cpu_view(region).copy(t.reference.contents().data(), expected.data(), false);
        expected = stored(std::move(expected), region);
        StoppedPages out(region.size);
        during(out, name, [&] { f.engine.transfer_texture(region, t.gpu, out.bytes().data(), false); });
        require(std::ranges::equal(out.bytes().first(region.size), expected), name + ": every byte arrives");
    }
    {
        // A copy the 2D engine cannot do reads its source on the CPU.
        const tex::TextureSpec wide{.format = F::rgba32_float, .mode = M::tiled, .width = 19, .height = 9, .samples = 4};
        const auto t = texture(f.engine, wide, 8);
        const auto destination = texture(f.engine, wide, 9);
        StoppedPages pages(t.layout.size_bytes());
        std::ranges::copy(t.reference.contents(), pages.bytes().begin());
        const auto source = f.engine.import(pages.bytes(), std::make_shared<int>());
        const auto region = transfer(t.layout, {});
        during(pages, "CPU texture copy", [&] { f.engine.copy_texture(region, source, region, destination.gpu); });
        std::vector<std::byte> read(region.size), expected(region.size);
        region.copy(t.reference.contents().data(), expected.data(), false);
        region.copy(destination.gpu.contents().data(), read.data(), false);
        require(read == expected, "CPU texture copy: every byte arrives");
    }
}

// A burst leaves 64 small BOs. Each frame after it needs two.
void transient_burst_decay()
{
    auto io = std::make_shared<RetryTransport>();
    auto device = std::make_shared<Device>(io, render_aperture);
    std::vector<std::shared_ptr<piano::a830::render::detail::Allocation>> burst;
    for (unsigned i = 0; i < 64; ++i)
        burst.push_back(device->take_transient(4096, false, false));
    for (auto& bo : burst)
        device->recycle_transient(std::move(bo));
    require(device->transient_pool.size() == 64, "the pool keeps the burst's BOs for a while");
    const auto allocs = io->bo_allocs;
    for (const auto end = std::chrono::steady_clock::now() + 3 * TransientCredit::sample_period;
         std::chrono::steady_clock::now() < end; std::this_thread::sleep_for(2ms)) {
        auto a = device->take_transient(4096, false, false), b = device->take_transient(4096, false, false);
        device->recycle_transient(std::move(a));
        device->recycle_transient(std::move(b));
        device->expire_transient_pool();
    }
    require(device->transient_pool.size() == 2, "steady frames keep the BOs they use, not the burst's (" +
            std::to_string(device->transient_pool.size()) + " left)");
    require(io->bo_allocs == allocs, "and allocate none");
}

void index_snapshot_idle()
{
    Fixture f;
    auto pool = std::make_shared<IndexSnapshotPool>(16 * 1024 * 1024, true);
    unsigned allocated = 0;
    const auto arena = [&] {
        auto out = std::make_shared<IndexSnapshots>(pool);
        const std::array<uint16_t, 3> source{0, 1, 2};
        out->copy(std::as_bytes(std::span(source)), vfd::IndexType::UInt16, 0,
                  [&](size_t size) { ++allocated; return f.engine.allocate(size); });
        return out;
    };
    const auto live = [&] { return f.transport->stats().live_bos; };
    const auto falls_to = [&](size_t count) {
        for (const auto limit = std::chrono::steady_clock::now() + 5s; live() > count; std::this_thread::sleep_for(1ms))
            if (std::chrono::steady_clock::now() > limit)
                return false;
        return live() == count;
    };
    const auto start = live();
    for (unsigned round = 0; round < 2; ++round) {
        // 256 command buffers wait for the GPU: the whole pool.
        std::vector<std::shared_ptr<IndexSnapshots>> backlog;
        for (unsigned i = 0; i < 256; ++i)
            backlog.push_back(arena());
        require(live() == start + 256 && !pool->stats().fallbacks, "one block for each command buffer in flight");
        backlog.clear();
        for (const auto end = std::chrono::steady_clock::now() + 1s;
             std::chrono::steady_clock::now() < end; std::this_thread::sleep_for(1ms))
            arena();
        require(live() == start + 1, "steady command buffers keep the one block they use (" +
                std::to_string(live() - start) + " left)");
        // A client that draws less often than the period takes the same block each time.
        const auto before = allocated;
        for (unsigned draw = 0; draw < 3; ++draw) {
            std::this_thread::sleep_for(2 * 250ms);
            arena();
        }
        require(live() == start + 1 && allocated == before, "a slow client's block stays (" +
                std::to_string(allocated - before) + " allocated again)");
        std::vector<std::shared_ptr<IndexSnapshots>> several;
        for (unsigned i = 0; i < 8; ++i)
            several.push_back(arena());
        several.clear();
        require(falls_to(start + 1), "an idle pool keeps one");
    }
    // The timer is armed.
    {
        const auto one = arena(), two = arena();
    }
    pool.reset();
    require(falls_to(start), "the pool may end before its timer");
}

} // namespace long_run_tests
