// What a display server meets after hours: GPU work that ends while another thread is in a slow kernel call, a large
// readback next to other threads' work, and what the pools keep after a burst.
namespace long_run_tests {

using namespace std::chrono_literals;
using namespace texture_transfer_tests;
using piano::a830::render::detail::Device;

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

void retire_during_kernel_call()
{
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

} // namespace long_run_tests
