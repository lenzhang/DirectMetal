/* SPDX-License-Identifier: MIT */
// The transport's use of the kernel's progress page and of accepted frees, on the real Memory, Device::allocate and
// Device::retire_prefix over a kernel that answers as NativeAdrenoUserClient does. No engine and no shader.
#include "DirectRenderTransport.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>

using namespace piano::a830::render;
using namespace piano::a830::render::detail;

namespace {
unsigned checks;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } ++checks; } while (0)

constexpr uint64_t window_start = UINT64_C(0x100000000), page_bytes = 4096;

struct Kernel final : piano::a830::detail::Transport {
    struct Bo { uint64_t bytes = 0, iova = 0; std::byte* cpu = nullptr; };
    alignas(4096) NativeAdrenoAbiProgress page{};
    bool has_page = true, busy = false, sweep_on_alloc = false;
    uint64_t window = 1u << 20, handles = 0, accepted = 0;
    std::vector<uint64_t> sequences; // the replies of the next accepted frees, when not in order
    std::map<uint64_t, Bo> bos;
    std::map<uint64_t, IOReturn> outcomes; // of every issued fence; none: pending
    std::vector<uint64_t> mapped_at;
    unsigned waits = 0, frees = 0, page_maps = 0, page_unmaps = 0;

    Kernel() { page.generation = 1; }

    template<class T> static IOReturn answer(void* out, size_t* bytes, const T& value)
    {
        CHECK(out && bytes && *bytes >= sizeof(value));
        std::memcpy(out, &value, sizeof(value));
        *bytes = sizeof(value);
        return kIOReturnSuccess;
    }
    template<class T> static T read(const void* in, size_t bytes)
    {
        T value;
        CHECK(in && bytes == sizeof(value));
        std::memcpy(&value, in, sizeof(value));
        return value;
    }

    IOReturn call(unsigned method, const void* in, size_t size, void* out, size_t* used) override
    {
        switch (method) {
        case NativeAdrenoMethodQuery: {
            NativeAdrenoAbiParams params{};
            params.abi_version = NativeAdrenoAbiVersion;
            params.input_bits = 36;
            params.max_bo_bytes = window;
            params.flags = 64u << NativeAdrenoParamsPinLimitShift;
            return answer(out, used, params);
        }
        case NativeAdrenoMethodGetDeviceInfo: {
            NativeAdrenoAbiDeviceInfo info{};
            info.flags = NativeAdrenoDeviceClientIova;
            info.va_start = window_start;
            info.va_size = window;
            return answer(out, used, info);
        }
        case NativeAdrenoMethodBoAlloc: {
            if (sweep_on_alloc) // NativeAdrenoUserClient::allocBo finishes the accepted frees that are due first
                __atomic_store_n(&page.reclaimed, accepted, __ATOMIC_RELEASE);
            bos[++handles].bytes = read<NativeAdrenoAbiBoAlloc>(in, size).bytes;
            return answer(out, used, NativeAdrenoAbiBoAllocReply{handles});
        }
        case NativeAdrenoMethodBoMap: {
            const auto map = read<NativeAdrenoAbiBoMap>(in, size);
            bos.at(map.handle).iova = map.iova;
            mapped_at.push_back(map.iova);
            return answer(out, used, NativeAdrenoAbiBoMapReply{map.iova});
        }
        case NativeAdrenoMethodBoCpuMap: {
            auto& bo = bos.at(read<NativeAdrenoAbiBoCpuMap>(in, size).handle);
            return answer(out, used, NativeAdrenoAbiBoCpuMapReply{uint32_t(handles), 0, bo.bytes});
        }
        case NativeAdrenoMethodBoCpuUnmap:
            return kIOReturnSuccess;
        case NativeAdrenoMethodBoFree: {
            ++frees;
            const auto handle = read<NativeAdrenoAbiBoFree>(in, size).handle;
            if (!bos.contains(handle))
                return kIOReturnBadArgument;
            if (busy && !out)
                return kIOReturnBusy;
            bos.erase(handle);
            if (!out)
                return kIOReturnSuccess;
            uint64_t sequence = 0;
            if (busy) {
                sequence = ++accepted;
                if (!sequences.empty()) {
                    sequence = sequences.front();
                    sequences.erase(sequences.begin());
                }
            }
            CHECK(used && *used == sizeof(uint64_t));
            std::memcpy(out, &sequence, sizeof(sequence));
            return kIOReturnSuccess;
        }
        case NativeAdrenoMethodWaitFence: {
            ++waits;
            const auto found = outcomes.find(read<NativeAdrenoAbiWaitFence>(in, size).fence);
            return found == outcomes.end() ? kIOReturnTimeout : found->second;
        }
        default:
            return kIOReturnUnsupported;
        }
    }
    IOReturn map_cpu(unsigned token, bool, uintptr_t& address, size_t& bytes) override
    {
        if (token == NativeAdrenoProgressType) {
            if (!has_page)
                return kIOReturnNoMemory;
            ++page_maps;
            address = reinterpret_cast<uintptr_t>(&page);
            bytes = 16384;
            return kIOReturnSuccess;
        }
        auto& bo = bos.at(token);
        bo.cpu = static_cast<std::byte*>(std::aligned_alloc(page_bytes, bo.bytes));
        address = reinterpret_cast<uintptr_t>(bo.cpu);
        bytes = bo.bytes;
        return kIOReturnSuccess;
    }
    IOReturn unmap_cpu(unsigned token, uintptr_t address) override
    {
        if (token == NativeAdrenoProgressType) {
            CHECK(address == reinterpret_cast<uintptr_t>(&page));
            ++page_unmaps;
        } else {
            std::free(reinterpret_cast<void*>(address));
        }
        return kIOReturnSuccess;
    }
};

// Jobs in flight, each a command of its own with written endpoints.
struct Jobs {
    std::array<uint64_t, 2> ticks{1, 2};
    std::vector<std::shared_ptr<Commands>> commands;
    void add(Device& device, uint64_t queue, uint64_t fence)
    {
        auto job = std::make_shared<Commands>();
        auto& chunk = job->chunks.emplace_back();
        chunk.wire.queue = queue;
        chunk.timestamps = reinterpret_cast<std::byte*>(ticks.data());
        commands.push_back(job);
        PendingSubmission entry;
        entry.commands = std::move(job);
        entry.fence = fence;
        device.pending.push_back(std::move(entry));
    }
    bool succeeded(size_t i) const { return commands[i]->chunks[0].retired_ok; }
};

unsigned drain_seven(bool with_page)
{
    const auto kernel = std::make_shared<Kernel>();
    kernel->has_page = with_page;
    Device device(kernel, {});
    Jobs jobs;
    for (uint64_t fence = 1; fence <= 7; ++fence) {
        jobs.add(device, 0, fence);
        kernel->outcomes[fence] = kIOReturnSuccess;
    }
    kernel->page.issued = 7;
    kernel->page.queues[0].completed = 7; // published before the first WaitFence returned
    std::vector<PendingSubmission> retired;
    bool discarded = false;
    std::lock_guard guard(device.queue);
    CHECK(device.retire_prefix(7, retired, 1'000'000'000, discarded, kIOReturnSuccess) == kIOReturnSuccess);
    CHECK(retired.size() == 7 && !discarded && device.pending.empty());
    for (size_t i = 0; i < 7; ++i)
        CHECK(jobs.succeeded(i));
    return kernel->waits;
}

void sibling_past_a_failure()
{
    const auto kernel = std::make_shared<Kernel>();
    Device device(kernel, {});
    Jobs jobs;
    // Fence 2 hung; 3 and 5 of the other queue ran past it, 4 was discarded with it.
    for (uint64_t fence = 1; fence <= 5; ++fence) {
        jobs.add(device, fence == 3 || fence == 5, fence);
        kernel->outcomes[fence] = fence == 2 || fence == 4 ? NativeAdrenoAbiFenceDiscarded : kIOReturnSuccess;
    }
    kernel->page.issued = 5;
    kernel->page.queues[0] = {4, 4};
    kernel->page.queues[1] = {5, 0};
    std::vector<PendingSubmission> retired;
    bool discarded = false;
    std::lock_guard guard(device.queue);
    CHECK(device.retire_prefix(5, retired, 1'000'000'000, discarded) == kIOReturnSuccess);
    CHECK(discarded && retired.size() == 5);
    for (size_t i = 0; i < 5; ++i)
        CHECK(jobs.succeeded(i) == (i != 1 && i != 3));
    CHECK(kernel->waits == 3); // 1, 2 and 4: the page does not vouch for anything up to a hole
}

void pending_and_closed()
{
    const auto kernel = std::make_shared<Kernel>();
    Device device(kernel, {});
    Jobs jobs;
    jobs.add(device, 0, 1);
    std::vector<PendingSubmission> retired;
    bool discarded = false;
    std::lock_guard guard(device.queue);
    CHECK(device.retire_prefix(1, retired, 0, discarded) == kIOReturnTimeout && kernel->waits == 1); // pending: the kernel's
    kernel->outcomes[1] = kIOReturnSuccess;
    kernel->page.issued = 1;
    kernel->page.queues[0].completed = 1;
    kernel->page.generation = 0;
    CHECK(device.retire_prefix(1, retired, 0, discarded) == kIOReturnSuccess && kernel->waits == 2);
}

void accepted_frees()
{
    const auto kernel = std::make_shared<Kernel>();
    {
        Device device(kernel, {});
        auto bo = device.allocate(page_bytes);
        const auto address = bo->address;
        kernel->busy = true;
        bo.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        CHECK(kernel->frees == 1 && kernel->bos.empty()); // the older transport asked again after 250 ms
        CHECK(device.memory->deferred_frees.size() == 1);
        auto other = device.allocate(page_bytes);
        CHECK(other->address != address); // the kernel still has it mapped there
        __atomic_store_n(&kernel->page.reclaimed, 1, __ATOMIC_RELEASE);
        auto again = device.allocate(page_bytes);
        CHECK(again->address == address && device.memory->deferred_frees.empty());
        // Two threads' frees recorded in the other order than the kernel took them.
        const auto first = other->address, second = again->address;
        kernel->sequences = {3, 2};
        other.reset();
        again.reset();
        __atomic_store_n(&kernel->page.reclaimed, 2, __ATOMIC_RELEASE);
        auto reused = device.allocate(page_bytes);
        CHECK(reused->address == second && first != second && device.memory->deferred_frees.size() == 1);
        kernel->busy = false;
    }
    CHECK(kernel->page_maps == 1 && kernel->page_unmaps == 1);
}

void full_window()
{
    const auto kernel = std::make_shared<Kernel>();
    kernel->window = 4 * page_bytes;
    Device device(kernel, {});
    auto bo = device.allocate(4 * page_bytes);
    kernel->busy = true;
    bo.reset();
    bool full = false;
    try {
        bo = device.allocate(page_bytes);
    } catch (const std::runtime_error&) {
        full = true;
    }
    CHECK(full && kernel->bos.empty()); // no address: the new object went back
    kernel->sweep_on_alloc = true; // its jobs are done; nothing told the client yet
    bo = device.allocate(4 * page_bytes);
    CHECK(bo->address == window_start);
    kernel->busy = false;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc > 1) {
        const std::string only = argv[1];
        only == "failure" ? sibling_past_a_failure() : only == "pending" ? pending_and_closed() :
        only == "frees" ? accepted_frees() : full_window();
        std::printf("PASS: %s\n", argv[1]);
        return 0;
    }
    const auto before = drain_seven(false), after = drain_seven(true);
    std::printf("WaitFence calls for 7 finished jobs after the newest one's answer: %u without the page, %u with it\n", before, after);
    CHECK(before == 6 && after == 0);
    sibling_past_a_failure();
    pending_and_closed();
    accepted_frees();
    full_window();
    std::printf("PASS: transport progress: %u checks: drain without calls, a sibling past a failure, pending and closed asked, "
                "accepted frees sent once, address reuse when published, out-of-order replies, full window\n", checks);
}
