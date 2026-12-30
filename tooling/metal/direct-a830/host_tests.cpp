/* SPDX-License-Identifier: MIT */
#include "tests/slim-service/loopback.h"
#include "cache/DirectShaderCache.hpp"
#include "NBDirectComputeEngine.hpp"
#include "NativeAdrenoDirectShared.h"
#include <algorithm>
#include "PianoGpuInputs.h"
#include "HandleTable.hpp"
#include "mock.hpp"
#include "pm4.hpp"
#include "StorageIntervals.hpp"
#include "device_memory_fixture.hpp"
#include "spirv_file.hpp"
#include "transport.hpp"

#include <crt_externs.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#include <sanitizer/asan_interface.h>
#endif
#endif
#include <iterator>
#include <memory>
#include <filesystem>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "AdrenoPM4.h"
#include "RegisterPack.hpp"
#include "adreno_pm4.xml.h"
#include "spirv.h"

namespace {
using namespace piano::a830;
using piano::a830::Size;
using namespace piano::a830::detail;
using namespace std::chrono_literals;

#define REQUIRE(test) do { if (!(test)) throw std::runtime_error(#test); } while (false)

template<class Call>
void expect_error(Call call)
{
    try {
        call();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected an error");
}

auto vector_args(Engine& engine, size_t bytes = 4096)
{
    return std::array{
        Binding{0, engine.allocate(bytes), 0, bytes},
        Binding{1, engine.allocate(bytes), 0, bytes},
        Binding{2, engine.allocate(bytes), 0, bytes},
    };
}

void shared_import_test(std::span<const uint32_t> spirv, bool coherent)
{
    struct Wire {
        std::shared_ptr<Transport> io;
        std::vector<uint64_t> imported;
        unsigned frees = 0;
        unsigned read_only_maps = 0;
        unsigned transfers = 0;
        bool fail_import_map = false;
    } wire;
    wire.io = make_mock({.cached_coherent = coherent, .context = &wire, .complete = +[](void* context, const MockDispatch& launch) {
        auto& wire = *static_cast<Wire*>(context);
        const auto& input = launch.arguments[0];
        const auto& output = launch.arguments[2];
        if (input.read_only && !input.bytes.empty() && !output.read_only && !output.bytes.empty()) {
            output.bytes.front() = input.bytes.front();
            ++wire.transfers;
        }
    }});
    const SharedTransport callbacks{
        &wire,
        +[](void* context, unsigned method, const void* in, size_t size, void* out, size_t* length) {
            auto& wire = *static_cast<Wire*>(context);
            if (wire.fail_import_map && method == NativeAdrenoMethodBoMap &&
                std::ranges::find(wire.imported, static_cast<const NativeAdrenoAbiBoMap*>(in)->handle)
                    != wire.imported.end()) {
                wire.fail_import_map = false;
                return kIOReturnNoMemory;
            }
            const auto status = wire.io->call(method, in, size, out, length);
            if (status != kIOReturnSuccess)
                return status;
            if (method == NativeAdrenoMethodBoImport)
                wire.imported.push_back(static_cast<NativeAdrenoAbiBoAllocReply*>(out)->handle);
            if (method == NativeAdrenoMethodBoMap &&
                static_cast<const NativeAdrenoAbiBoMap*>(in)->permissions == 1)
                ++wire.read_only_maps;
            if (method == NativeAdrenoMethodBoFree &&
                std::ranges::find(wire.imported, static_cast<const NativeAdrenoAbiBoFree*>(in)->handle)
                    != wire.imported.end())
                ++wire.frees;
            return status;
        },
        +[](void* context, unsigned token, bool coherent, uintptr_t* address, size_t* length) {
            return static_cast<Wire*>(context)->io->map_cpu(token, coherent, *address, *length);
        },
        +[](void* context, unsigned token, uintptr_t address) {
            return static_cast<Wire*>(context)->io->unmap_cpu(token, address);
        },
    };

    constexpr IovaWindow a{UINT64_C(0x101000000), 1024 * 1024};
    constexpr IovaWindow b{a.base + a.bytes, a.bytes};
    Engine engine(callbacks, a);
    Engine legacy(callbacks, b);
    auto inside = [](const Buffer& buffer, IovaWindow window) {
        return GpuRange{window.base, window.bytes}.contains(buffer.gpu_address(), buffer.contents().size());
    };
    REQUIRE(inside(engine.allocate(256), a));
    REQUIRE(inside(legacy.allocate(256), b));
    expect_error([&] { Engine invalid(callbacks, {a.base - 1, a.bytes}); });
    expect_error([&] { Engine invalid(callbacks, {UINT64_C(0x200000000), a.bytes}); });

    alignas(4096) std::array<std::byte, 4096> source{};
    alignas(4096) std::array<std::byte, 4096> output{};
    expect_error([&] { engine.import_host_buffer(source.data(), 0); });
    expect_error([&] { engine.import_host_buffer(nullptr, 1); });
    expect_error([&] { engine.import_host_buffer(reinterpret_cast<void*>(UINTPTR_MAX - 8), 16); });
    expect_error([&] { engine.import_host_buffer(reinterpret_cast<void*>(UINTPTR_MAX - 8), 4); });
    expect_error([&] { engine.import_host_buffer(source.data() + 1, a.bytes); });
    auto arguments = vector_args(engine);
    arguments[0].buffer = engine.import_host_buffer(source.data(), source.size(), true);
    arguments[2].buffer = engine.import_host_buffer(output.data(), output.size());
    REQUIRE(wire.imported.size() == 2);
    REQUIRE(wire.read_only_maps == 1);
    REQUIRE(inside(arguments[0].buffer, a));
    REQUIRE(inside(arguments[2].buffer, a));
    REQUIRE(arguments[0].buffer.contents().data() == source.data());
    REQUIRE(arguments[2].buffer.contents().data() == output.data());
    source[0] = std::byte{8};
    REQUIRE(arguments[0].buffer.contents().front() == std::byte{8});
    arguments[2].buffer.contents().front() = std::byte{16};
    REQUIRE(output[0] == std::byte{16});

    const auto pipeline = engine.compile(spirv);
    auto invalid = arguments;
    invalid[2].buffer = arguments[0].buffer;
    expect_error([&] { engine.dispatch(pipeline, invalid, {1, 1, 1}); });
    invalid = {};
    const auto fence = engine.dispatch(pipeline, arguments, {1, 1, 1});
    arguments = {};
    REQUIRE(wire.frees == 0);
    const auto legacy_fence = legacy.dispatch(legacy.compile(spirv), vector_args(legacy), {1, 1, 1});
    REQUIRE(legacy.wait(legacy_fence));
    REQUIRE(wire.transfers == 1);
    REQUIRE(wire.frees == 0);
    REQUIRE(engine.wait(fence, 0ns));
    REQUIRE(output.front() == source.front());
    REQUIRE(wire.frees == 2);
    REQUIRE(inside(legacy.allocate(4096), b));

    wire.fail_import_map = true;
    expect_error([&] { engine.import_host_buffer(source.data(), source.size()); });
    REQUIRE(wire.frees == 3);
    REQUIRE(engine.import_host_buffer(source.data(), source.size()));
    REQUIRE(wire.frees == 4);

    // Both pages are mapped writable. The shader reads the first and
    // writes the second. A single tail wait covers the two writes.
    const auto before = engine.try_compute_stats().value();
    auto shared = vector_args(engine);
    shared[0].buffer = engine.import_host_buffer(source.data(), source.size());
    shared[2].buffer = engine.import_host_buffer(output.data(), output.size());
    auto head = engine.dispatch(pipeline, shared, {1, 1, 1});
    auto tail = engine.dispatch(pipeline, shared, {1, 1, 1});
    REQUIRE(engine.wait(tail) && engine.wait(head, 0ns));
    const auto after = engine.try_compute_stats().value();
    REQUIRE(after.fence_waits - before.fence_waits == 1);
    REQUIRE(after.queue.submitted - before.queue.submitted == 2);
    REQUIRE(after.published_bytes - before.published_bytes == source.size() + output.size());
    REQUIRE(after.acquired_bytes - before.acquired_bytes == output.size());

    // A later write in the same IB upgrades the earlier read. A new
    // ownership interval must publish both pages again.
    Engine::Batch batch;
    for (unsigned i = 0; i < 2; ++i) {
        batch.dispatches.push_back({.pipeline = pipeline, .bindings = {shared.begin(), shared.end()},
                                    .groups = {1, 1, 1}});
        std::swap(shared[0].buffer, shared[2].buffer);
    }
    REQUIRE(engine.wait(engine.submit(batch)));
    const auto both = engine.try_compute_stats().value();
    REQUIRE(both.published_bytes - after.published_bytes == source.size() + output.size());
    REQUIRE(both.acquired_bytes - after.acquired_bytes == source.size() + output.size());

    // The middle fence returns both outputs to the CPU, even though the
    // tail writes one of them again. Publishing and acquiring are distinct
    // ownership intervals. Only coherent barrier instructions can be shared.
    const auto first = engine.dispatch(pipeline, shared, {1, 1, 1});
    std::swap(shared[0].buffer, shared[2].buffer);
    const auto middle = engine.dispatch(pipeline, shared, {1, 1, 1});
    const auto last = engine.dispatch(pipeline, shared, {1, 1, 1});
    REQUIRE(engine.wait(middle) && engine.wait(first, 0ns));
    const auto prefix = engine.try_compute_stats().value();
    REQUIRE(prefix.published_bytes - both.published_bytes == source.size() + output.size());
    REQUIRE(prefix.acquired_bytes - both.acquired_bytes == source.size() + output.size());
    REQUIRE(prefix.queue.in_flight == 1 && engine.wait(last));
    REQUIRE(engine.try_compute_stats()->acquired_bytes - prefix.acquired_bytes == source.size());

    alignas(4096) std::array<std::byte, 8192> subpages{};
    for (const size_t length : {1u, 63u, 65u, 4093u}) {
        subpages.fill(std::byte{0x55});
        auto* destination = subpages.data() + 127;
        source[1] = std::byte{0xa3};
        auto partial = vector_args(engine, length);
        partial[0].buffer = engine.import_host_buffer(source.data() + 1, length, true);
        partial[2].buffer = engine.import_host_buffer(destination, length);
        REQUIRE(partial[2].buffer.gpu_address() % 4096 == 127);
        REQUIRE(partial[2].buffer.contents().data() == destination);
        REQUIRE(partial[2].buffer.contents().size() == length);
        ++partial[2].length;
        expect_error([&] { engine.dispatch(pipeline, partial, {1, 1, 1}); });
        --partial[2].length;
        const auto start = engine.try_compute_stats().value();
        auto pending = engine.dispatch(pipeline, partial, {1, 1, 1});
        destination[-1] = std::byte{0x71};
        destination[length] = std::byte{0x82};
        REQUIRE(engine.wait(pending));
        REQUIRE(destination[-1] == std::byte{0x71} && destination[length] == std::byte{0x82});
        REQUIRE(destination[0] == source[1]);
        const auto stop = engine.try_compute_stats().value();
        REQUIRE(stop.published_bytes - start.published_bytes == 2 * length);
        REQUIRE(stop.acquired_bytes - start.acquired_bytes == length);
    }
}

void indirect_test(std::span<const uint32_t> spirv)
{
    MockDispatch observed;
    auto mock = make_mock_engine({.context = &observed, .complete = +[](void* context, const MockDispatch& d) {
        auto& trace = *static_cast<MockDispatch*>(context);
        trace.groups = d.groups;
        trace.indirect_driver_groups = d.indirect_driver_groups;
    }});
    auto& engine = *mock;
    const auto pipeline = engine.compile(spirv);
    auto arguments = vector_args(engine);
    auto counts = engine.allocate(16);
    const Size groups{3, 1, 2};
    std::memcpy(counts.contents().data() + 4, groups.data(), sizeof(groups));
    expect_error([&] { engine.dispatch_indirect(pipeline, arguments, counts, 2); });
    expect_error([&] { engine.dispatch_indirect(pipeline, arguments, counts, 8); });
    expect_error([&] { engine.dispatch_indirect(pipeline, arguments, Buffer{}, 0); });
    const auto fence = engine.dispatch_indirect(pipeline, arguments, counts, 4);
    counts = {};
    REQUIRE(!engine.wait(fence, 0ns));
    REQUIRE(engine.wait(fence));
    REQUIRE(engine.queue_stats().submitted == 1);
    REQUIRE(observed.groups == groups && observed.indirect_driver_groups == groups);
}

void queue_test(std::span<const uint32_t> spirv)
{
    Engine engine(Backend::mock);
    REQUIRE(engine.chip_id() == PIANO_GPU_CHIP_ID);
    auto pipeline = engine.compile(spirv);
    REQUIRE(pipeline.thread_execution_width() == 64);
    REQUIRE(pipeline.threads_per_threadgroup() == (Size{64, 1, 1}));

    // Each argument occupies a distinct backing BO, exercising the retention
    // IBs independently of the command, preamble, program and writeback.
    auto args = vector_args(engine, 32 * 1024);
    const auto pending_address = args[0].buffer.gpu_address();
    std::array<Fence, queue_depth> fences;
    for (auto& fence : fences)
        fence = engine.dispatch(pipeline, args, {16, 1, 1});
    REQUIRE(engine.queue_stats().in_flight == 4);
    REQUIRE(engine.queue_stats().peak_in_flight == 4);
    REQUIRE(engine.queue_stats().backpressure == 0);
    REQUIRE(!engine.wait(fences.back(), 0ns));

    args = {};
    pipeline = {};
    {
        auto another = engine.allocate(32 * 1024);
        REQUIRE(another.gpu_address() != pending_address);
    }
    REQUIRE(engine.wait(fences.back()));
    for (const auto& fence : fences)
        REQUIRE(engine.wait(fence, 0ns));
    REQUIRE(engine.queue_stats().in_flight == 0);

    auto reused = engine.allocate(32 * 1024);
    REQUIRE(reused.gpu_address() == pending_address);
    std::cout << "4 active submissions, wrapped native fences, retained and reused BOs\n";
}

void backpressure_test(std::span<const uint32_t> spirv)
{
    auto engine = make_mock_engine({.max_jobs = 1});
    const auto args = vector_args(*engine);
    const auto pipeline = engine->compile(spirv);
    std::array<Fence, 7> fences;
    for (auto& fence : fences)
        fence = engine->dispatch(pipeline, args, {1, 1, 1});
    REQUIRE(engine->queue_stats().backpressure == 6);
    REQUIRE(engine->queue_stats().peak_in_flight == 1);
    REQUIRE(engine->wait(fences.front(), 0ns));
    REQUIRE(engine->wait(fences.back()));

    Engine four(Backend::mock);
    const auto bindings = vector_args(four);
    const auto shader = four.compile(spirv);
    Fence last;
    for (unsigned i = 0; i < 19; ++i)
        last = four.dispatch(shader, bindings, {1, 1, 1});
    REQUIRE(four.queue_stats().submitted == 19);
    REQUIRE(four.queue_stats().in_flight == 4);
    REQUIRE(four.wait(last));
    REQUIRE(four.queue_stats().in_flight == 0);
}

void batch_lifetime_test(std::span<const uint32_t> spirv)
{
    {
        auto small = make_mock_engine({.max_bo_bytes = 64 * 1024});
        auto args = vector_args(*small);
        Engine::Batch batch;
        batch.dispatches.resize(encoder_dispatch_limit, Engine::Batch::Dispatch{
            .pipeline = small->compile(spirv), .bindings = {args.begin(), args.end()}, .groups = {1,1,1}});
        bool oversized = false;
        try {
            small->submit(batch);
        } catch (const ComputeIBTooLarge&) {
            oversized = true;
        }
        REQUIRE(oversized && !small->queue_stats().submitted && !small->has_unretired_work());
        batch.dispatches.resize(64);
        REQUIRE(small->wait(small->submit(batch)));
        REQUIRE(small->queue_stats().submitted == 1);
    }

    struct Trace {
        unsigned launches = 0;
        Buffer counts;
        Size indirect_groups{};
        bool indirect_barrier = false;
        unsigned barrier_count = 0;
    } trace;
    auto engine = make_mock_engine({.max_jobs = 1, .context = &trace,
        .complete = +[](void* context, const MockDispatch& dispatch) {
            auto& trace = *static_cast<Trace*>(context);
            ++trace.launches;
            trace.barrier_count += dispatch.dependency_barrier;
            if (trace.counts && dispatch.arguments[2].bytes.data() == trace.counts.contents().data()) {
                const Size counts{3, 1, 2};
                std::memcpy(dispatch.arguments[2].bytes.data(), counts.data(), sizeof(counts));
            }
            if (dispatch.indirect_driver_groups != Size{}) {
                REQUIRE(dispatch.groups == dispatch.indirect_driver_groups);
                trace.indirect_groups = dispatch.groups;
                trace.indirect_barrier = dispatch.dependency_barrier;
            }
        },
    });
    const auto pipeline = engine->compile(spirv);
    auto arguments = vector_args(*engine);
    Engine::Batch batch;
    const unsigned launch_count = NativeAdrenoAbiMaxBuffers + 8;
    for (unsigned i = 0; i < launch_count; ++i) {
        auto& work = batch.dispatches.emplace_back(Engine::Batch::Dispatch{
            .pipeline = pipeline, .bindings = {arguments.begin(), arguments.end()}, .groups = {1,1,1},
        });
        // Each output uses its own BO. The batch exceeds the retention IB slots.
        work.bindings[2].buffer = engine->allocate(32 * 1024);
    }
    batch.dispatches.back().bindings[2].length = 32 * 1024 + 1;
    expect_error([&] { engine->submit(batch); });
    REQUIRE(engine->queue_stats().submitted == 0 && trace.launches == 0);
    batch.dispatches.back().bindings[2].length = 4096;
    const auto fence = engine->submit(batch);
    batch.dispatches.clear();

    trace.counts = engine->allocate(256);
    auto produce = arguments;
    produce[2] = {2, trace.counts, 0, trace.counts.contents().size()};
    batch.dispatches.push_back({pipeline, {produce.begin(), produce.end()}, {1,1,1}});
    batch.dispatches.push_back({pipeline, {arguments.begin(), arguments.end()}, {}, trace.counts});
    const auto second_fence = engine->submit(batch);
    REQUIRE(engine->queue_stats().backpressure == 1);
    REQUIRE(engine->wait(fence, 0ns) && trace.launches == launch_count);
    REQUIRE(trace.barrier_count == 0);
    REQUIRE(engine->wait(second_fence));
    const Size expected{3,1,2};
    REQUIRE(trace.launches == launch_count + 2 && trace.indirect_groups == expected);
    REQUIRE(trace.indirect_barrier && trace.barrier_count == 1);

    // Independent prior writes still need a clean before the driver's UBO copy invalidates UCHE.
    batch.dispatches.front().bindings[2].buffer = engine->allocate(4096);
    REQUIRE(engine->wait(engine->submit(batch)));
    REQUIRE(trace.launches == launch_count + 4);
    REQUIRE(trace.indirect_barrier && trace.barrier_count == 2);
}

// Calibrate a primary IB backed by a 128 KiB slab. Warm every queue
// slot, then put the next available slab just below a 4 GiB boundary.
// The command backing must start at the boundary so its fetch stays
// inside one 4 GiB segment.
void ib_boundary_test(std::span<const uint32_t> spirv)
{
    // Calibrate on a counting mock: two batch sizes give the fixed framing plus the exact per-dispatch dword
    // count, so the dispatch count that lands the stream in range is known before the real submission is built.
    MockPm4Stats calibration{};
    unsigned count = 0;
    {
        Engine probe(make_counting_mock({}, calibration), IovaWindow{UINT64_C(0x100000000), 16 << 20});
        const auto pipeline = probe.compile(spirv);
        auto arguments = vector_args(probe);
        uint64_t seen = 0;
        const auto measure = [&](unsigned dispatches) {
            Engine::Batch batch;
            batch.dispatches.resize(dispatches, Engine::Batch::Dispatch{
                .pipeline = pipeline, .bindings = {arguments.begin(), arguments.end()}, .groups = {1,1,1}});
            REQUIRE(probe.wait(probe.submit(batch)));
            const uint64_t stream = calibration.dwords - seen; // the counter accumulates across submits
            seen = calibration.dwords;
            return stream;
        };
        const uint64_t four = measure(4), eight = measure(8);
        const uint64_t each = (eight - four) / 4, fixed = four - 4 * each;
        REQUIRE(each && fixed);
        count = unsigned((24576 - fixed + each / 2) / each); // aim at 0x18000 bytes, the middle of the range
        // The stream is bytes, the counter is dwords: the slot is 128 KiB only inside (64 KiB, 128 KiB] of
        // stream bytes, which is (16384, 32768] dwords. The warm batches (count + 1) and the final one
        // (count + 2) both have to stay in that window - it is where a 0x20000 backing comes from.
        const uint64_t first = fixed + uint64_t(count + 1) * each, last = fixed + uint64_t(count + 2) * each;
        REQUIRE(first > 16384 && last <= 32768);
        REQUIRE(count >= 4 && count + 2 <= encoder_dispatch_limit);
    }

    // The kernel IB list is where the batch command's own extent is visible, so the transport is wrapped and
    // every BoAlloc size and BoMap IOVA is recorded.
    struct Wire {
        std::shared_ptr<Transport> io;
        std::unordered_map<uint64_t, uint64_t> sizes; // handle -> BO bytes
        std::unordered_map<uint64_t, uint64_t> iovas; // handle -> IOVA
        std::vector<NativeAdrenoAbiSubmitBuffer> ibs; // the kernel IB list of the last submit
    } wire;
    MockPm4Stats counted{};
    wire.io = make_counting_mock({.window_bytes = UINT64_C(4) << 30,
                                  .window_start = UINT64_C(0xf8000000)}, counted);
    const SharedTransport callbacks{
        &wire,
        +[](void* context, unsigned method, const void* in, size_t size, void* out, size_t* length) {
            auto& wire = *static_cast<Wire*>(context);
            const auto status = wire.io->call(method, in, size, out, length);
            if (status != kIOReturnSuccess)
                return status;
            if (method == NativeAdrenoMethodBoAlloc)
                wire.sizes[static_cast<const NativeAdrenoAbiBoAllocReply*>(out)->handle] =
                    static_cast<const NativeAdrenoAbiBoAlloc*>(in)->bytes;
            else if (method == NativeAdrenoMethodBoMap)
                wire.iovas[static_cast<const NativeAdrenoAbiBoMap*>(in)->handle] =
                    static_cast<const NativeAdrenoAbiBoMapReply*>(out)->iova;
            else if (method == NativeAdrenoMethodSubmitJob) {
                NativeAdrenoAbiSubmitJob head{};
                uint64_t pins_offset = 0;
                if (NativeAdrenoSubmitJobLayout(in, size, head, pins_offset)) {
                    const auto* buffers = reinterpret_cast<const NativeAdrenoAbiSubmitBuffer*>(
                        static_cast<const std::byte*>(in) + sizeof(head));
                    wire.ibs.assign(buffers, buffers + head.buffer_count);
                }
            }
            return status;
        },
        +[](void* context, unsigned token, bool coherent, uintptr_t* address, size_t* length) {
            return static_cast<Wire*>(context)->io->map_cpu(token, coherent, *address, *length);
        },
        +[](void* context, unsigned token, uintptr_t address) {
            return static_cast<Wire*>(context)->io->unmap_cpu(token, address);
        },
    };
    // The window spans the 4 GiB boundary so a slab the boundary check bumps still has room to be placed.
    Engine engine(callbacks, IovaWindow{UINT64_C(0xff000000), 64 << 20});
    const auto pipeline = engine.compile(spirv);
    auto arguments = vector_args(engine);
    const auto batch_of = [&](unsigned dispatches) {
        Engine::Batch batch;
        batch.dispatches.resize(dispatches, Engine::Batch::Dispatch{
            .pipeline = pipeline, .bindings = {arguments.begin(), arguments.end()}, .groups = {1,1,1}});
        return batch;
    };

    // submit walks the slots round robin (engine.cpp:2480), so warming each slot once brings the last batch
    // back to the first slot, where every dispatch's parameter slice is already cached.
    const unsigned depth = std::max(queue_depth, compute_window_depth());
    uint64_t seen = 0;
    for (unsigned slot = 0; slot < depth; ++slot) {
        REQUIRE(engine.wait(engine.submit(batch_of(count + 1))));
        const uint64_t stream = counted.dwords - seen; // the counter accumulates across submits
        seen = counted.dwords;
        REQUIRE(stream > 16384 && stream <= 32768); // every warm command is a 0x20000 slab
    }

    // The top of the layout is the warm command slab, whose end is 4 KiB short of the next 64 KiB boundary;
    // the reserve aligns a request of at least 64 KiB up before fitting it, so that is where the filler lands.
    uint64_t top = 0;
    for (const auto& [handle, iova] : wire.iovas)
        top = std::max(top, iova + wire.sizes.at(handle));
    const uint64_t gap = (top + 64 * 1024 - 1) & ~uint64_t(64 * 1024 - 1);
    REQUIRE(gap < UINT64_C(0xfffef000));

    // A large heap takes the next 2 MiB boundary. Fill the padding too, so the IB must use the tail.
    constexpr uint64_t block = 2 << 20;
    const uint64_t aligned = (gap + block - 1) & ~(block - 1);
    const uint64_t filler_bytes = UINT64_C(0xfffef000) - aligned;
    auto filler = engine.allocate_heap(filler_bytes);
    REQUIRE(filler.gpu_address() == aligned);
    std::optional<Heap> padding;
    if (aligned > gap) {
        padding.emplace(engine.allocate_heap(aligned - gap));
        REQUIRE(padding->gpu_address() == gap);
    }
    uint64_t filler_handle = 0;
    for (const auto& [handle, iova] : wire.iovas)
        if (iova == aligned)
            filler_handle = handle;
    REQUIRE(filler_handle && wire.sizes[filler_handle] == filler_bytes);
    REQUIRE(aligned + filler_bytes == UINT64_C(0xfffef000));

    // The last batch adds one dispatch to the warmed slot: that parameter slice reuses a free slot of the last
    // parameter slab, so the command backing is the only reserve and the first allocation offered the gap that
    // starts at 0xfffef000.
    REQUIRE(engine.wait(engine.submit(batch_of(count + 2))));
    // The engine adds a few dwords over the calibration around a fresh heap filler, so what is checked is the
    // byte range that makes bit_ceil() pick the 128 KiB slot rounding to a 0x20000 slab: (64 KiB, 128 KiB].
    const uint64_t stream = counted.dwords - seen;
    REQUIRE(stream > 16384 && stream <= 32768);

    // The command IB is the widest entry of the kernel IB list; its backing is the slab the reserve placed.
    const NativeAdrenoAbiSubmitBuffer* command = nullptr;
    for (const auto& buffer : wire.ibs)
        if (!command || buffer.bytes > command->bytes)
            command = &buffer;
    REQUIRE(command && command->bytes == stream * sizeof(uint32_t));
    REQUIRE(wire.sizes.at(command->handle) == 0x20000);
    const uint64_t iova = wire.iovas.at(command->handle);
    REQUIRE(iova == UINT64_C(0x100000000)); // the aligned candidate 0xffff0000 would have crossed
    REQUIRE((iova >> 32) == ((iova + 0x20000 - 1) >> 32));
    // CP fetches every kernel IB of the submission without crossing the 4 GiB boundary.
    for (const auto& buffer : wire.ibs)
        REQUIRE((buffer.iova >> 32) == ((buffer.iova + buffer.bytes - 1) >> 32));
}

void extent_test(std::span<const uint32_t> spirv)
{
    piano_direct_shader shader{};
    const char* error = nullptr;
    REQUIRE(!piano_direct_compile(PIANO_GPU_CHIP_ID, 0, spirv.data(), spirv.size(), "main", &shader, &error));
    std::free(shader.binary);
    Size grid{1, 1, 1};
    StorageIntervals one(shader.intervals, grid.data(), {}, {});
    REQUIRE(one[0].lo == 32 && one[0].hi == 48);
    REQUIRE(one[1].lo == 4 && one[1].hi == (3 + 64) * 12 + 8);
    for (unsigned axis = 0; axis < 3; ++axis) {
        grid[axis] = 2;
        StorageIntervals two(shader.intervals, grid.data(), {}, {});
        constexpr unsigned stride[] = {48, 128 * 12, 1024 * 12};
        REQUIRE(two[1].lo == 4 && two[1].hi == one[1].hi + stride[axis]);
        grid[axis] = 1;
    }
    REQUIRE(shader.unused_bindings == (1u << 4));
    REQUIRE(!(shader.bindings & (1u << 5)));
    for (unsigned i : {2, 3, 6, 7})
        REQUIRE(!one[i].known());

    struct Event { bool dependency, pipelined; };
    std::vector<Event> events;
    auto engine = make_mock_engine({.context = &events, .complete = +[](void* ctx, const MockDispatch& d) {
        static_cast<std::vector<Event>*>(ctx)->push_back({d.dependency_barrier, d.pipelined});
    }});
    const auto program = engine->compile(spirv);
    auto heap = engine->allocate_heap(65536);
    auto whole = heap.new_buffer(0, 65536);
    auto alias = heap.new_buffer(256, 65280);
    auto separate = engine->allocate(65536);
    auto run = [&](unsigned slot, unsigned offset, bool reverse, bool expect, unsigned first_slot = 1) {
        Engine::Batch batch;
        for (unsigned i = 0; i < 2; ++i) {
            const bool first = (i == 0) != reverse;
            Engine::Batch::Dispatch work{.pipeline = program, .groups = {2, 2, 2}};
            for (unsigned j = 0; j < 8; ++j) {
                if (first && j == first_slot)
                    work.bindings.push_back({j, whole, 256, 65280});
                else if (!first && j == slot)
                    work.bindings.push_back({j, alias, offset, 65280 - offset});
                else
                    work.bindings.push_back({j, separate, 32768 * i, 32768});
            }
            batch.dispatches.push_back(std::move(work));
        }
        events.clear();
        REQUIRE(engine->wait(engine->submit(batch)));
        REQUIRE(events.size() == 2);
        REQUIRE(events[1].dependency == expect);
        REQUIRE(events[1].pipelined == !expect);
    };
    constexpr unsigned end = (7 + 3 * 64 + 1024) * 12 + 8;
    for (bool reverse : {false, true}) {
        // Shared underlying heap, different views. Include every byte of
        // padding up to the last strided write and its final dword.
        for (unsigned slot : {0, 1}) {
            run(slot, end, reverse, false);
            const unsigned begin = slot ? 4 : 32;
            run(slot, end - begin, reverse, false);
            run(slot, end - begin - 4, reverse, true);
            run(slot, 0, reverse, true);
        }
        // A small known access must not mask a later unbounded one.
        for (unsigned slot : {2, 3, 6, 7})
            run(1, 32000, reverse, true, slot);
        run(0, 0, reverse, false, 0); // RAR
        run(4, 0, reverse, false); // only the descriptor size is queried
        run(5, 0, reverse, false); // not referenced
    }

    // An unbound slot reads zeros (one vec4) and drops its writes, as on an Apple GPU: no other slot sees them.
    struct Views {
        std::vector<std::array<size_t, 8>> sizes;
        std::array<const std::byte*, 8> starts{};
    } views;
    auto& [sizes, starts] = views;
    auto sized = make_mock_engine({.context = &views, .complete = +[](void* ctx, const MockDispatch& d) {
        auto& [sizes, starts] = *static_cast<Views*>(ctx);
        auto& out = sizes.emplace_back();
        for (unsigned j = 0; j < out.size(); ++j) {
            out[j] = d.arguments[j].bytes.size();
            starts[j] = d.arguments[j].bytes.data();
        }
    }});
    const auto sized_program = sized->compile(spirv);
    auto storage = sized->allocate(65536);
    auto without = [&](unsigned missing) {
        Engine::Batch::Dispatch work{.pipeline = sized_program, .groups = {1, 1, 1}};
        for (unsigned j = 0; j < 8; ++j)
            if (j != missing)
                work.bindings.push_back({j, storage, 8192 * j, 8192});
        Engine::Batch batch;
        batch.dispatches.push_back(std::move(work));
        return sized->submit(batch);
    };
    REQUIRE(sized->wait(without(4)));
    REQUIRE(sizes.size() == 1 && sizes[0][4] == 16 && sizes[0][1] == 8192);
    const auto counted = driver_stats::zero_reads(driver_stats::ZeroRead::kernel_buffer);
    for (unsigned accessed : {0u, 1u, 2u, 7u}) {
        REQUIRE(sized->wait(without(accessed)));
        REQUIRE(sizes.back()[accessed] == 16 && sizes.back()[accessed ? 0 : 1] == 8192);
    }
    REQUIRE(driver_stats::zero_reads(driver_stats::ZeroRead::kernel_buffer) == counted + 4);
    Engine::Batch none;
    none.dispatches.push_back({.pipeline = sized_program, .groups = {1, 1, 1}});
    REQUIRE(sized->wait(sized->submit(none)));
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned j = 0; j < 8; ++j)
            if (i != j && (shader.writes & (1u << i)))
                REQUIRE(starts[i] && starts[i] != starts[j]);
}

void guarded_extent_test(std::span<const uint32_t> spirv)
{
    piano_direct_shader shader{};
    const char* error = nullptr;
    REQUIRE(!piano_direct_compile(PIANO_GPU_CHIP_ID, 0, spirv.data(), spirv.size(), "main", &shader, &error));
    std::free(shader.binary);
    Size groups{4, 1, 1};
    std::array<uint32_t, 3> words{7, 5, 13};
    InlineViews bytes{};
    for (unsigned slot : {1, 2}) {
        bytes[0] = std::as_bytes(std::span(words));
        auto bounds = [&] { return StorageIntervals(shader.intervals, groups.data(), {}, bytes)[slot]; };
        REQUIRE(bounds().lo == 28 && bounds().hi == 272);
        words[2] = 128;
        REQUIRE(bounds().hi == 652);
        words[2] = 13;
        words[1] = 1u << 30;
        REQUIRE(!bounds().known());
        words[1] = 5;
        bytes[0] = bytes[0].first(8);
        REQUIRE(!bounds().known() || bounds().hi == 652);
        bytes[0] = {};
        REQUIRE(!bounds().known());
    }
}

void inline_extent_test(std::span<const uint32_t> spirv)
{
    // A strided window starts at a uniform byte offset. Check both
    // dwords of an eight-byte guarded span against non-word lengths.
    piano_direct_intervals window{{6, 7, 8}, 8, {
        {0, PIANO_PUSH_WORD}, {1, PIANO_PUSH_WORD}, {0, PIANO_SUB, 1, 2},
        {64, PIANO_LOCAL_ID}, {0, PIANO_ADD, 3, 4},
        {8, PIANO_CHECKED_WORD, 5, 0, 1},
        {(4u << 16) + 8, PIANO_CHECKED_WORD, 5, 0, 1},
        {4, PIANO_ACCESS, 5, 0, 128},
    }};
    Size window_grid{1, 1, 1};
    std::array<GpuRange, 2> roots{{{0, 12}, {0, 55}}};
    std::array<uint32_t, 2> start{45, 12};
    StorageIntervals clipped(window, window_grid.data(), start, {}, roots);
    REQUIRE(clipped[0].lo == 32 && clipped[0].hi == 48);
    REQUIRE(clipped[1].lo == 36 && clipped[1].hi == 52);
    REQUIRE(clipped[2].lo == 32 && clipped[2].hi == 100);
    REQUIRE(StorageIntervals(window, window_grid.data(), start, {})[1].hi == 104);
    start[0] = 11;
    REQUIRE(!StorageIntervals(window, window_grid.data(), start, {}, roots)[0].known());

    // Both arms contribute, even when one of them addresses the first
    // vector. Overflow before a shift cannot be hidden by the shift.
    piano_direct_intervals graph{{4, 5, 9, 10}, 10, {
        {3, PIANO_PUSH_WORD}, {0, PIANO_CONSTANT}, {0, PIANO_UNION, 1, 2},
        {16, PIANO_ACCESS, 3}, {16, PIANO_ACCESS, 1},
        {24, PIANO_CONSTANT}, {0, PIANO_SHL, 1, 6}, {0, PIANO_SHR, 7, 6},
        {4, PIANO_ACCESS, 8}, {(4u << 16) + 4, PIANO_ACCESS, 1, 0, 128},
    }};
    Size groups{1, 1, 1};
    std::array<uint32_t, 4> push{0, 0, 0, 192};
    StorageIntervals both(graph, groups.data(), push, {});
    REQUIRE(both[0].lo == 0 && both[0].hi == 208);
    REQUIRE(both[1].lo == 192 && both[1].hi == 208);
    REQUIRE(!both[2].known());
    REQUIRE(!StorageIntervals(graph, groups.data(), {}, {})[0].known());
    REQUIRE(!StorageIntervals(graph, nullptr, push, {})[1].known());
    push[3] = 195;
    auto aligned = StorageIntervals(graph, groups.data(), push, {})[3];
    REQUIRE(aligned.lo == 196 && aligned.hi == 200);
    push[3] = UINT32_MAX;
    REQUIRE(!StorageIntervals(graph, groups.data(), push, {})[0].known());

    using Dispatch = Engine::Batch::Dispatch;
    std::vector<bool> events;
    auto engine = make_mock_engine({.cached_coherent = true, .context = &events,
        .complete = +[](void* ctx, const MockDispatch& d) {
            static_cast<std::vector<bool>*>(ctx)->push_back(d.dependency_barrier);
        }});
    auto program = engine->compile(spirv);
    constexpr uint32_t bytes = 6553600, split = 6488064;
    auto shared = engine->allocate(bytes);
    auto src = engine->allocate(bytes);
    auto dst = engine->allocate(bytes);
    auto parameters = [&](unsigned start, unsigned step) {
        std::array<uint32_t, 3> words{UINT32_MAX, start, step};
        return engine->copy_inline(std::as_bytes(std::span(words)));
    };
    auto work = [&](unsigned start, unsigned length, bool write) {
        Binding args{0, {}, 4, 8, {}, parameters(start / 4, 1)};
        return Dispatch{.pipeline = program, .bindings = {
            args, {1, write ? src : shared, 0, bytes}, {2, write ? shared : dst, 0, bytes}},
            .groups = {length / 4, 1, 1}};
    };
    auto check = [&](Dispatch a, Dispatch b, bool dependency) {
        Engine::Batch batch;
        batch.dispatches = {a, b};
        events.clear();
        REQUIRE(engine->wait(engine->submit(batch)));
        REQUIRE(events.size() == 2 && !events[0] && events[1] == dependency);
    };
    for (auto [first, second] : {std::pair{true, false}, {false, true}, {true, true}}) {
        check(work(0, 256, first), work(192, 320, second), true);
        check(work(0, split, first), work(split, bytes - split, second), false);
        check(work(0, split + 4, first), work(split, bytes - split, second), true);
        check(work(split, bytes - split, first), work(0, split, second), false);
        for (unsigned begin = 0; begin <= 64; begin += 4) {
            for (unsigned next = 0; next <= 64; next += 4)
                check(work(begin, 16, first), work(next, 24, second),
                      begin < next + 24 && next < begin + 16);
        }
    }

    auto low = work(0, 32, true);
    auto high = work(256, 32, false);
    check(low, high, false);
    // Four dwords at byte offsets 32, 44, 56, 68. Gaps stay covered,
    // and the next word after the final component is independent.
    high.groups[0] = 4;
    high.bindings[0].inline_bytes = parameters(8, 3);
    check(low, high, false);
    check(work(36, 4, true), high, true);
    check(work(68, 4, true), high, true);
    check(work(72, 4, true), high, false);
    high = work(256, 32, false);
    // A matching byte pattern in a GPU-writable allocation proves nothing.
    auto mutable_args = engine->allocate(12);
    std::array<uint32_t, 3> data{0, 64, 1};
    std::memcpy(mutable_args.contents().data(), data.data(), sizeof(data));
    high.bindings[0] = {0, mutable_args, 4, 8};
    check(low, high, true);
    for (auto args : {parameters(UINT32_MAX, 1), parameters(64, 1u << 30), parameters(64, UINT32_MAX)}) {
        high.bindings[0] = {0, {}, 4, 8, {}, args};
        check(low, high, true);
    }
    high = work(256, 32, false);
    high.bindings[0].length = 4; // stride is out of the declared view
    check(low, high, true);
    high = work(256, 32, false);
    // Reuse the encoder copy after a GPU write through a different slot.
    auto token = high.bindings[0].inline_bytes;
    auto mutate = work(0, 8, true);
    mutate.bindings[2] = {2, {}, 4, 8, {}, token};
    REQUIRE(engine->wait(engine->dispatch(program, mutate.bindings, mutate.groups)));
    check(low, high, true);

    high = work(256, 32, false);
    high.bindings[2] = {2, {}, 4, 8, {}, high.bindings[0].inline_bytes};
    check(low, high, true); // same-launch alias
    auto grid = engine->allocate(sizeof(Size));
    Size size{8, 1, 1};
    std::memcpy(grid.contents().data(), &size, sizeof(size));
    high = work(256, 32, false);
    high.indirect = grid;
    high.groups = {};
    check(low, high, true);
    // Simulate a GPU producer of the grid and of an ordinary argument.
    // The mock leaves the stale, apparently disjoint CPU bytes in place.
    for (const auto& output : {grid, mutable_args}) {
        auto producer = work(0, 12, true);
        producer.bindings[2] = {2, output, 0, 12};
        REQUIRE(engine->wait(engine->dispatch(program, producer.bindings, producer.groups)));
    }
    check(low, high, true);
    high = work(256, 32, false);
    high.bindings[0] = {0, mutable_args, 4, 8};
    check(low, high, true);

    alignas(16384) std::array<std::byte, 16384> host{};
    auto a = engine->import_host_buffer(host.data(), host.size());
    auto b = engine->import_host_buffer(host.data(), host.size());
    REQUIRE(a.gpu_address() != b.gpu_address());
    auto writer = work(256, 64, true);
    writer.bindings[2] = {2, a, 0, host.size()};
    auto reader = work(0, 64, false);
    reader.bindings[1] = {1, b, 192, host.size() - 192};
    check(writer, reader, false);
    reader.bindings[1].offset += 4;
    reader.bindings[1].length -= 4;
    check(writer, reader, true);
    check(reader, writer, true);
}

void import_interval_test(std::span<const uint32_t> spirv)
{
    // storage-inline copies 16 words at an immutable starting index.
    // Give the unrelated operand its own allocation on each dispatch.
    using Dispatch = Engine::Batch::Dispatch;
    MockPm4Stats packets;
    std::vector<MockDispatch> events;
    alignas(16384) std::array<std::byte, 16384> host{};
    Engine engine(make_counting_mock({.cached_coherent = true, .context = &events,
        .complete = +[](void* ctx, const MockDispatch& d) {
            static_cast<std::vector<MockDispatch>*>(ctx)->push_back(d);
        }}, packets), {UINT64_C(0x101000000), 16 << 20});
    const auto program = engine.compile(spirv);
    auto a = engine.import_host_buffer(host.data(), host.size());
    auto b = engine.import_host_buffer(host.data(), host.size());
    REQUIRE(a.gpu_address() != b.gpu_address());
    auto work = [&](Buffer buffer, bool write, unsigned start, unsigned offset = 0, unsigned bytes = 4096) {
        std::array<uint32_t, 2> params{start / 4, 1};
        Binding args{0, {}, 0, sizeof(params), {}, engine.copy_inline(std::as_bytes(std::span(params)))};
        Dispatch d{.pipeline = program, .bindings = {args, {1}, {2}}, .groups = {16, 1, 1}};
        d.bindings[write ? 2 : 1] = {write ? 2u : 1u, buffer, offset, bytes};
        d.bindings[write ? 1 : 2] = {write ? 1u : 2u, engine.allocate(4096), 0, 4096};
        return d;
    };
    auto check = [&](std::vector<Dispatch> launches, unsigned cche, unsigned full) {
        Engine::Batch batch;
        batch.dispatches = std::move(launches);
        packets = {};
        events.clear();
        REQUIRE(engine.wait(engine.submit(batch)));
        REQUIRE(events.size() == batch.dispatches.size() && packets.ibs == 1);
        REQUIRE(packets.cche == cche && packets.invalidate == full);
        REQUIRE(packets.clean == full && packets.me == cche + full && packets.idle == 2 * cche + full);
    };

    for (auto [first, second] : {std::pair{true, false}, {false, true}, {true, true}}) {
        // Same mapping, distinct descriptors. [256,320) touches [320,384)
        // at the boundary only. A one-word overlap still orders the pair.
        for (unsigned prefix : {0, 6}) {
            std::vector<Dispatch> earlier;
            // Three bindings per launch. Six fills put the tested pair
            // beyond the 16-entry linear scan in the indexed domains.
            for (unsigned i = 0; i < prefix; ++i)
                earlier.push_back(work(a, true, 1024 + 64 * i));
            earlier.push_back(work(a, first, 256));
            for (unsigned overlap : {0, 4}) {
                auto launches = earlier;
                launches.push_back(work(a, second, 128 - overlap, 192, 2048));
                check(std::move(launches), overlap != 0, 0);
                REQUIRE(events.back().pipelined == !overlap);
            }
        }
        // Only the full descriptors overlap, via distinct IOVAs. Neither
        // the earlier nor the later hazard range reaches the intersection.
        check({work(a, first, 0, 0, 512), work(b, second, 256, 508, 512)}, 0, 1);
        check({work(a, first, 0, 0, 512), work(b, second, 256, 512, 512)}, 0, 0);
    }

    // Two unrelated CCHE-only epochs must preserve the original mapping.
    // A full invalidate then forgets it and starts tracking the new one.
    auto other = engine.allocate(4096);
    check({work(a, true, 0), work(other, true, 0), work(other, true, 0),
           work(other, false, 0), work(b, false, 256), work(b, true, 768),
           work(a, false, 1024)}, 2, 2);
    REQUIRE(events[4].dependency_barrier && events[5].pipelined && events[6].dependency_barrier);
    // RAR across aliases is safe. A contained write through the original
    // view must upgrade the read history for subsequent remaps.
    check({work(a, false, 0), work(b, false, 0)}, 0, 0);
    check({work(a, false, 0), work(a, true, 0, 256, 512), work(b, false, 640)}, 0, 1);

    // ISAM selection sees the whole descriptor, even when the actual
    // read and write are disjoint and the slots use different IOVAs.
    auto reader = work(a, false, 0);
    auto alias = reader;
    alias.bindings[2] = {2, b, 1024, 4096};
    check({reader, alias}, 0, 1);
    const auto cached = [&](const MockDispatch& d) {
        return std::ranges::any_of(d.ibos, [&](auto ibo) { return ibo[0] == a.gpu_address(); });
    };
    REQUIRE(cached(events.front()) && !cached(events.back()));
}

void dispatch_order_test(std::span<const uint32_t> spirv, bool pipeline)
{
    struct Event { bool dependency, pipelined; };
    std::vector<Event> events;
    auto engine = make_mock_engine({.context = &events, .complete = +[](void* ctx, const MockDispatch& d) {
        static_cast<std::vector<Event>*>(ctx)->push_back({d.dependency_barrier, d.pipelined});
    }});
    const auto shader = engine->compile(spirv);
    auto heap = engine->allocate_heap(4096);
    Engine::Batch batch;
    auto launch = [&](size_t src, size_t dst, bool barrier = false) {
        batch.dispatches.push_back({.pipeline = shader,
            .bindings = {{0, heap.new_buffer(src, 256), 0, 256}, {1, heap.new_buffer(3840, 256), 0, 256},
                         {2, heap.new_buffer(dst, 256), 0, 256}},
            .groups = {1,1,1}, .barrier_before = barrier});
    };
    launch(0, 256);
    launch(0, 512);          // shared reader, disjoint writer
    launch(256, 768);        // RAW against the first launch
    launch(1024, 768);       // WAW
    launch(1280, 1024);      // WAR
    launch(1536, 1792, true);
    launch(1536, 2048);
    REQUIRE(engine->wait(engine->submit(batch)));
    REQUIRE(events.size() == 7);
    for (size_t i = 0; i < events.size(); ++i) {
        REQUIRE(events[i].dependency == (i >= 2 && i <= 5));
        REQUIRE(events[i].pipelined == (pipeline && (i == 1 || i == 6)));
    }

    // Overlapping views of the same heap can bind disjoint byte ranges.
    // The third dispatch reads only the last dword of the first write.
    events.clear();
    batch.dispatches.clear();
    auto view = heap.new_buffer(256, 2048);
    for (size_t offset : {0, 256, 512}) {
        const auto src = offset == 512 ? 252u : 1280u;
        batch.dispatches.push_back({.pipeline = shader,
            .bindings = {{0, heap.new_buffer(0, 2048), 256 + src, 256},
                         {1, view, 1536, 256}, {2, view, offset, 256}},
            .groups = {1,1,1}});
    }
    REQUIRE(engine->wait(engine->submit(batch)));
    REQUIRE(events.size() == 3);
    REQUIRE(!events[1].dependency && events[1].pipelined == pipeline);
    REQUIRE(events[2].dependency && !events[2].pipelined);

    // Overflow the short-epoch storage. Both its oldest and newest writes
    // must remain visible, then disappear together after a dependency.
    for (const size_t conflict : {256u, 2560u}) {
        events.clear();
        batch.dispatches.clear();
        for (size_t i = 1; i <= 10; ++i)
            launch(0, i * 256);
        launch(conflict, 2816);
        launch(0, conflict == 256 ? 2560 : 256);
        REQUIRE(engine->wait(engine->submit(batch)));
        REQUIRE(events.size() == 12);
        for (size_t i = 0; i < events.size(); ++i) {
            REQUIRE(events[i].dependency == (i == 10));
            REQUIRE(events[i].pipelined == (pipeline && i && i != 10));
        }
    }
}

void descriptor_reuse_test(std::span<const uint32_t> spirv)
{
    // Six ISAM dispatches per fence, like the captured Super Resolution
    // batch. Rotate the inputs when each ring slot comes round again.
    constexpr unsigned width = 6;
    struct Trace {
        std::array<std::array<uint64_t, width>, queue_depth> heaps{};
        uint64_t input = 0;
        unsigned launches = 0;
    } trace;
    auto engine = make_mock_engine({.context = &trace,
        .complete = +[](void* context, const MockDispatch& d) {
            auto& t = *static_cast<Trace*>(context);
            const unsigned batch = t.launches / width, index = t.launches % width;
            REQUIRE(d.ibo_heap && d.ibos.size() == 2);
            REQUIRE(d.ibos[0][0] == t.input + index * 256 && d.ibos[0][1] == 256);
            auto& row = t.heaps[batch % queue_depth];
            if (batch >= queue_depth)
                REQUIRE(row[index] == d.ibo_heap);
            for (unsigned i = 0; i < index; ++i)
                REQUIRE(row[i] != d.ibo_heap);
            row[index] = d.ibo_heap;
            ++t.launches;
        }});
    const auto pipeline = engine->compile(spirv);
    const auto args = vector_args(*engine);
    Engine::Batch batch;
    for (unsigned i = 0; i < width; ++i)
        batch.dispatches.push_back({.pipeline = pipeline,
            .bindings = {{0, args[0].buffer, i * 256, 256}, {1, args[1].buffer, 0, 256},
                         {2, args[2].buffer, 0, 256}}, .groups = {1, 1, 1}});
    constexpr unsigned submissions = 18421;
    uint64_t warmed = 0;
    for (unsigned i = 0; i < submissions; ++i) {
        const auto& input = args[(i / queue_depth) % 2].buffer;
        trace.input = input.gpu_address();
        for (auto& dispatch : batch.dispatches)
            dispatch.bindings[0].buffer = input;
        REQUIRE(engine->wait(engine->submit(batch)));
        if (i + 1 == queue_depth)
            warmed = engine->cache_stats().allocations;
    }
    REQUIRE(trace.launches == submissions * width);
    REQUIRE(engine->queue_stats().submitted == submissions && !engine->has_unretired_work());
    REQUIRE(engine->cache_stats().allocations == warmed);
    std::cout << submissions << " fences, " << trace.launches << " launches with recycled IBO tables\n";
}

void declared_descriptor_test(std::span<const uint32_t> spirv)
{
    // dm-08: the declared-use bridge carries conservative host intent (root,
    // byte interval, read/write usage, stage mask) into each dispatch. It is
    // resolved from declared residency, never from argument bytes, and must not
    // alter the descriptor sink or hazard ordering: a launch that declares its
    // ranges retires exactly like one that declares none.
    struct Trace { unsigned launches = 0; } trace;
    auto engine = make_mock_engine({.context = &trace,
        .complete = +[](void* context, const MockDispatch&) {
            ++static_cast<Trace*>(context)->launches;
        }});
    const auto pipeline = engine->compile(spirv);
    const auto args = vector_args(*engine);
    auto make_batch = [&](bool declare) {
        Engine::Batch batch;
        Engine::Batch::Dispatch dispatch{.pipeline = pipeline,
            .bindings = {{0, args[0].buffer, 0, 4096}, {1, args[1].buffer, 0, 4096},
                         {2, args[2].buffer, 0, 4096}},
            .groups = {1, 1, 1}};
        if (declare)
            for (const auto& binding : dispatch.bindings)
                dispatch.declared_uses.push_back(
                    {binding.buffer.gpu_address(), binding.offset,
                     binding.offset + binding.length, 3, 1});
        batch.dispatches.push_back(std::move(dispatch));
        return batch;
    };
    auto declared = make_batch(true);
    REQUIRE(declared.dispatches[0].declared_uses.size() == 3);
    for (const auto& use : declared.dispatches[0].declared_uses) {
        REQUIRE(use.begin < use.end);
        REQUIRE(use.usage == (3u));   // read | write, an unproven reachability stays a potential write
        REQUIRE(use.stages == 1u);    // the compute stage bit
    }
    REQUIRE(engine->wait(engine->submit(declared)));
    auto plain = make_batch(false);
    REQUIRE(plain.dispatches[0].declared_uses.empty());
    REQUIRE(engine->wait(engine->submit(plain)));
    REQUIRE(trace.launches == 2);
    REQUIRE(!engine->has_unretired_work());
    std::cout << "declared-use bridge retired " << trace.launches << " launches unchanged\n";
}

void bulk_blit_test()
{
    Engine engine(Backend::mock);
    constexpr uint32_t length = 3 * 1024 * 1024 + 4;
    auto src = engine.allocate(length + 8);
    auto dst = engine.allocate(length + 8);
    for (size_t i = 0; i < src.size(); ++i)
        src.contents()[i] = std::byte(i % 251);
    std::memset(dst.contents().data(), 0xff, dst.size());
    Engine::Batch batch;
    batch.blits.push_back({0, {0, src, 4, length}, {0, dst, 4, length}, length, 1, 0, 0, 0});
    REQUIRE(engine.wait(engine.submit(batch)));
    REQUIRE(!std::memcmp(dst.contents().data() + 4, src.contents().data() + 4, length));
    REQUIRE(dst.contents()[3] == std::byte{0xff} && dst.contents()[length + 4] == std::byte{0xff});
    batch.blits[0].source.length -= 4;
    expect_error([&] { engine.submit(batch); });
    batch.blits[0].source = {0, dst, 0, length};
    expect_error([&] { engine.submit(batch); });
}

void cache_test()
{
    Engine engine(Backend::mock);
    const auto base = engine.cache_stats();
    constexpr std::array<size_t, 8> sizes{128, 513, 1024, 3000, 8192, 16384, 32768, 1048576};
    for (unsigned i = 0; i < 8192; ++i) {
        const size_t size = sizes[i % sizes.size()];
        auto buffer = engine.allocate(size);
        REQUIRE(buffer.gpu_address() > UINT32_MAX);
        REQUIRE(buffer.gpu_address() % 256 == 0);
        REQUIRE(buffer.contents().size() == size);
        REQUIRE(buffer.contents().front() == std::byte{0});
        REQUIRE(buffer.contents().back() == std::byte{0});
        buffer.contents().front() = std::byte{0x62};
        buffer.contents().back() = std::byte{0x18};
    }
    const auto end = engine.cache_stats();
    const auto cycles = end.allocations - base.allocations;
    const auto hits = end.reuses - base.reuses;
    REQUIRE(cycles == 8192);
    REQUIRE(hits * 100 > cycles * 95);
    REQUIRE(end.backing_objects - base.backing_objects <= sizes.size());
    std::cout << hits << '/' << cycles << " reused (" << 100.0 * hits / cycles << "%)\n";
}

void concurrent_cache_test()
{
    Engine engine(Backend::mock);
    std::atomic_bool ok{true};
    const auto worker = [&] {
        for (unsigned i = 0; i < 256; ++i) {
            auto first = engine.allocate(768);
            auto second = engine.allocate(768);
            if (first.gpu_address() == second.gpu_address())
                ok = false;
            std::memset(first.contents().data(), 0x40, first.contents().size());
            std::memset(second.contents().data(), 0x81, second.contents().size());
            if (first.contents().back() != std::byte{0x40} || second.contents().back() != std::byte{0x81})
                ok = false;
        }
    };
    {
        std::array workers{std::jthread(worker), std::jthread(worker),
                           std::jthread(worker), std::jthread(worker)};
    }
    REQUIRE(ok);
}

void allocator_rollback_test()
{
    // Fail a map after the native BO was allocated. The next allocation must
    // reuse the extent once rollback frees the original handle.
    const std::array faults{MockFault::bo_map, MockFault::cpu_map};
    for (auto point : faults) {
        auto expected_engine = make_mock_engine({});
        const auto existing = unsigned(expected_engine->cache_stats().backing_objects);
        const auto expected = expected_engine->allocate(64 * 1024).gpu_address();
        auto engine = make_mock_engine({.fault = point, .fail_on = existing + 1});
        expect_error([&] { engine->allocate(64 * 1024); });
        auto retry = engine->allocate(64 * 1024);
        REQUIRE(retry.gpu_address() == expected);
    }

    auto engine = make_mock_engine({.fault = MockFault::free_bo});
    {
        auto large = engine->allocate(16 * 1024 * 1024 + 4096);
        REQUIRE(large);
    }
    expect_error([&] { engine->allocate(4); });
}

// The CPU lease's staged release (IOConnectUnmapMemory64, then BoCpuUnmap, then BoFree) with a failure injected at each stage
// (Kimi s36p22 P2-2). A retryable refusal keeps the slab out of allocation with its partial progress, and the next trim
// finishes it without repeating a stage that succeeded; a hard failure abandons the allocator. Either way no CPU view outlives
// the arena: the leases and BOs of an abandoned arena are left to the connection's close. The mock counts every BO, lease and
// view it holds, refuses a stage repeated after it succeeded (misuse), and under ASan poisons a BO's bytes whenever the client
// has no CPU view of them, so an access through a released view is reported as a use after unmap.
void lease_rollback_test()
{
    constexpr size_t large = 16 * 1024 * 1024 + 4096;   // past the idle budget: its release disposes its slab at once
    using Live = std::array<unsigned, 3>;
    const auto live = [](const MockLedger& l) { return Live{l.objects, l.leases, l.cpu_maps}; };
    const auto held = [](Live base, unsigned leases, unsigned views) { return Live{base[0] + leases, base[1] + leases, base[2] + views}; };

    // A clean run: where the large slab's map and release stages fall, and the teardown's first unmap.
    MockLedger clean;
    unsigned map_at = 0, unmap_at = 0, lease_at = 0, teardown_unmap_at = 0, teardown_lease_at = 0;
    {
        auto engine = make_mock_engine({.ledger = &clean});
        const auto before = live(clean);
        map_at = clean.map_calls + 1;
        {
            auto buffer = engine->allocate(large);
            REQUIRE(live(clean) == held(before, 1, 1));
            unmap_at = clean.unmap_calls + 1;
            lease_at = clean.lease_unmap_calls + 1;
            std::memset(buffer.contents().data(), 0x5a, buffer.contents().size());
        }
        REQUIRE(live(clean) == before && clean.unmap_calls == unmap_at && clean.lease_unmap_calls == lease_at);
        auto small = engine->allocate(4);   // a cached slab the teardown disposes
        REQUIRE(small);
        teardown_unmap_at = clean.unmap_calls + 1;
        teardown_lease_at = clean.lease_unmap_calls + 1;
    }
    REQUIRE(live(clean) == Live{} && !clean.misuse && !clean.abandons && !clean.injected);

    // Retryable refusals at either stage of a trim.
    for (const auto point : {MockFault::cpu_unmap, MockFault::lease_unmap}) {
        for (const IOReturn status : {kIOReturnBusy, kIOReturnNotReady}) {
            MockLedger l;
            {
                auto engine = make_mock_engine({.fault = point, .fail_on = point == MockFault::cpu_unmap ? unmap_at : lease_at,
                                                .fault_status = status, .ledger = &l});
                const auto before = live(l);
                [[maybe_unused]] const std::byte* view = nullptr;
                {
                    auto buffer = engine->allocate(large);
                    view = buffer.contents().data();
                    std::memset(buffer.contents().data(), 0xa5, buffer.contents().size());
                }
                REQUIRE(l.injected == 1 && !l.abandons && !l.misuse);
                // Held with its progress: the view after a refused unmap, only the lease after a refused BoCpuUnmap.
                REQUIRE(live(l) == held(before, 1, point == MockFault::cpu_unmap));
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
                REQUIRE(__asan_address_is_poisoned(view) == (point == MockFault::lease_unmap));
#endif
#endif
                const unsigned unmaps = l.unmap_calls, leases = l.lease_unmap_calls, frees = l.free_calls;
                {
                    auto next = engine->allocate(large);   // the held slab is not reused
                    REQUIRE(live(l) == held(before, 2, 1 + (point == MockFault::cpu_unmap)));
                }
                // That release's trim finished both slabs, each stage once.
                REQUIRE(live(l) == before && !l.misuse && !l.abandons && l.injected == 1);
                REQUIRE(l.unmap_calls == unmaps + 1 + (point == MockFault::cpu_unmap));
                REQUIRE(l.lease_unmap_calls == leases + 2 && l.free_calls == frees + 2);
                auto small = engine->allocate(4);
                REQUIRE(small);
            }
            REQUIRE(live(l) == Live{} && !l.misuse && !l.abandons);
        }
    }

    // A hard failure at either stage abandons the allocator; its teardown still releases every CPU view.
    for (const auto point : {MockFault::cpu_unmap, MockFault::lease_unmap}) {
        MockLedger l;
        Live before{};
        {
            auto engine = make_mock_engine({.fault = point, .fail_on = point == MockFault::cpu_unmap ? unmap_at : lease_at,
                                            .ledger = &l});
            before = live(l);
            {
                auto buffer = engine->allocate(large);
                REQUIRE(buffer);
            }
            REQUIRE(l.injected == 1 && l.abandons == 1 && !l.misuse);
            REQUIRE(live(l) == held(before, 1, point == MockFault::cpu_unmap));
            expect_error([&] { engine->allocate(4); });
        }
        REQUIRE(!l.cpu_maps && !l.misuse && l.leases == held(before, 1, 0)[1] && l.objects == l.leases);
    }

    // A failed allocation whose rollback is refused: the CPU map fails, then the rollback's BoCpuUnmap is busy. The extent stays
    // reserved and retiring; the next trim completes the rollback.
    {
        MockLedger l;
        {
            auto engine = make_mock_engine({.fault = MockFault::lease_unmap, .fail_on = lease_at, .fault_status = kIOReturnBusy,
                                            .fault2 = MockFault::cpu_map, .fail_on2 = map_at, .ledger = &l});
            const auto before = live(l);
            expect_error([&] { engine->allocate(large); });
            REQUIRE(l.injected == 1 && !l.abandons && !l.misuse && live(l) == held(before, 1, 0));
            {
                auto next = engine->allocate(large);
                REQUIRE(next.contents().size() == large);
            }
            REQUIRE(live(l) == before && !l.misuse && !l.abandons);
        }
        REQUIRE(live(l) == Live{} && !l.misuse);
    }

    // A refusal while the arena itself is torn down (a cached slab, no abandon before): the BOs and leases go to the close, but
    // no CPU view may outlive the arena.
    for (const auto point : {MockFault::cpu_unmap, MockFault::lease_unmap}) {
        for (const IOReturn status : {kIOReturnBusy, kIOReturnIOError}) {
            MockLedger l;
            {
                auto engine = make_mock_engine({.fault = point,
                                                .fail_on = point == MockFault::cpu_unmap ? teardown_unmap_at : teardown_lease_at,
                                                .fault_status = status, .ledger = &l});
                auto small = engine->allocate(4);
                REQUIRE(small);
            }
            REQUIRE(l.injected == 1 && l.abandons == 1 && !l.misuse);
            REQUIRE(!l.cpu_maps && l.leases >= 1 && l.objects >= l.leases);
        }
    }
}

void loss_test(std::span<const uint32_t> spirv)
{
    auto engine = make_mock_engine({.fault = MockFault::submit_reply});
    const auto args = vector_args(*engine);
    const auto pipeline = engine->compile(spirv);
    expect_error([&] { engine->dispatch(pipeline, args, {1, 1, 1}); });
    expect_error([&] { engine->allocate(4); });
    expect_error([&] { engine->dispatch(pipeline, args, {1, 1, 1}); });

    auto wait_error = make_mock_engine({.fault = MockFault::wait_error, .fault_status = kIOReturnOffline});
    const auto wait_args = vector_args(*wait_error);
    auto fence = wait_error->dispatch(wait_error->compile(spirv), wait_args, {1, 1, 1});
    expect_error([&] { wait_error->wait(fence); });
    REQUIRE(wait_error->lost());
    expect_error([&] { wait_error->allocate(4); });
}

void fence_recovery_test(std::span<const uint32_t> spirv)
{
    auto expect_status = [](IOReturn status, auto operation) {
        try {
            operation();
        } catch (const std::system_error& error) {
            REQUIRE(error.code().value() == status);
            return;
        }
        throw std::runtime_error("expected a fence error");
    };
    for (unsigned timeouts : {1, 2}) {
        auto engine = make_mock_engine({.fault = MockFault::wait_error, .fault_count = timeouts,
                                        .fault_status = kIOReturnTimeout});
        const auto args = vector_args(*engine);
        const auto pipeline = engine->compile(spirv);
        auto submit = [&] { return engine->dispatch(pipeline, args, {1, 1, 1}); };
        const auto first = submit();
        REQUIRE(!engine->wait(first, 5s) && !engine->lost() && engine->has_unretired_work());
        REQUIRE(engine->fence_status(first) == FenceStatus::pending);
        if (timeouts == 2) {
            expect_status(kIOReturnTimeout, submit);
            REQUIRE(engine->queue_stats().submitted == 1 && engine->queue_stats().in_flight == 1 && !engine->lost());
        }
        const auto second = submit();
        REQUIRE(engine->fence_status(first) == FenceStatus::completed && engine->queue_stats().in_flight == 1);
        REQUIRE(engine->wait(second, 5s) && engine->wait(first, 0ns) && !engine->has_unretired_work());
    }

    // NotResponding is recoverable: a closed gate fails the wait without
    // retiring the slot, resync fails fast while closed, and revival can
    // either discard the lost job or replay it successfully.
    for (const bool discarded : {false, true}) {
        auto engine = make_mock_engine({.fault = MockFault::wait_error, .fault_count = 2,
                                        .fault_status = kIOReturnNotResponding,
                                        .discard_on_submit = discarded ? 1u : 0u});
        const auto args = vector_args(*engine);
        const auto pipeline = engine->compile(spirv);
        auto submit = [&] { return engine->dispatch(pipeline, args, {1, 1, 1}); };
        const auto first = submit();
        expect_status(kIOReturnNotResponding, [&] { engine->wait(first, 5s); });
        REQUIRE(!engine->lost() && engine->has_unretired_work());
        REQUIRE(engine->fence_status(first) == FenceStatus::pending);
        expect_status(kIOReturnNotResponding, submit);
        REQUIRE(engine->queue_stats().submitted == 1 && engine->queue_stats().in_flight == 1);
        const auto second = submit();
        REQUIRE(engine->queue_stats().submitted == 2 && !engine->lost());
        if (discarded) {
            REQUIRE(engine->fence_status(first) == FenceStatus::discarded);
            expect_status(NativeAdrenoAbiFenceDiscarded, [&] { engine->wait(first, 0ns); });
        } else {
            REQUIRE(engine->fence_status(first) == FenceStatus::completed);
            REQUIRE(engine->wait(first, 0ns));
        }
        REQUIRE(engine->wait(second, 5s) && !engine->has_unretired_work());
    }

    // Exercise both a discarded tail and an earlier hole under a successful tail wait.
    for (unsigned discarded : {1, 2}) {
        auto engine = make_mock_engine({.discard_on_submit = discarded});
        const auto args = vector_args(*engine);
        const auto pipeline = engine->compile(spirv);
        auto submit = [&] { return engine->dispatch(pipeline, args, {1, 1, 1}); };
        const auto first = submit(), second = submit();
        const auto& dropped = discarded == 1 ? first : second;
        const auto& completed = discarded == 1 ? second : first;
        expect_status(NativeAdrenoAbiFenceDiscarded, [&] { engine->wait(second, 5s); });
        REQUIRE(engine->fence_status(dropped) == FenceStatus::discarded);
        REQUIRE(engine->wait(completed, 0ns) && !engine->has_unretired_work() && !engine->lost());
        expect_status(NativeAdrenoAbiFenceDiscarded, [&] { engine->wait(dropped, 0ns); });
        REQUIRE(engine->wait(submit(), 5s) && engine->queue_stats().in_flight == 0);
    }
}

void range_test(std::span<const uint32_t> spirv)
{
    Engine engine(Backend::mock);
    Engine foreign(Backend::mock);
    auto args = vector_args(engine);
    const auto pipeline = engine.compile(spirv);

    expect_error([&] { engine.allocate(0); });
    expect_error([&] { engine.allocate(size_t(-1)); });
    expect_error([&] { engine.compile(spirv.first(4)); });
    expect_error([&] { engine.compile(spirv, "missing-entry"); });
    auto physical_spirv = std::vector(spirv.begin(), spirv.end());
    for (size_t i = 5; i < physical_spirv.size(); i += physical_spirv[i] >> 16) {
        if ((physical_spirv[i] & 0xffff) == SpvOpMemoryModel) {
            physical_spirv[i + 1] = SpvAddressingModelPhysicalStorageBuffer64;
            break;
        }
    }
    expect_error([&] { engine.compile(physical_spirv); });
    REQUIRE(engine.wait(engine.dispatch(pipeline, {}, {0, 1, 1}), 0ns));
    REQUIRE(engine.wait(engine.dispatch(pipeline, std::span(args).first(2), {1, 1, 1}))); // the third reads zeros
    expect_error([&] { engine.dispatch(pipeline, args, {UINT32_MAX, 1, 1}); });
    expect_error([&] { foreign.dispatch(pipeline, args, {1, 1, 1}); });

    args[0].offset = 1;
    args[0].length = 4092;
    expect_error([&] { engine.dispatch(pipeline, args, {1, 1, 1}); });
    args[0].offset = 8;
    expect_error([&] { engine.dispatch(pipeline, args, {1, 1, 1}); });
    args[0].offset = 4;
    const auto fence = engine.dispatch(pipeline, args, {1, 1, 1});
    expect_error([&] { foreign.wait(fence); });
    REQUIRE(engine.wait(fence));
    REQUIRE(engine.queue_stats().submitted == 2);
}

// The registers and the reservation cover what the A830 reaches in each private memory layout. The expected sizes
// are written out here: 4096 fibers per SP, 6 SPs, and twice the per-SP size in the per-wave layout only.
void private_memory_test(std::span<const uint32_t> spirv, bool per_wave)
{
    piano_direct_shader shader{};
    const char* error = nullptr;
    REQUIRE(piano_direct_compile(PIANO_GPU_CHIP_ID, 0, spirv.data(), spirv.size(),
                                 "main", &shader, &error) == 0);
    std::unique_ptr<void, decltype(&std::free)> program(shader.binary, std::free);
    REQUIRE(shader.private_item_units && bool(shader.private_per_wave) == per_wave);

    const auto registers = [](const Dispatch& dispatch) {
        std::array<uint64_t, 4> values{};
        const auto words = build_dispatch(dispatch);
        std::span<const uint32_t> stream(words);
        Packet packet{};
        while (!stream.empty()) {
            REQUIRE(read_packet(stream, packet));
            if (!packet.register_write)
                continue;
            if (packet.id == REG_A6XX_SP_CS_PVT_MEM_PARAM)
                values[0] = packet.payload[0];
            if (packet.id == REG_A6XX_SP_CS_PVT_MEM_BASE)
                values[1] = packet.payload[0] | uint64_t(packet.payload[1]) << 32;
            if (packet.id == REG_A6XX_SP_CS_PVT_MEM_SIZE)
                values[2] = packet.payload[0];
            if (packet.id == REG_A6XX_SP_CS_PVT_MEM_STACK_OFFSET)
                values[3] = packet.payload[0];
        }
        return values;
    };
    for (const unsigned units : {1u, 2u, unsigned(shader.private_item_units), 128u}) {
        shader.private_item_units = uint8_t(units);
        const uint64_t per_sp = uint64_t(units) * 512 * 4096 * (per_wave ? 2 : 1), bytes = per_sp * 6;
        Dispatch dispatch{
            shader, {7, 1, 1},
            {0x10000, build_preamble().size() * sizeof(uint32_t)},
            {0x20000, shader.binary_bytes},
            {0x40000, sizeof(ArgumentTable)},
            {0x41000, 64},
            {0x42000, 4},
            {{{0x50000, 4096}}},
            1,
        };
        dispatch.ibo_table = {0x60000, 2 * sizeof(tex::TextureDescriptor)};
        dispatch.private_memory = {UINT64_C(0x200000000), bytes};
        const auto values = registers(dispatch);
        std::cout << (per_wave ? "per wave, " : "per fiber, ") << units * 512 << " B per item: "
                  << ((values[2] & 0x7fffffffu) >> 8) << " MiB per SP, " << (bytes >> 20) << " MiB in all\n";
        REQUIRE(values[0] == units && values[1] == UINT64_C(0x200000000));
        REQUIRE(values[2] == (per_sp / 4096 | (per_wave ? 1u << 31 : 0u)));
        REQUIRE(values[3] == per_sp / 2048);
        dispatch.private_memory.bytes = bytes - 1;
        expect_error([&] { build_dispatch(dispatch); });
        // Without private memory the program state keeps its zero registers in both layouts' place.
        auto plain = shader;
        plain.private_item_units = plain.private_per_wave = 0;
        Dispatch none{plain, dispatch.groups, dispatch.preamble, dispatch.code, dispatch.argument_table,
                      dispatch.parameters, dispatch.writeback, dispatch.arguments, dispatch.tag};
        none.ibo_table = dispatch.ibo_table;
        REQUIRE(registers(none) == (std::array<uint64_t, 4>{}));
    }

    // The mock checks the live BO behind the registers against its own model of the hardware's reach.
    const auto run = [&](MockOptions options) {
        MockDispatch observed;
        options.context = &observed;
        options.complete = +[](void* context, const MockDispatch& d) {
            auto& out = *static_cast<MockDispatch*>(context);
            out.private_memory_bytes = d.private_memory_bytes;
            out.private_per_wave = d.private_per_wave;
        };
        auto engine = make_mock_engine(options);
        const auto pipeline = engine->compile(spirv);
        const std::array args{Binding{0, engine->allocate(1024), 0, 1024}};
        REQUIRE(engine->wait(engine->dispatch(pipeline, args, {4, 1, 1})));
        REQUIRE(observed.private_per_wave == per_wave);
        return observed.private_memory_bytes;
    };
    // Both programs hold 768 bytes per item, so the reservation is for 1024.
    const uint64_t bytes = UINT64_C(1024) * 4096 * 6 * (per_wave ? 2 : 1);
    REQUIRE(run({}) == bytes);
    // A reservation over the BO limit is an error, never a smaller reservation.
    REQUIRE(run({.max_bo_bytes = bytes}) == bytes);
    expect_error([&] { run({.max_bo_bytes = bytes - 4096}); });
}

void local_buffer_test(std::span<const uint32_t> spirv, unsigned kib)
{
    piano_direct_shader shader{};
    const char* error = nullptr;
    REQUIRE(piano_direct_compile(PIANO_GPU_CHIP_ID, 0, spirv.data(), spirv.size(),
                                 "main", &shader, &error) == 0);
    std::unique_ptr<void, decltype(&std::free)> program(shader.binary, std::free);
    REQUIRE(shader.shared_bytes == kib * 1024);
    REQUIRE(shader.local[0] == 256 && shader.subgroup_size == 64);
    std::cout << kib << " KiB shared, " << shader.constlen << " vec4 constants\n";
    // With 24 KiB shared the 512-vec4 mode fits. With 32 KiB it would
    // consume 48 KiB in the 40 KiB local buffer, even at just 257 vec4s.
    REQUIRE(kib == 24 ? shader.constlen > 256 : shader.constlen <= 256);

    Dispatch dispatch{
        shader, {32, 18, 1},
        {0x10000, build_preamble().size() * sizeof(uint32_t)},
        {0x20000, shader.binary_bytes},
        {0x40000, sizeof(ArgumentTable)},
        {0x41000, 64},
        {0x42000, 4},
        {{{0x50000, 4096}}},
        1,
    };
    const auto words = build_dispatch(dispatch);
    std::span<const uint32_t> stream(words);
    bool found = false;
    while (!stream.empty()) {
        Packet pkt{};
        REQUIRE(read_packet(stream, pkt));
        if (pkt.register_write && pkt.id == REG_A6XX_SP_CS_CNTL_1) {
            REQUIRE(pkt.payload.size() == 1);
            const uint32_t value = pkt.payload.front();
            const unsigned capacities[] = {128, 192, 256, 512};
            const unsigned capacity = capacities[(value >> 5) & 3];
            REQUIRE((value & 31) + 1 == kib);
            REQUIRE(shader.constlen <= capacity);
            REQUIRE(shader.shared_bytes + 2 * 16 * capacity <= 40 * 1024);
            found = true;
        }
    }
    REQUIRE(found);
}

void pm4_test(std::span<const uint32_t> spirv)
{
    piano_direct_shader shader{};
    const char* error = nullptr;
    REQUIRE(piano_direct_compile(PIANO_GPU_CHIP_ID, 0, spirv.data(), spirv.size(),
                                 "main", &shader, &error) == 0);
    std::unique_ptr<void, decltype(&std::free)> program(shader.binary, std::free);
    REQUIRE(shader.driver_ubo >= 0);
    REQUIRE(shader.subgroup_size == 64 && !shader.supports_double_threadsize);
    const auto preamble = build_preamble();
    REQUIRE(validate_preamble(preamble));
    std::span<const uint32_t> init(preamble);
    Packet packet{};
    REQUIRE(read_packet(init, packet) && !packet.register_write && packet.id == CP_THREAD_CONTROL);
    REQUIRE(read_packet(init, packet) && !packet.register_write && packet.id == CP_EVENT_WRITE7 &&
            packet.payload.size() == 1 && packet.payload[0] == CACHE_INVALIDATE7);
    REQUIRE(read_packet(init, packet) && !packet.register_write && packet.id == CP_WAIT_FOR_IDLE &&
            packet.payload.empty());

    Dispatch dispatch{
        shader, {7, 1, 1},
        {UINT64_C(0x612345000), preamble.size() * sizeof(uint32_t)},
        {UINT64_C(0x612346000), 8192},
        {UINT64_C(0x612348000), 256},
        {UINT64_C(0x612348100), 64},
        {UINT64_C(0x612349000), 4},
        {{{UINT64_C(0x61234a000), 4096}, {UINT64_C(0x61234b000), 4096},
          {UINT64_C(0x61234c000), 4096}}},
        13,
    };
    dispatch.ibo_table = {UINT64_C(0x61234e000), 2 * sizeof(tex::TextureDescriptor)};
    const auto table = pack_arguments(dispatch);
    const auto stream = build_dispatch(dispatch);
    REQUIRE(validate_dispatch(stream, dispatch, table));

    std::vector<AdrenoPM4Packet> decoded(stream.size());
    size_t packets = 0;
    REQUIRE(AdrenoPM4Plan(stream.data(), stream.size(), decoded.data(), decoded.size(), &packets) ==
            AdrenoPM4Success);
    decoded.resize(packets);
    REQUIRE(decoded.front().type == 7 && decoded.front().identifier == CP_INDIRECT_BUFFER);
    REQUIRE(stream[2] == 6);
    REQUIRE(decoded.back().identifier == CP_EVENT_WRITE7);

    unsigned buffer_address_packets = 0;
    for (const auto pkt : decoded) {
        const auto data = std::span(stream).subspan(pkt.header_word + 1, pkt.payload_words);
        if (pkt.type == 4 && pkt.identifier == REG_A6XX_SP_CS_BASE) {
            REQUIRE(data.size() == 2 && data[0] == 0x12346000 && data[1] == 6);
            ++buffer_address_packets;
        }
        if (pkt.type == 7 && pkt.identifier == CP_LOAD_STATE6_FRAG &&
            (data[0] & CP_LOAD_STATE6_0_DST_OFF__MASK) == PIANO_DIRECT_ARGUMENT_UBO) {
            REQUIRE(data.size() == 5 && data[3] == 0x12348000);
            REQUIRE((data[4] & A6XX_UBO_1_BASE_HI__MASK) == 6);
            REQUIRE((data[4] >> A6XX_UBO_1_SIZE__SHIFT) == 3);
            // ISAM bindings keep their descriptor's address in the record too: a
            // run of vectors checked once loads its base from there (air_streams.h).
            REQUIRE(table[0] == 0x1234a000 && table[1] == 6 && table[2] == 4096);
            REQUIRE(table[4] == 0x1234b000 && table[5] == 6 && table[6] == 4096);
            REQUIRE(table[8] == 0x1234c000 && table[9] == 6 && table[10] == 4096);
            ++buffer_address_packets;
        }
    }
    REQUIRE(buffer_address_packets == 2);

    // Every single-bit corruption of either IB must be rejected.
    const auto flip = [](const auto& original, auto validate) {
        auto changed = original;
        for (size_t i = 0; i < changed.size(); ++i) {
            for (unsigned bit = 0; bit < 32; ++bit) {
                changed[i] ^= uint32_t(1) << bit;
                REQUIRE(!validate(changed));
                changed[i] ^= uint32_t(1) << bit;
            }
        }
    };
    for (bool dependency : {false, true}) {
        DispatchFraming frame{.first = false, .dependency = dependency, .pipeline = true};
        std::vector<uint32_t> next;
        append_dispatch(next, dispatch, frame);
        REQUIRE(validate_dispatch(next, dispatch, table, frame));
        flip(next, [&](auto words) { return validate_dispatch(words, dispatch, table, frame); });
        std::span<const uint32_t> remaining(next);
        unsigned idle = 0, me = 0, clean = 0, invalidate = 0, update = 0, bindless = 0, loads = 0;
        while (!remaining.empty()) {
            REQUIRE(read_packet(remaining, packet));
            if (packet.register_write) {
                update += packet.id == SP_UPDATE_CNTL(A8XX).reg && packet.payload[0] == A8XX_SP_UPDATE_CNTL_CS_STATE;
                bindless += packet.id == REG_A6XX_SP_CS_BINDLESS_INVALIDATE && packet.payload[0] == 1;
            } else {
                idle += packet.id == CP_WAIT_FOR_IDLE;
                me += packet.id == CP_WAIT_FOR_ME;
                clean += packet.id == CP_EVENT_WRITE7 && packet.payload[0] == CACHE_CLEAN;
                invalidate += packet.id == CP_EVENT_WRITE7 && packet.payload[0] == CACHE_INVALIDATE7;
                loads += packet.id == CP_LOAD_STATE6_FRAG;
            }
        }
        REQUIRE(idle == dependency && me == dependency && clean == dependency && invalidate == dependency);
        REQUIRE(update == 1 && bindless == 1 && loads >= 2);
        frame.pipeline = false;
        REQUIRE(validate_dispatch(next, dispatch, table, frame) == dependency);
    }
    // Check actual order, including both distinct WFI requirements from
    // tu6_emit_flushes. A direct state change needs only the stage WFI.
    auto check_prefix = [&](DispatchFraming frame, std::initializer_list<uint32_t> expected) {
        std::vector<uint32_t> words;
        append_dispatch(words, dispatch, frame);
        REQUIRE(validate_dispatch(words, dispatch, table, frame));
        flip(words, [&](auto changed) { return validate_dispatch(changed, dispatch, table, frame); });
        std::span<const uint32_t> rest(words);
        for (auto value : expected) {
            REQUIRE(read_packet(rest, packet) && !packet.register_write);
            if (value == CACHE_CLEAN || value == CACHE_INVALIDATE7) {
                REQUIRE(packet.id == CP_EVENT_WRITE7 && packet.payload.size() == 1 &&
                        packet.payload.front() == value);
            } else {
                REQUIRE(packet.id == value && packet.payload.empty());
            }
        }
        REQUIRE(read_packet(rest, packet) && packet.register_write && packet.id == REG_A6XX_SP_MODE_CNTL);
        if (!dispatch.indirect.address)
            return;
        unsigned copies = 0;
        while (!rest.empty()) {
            REQUIRE(read_packet(rest, packet));
            if (!packet.register_write && packet.id == CP_MEM_TO_MEM) {
                REQUIRE(packet.payload.size() == 5);
                if (++copies == 3) {
                    REQUIRE(read_packet(rest, packet) && !packet.register_write &&
                            packet.id == CP_WAIT_MEM_WRITES && packet.payload.empty());
                    REQUIRE(read_packet(rest, packet) && !packet.register_write && packet.id == CP_EVENT_WRITE7 &&
                            packet.payload.size() == 1 && packet.payload.front() == CACHE_INVALIDATE7);
                    REQUIRE(read_packet(rest, packet) && !packet.register_write &&
                            packet.id == CP_WAIT_FOR_IDLE && packet.payload.empty());
                }
            }
        }
        REQUIRE(copies == (shader.driver_ubo >= 0 ? 3 : 0));
    };
    DispatchFraming ordered{.first = false, .last = false, .turnip = true};
    check_prefix(ordered, {CP_WAIT_FOR_IDLE, CP_WAIT_FOR_ME});
    ordered.dependency = true;
    ordered.pipeline = true;
    check_prefix(ordered, {CP_WAIT_FOR_IDLE, CP_CCHE_INVALIDATE, CP_WAIT_FOR_IDLE, CP_WAIT_FOR_ME});
    ordered.image_write = true;
    check_prefix(ordered, {CACHE_CLEAN, CP_WAIT_FOR_IDLE, CP_CCHE_INVALIDATE, CP_WAIT_FOR_IDLE, CP_WAIT_FOR_ME});
    dispatch.indirect = {UINT64_C(0x61234f000), sizeof(Size)};
    check_prefix(ordered, {CACHE_CLEAN, CACHE_INVALIDATE7, CP_WAIT_FOR_IDLE});
    const auto driver_ubo = shader.driver_ubo;
    shader.driver_ubo = -1;
    ordered.dependency = ordered.image_write = false;
    check_prefix(ordered, {CACHE_CLEAN, CACHE_INVALIDATE7, CP_WAIT_FOR_IDLE});
    shader.driver_ubo = driver_ubo;
    // A8XX CP_EXEC_CS_INDIRECT reads its counts on the CP and passes earlier
    // WFIs (Turnip tu_cmd_buffer.cc:6301-6311): the packet right before it
    // is CP_WAIT_FOR_ME, as the first launch after the preamble and as a
    // later one, with and without the driver-UBO copies and their WFI.
    for (bool first : {true, false}) {
        for (bool copies : {true, false}) {
            shader.driver_ubo = copies ? driver_ubo : -1;
            const DispatchFraming frame{.first = first, .last = false, .turnip = true};
            std::vector<uint32_t> words;
            append_dispatch(words, dispatch, frame);
            REQUIRE(validate_dispatch(words, dispatch, table, frame));
            std::span<const uint32_t> rest(words);
            size_t at = 0, wait_at = 0, waits = 0, launches = 0, mem_to_mem = 0;
            uint32_t previous = 0;
            while (!rest.empty()) {
                const size_t before = rest.size();
                REQUIRE(read_packet(rest, packet));
                if (!packet.register_write) {
                    if (packet.id == CP_WAIT_FOR_ME) {
                        wait_at = at;
                        ++waits;
                    }
                    if (packet.id == CP_EXEC_CS_INDIRECT) {
                        REQUIRE(previous == CP_WAIT_FOR_ME);
                        ++launches;
                    }
                    mem_to_mem += packet.id == CP_MEM_TO_MEM;
                    previous = packet.id;
                } else {
                    previous = 0;
                }
                at += before - rest.size();
            }
            REQUIRE(launches == 1 && waits == 1 && mem_to_mem == (copies ? 3u : 0u));
            auto unwaited = words;
            unwaited.erase(unwaited.begin() + ptrdiff_t(wait_at));
            REQUIRE(!validate_dispatch(unwaited, dispatch, table, frame));
        }
    }
    shader.driver_ubo = driver_ubo;
    dispatch.indirect = {};
    flip(preamble, validate_preamble);
    flip(stream, [&](auto words) { return validate_dispatch(words, dispatch, table); });
    flip(table, [&](auto words) { return validate_dispatch(stream, dispatch, words); });
    REQUIRE(!validate_dispatch(std::span(stream).first(stream.size() - 1), dispatch, table));

    // Exercise the FS instrlen workaround without relying on a particular
    // register allocation to make the test shader cross the cache threshold.
    DispatchFraming fast{.first = false, .pipeline = true};
    REQUIRE(fast.pipelined(dispatch));
    // Replaying a dispatch in the same IB should omit exactly the 17
    // ordinary shader writes (two are address pairs). All load-state,
    // descriptor invalidation and NDRANGE packets remain in the stream.
    std::vector<uint32_t> head, full, delta;
    const auto state = append_dispatch(head, dispatch, {.last = false});
    REQUIRE(state.valid);
    append_dispatch(full, dispatch, fast);
    REQUIRE(!append_dispatch(delta, dispatch, fast, state).valid);
    REQUIRE(full.size() == delta.size() + 36);
    REQUIRE(validate_dispatch(delta, dispatch, table, fast, state));
    REQUIRE(!validate_dispatch(delta, dispatch, table, fast));
    flip(delta, [&](auto words) { return validate_dispatch(words, dispatch, table, fast, state); });
    auto moved = dispatch;
    moved.code.address += UINT64_C(1) << 32;
    std::vector<uint32_t> change;
    append_dispatch(change, moved, fast, state);
    REQUIRE(change.size() == delta.size() + 3);
    REQUIRE(validate_dispatch(change, moved, table, fast, state));
    REQUIRE(!validate_dispatch(delta, moved, table, fast, state));
    REQUIRE(!validate_dispatch(change, dispatch, table, fast, state));
    auto other = shader;
    ++other.full_regs;
    Dispatch rebind{other, dispatch.groups, dispatch.preamble, dispatch.code, dispatch.argument_table,
                    dispatch.parameters, dispatch.writeback, dispatch.arguments, dispatch.tag};
    rebind.ibo_table = dispatch.ibo_table;
    change.clear();
    append_dispatch(change, rebind, fast, state);
    REQUIRE(change.size() == delta.size() + 2);
    REQUIRE(validate_dispatch(change, rebind, table, fast, state));
    for (auto boundary : {DispatchFraming{}, DispatchFraming{.first = false},
                          DispatchFraming{.first = false, .dependency = true, .pipeline = true, .turnip = true}}) {
        std::vector<uint32_t> expected, actual;
        append_dispatch(expected, dispatch, boundary);
        append_dispatch(actual, dispatch, boundary, state);
        REQUIRE(actual == expected);
    }
    REQUIRE(!can_pipeline(shader, true));
    auto special = shader;
    special.private_item_units = 1;
    REQUIRE(!can_pipeline(special, false));
    special = shader;
    special.uses_ray_intersection = true;
    REQUIRE(!can_pipeline(special, false));
    shader.instruction_cache_units = 1;
    REQUIRE(!fast.pipelined(dispatch));
    change.clear();
    REQUIRE(!append_dispatch(change, dispatch, {.first = false, .last = false, .pipeline = true}, state).valid);
    REQUIRE(validate_dispatch(change, dispatch, table, {.first = false, .last = false, .pipeline = true}));
    REQUIRE(validate_dispatch(build_dispatch(dispatch), dispatch, table));
    dispatch.arguments[0].address = UINT64_MAX - 3;
    expect_error([&] { build_dispatch(dispatch); });
    std::cout << (preamble.size() + stream.size() + table.size()) * 32 << " single-bit corruptions rejected\n";
}

void shader_cache_test(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    const auto air = std::as_bytes(std::span(bytes));
    const Size local{16, 16, 1};
    auto compile = [&](Engine& engine, std::vector<uint32_t>& words) {
        return engine.compile_air(air, "matmul_tiled", local, &words);
    };
    Engine cold(Backend::mock);
    std::array<std::vector<uint32_t>, 8> outputs;
    std::vector<std::thread> workers;
    for (auto& words : outputs)
        workers.emplace_back([&] { compile(cold, words); });
    for (auto& thread : workers)
        thread.join();
    const auto stats = cold.shader_cache_stats();
    REQUIRE(stats.misses >= 2 && stats.misses <= 3);
    REQUIRE(stats.hits == (outputs.size() - 1) * stats.misses);
    REQUIRE(!outputs.front().empty());
    for (const auto& words : outputs)
        REQUIRE(words == outputs.front());

    // Another engine asks again, and Metal's cache answers: the service compiles nothing.
    auto builds = piano_loopback_stats().builds;
    Engine warm(Backend::mock);
    std::vector<uint32_t> words;
    auto pipeline = compile(warm, words);
    REQUIRE(warm.shader_cache_stats().misses == stats.misses && piano_loopback_stats().builds == builds);
    REQUIRE(words == outputs.front());
    REQUIRE(warm.wait(warm.dispatch(pipeline, vector_args(warm, 32768), {1, 1, 1})));

    auto limits = [&](Engine& engine, uint32_t maximum) {
        return engine.linked_air_info(air, "matmul_tiled", {}, {}, maximum);
    };
    const auto unconstrained = limits(cold, 0);
    const auto constrained = limits(cold, 256);
    REQUIRE(cold.shader_cache_stats().misses == stats.misses + 2);
    builds = piano_loopback_stats().builds;
    Engine reopened(Backend::mock);
    const auto restored = limits(reopened, 0);
    REQUIRE(restored.thread_execution_width == unconstrained.thread_execution_width);
    REQUIRE(restored.max_total_threads == unconstrained.max_total_threads);
    REQUIRE(restored.static_threadgroup_bytes == unconstrained.static_threadgroup_bytes);
    REQUIRE(limits(reopened, 256).max_total_threads == constrained.max_total_threads);
    REQUIRE(piano_loopback_stats().builds == builds);

    // A binary archive holds the artifact itself: its engine asks the compiler nothing, even with every cache empty.
    DirectShaderArchiveAccess::Record record;
    cold.linked_air_info(air, "matmul_tiled", {}, {}, 256, {.recorded = &record}, nullptr);
    REQUIRE(record.shader);
    piano_loopback_forget();
    const auto requests = piano_loopback_stats().requests;
    Engine archived(Backend::mock);
    const auto replayed = archived.linked_air_info(air, "matmul_tiled", {}, {}, 256,
        {.find = [&](const DirectShaderKey& key) { return key == record.key ? record.shader : nullptr; }}, nullptr);
    REQUIRE(replayed.max_total_threads == constrained.max_total_threads);
    REQUIRE(replayed.thread_execution_width == constrained.thread_execution_width);
    expect_error([&] {
        archived.linked_air_info(air, "matmul_tiled", {}, {}, 128,
            {.find = [&](const DirectShaderKey& key) { return key == record.key ? record.shader : nullptr; }}, nullptr);
    });
    REQUIRE(piano_loopback_stats().requests == requests);
}

void air_pm4_test(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
    REQUIRE(!bytes.empty());
    struct Compile {
        piano_direct_shader shader{};
        const char* error = nullptr;
    } result;
    const auto consume = +[](void* context, const uint32_t* words, size_t count, const char* entry,
                             const piano_direct_air_abi* abi) {
        auto& compile = *static_cast<Compile*>(context);
        return piano_direct_compile_air_spirv(PIANO_GPU_CHIP_ID, 0, words, count, entry, abi,
                                             &compile.shader, &compile.error);
    };
    const Size threads{8, 8, 1};
    char error[1024]{};
    const auto status = piano_direct_translate_air(bytes.data(), bytes.size(), "matmul_tiled",
                                                  threads.data(), false, nullptr, 0, consume, &result, error,
                                                  sizeof(error));
    if (status)
        throw std::runtime_error(result.error ? result.error : error);
    const auto& shader = result.shader;
    std::unique_ptr<void, decltype(&std::free)> program(shader.binary, std::free);
    REQUIRE(shader.physical_spirv && shader.uses_root_table && shader.bindings == 7);
    REQUIRE(shader.root_dwords && shader.shared_bytes == 32768);
    const auto preamble = build_preamble();
    Dispatch dispatch{
        shader, {64, 64, 1},
        {UINT64_C(0x612345000), preamble.size() * sizeof(uint32_t)},
        {UINT64_C(0x612346000), 8192},
        {UINT64_C(0x612348000), 256},
        {UINT64_C(0x612348100), 64},
        {UINT64_C(0x612349000), 4},
        {{{UINT64_C(0x61234b400), 4096}, {UINT64_C(0x61234a000), 4096},
          {UINT64_C(0x61234b000), 4096}}},
        13,
        {UINT64_C(0x612348140), sizeof(RootTable)},
    };
    dispatch.storage = {UINT64_C(0x61234e000), sizeof(ArgumentTable)};
    dispatch.ibo_table = {UINT64_C(0x61234e200), 2 * sizeof(tex::TextureDescriptor)};
    const auto arguments = pack_arguments(dispatch);
    const auto roots = pack_roots(dispatch);
    REQUIRE(arguments[0] == 0x12348140 && arguments[1] == 6 && !arguments[2]);
    REQUIRE(roots.entries[1] == (RootTable::Entry{UINT64_C(0x612348940), 33, 2, 0}));
    REQUIRE(roots.entries[2] == (RootTable::Entry{UINT64_C(0x61234b400), UINT64_C(0x61234b400), 4096, 0}));
    REQUIRE(roots.entries[33][0] == UINT64_C(0x61234a000));
    REQUIRE(roots.entries[34] == (RootTable::Entry{UINT64_C(0x61234b000), UINT64_C(0x61234b000), 5120, 0}));

    // Fixed slots retain their original lengths even when resident ranges
    // merge. The adjacent interval must not extend a pointer's legal window.
    REQUIRE(roots.entries[3][2] == 4096 && roots.entries[4][2] == 4096);
    REQUIRE(roots.entries[33][0] + roots.entries[33][2] == roots.entries[34][0]);
    auto rt_shader = shader;
    rt_shader.blas_slots = 1;
    rt_shader.tlas_slots = 2;
    auto rt_dispatch = Dispatch{rt_shader, dispatch.groups, dispatch.preamble, dispatch.code,
        dispatch.argument_table, dispatch.parameters, dispatch.writeback, dispatch.arguments,
        dispatch.tag, dispatch.root_table};
    const auto rt = pack_roots(rt_dispatch);
    REQUIRE(rt.entries[1][0] == roots.entries[1][0] && rt.entries[1][2] == 1);
    REQUIRE(rt.entries[2][3] && rt.entries[3][3] && rt.entries[2][3] != rt.entries[3][3]);
    REQUIRE(rt.entries[RootTable::first_resident] == roots.entries[4]);
    {
        // Records of indirect command buffers follow the buffers, sorted by the address shaders look them up at and
        // never joined with each other, whatever their GPU addresses are.
        constexpr uint64_t base = UINT64_C(1) << 63, step = UINT64_C(1) << 31;
        auto table = roots;
        std::vector<GpuRange> buffers{{UINT64_C(0x500000000), 64}};
        std::array<RootTable::Entry, 5> rows{};
        append_resident_ranges(table, buffers, {{base + 2 * step, {UINT64_C(0x400000000), 4512}},
                                                {base + step, {UINT64_C(0x4000011a0), 2272}},
                                                {base + step, {UINT64_C(0x4000011a0), 2272}}},
                               reinterpret_cast<std::byte*>(rows.data()));
        REQUIRE(table.entries[1][1] == sizeof(RootTable) / sizeof(RootTable::Entry) && table.entries[1][2] == 5);
        REQUIRE(rows[0] == (RootTable::Entry{UINT64_C(0x500000000), UINT64_C(0x500000000), 64, 0}) &&
                rows[1] == roots.entries[33] && rows[2] == roots.entries[34]);
        REQUIRE(rows[3] == (RootTable::Entry{UINT64_C(0x4000011a0), base + step, 2272, 0}) &&
                rows[4] == (RootTable::Entry{UINT64_C(0x400000000), base + 2 * step, 4512, 0}));
    }

    const auto stream = build_dispatch(dispatch);
    REQUIRE(validate_dispatch(stream, dispatch, arguments));
    std::vector<AdrenoPM4Packet> decoded(stream.size());
    size_t packets = 0;
    REQUIRE(AdrenoPM4Plan(stream.data(), stream.size(), decoded.data(), decoded.size(), &packets) ==
            AdrenoPM4Success);
    bool shared = false;
    bool root_ubo = false;
    for (const auto pkt : std::span(decoded).first(packets)) {
        const auto data = std::span(stream).subspan(pkt.header_word + 1, pkt.payload_words);
        if (pkt.type == 4 && pkt.identifier == REG_A6XX_SP_CS_CNTL_1) {
            REQUIRE(data.size() == 1 && (data[0] & A6XX_SP_CS_CNTL_1_SHARED_SIZE__MASK) == 31);
            shared = true;
        }
        if (pkt.type == 7 && pkt.identifier == CP_LOAD_STATE6_FRAG &&
            (data[0] & CP_LOAD_STATE6_0_DST_OFF__MASK) == PIANO_DIRECT_AIR_ROOT_UBO) {
            REQUIRE(data.size() == 5 && data[3] == 0x12348140);
            REQUIRE((data[4] & A6XX_UBO_1_BASE_HI__MASK) == 6);
            REQUIRE((data[4] >> A6XX_UBO_1_SIZE__SHIFT) == (shader.root_dwords + 3) / 4);
            root_ubo = true;
        }
    }
    REQUIRE(shared && root_ubo);
    dispatch.root_table.address += 4;
    expect_error([&] { build_dispatch(dispatch); });

    Engine engine(Backend::mock);
    auto pipeline = engine.compile_air(std::as_bytes(std::span(bytes)), "matmul_tiled", threads);
    const auto bindings = vector_args(engine, 32 * 1024);
    REQUIRE(engine.wait(engine.dispatch(pipeline, std::span(bindings).first(2), {1, 1, 1})));
    REQUIRE(engine.wait(engine.dispatch(pipeline, bindings, {1, 1, 1})));
    // The mock takes the offset past the word from the root table: 1 and 2 are no kinds of acceleration structures.
    const auto counted = driver_stats::bind_offset_dispatches();
    for (size_t offset : {1, 2, 3}) {
        auto moved = bindings;
        for (auto& one : moved)
            one.offset += offset, one.length -= offset;
        REQUIRE(engine.wait(engine.dispatch(pipeline, moved, {1, 1, 1})));
    }
    REQUIRE(driver_stats::bind_offset_dispatches() == counted + 3);
}

void air_sparse_bindings_test(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    setenv("PIANO_METAL_DIRECT_COMPUTE", "1", 1);
    auto direct = NBDirectComputeEngine::create_if_enabled(Backend::mock);
    REQUIRE(direct);
    const Size threads{64, 1, 1};
    auto pipeline = direct->new_pipeline(std::as_bytes(std::span(bytes)), "sparse_buffer_slots",
                                         threads);
    REQUIRE(pipeline.uses_physical_addresses());

    // Offset the bindings into different points of one BO to exercise aliases at
    // high Metal slot numbers. The mock validates the uploaded resident ranges.
    auto aliased = direct->new_buffer(1024);
    REQUIRE(aliased.gpu_address() > UINT32_MAX);
    auto encoder = direct->new_encoder();
    encoder.set_pipeline(pipeline);
    encoder.set_buffer(7, aliased, 0, 512);
    encoder.set_buffer(30, aliased, 256, 512);
    encoder.dispatch_threadgroups({1, 1, 1}, threads);
    REQUIRE(direct->wait(encoder.commit()));
}

void air_writable_storage_test(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    constexpr size_t view_offset = 16, view_bytes = 16, word_offset = 2 * sizeof(uint32_t);
    std::vector<bool> barriers;
    auto engine = make_mock_engine({.context = &barriers, .complete = +[](void* ctx, const MockDispatch& d) {
        const auto& input = d.arguments[3];
        const auto& output = d.arguments[7];
        REQUIRE(input.bytes.size() == view_bytes && output.bytes.size() == view_bytes && !output.read_only);
        // The mock runs the fixture operation on the bindings decoded from PM4.
        uint32_t value;
        std::memcpy(&value, input.bytes.data() + word_offset, sizeof(value));
        ++value;
        std::memcpy(output.bytes.data() + word_offset, &value, sizeof(value));
        static_cast<std::vector<bool>*>(ctx)->push_back(d.dependency_barrier);
    }});
    const auto pipeline = engine->compile_air(std::as_bytes(std::span(bytes)), "phase2_bounded_copy", {1, 1, 1});
    REQUIRE(!pipeline.uses_physical_addresses());

    auto input = engine->allocate(64);
    auto intermediate = engine->allocate(64);
    auto output = engine->allocate(64);
    const uint32_t seed = 41;
    std::memcpy(input.contents().data() + view_offset + word_offset, &seed, sizeof(seed));
    std::ranges::fill(output.contents(), std::byte{0});

    Engine::Batch batch;
    batch.dispatches = {
        {.pipeline = pipeline, .bindings = {{3, input, view_offset, view_bytes},
                                           {7, intermediate, view_offset, view_bytes}}, .groups = {1, 1, 1}},
        {.pipeline = pipeline, .bindings = {{3, intermediate, view_offset, view_bytes},
                                           {7, output, view_offset, view_bytes}}, .groups = {1, 1, 1}},
    };
    REQUIRE(engine->wait(engine->submit(batch)));
    REQUIRE(barriers == (std::vector<bool>{false, true}));

    auto expected = std::array<std::byte, 64>{};
    const uint32_t result = seed + 2;
    std::memcpy(expected.data() + view_offset + word_offset, &result, sizeof(result));
    REQUIRE(std::ranges::equal(output.contents(), expected));

    alignas(4096) std::array<std::byte, 4096> host{};
    auto read_only = engine->import_host_buffer(host.data(), host.size(), true);
    batch.dispatches[1].bindings[1].buffer = read_only;
    expect_error([&] { engine->submit(batch); });
}

// Run the offline AIR assembler and inspect both ir3 variants in a fresh
// process, before the compiler caches its capture and debug settings.
void narrow_storage_test(char* executable)
{
    // Ninja records __FILE__ relative to the Meson build directory.
    const auto bin = std::filesystem::absolute(executable).parent_path();
    const auto source = bin.parent_path().parent_path() / std::filesystem::path(__FILE__).parent_path();
    auto script = (source / "tests/narrow_storage.py").string();
    char python[] = "python3";
    char* args[] = {python, script.data(), executable, nullptr};
    pid_t child;
    REQUIRE(!posix_spawnp(&child, python, nullptr, nullptr, args, *_NSGetEnviron()));
    int status;
    REQUIRE(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

void narrow_storage_dispatch(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    using Lengths = std::array<size_t, 4>;
    struct Case {
        Lengths sizes;
        bool unaligned = false;
        bool alias = false;
    } scenario{};
    auto engine = make_mock_engine({.context = &scenario, .complete = +[](void* ctx, const MockDispatch& d) {
        const auto& [sizes, unaligned, alias] = *static_cast<Case*>(ctx);
        for (unsigned i = 0; i < sizes.size(); ++i)
            REQUIRE(d.arguments[2 * i + 1].bytes.size() == sizes[i] + (unaligned && !i)); // from the word on
        if (unaligned)
            REQUIRE(reinterpret_cast<uintptr_t>(d.arguments[1].bytes.data()) % 4 == 0);
        if (alias)
            REQUIRE(d.arguments[1].bytes.data() == d.arguments[5].bytes.data());
        const bool byte_isam = sizes[0] >= 4 && sizes[0] % 4 == 0 && !unaligned && !alias;
        const bool half_isam = sizes[1] >= 4 && !unaligned;
        REQUIRE(d.ibos.size() == size_t(byte_isam) + size_t(half_isam));
        if (byte_isam)
            REQUIRE(d.ibos.front()[1] == sizes[0]);
        if (half_isam)
            REQUIRE(d.ibos.back()[1] == (sizes[1] & ~size_t{1}));
    }});
    const auto pipeline = engine->compile_air(std::as_bytes(std::span(bytes)), "narrow_copy", {8, 1, 1});
    REQUIRE(!pipeline.uses_physical_addresses());
    alignas(4096) std::array<std::byte, 4096> host{};
    const auto imported = engine->import_host_buffer(host.data(), host.size(), true);
    const std::array buffers{engine->allocate(32), engine->allocate(32),
                             engine->allocate(32), engine->allocate(32)};
    for (const auto& test : {Case{{4, 4, 8, 8}}, Case{{8, 2, 8, 8}}, Case{{3, 5, 4, 8}},
                             Case{{7, 6, 8, 8}}, Case{{1, 2, 4, 8}}, Case{{8, 6, 8, 8}, true},
                             Case{{8, 6, 8, 8}, false, true}}) {
        scenario = test;
        const std::array args{
            Binding{1, test.unaligned ? imported : buffers[0], test.unaligned ? 1u : 4u, test.sizes[0]},
            Binding{3, buffers[1], 4, test.sizes[1]},
            Binding{5, test.alias ? buffers[0] : buffers[2], 4, test.sizes[2]},
            Binding{7, buffers[3], 4, test.sizes[3]},
        };
        REQUIRE(engine->wait(engine->dispatch(pipeline, args, {1, 1, 1})));
    }
    // An independent word update must retain its original physical slot.
    const auto mixed = engine->compile_air(std::as_bytes(std::span(bytes)), "narrow_update", {4, 1, 1});
    REQUIRE(mixed.uses_physical_addresses());
}

void air_function_constants_test(Engine& engine)
{
    // Build the entries together. Only the offline compiler is needed on the host.
    auto* pipe = popen(R"(xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=14.0 -x metal - -o - <<'METAL'
#include <metal_stdlib>
using namespace metal;
constant uint a [[function_constant(1)]];
constant uint b [[function_constant(2)]];
constant ushort3 shape [[function_constant(3)]];
constant bool enabled [[function_constant(4)]];
constant uint scale [[function_constant(5)]];

kernel void read_constants(device uint* out [[buffer(0)]]) {
    const uint factor = is_function_constant_defined(scale) ? scale : 100u;
    *out = a + b * factor + uint(shape.z) + uint(enabled);
}

kernel void read_optional_constants(device uint* out [[buffer(0)]]) {
    *out = a + b + uint(is_function_constant_defined(a)) + uint(is_function_constant_defined(b));
}

constant bool retryEnabled [[function_constant(53)]];
constant uint retryAmount [[function_constant(7)]];
constant uint retryOptional [[function_constant(21)]];
constant uint retryDefault = is_function_constant_defined(retryOptional) ? retryOptional : 19u;

kernel void read_retry_constants(device uint* out [[buffer(0)]]) {
    *out = retryAmount + 100u * retryDefault + 10000u * retryOptional
        + 1000000u * uint(retryEnabled)
        + 2000000u * uint(is_function_constant_defined(retryEnabled))
        + 4000000u * uint(is_function_constant_defined(retryOptional));
}

struct Inputs { uint value [[attribute(3)]]; };
kernel void read_stage_in(Inputs in [[stage_in]], device uint* out [[buffer(0)]]) {
    *out = is_function_constant_defined(scale) ? scale : in.value;
}
METAL
)", "r");
    REQUIRE(pipe);
    std::vector<std::byte> library;
    std::array<std::byte, 4096> chunk;
    while (const auto n = std::fread(chunk.data(), 1, chunk.size(), pipe))
        library.insert(library.end(), chunk.begin(), chunk.begin() + n);
    REQUIRE(pclose(pipe) == 0 && !library.empty());

    // The mock does not execute shaders. Check the actual value of the kernel's
    // single store after the translator has folded the function constants.
    auto stored = [&](const char* entry, std::span<const FunctionConstant> constants) {
        std::vector<uint32_t> words;
        engine.compile_air(library, entry, {1, 1, 1}, constants, &words);
        std::unordered_map<uint32_t, uint32_t> literals;
        for (size_t i = 5; i < words.size();) {
            const auto count = words[i] >> 16;
            const auto op = words[i] & 0xffff;
            REQUIRE(count && count <= words.size() - i);
            if (op == SpvOpConstant && count == 4)
                literals[words[i + 2]] = words[i + 3];
            if (op == SpvOpStore && count >= 3)
                return literals.at(words[i + 2]);
            i += count;
        }
        throw std::runtime_error("missing function constant store");
    };

    const uint32_t amount = 12;
    const std::array amount_only{
        FunctionConstant{0, 33, std::as_bytes(std::span(&amount, 1)), "retryAmount"},
    };
    REQUIRE(stored("read_retry_constants", amount_only) == 12 + 100 * 19);

    // An explicit false is present, even when a different omission triggers the retry.
    const uint8_t retry_disabled = 0;
    const std::array amount_and_false{
        amount_only[0], FunctionConstant{53, 53, std::as_bytes(std::span(&retry_disabled, 1))},
    };
    REQUIRE(stored("read_retry_constants", amount_and_false) == 12 + 100 * 19 + 2000000);

    const uint32_t override_value = 7;
    const std::array amount_and_override{
        amount_only[0], FunctionConstant{21, 33, std::as_bytes(std::span(&override_value, 1))},
    };
    REQUIRE(stored("read_retry_constants", amount_and_override) == 12 + 100 * 7 + 10000 * 7 + 4000000);

    REQUIRE(stored("read_constants", {}) == 0);
    const uint32_t low = 7, high = 13;
    const std::array values{
        FunctionConstant{1, 33, std::as_bytes(std::span(&low, 1))},
        FunctionConstant{0, 33, std::as_bytes(std::span(&high, 1)), "b"},
    };
    // The missing ushort3 and bool trigger the retry. Undefined scale still selects 100.
    REQUIRE(stored("read_constants", values) == 1307);
    REQUIRE(engine.linked_air_info(library, "read_constants", values, {}, 0).max_total_threads > 0);

    const std::array<uint16_t, 3> shape{};
    const uint8_t enabled = 0;
    const std::array required_values{
        values[0], values[1],
        FunctionConstant{3, 43, std::as_bytes(std::span(shape))},
        FunctionConstant{4, 53, std::as_bytes(std::span(&enabled, 1))},
    };
    // With all required values present, scale stays undefined and selects the default.
    REQUIRE(stored("read_constants", required_values) == 1307);

    // The retry gives each omitted constant a zero value and keeps it undefined.
    REQUIRE(stored("read_optional_constants", {}) == 0);
    const uint32_t a = 5;
    const std::array optional_values{
        FunctionConstant{1, 33, std::as_bytes(std::span(&a, 1))},
    };
    REQUIRE(stored("read_optional_constants", optional_values) == 5 + 1);

    try {
        engine.compile_air(library, "read_stage_in", {1, 1, 1});
    } catch (const std::runtime_error& error) {
        REQUIRE(std::string_view(error.what()) == "needs pipeline input: StageInputDescriptor { attribute: 3 }");
        return;
    }
    throw std::runtime_error("missing stage input descriptor was accepted");
}

void air_dynamic_test(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    REQUIRE(!bytes.empty());
    const auto metallib = std::as_bytes(std::span(bytes));
    constexpr Size local{32, 1, 1};
    constexpr Size groups{3, 1, 1};
    struct SharedTrace {
        std::vector<unsigned> shared_fields;
        uint32_t blob_first_word = 0;
    } trace;
    auto mock = make_mock_engine({.context = &trace, .complete = +[](void* context, const MockDispatch& d) {
        auto& trace = *static_cast<SharedTrace*>(context);
        trace.shared_fields.push_back(d.shared_field);
        if (!d.blob_prefix.empty())
            trace.blob_first_word = d.blob_prefix.front();
    }});
    auto& engine = *mock;
    air_function_constants_test(engine);
    const auto histogram = engine.compile_air(metallib, "phase2_histogram", local);
    const std::array args{
        Binding{0, engine.allocate(512), 0, 512},
        Binding{1, engine.allocate(64), 0, 64},
        Binding{4, engine.allocate(8), 0, 8},
    };
    REQUIRE(histogram.shared_memory_bytes() > 0);
    const std::array memory{ThreadgroupMemory{3, 2048}};
    REQUIRE(engine.wait(engine.dispatch(histogram, args, groups, {.threadgroup = memory})));
    const auto before = engine.cache_stats().allocations;
    REQUIRE(engine.wait(engine.dispatch(histogram, args, groups, {.threadgroup = memory})));
    REQUIRE(engine.cache_stats().allocations == before);
    const std::array oversize{ThreadgroupMemory{3, 32768}};
    expect_error([&] { engine.dispatch(histogram, args, groups, {.threadgroup = oversize}); });
    const std::array ceiling{ThreadgroupMemory{3, 32768 - histogram.shared_memory_bytes()}};
    REQUIRE(engine.wait(engine.dispatch(histogram, args, groups, {.threadgroup = ceiling})));
    REQUIRE(trace.blob_first_word == 11);
    REQUIRE(trace.shared_fields == (std::vector<unsigned>{2, 2, 31}));

    const auto atomics = engine.compile_air(metallib, "phase2_particle_atomics", local);
    REQUIRE(engine.wait(engine.dispatch(atomics, std::span(args).first(1), groups)));

    setenv("PIANO_METAL_DIRECT_COMPUTE", "1", 1);
    auto frontend = NBDirectComputeEngine::create_if_enabled(Backend::mock);
    auto encoder = frontend->new_encoder();
    encoder.set_pipeline(frontend->new_pipeline(metallib, "phase2_histogram", local));
    encoder.set_buffer(0, frontend->new_buffer(512), 0, 512);
    encoder.set_buffer(1, frontend->new_buffer(64), 0, 64);
    encoder.set_threadgroup_memory_length(3, 64);
    struct { uint32_t count; uint32_t salt; } params{96, 7};
    encoder.set_bytes(4, &params, sizeof(params));
    encoder.dispatch_threadgroups(groups, local);
    params.salt = 13;
    encoder.set_bytes(4, &params, sizeof(params));
    encoder.dispatch_threadgroups(groups, local);
    REQUIRE(frontend->wait(encoder.commit()));
    unsetenv("PIANO_METAL_DIRECT_COMPUTE");
}

void air_remainder_test(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    REQUIRE(!bytes.empty());
    constexpr Size local{8, 4, 2};
    struct RegionTrace {
        Size local;
        Size groups;
        AirData push;
    };
    std::vector<RegionTrace> trace;
    auto mock = make_mock_engine({.context = &trace, .complete = +[](void* context, const MockDispatch& d) {
        static_cast<std::vector<RegionTrace>*>(context)->push_back({d.local, d.groups, d.air_data});
    }});
    auto& engine = *mock;
    std::vector<uint32_t> spirv;
    const auto pipeline = engine.compile_air(std::as_bytes(std::span(bytes)), "phase2_edge_shuffle", local,
                                             {}, &spirv);
    unsigned barriers = 0;
    for (auto instructions = std::span(spirv).subspan(5); !instructions.empty();) {
        const unsigned count = instructions.front() >> 16;
        REQUIRE(count && count <= instructions.size());
        const auto opcode = instructions.front() & 0xffff;
        barriers += opcode == SpvOpControlBarrier;
        REQUIRE(opcode != SpvOpGroupNonUniformShuffle);
        instructions = instructions.subspan(count);
    }
    REQUIRE(barriers >= 3); // Explicit threadgroup barrier and both emulated exchange barriers.
    const std::array args{Binding{0, engine.allocate(4096), 0, 4096}};
    constexpr Size grid{19, 5, 3};
    REQUIRE(engine.wait(engine.dispatch_threads(pipeline, args, grid)));
    REQUIRE(engine.queue_stats().submitted == 1);
    REQUIRE(trace.size() == 8);
    std::array<bool, 8> covered{};
    for (const auto& region : trace) {
        const auto match = std::ranges::search(region.push, grid);
        REQUIRE(!match.empty() && match.begin() - region.push.begin() >= 4);
        const auto* base = match.begin() - 4;
        REQUIRE(base[3] == (7u | 3u << 10 | 1u << 20));
        unsigned mask = 0;
        for (unsigned axis = 0; axis < 3; ++axis) {
            const bool edge = region.local[axis] != local[axis];
            REQUIRE(region.local[axis] == (edge ? grid[axis] % local[axis] : local[axis]));
            REQUIRE(base[axis] == (edge ? grid[axis] / local[axis] : 0));
            REQUIRE(region.groups[axis] == (edge ? 1 : grid[axis] / local[axis]));
            mask |= unsigned(edge) << axis;
        }
        REQUIRE(!covered[mask]);
        covered[mask] = true;
    }
    REQUIRE(engine.wait(engine.dispatch_threads(pipeline, args, {7, 3, 1})));
    REQUIRE(engine.queue_stats().submitted == 2);
    REQUIRE(engine.wait(engine.dispatch_threads(pipeline, args, local)));
    REQUIRE(engine.queue_stats().submitted == 3);
    REQUIRE(engine.wait(engine.dispatch_threads(pipeline, args, {0, 5, 3})));
    REQUIRE(engine.queue_stats().submitted == 3);
}

// HandleTable.hpp: the row the shader reads for an ID, as the translator's slotted lookup reads it.
uint32_t looked_up(std::span<const HandleRow> table, uint64_t id)
{
    const auto& row = table[uint32_t(id) & (table.size() - 1)];
    return row.id == id ? row.element : 0;
}

// The table of ROWS as an upload makes it: over memory with old content.
std::vector<HandleRow> table_of(std::span<const HandleRow> rows)
{
    std::vector<HandleRow> table(handle_table_rows(rows, UINT32_MAX), HandleRow{~uint64_t(0), 77, 77});
    write_handle_table(table, rows);
    return table;
}

void handle_tables()
{
    const auto id = [](uint32_t generation, uint32_t slot) { return uint64_t(generation) << 32 | slot; };
    // No resident: every ID, zero among them, resolves to the neutral resource.
    auto table = table_of({});
    REQUIRE(table.size() == 1 && !looked_up(table, 0) && !looked_up(table, id(1, 1)));

    // The shortest power of two that keeps the slots apart: 5 and 9 share a row of 4.
    const std::array rows{HandleRow{id(3, 9), 1, 7}, HandleRow{id(1, 5), 2, 0}, HandleRow{id(2, 2), 3, 0}};
    table = table_of(rows);
    REQUIRE(table.size() == 8);
    for (const auto& row : rows)
        REQUIRE(looked_up(table, row.id) == row.element);
    REQUIRE(table[1].flags == 7);
    // Zero, a stale ID (its slot has a later object), an ID of a slot that folds onto a taken row, one
    // whose row is empty and one that never was ours.
    for (const auto other : {uint64_t(0), id(2, 9), id(3, 17), id(3, 1), id(4, 6), id(0, 9), ~uint64_t(0)})
        REQUIRE(!looked_up(table, other));
    REQUIRE(!table[0].id && !table[0].element && !table[0].flags);

    // Slot zero is the null row's; two IDs of one slot cannot both be alive.
    for (const auto& bad : {std::vector{HandleRow{id(1, 0), 1, 0}},
                            std::vector{HandleRow{id(1, 4), 1, 0}, HandleRow{id(2, 4), 2, 0}}}) {
        bool refused = false;
        try {
            (void)handle_table_rows(bad, UINT32_MAX);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        REQUIRE(refused);
    }

    // The length is a matter of the slots, whatever their number, and is known (and refused) before
    // anything of its size exists: slots 1 and 2^31 + 1 would take 64 GiB.
    const auto length = [&](std::initializer_list<uint32_t> slots, uint64_t bytes) {
        std::vector<HandleRow> set;
        for (const auto slot : slots)
            set.push_back({id(1, slot), 1, 0});
        try {
            return handle_table_rows(set, bytes);
        } catch (const std::length_error&) {
            return size_t(0);
        }
    };
    REQUIRE(length({1, 1000000}, UINT32_MAX) == 128);
    REQUIRE(length({4096}, UINT32_MAX) == 8192);
    REQUIRE(length({1, 4097}, 8192 * 16) == 8192 && !length({1, 4097}, 8192 * 16 - 1));
    REQUIRE(length({1, 0x08000001}, UINT32_MAX) == 0 && length({1, 0x04000001}, UINT32_MAX) == 0x08000000);
    REQUIRE(!length({1, 0x80000001}, UINT32_MAX) && !length({0x80000000}, UINT32_MAX));
    std::mt19937 random(7);
    for (unsigned round = 0; round < 400; ++round) {
        std::set<uint32_t> slots;
        while (slots.size() < 1 + round % 40)
            slots.insert(1 + random() % (round % 2 ? 100 : 5000));
        std::vector<HandleRow> set;
        for (const auto slot : slots)
            set.push_back({id(1, slot), 1, 0});
        const auto apart = [&](size_t count) {
            std::set<size_t> taken{0};
            return std::ranges::all_of(slots, [&](uint32_t slot) { return taken.insert(slot % count).second; });
        };
        const auto count = handle_table_rows(set, UINT32_MAX);
        REQUIRE(std::has_single_bit(count) && apart(count) && !apart(count / 2));
    }

    // One pass keeps the tables of its last four resident sets. A set is its IDs, elements and flags.
    HandleTables<size_t> tables;
    size_t made = 0;
    const auto make = [&] { return ++made; };
    const std::array other{HandleRow{id(3, 9), 1, 8}, rows[1], rows[2]};
    REQUIRE(tables.get(rows, make) == 1 && tables.get(rows, make) == 1 && tables.get(other, make) == 2);
    REQUIRE(tables.get({}, make) == 3 && tables.get({}, make) == 3 && tables.get(rows, make) == 1);
    REQUIRE(tables.get(std::span(rows).first(1), make) == 4 && tables.get(std::span(rows).first(2), make) == 5);
    REQUIRE(tables.get(other, make) == 2 && tables.get(rows, make) == 6);

    // Every kind has slots of its own, lowest first; a multiple of 64, which a table of 64 rows and less
    // has no row for, is nobody's. No two IDs are the same, of whatever kinds.
    HandleSlots slots;
    std::vector<HandleRow> live;
    std::set<uint64_t> ids;
    for (uint32_t i = 1; i <= 1000; ++i) {
        live.push_back({slots.take(HandleKind::texture), i, 0});
        const auto slot = uint32_t(live.back().id);
        REQUIRE(slot % 64 && slot == i + (i - 1) / 63 && ids.insert(live.back().id).second);
        if (std::has_single_bit(i) || i == 1000) {
            table = table_of(live);
            REQUIRE(table.size() == std::bit_ceil(size_t(slot) + 1));
            for (const auto& row : live)
                REQUIRE(looked_up(table, row.id) == row.element);
        }
    }
    for (const auto kind : {HandleKind::sampler, HandleKind::function_table})
        for (uint32_t slot = 1; slot <= 3; ++slot) {
            const auto one = slots.take(kind);
            REQUIRE(uint32_t(one) == slot && ids.insert(one).second);
        }

    // An ID outlives its object: the slot goes to the next object of the kind, the old ID to the neutral
    // resource.
    const auto removed = live[499];
    live.erase(live.begin() + 499);
    slots.give(HandleKind::texture, removed.id);
    table = table_of(live);
    REQUIRE(!looked_up(table, removed.id));
    REQUIRE(uint32_t(slots.take(HandleKind::sampler)) == 4);
    const auto reused = slots.take(HandleKind::texture);
    REQUIRE(uint32_t(reused) == uint32_t(removed.id) && reused != removed.id);
    live.push_back({reused, 1001, 0});
    table = table_of(live);
    REQUIRE(looked_up(table, reused) == 1001 && !looked_up(table, removed.id) && table.size() == 1024);

    // The lowest free slot goes first, which keeps tables short.
    for (const uint32_t slot : {700, 20, 300})
        slots.give(HandleKind::texture, live[slot].id);
    REQUIRE(uint32_t(slots.take(HandleKind::texture)) == uint32_t(live[20].id) &&
            uint32_t(slots.take(HandleKind::texture)) == uint32_t(live[300].id));

    // Objects minted on several threads at once.
    std::array<std::vector<uint64_t>, 4> minted;
    std::vector<std::thread> threads;
    for (auto& ids : minted)
        threads.emplace_back([&ids] {
            std::vector<std::unique_ptr<HandleID>> objects;
            for (unsigned i = 0; i < 500; ++i) {
                const auto kind = HandleKind(i % 3);
                objects.push_back(std::make_unique<HandleID>());
                ids.push_back(objects.back()->get(kind));
                REQUIRE(ids.back() == objects.back()->get(kind));
                if (i % 3 == 0)
                    objects.erase(objects.begin());
            }
        });
    for (auto& thread : threads)
        thread.join();
    std::set<uint64_t> distinct;
    for (const auto& ids : minted)
        for (const auto one : ids)
            REQUIRE(one >> 32 && uint32_t(one) && distinct.insert(one).second);
    // An object's slot is free again, to its kind, when the object is gone.
    const auto once = [](HandleKind kind) {
        HandleID object;
        return object.get(kind);
    };
    const auto first = once(HandleKind::sampler), second = once(HandleKind::sampler);
    REQUIRE(first != second && uint32_t(first) == uint32_t(second));
    HandleID held;
    REQUIRE(uint32_t(held.get(HandleKind::sampler)) == uint32_t(first));
}

// Conformance D05 (23 Dawn rows "unsupported compute argument-buffer view Image(ImageHandleClass {...})"): a kernel's
// argument buffer holds a 2D array, a multisampled 2D, a read-write 3D and a write-only 1D texture. The kernel
// translates, and each image reaches the dispatch through its own packed descriptor: the sampled ones in the
// texture heap with their type and layer count, the storage ones as IBOs over their storage.
void heap_image_classes(std::span<const std::byte> metallib)
{
    MockDispatch trace;
    auto mock = make_mock_engine({.context = &trace, .complete = +[](void* context, const MockDispatch& d) {
        *static_cast<MockDispatch*>(context) = d;
    }});
    auto& engine = *mock;
    using T = tex::TextureType;
    using F = tex::Format;
    std::vector<Buffer> storage;
    auto texture = [&](tex::TextureSpec spec, bool writable) {
        auto layout = tex::TextureLayout::create(spec);
        auto buffer = engine.allocate(layout.size_bytes());
        storage.push_back(buffer);
        auto packed = tex::pack_texture(layout, {}, {buffer.gpu_address(), buffer.size()});
        NativeAdrenoDirectImage image{buffer.gpu_address(), buffer.size(), spec.width, spec.height,
            layout.mips()[0].row_pitch, tex::format_info(spec.format).metal, writable};
        std::ranges::copy(packed.sampled, image.sampled);
        std::ranges::copy(packed.storage, image.storage);
        const auto pixel = spec.format == F::r32_uint ? PixelFormat::r32_uint : PixelFormat::rgba16_float;
        return engine.borrow_texture_2d(pixel, image, std::move(buffer), &layout);
    };
    ArgumentResources arguments;
    arguments.images.push_back({301, texture({.format = F::rgba16_float, .type = T::d2_array, .width = 8, .height = 4,
                                              .layers = 3}, false), 0});
    arguments.images.push_back({302, texture({.format = F::rgba16_float, .width = 8, .height = 4, .samples = 4}, false),
                                0});
    arguments.images.push_back({303, texture({.format = F::r32_uint, .type = T::d3, .width = 8, .height = 4,
                                              .depth = 2}, true), 0});
    arguments.images.push_back({304, texture({.format = F::r32_uint, .type = T::d1, .width = 8}, true), 0});
    const auto program = engine.compile_air(metallib, "phase2_heap_classes", {8, 1, 1});
    auto ids = engine.allocate(4 * sizeof(uint64_t));
    const uint64_t words[] = {301, 302, 303, 304};
    std::memcpy(ids.contents().data(), words, sizeof(words));
    auto out = engine.allocate(8 * 16);
    const std::array bindings{Binding{0, ids, 0, sizeof(words)}, Binding{1, out, 0, 8 * 16}};
    REQUIRE(engine.wait(engine.dispatch(program, bindings, {1, 1, 1}, {.arguments = &arguments})));
    const auto sampled = [&](uint32_t type, uint32_t layers) {
        return std::ranges::any_of(trace.images, [&](const auto& image) {
            return image.width == 8 && image.height == 4 && image.type == type && image.layers == layers;
        });
    };
    REQUIRE(sampled(1, 3));   // TEX_2D, three layers: the 2D array
    REQUIRE(sampled(1, 1));   // the multisampled 2D
    // The storage entries are the textures' own descriptors: TEX_3D with two planes, TEX_1D.
    const auto image_at = [&](const Buffer& buffer, uint32_t type, uint32_t depth) {
        return std::ranges::any_of(trace.images, [&](const auto& image) {
            return image.address == buffer.gpu_address() && image.type == type && image.depth == depth;
        });
    };
    REQUIRE(image_at(storage[2], 3, 2));
    REQUIRE(image_at(storage[3], 0, 1));
}

// One buffer of IDs over a changing set of resources: the dispatch's directory resolves the live ones to
// their own descriptors, and zero, an unknown ID and the ID of a texture that is gone to element zero.
void argument_ids(std::span<const std::byte> metallib)
{
    struct Seen { std::vector<HandleRow> table; } seen;
    auto mock = make_mock_engine({.context = &seen, .complete = +[](void* context, const MockDispatch& d) {
        auto& table = static_cast<Seen*>(context)->table;
        table.resize(d.lookups[0].size() / 4);
        std::memcpy(table.data(), d.lookups[0].data(), table.size() * sizeof(HandleRow));
    }});
    auto& engine = *mock;
    const auto layout = tex::TextureLayout::create({.format = tex::Format::rgba16_float, .width = 8, .height = 4});
    const auto texture = [&] {
        auto buffer = engine.allocate(layout.size_bytes());
        auto packed = tex::pack_texture(layout, {}, {buffer.gpu_address(), buffer.size()});
        NativeAdrenoDirectImage image{buffer.gpu_address(), buffer.size(), 8, 4, layout.mips()[0].row_pitch,
                                      tex::format_info(tex::Format::rgba16_float).metal, false};
        std::ranges::copy(packed.sampled, image.sampled);
        std::ranges::copy(packed.storage, image.storage);
        return engine.borrow_texture_2d(PixelFormat::rgba16_float, image, std::move(buffer), &layout);
    };
    const auto program = engine.compile_air(metallib, "phase2_heap_classes", {8, 1, 1});
    HandleSlots slots;
    std::vector<uint64_t> live;
    for (unsigned i = 0; i < 3; ++i)
        live.push_back(slots.take(HandleKind::texture));
    const auto stale = live[1];
    auto ids = engine.allocate(4 * sizeof(uint64_t));
    const uint64_t words[] = {live[0], stale, 0, 0x7000000400000002};
    std::memcpy(ids.contents().data(), words, sizeof(words));
    const auto run = [&] {
        ArgumentResources arguments;
        for (const auto id : live)
            arguments.images.push_back({id, texture(), 0});
        auto out = engine.allocate(8 * 16);
        const std::array bindings{Binding{0, ids, 0, sizeof(words)}, Binding{1, out, 0, 8 * 16}};
        REQUIRE(engine.wait(engine.dispatch(program, bindings, {1, 1, 1}, {.arguments = &arguments})));
        for (size_t i = 0; i < live.size(); ++i)
            REQUIRE(looked_up(seen.table, live[i]) == i + 1);
        REQUIRE(!looked_up(seen.table, words[2]) && !looked_up(seen.table, words[3]));
        return looked_up(seen.table, stale);
    };
    REQUIRE(run() == 2);
    slots.give(HandleKind::texture, stale);
    live.erase(live.begin() + 1);
    REQUIRE(run() == 0);
    live.push_back(slots.take(HandleKind::texture)); // The slot of the texture that is gone.
    REQUIRE(uint32_t(live.back()) == uint32_t(stale) && run() == 0);
    const auto small = seen.table.size();
    while (live.size() < 40)
        live.push_back(slots.take(HandleKind::texture));
    REQUIRE(run() == 0 && seen.table.size() > small);
}

// Two samplers of an argument buffer, of slots 38 and 7, beside a texture: the row of a sampler's ID names
// the element whose descriptor has its filters (the translator's
// argument_samplers_of_scattered_slots_filter_as_their_own runs the shader's half). The dispatches of one
// submission with the same resident set, here a grid of four regions and two more, read one table of each
// kind; another set has its own.
void argument_samplers(std::span<const std::byte> metallib)
{
    struct Seen { std::vector<MockDispatch> all; std::vector<std::vector<HandleRow>> samplers; } seen;
    auto mock = make_mock_engine({.context = &seen, .complete = +[](void* context, const MockDispatch& d) {
        auto& [all, samplers] = *static_cast<Seen*>(context);
        all.push_back(d);
        samplers.emplace_back(d.lookups[1].size() / 4);
        std::memcpy(samplers.back().data(), d.lookups[1].data(), d.lookups[1].size_bytes());
    }});
    auto& engine = *mock;
    const auto id = [](uint64_t generation, uint32_t slot) { return generation << 32 | slot; };
    const auto program = engine.compile_air(metallib, "phase2_argument_samplers", {4, 4, 1});
    const std::array<uint64_t, 3> words{id(4, 4097), id(9, 38), id(2, 7)};
    auto ids = engine.allocate(sizeof(words));
    std::memcpy(ids.contents().data(), words.data(), sizeof(words));
    auto out = engine.allocate(64 * 16);
    const auto color = engine.allocate_texture_2d(PixelFormat::rgba8_unorm, 8, 8);
    const auto set = [&](SamplerFilter first, SamplerFilter second) {
        auto arguments = std::make_shared<ArgumentResources>();
        arguments->images = {{words[0], color, 0}, {id(1, 1), color, 0}};
        arguments->samplers = {{words[1], {.min_filter = first, .mag_filter = first}},
                               {words[2], {.min_filter = second, .mag_filter = second}}};
        return arguments;
    };
    const auto a = set(SamplerFilter::nearest, SamplerFilter::linear);
    const auto b = set(SamplerFilter::linear, SamplerFilter::nearest);
    Engine::Batch batch;
    const auto add = [&](std::shared_ptr<const ArgumentResources> arguments, Size grid, bool threads) {
        Engine::Batch::Dispatch dispatch{.pipeline = program};
        dispatch.bindings = {Binding{0, ids, 0, sizeof(words)}, Binding{1, out, 0, 64 * 16}};
        dispatch.groups = grid;
        dispatch.threads = threads;
        dispatch.arguments = std::move(arguments);
        batch.dispatches.push_back(std::move(dispatch));
    };
    add(a, {7, 7, 1}, true);
    // The same set in another object: the front end makes one per dispatch.
    add(std::make_shared<ArgumentResources>(*a), {1, 1, 1}, false);
    add(b, {1, 1, 1}, false);
    add(a, {1, 1, 1}, false);
    REQUIRE(engine.wait(engine.submit(batch)));
    REQUIRE(seen.all.size() == 7);
    for (size_t i = 0; i < seen.all.size(); ++i) {
        const auto& d = seen.all[i];
        const auto& table = seen.samplers[i];
        for (size_t k = 0; k < 2; ++k) {
            const auto element = looked_up(table, words[1 + k]);
            REQUIRE(element == k + 1);
            const bool linear = (k == 1) != (i == 5);
            // The integer sampler class, if the shader has it, is another run of the heap.
            const size_t stride = d.samplers.size() / 3;
            REQUIRE(d.samplers.size() == 3 * stride && stride);
            const auto word = d.samplers[element * stride];
            REQUIRE(((word & A8XX_TEX_SAMP_0_XY_MAG__MASK) >> A8XX_TEX_SAMP_0_XY_MAG__SHIFT) ==
                    (linear ? A6XX_TEX_LINEAR : A6XX_TEX_NEAREST));
        }
        REQUIRE(d.lookups[0].data() == seen.all[0].lookups[0].data());
        REQUIRE((d.lookups[1].data() == seen.all[0].lookups[1].data()) == (i != 5));
        REQUIRE(d.lookups[0].size() == 4 * 8192);
    }

    // A table past the largest buffer is refused by name, without its memory.
    auto far = std::make_shared<ArgumentResources>(*a);
    far->images[1].id = id(1, 0x80001001);
    batch.dispatches.resize(1);
    batch.dispatches[0].arguments = far;
    bool refused = false;
    try {
        (void)engine.submit(batch);
    } catch (const std::length_error&) {
        refused = true;
    }
    REQUIRE(refused);
}

void volume_bindings(std::span<const std::byte> metallib)
{
    MockDispatch trace;
    auto mock = make_mock_engine({.context = &trace, .complete = +[](void* context, const MockDispatch& d) {
        *static_cast<MockDispatch*>(context) = d;
    }});
    auto& engine = *mock;
    using T = tex::TextureType;
    using F = tex::Format;
    auto bind = [&](uint32_t slot, tex::TextureSpec spec) {
        auto layout = tex::TextureLayout::create(spec);
        auto buffer = engine.allocate(layout.size_bytes());
        auto packed = tex::pack_texture(layout, {}, {buffer.gpu_address(), buffer.size()});
        NativeAdrenoDirectImage image{buffer.gpu_address(), buffer.size(), spec.width, spec.height,
            layout.mips()[0].row_pitch, tex::format_info(spec.format).metal, slot == 2};
        std::ranges::copy(packed.sampled, image.sampled);
        std::ranges::copy(packed.storage, image.storage);
        return TextureBinding{slot, engine.borrow_texture_2d(PixelFormat::rgba16_float, image, std::move(buffer), &layout)};
    };
    const std::array images{
        bind(0, {.format = F::rgba16_float, .type = T::d3, .width = 16, .height = 16, .depth = 8, .mip_levels = 5}),
        bind(1, {.format = F::rgba16_float, .type = T::cube, .width = 32, .height = 32, .layers = 6, .mip_levels = 6}),
        bind(2, {.format = F::rgba16_float, .type = T::d2_array, .width = 8, .height = 8, .layers = 2, .mip_levels = 4})};
    const std::array samplers{SamplerBinding{0, {.mip_filter = SamplerMipFilter::linear, .address_r = SamplerAddress::repeat}}};
    const auto program = engine.compile_air(metallib, "phase2_volume", {1, 1, 1});
    REQUIRE(engine.wait(engine.dispatch(program, {}, {1, 1, 1}, {.textures = images, .samplers = samplers})));
    auto observed = [&](uint32_t width, uint32_t type, uint32_t depth, uint32_t mips) {
        return std::ranges::any_of(trace.images, [&](const auto& image) {
            return image.width == width && image.height == width && image.format == 0x62 &&
                   image.type == type && image.depth == depth && image.mips == mips && image.row_bytes == 512;
        });
    };
    REQUIRE(observed(16, 3, 8, 5));
    REQUIRE(observed(32, 2, 1, 6));
    REQUIRE(observed(8, 1, 2, 4));
    REQUIRE(!trace.samplers.empty());
    for (const auto sampler : trace.samplers)
        REQUIRE((sampler & 3) == 1 && ((sampler >> 12) & 7) == 0);

    const std::array output{bind(2, {.format = F::rgba16_float, .width = 16, .height = 16, .mip_levels = 5})};
    const auto levels = engine.compile_air(metallib, "phase2_mip_count", {1, 1, 1});
    REQUIRE(engine.wait(engine.dispatch(levels, {}, {1, 1, 1}, {.textures = output})));
    REQUIRE(trace.air_data[0] == 5);
    // The dispatch region precedes TextureLevels when thread_position_in_grid is live.
    for (auto [name, word] : {std::pair{"phase2_write_level", 0u}, {"phase2_write_dynamic", 8u}}) {
        const auto write = engine.compile_air(metallib, name, {1, 1, 1});
        REQUIRE(engine.wait(engine.dispatch(write, {}, {3, 1, 1}, {.textures = output})));
        REQUIRE(trace.air_data[word] == 5 && trace.images.size() == 15);
        const auto root = tex::TextureLayout::create({.format = F::rgba16_float, .width = 16,
                                                       .height = 16, .mip_levels = 5});
        for (unsigned i = 0; i < 5; ++i) {
            const auto& image = trace.images[i];
            REQUIRE(image.width == (16u >> i) && image.height == image.width && image.mips == 1);
            REQUIRE(image.bytes.data() == trace.images[0].bytes.data() + root.mips()[i].offset);
            REQUIRE(image.row_bytes == root.mips()[i].row_pitch);
        }
    }

    const std::array pair{bind(0, {.format = F::rgba16_float, .width = 16, .height = 16, .mip_levels = 5}),
                          output.front()};
    const auto clamped = engine.compile_air(metallib, "phase2_lod_clamp", {1, 1, 1});
    REQUIRE(engine.wait(engine.dispatch(clamped, {}, {1, 1, 1}, {.textures = pair})));
    REQUIRE(trace.samplers.size() == 1 && (trace.samplers.front() & 3) == 1);
    REQUIRE((trace.sampler_lods.at(0) & 0xffffff) == (512u << 12 | 640u));

    struct FilterInput { uint32_t format; std::array<_Float16, 8> taps; } input{};
    auto filtered = make_mock_engine({.context = &input, .complete = +[](void* ctx, const MockDispatch& d) {
        auto& result = *static_cast<FilterInput*>(ctx);
        for (auto& image : d.images) {
            if (image.width != 4) continue;
            result.format = image.format;
            std::memcpy(result.taps.data(), image.bytes.data(), sizeof(result.taps));
        }
    }});
    const auto sample = filtered->compile_air(metallib, "phase2_lod_clamp", {1, 1, 1});
    for (const auto fmt : {PixelFormat::bgr10_xr_srgb, PixelFormat::bgra10_xr_srgb}) {
        auto xr = filtered->allocate_texture_2d(fmt, 4, 1);
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned code = i ? 894 : 384;
            const uint32_t packed = code * 0x100401;
            const uint16_t wide[] = {uint16_t(code << 6), uint16_t(code << 6), uint16_t(code << 6), 639 << 6};
            if (fmt == PixelFormat::bgr10_xr_srgb) std::memcpy(xr.contents().data() + i * 4, &packed, 4);
            else std::memcpy(xr.contents().data() + i * 8, wide, 8);
        }
        const std::array images{TextureBinding{0, xr},
            TextureBinding{2, filtered->allocate_texture_2d(PixelFormat::rgba16_float, 1, 1)}};
        REQUIRE(filtered->wait(filtered->dispatch(sample, {}, {1, 1, 1}, {.textures = images})));
        REQUIRE(input.format == 0x62);
        REQUIRE((float(input.taps[0]) + float(input.taps[4])) * .5f == .5f);
        REQUIRE(input.taps[3] == (fmt == PixelFormat::bgr10_xr_srgb ? 1.f : .5f));
    }
}

// Review 12-24 P1-2: cubic filtering is decided per sampled pair, by tex::cubic_view of the view
// the shader samples. A cubic sampler on a combined 3D or cube view packs LINEAR; a texture-less
// (argument-buffer) sampler packs CUBIC with its LINEAR twin in the next slot, and the dispatch's
// linear-view set marks the R32Float image's slot, not the RGBA8 one's.
void cubic_pairs(std::span<const std::byte> metallib)
{
    MockDispatch trace;
    auto mock = make_mock_engine({.context = &trace, .complete = +[](void* context, const MockDispatch& d) {
        *static_cast<MockDispatch*>(context) = d;
    }});
    auto& engine = *mock;
    const auto filter = [](uint32_t word) {
        return std::pair{(word & A8XX_TEX_SAMP_0_XY_MIN__MASK) >> A8XX_TEX_SAMP_0_XY_MIN__SHIFT,
                         (word & A8XX_TEX_SAMP_0_XY_MAG__MASK) >> A8XX_TEX_SAMP_0_XY_MAG__SHIFT};
    };
    constexpr std::pair<uint32_t, uint32_t> cubic{A6XX_TEX_CUBIC, A6XX_TEX_CUBIC}, linear{A6XX_TEX_LINEAR, A6XX_TEX_LINEAR};
    const Sampler bicubic{.min_filter = SamplerFilter::cubic, .mag_filter = SamplerFilter::cubic};

    using T = tex::TextureType;
    using F = tex::Format;
    auto bind = [&](uint32_t slot, tex::TextureSpec spec) {
        auto layout = tex::TextureLayout::create(spec);
        auto buffer = engine.allocate(layout.size_bytes());
        auto packed = tex::pack_texture(layout, {}, {buffer.gpu_address(), buffer.size()});
        NativeAdrenoDirectImage image{buffer.gpu_address(), buffer.size(), spec.width, spec.height,
            layout.mips()[0].row_pitch, tex::format_info(spec.format).metal, slot == 2};
        std::ranges::copy(packed.sampled, image.sampled);
        std::ranges::copy(packed.storage, image.storage);
        return TextureBinding{slot, engine.borrow_texture_2d(PixelFormat::rgba8_unorm, image, std::move(buffer), &layout)};
    };
    const std::array volumes{
        bind(0, {.format = F::rgba8_unorm, .type = T::d3, .width = 16, .height = 16, .depth = 8}),
        bind(1, {.format = F::rgba8_unorm, .type = T::cube, .width = 32, .height = 32, .layers = 6}),
        bind(2, {.format = F::rgba8_unorm, .type = T::d2_array, .width = 8, .height = 8, .layers = 2})};
    const std::array samplers{SamplerBinding{0, bicubic}};
    const auto volume = engine.compile_air(metallib, "phase2_volume", {1, 1, 1});
    REQUIRE(engine.wait(engine.dispatch(volume, {}, {1, 1, 1}, {.textures = volumes, .samplers = samplers})));
    REQUIRE(!trace.samplers.empty());
    for (const auto word : trace.samplers)
        REQUIRE(filter(word) == linear); // 3D and cube views take no cubic filter: linear, never nearest

    auto color = engine.allocate_texture_2d(PixelFormat::rgba8_unorm, 8, 8);
    auto values = engine.allocate_texture_2d(PixelFormat::r32_float, 8, 8);
    auto ids = engine.allocate(16);
    const std::array<uint64_t, 2> handles{117, 118};
    std::memcpy(ids.contents().data(), handles.data(), sizeof(handles));
    auto out = engine.allocate(32);
    ArgumentResources arguments;
    arguments.images = {{117, color, 0}, {118, values, 0}};
    const std::array args{Binding{0, ids, 0, 16}, Binding{1, out, 0, 32}};
    const auto pair = engine.compile_air(metallib, "phase2_argument_cubic", {1, 1, 1});
    REQUIRE(engine.wait(engine.dispatch(pair, args, {1, 1, 1}, {.samplers = samplers, .arguments = &arguments})));
    const auto at = std::ranges::find_if(trace.samplers, [&](uint32_t word) { return filter(word) == cubic; });
    REQUIRE(at != trace.samplers.end());
    const auto slot = trace.sampler_slots.at(size_t(at - trace.samplers.begin()));
    const auto twin = std::ranges::find(trace.sampler_slots, slot + 1);
    REQUIRE(twin != trace.sampler_slots.end() &&
            filter(trace.samplers.at(size_t(twin - trace.sampler_slots.begin()))) == linear);
    REQUIRE(!trace.linear_views.empty());
    const auto marked = [&](uint32_t k) { return k / 32 < trace.linear_views.size() && (trace.linear_views[k / 32] >> (k % 32) & 1); };
    unsigned seen = 0;
    for (const auto& image : trace.images) {
        if (image.width != 8)
            continue;
        const bool r32 = image.format == tex::format_info(F::r32_float).hw_format;
        REQUIRE(r32 || image.format == tex::format_info(F::rgba8_unorm).hw_format);
        REQUIRE(marked(image.slot) == r32); // linear twin only where the sampled view is R32Float
        ++seen;
    }
    REQUIRE(seen == 2);

    // The same dynamic pair carries ASTC LDR and HDR: only LDR gets a sampled-result clamp.
    auto ldr = engine.allocate_texture_2d(PixelFormat::astc_4x4_ldr, 16, 16);
    auto hdr = engine.allocate_texture_2d(PixelFormat::astc_4x4_hdr, 16, 16);
    arguments.images = {{117, ldr, 0}, {118, hdr, 0}};
    REQUIRE(engine.wait(engine.dispatch(pair, args, {1, 1, 1}, {.samplers = samplers, .arguments = &arguments})));
    REQUIRE(trace.clamp_views.size() == trace.linear_views.size());
    const auto clamped = [&](uint32_t k) {
        return k / 32 < trace.clamp_views.size() && (trace.clamp_views[k / 32] >> (k % 32) & 1);
    };
    seen = 0;
    std::array<uint32_t, 2> astc_slots{UINT32_MAX, UINT32_MAX};
    for (const auto& image : trace.images) {
        if (image.width != 16)
            continue;
        REQUIRE(image.format == tex::format_info(F::astc_4x4_ldr).hw_format);
        astc_slots[seen++] = image.slot;
    }
    REQUIRE(seen == 2);
    std::ranges::sort(astc_slots);
    REQUIRE(clamped(astc_slots[0]) && !clamped(astc_slots[1]));
}

void air_texture_test(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    REQUIRE(!bytes.empty());
    const auto metallib = std::as_bytes(std::span(bytes));
    constexpr Size local{8, 4, 1};
    constexpr Size groups{3, 4, 1};
    std::vector<uint32_t> observed;
    auto mock = make_mock_engine({.context = &observed, .complete = +[](void* context, const MockDispatch& d) {
        auto& words = *static_cast<std::vector<uint32_t>*>(context);
        words.insert(words.end(), d.samplers.begin(), d.samplers.end());
    }});
    auto& engine = *mock;
    auto check_mip_mode = [&](unsigned expected) {
        REQUIRE(!observed.empty());
        for (auto word : observed)
            REQUIRE((word & 3) == expected); // MIPMAPING_DIS (bit 1), MIPFILTER_LINEAR_NEAR (bit 0).
        observed.clear();
    };
    volume_bindings(metallib);
    cubic_pairs(metallib);
    handle_tables();
    heap_image_classes(metallib);
    argument_ids(metallib);
    argument_samplers(metallib);
    const auto sobel = engine.compile_air(metallib, "phase2_sobel", local);
    alignas(4096) std::array<std::byte, 8192> pixels{};
    auto source = engine.import_texture_2d(PixelFormat::r32_float, 19, 15,
                                           pixels.data() + 64, 4097, 128, true);
    REQUIRE(source.contents().data() == pixels.data() + 64 && source.row_bytes() == 128);
    expect_error([&] {
        engine.import_texture_2d(PixelFormat::r32_float, 19, 15, pixels.data(), pixels.size(), 76);
    });

    for (const auto format : {PixelFormat::rgba8_unorm, PixelFormat::bgra8_unorm, PixelFormat::r32_float,
                              PixelFormat::rgba16_float, PixelFormat::rgba32_float}) {
        auto target = engine.allocate_texture_2d(format, 19, 15);
        REQUIRE(target && target.width() == 19 && target.height() == 15 && target.row_bytes() % 64 == 0);
        REQUIRE(target.contents().size() >= target.row_bytes() * target.height());
        const std::array images{TextureBinding{2, source}, TextureBinding{7, target}};
        REQUIRE(engine.wait(engine.dispatch(sobel, {}, groups, {.textures = images})));
    }
    const std::array invalid{TextureBinding{2, source}, TextureBinding{7, source}};
    expect_error([&] { engine.dispatch(sobel, {}, groups, {.textures = invalid}); });
    const auto wrong = engine.allocate_texture_2d(PixelFormat::r32_uint, 19, 15);
    const std::array wrong_format{TextureBinding{2, source}, TextureBinding{7, wrong}};
    expect_error([&] { engine.dispatch(sobel, {}, groups, {.textures = wrong_format}); });
    {
        // Unbound texture and sampler slots read as Metal does: a zero 1x1 image of the slot's
        // class (also as a write target) and the default sampler. GB7 Path Tracer replays its
        // miss kernel from an ICB with texture(0) unbound.
        struct Seen { std::vector<MockDispatch::Image> images; std::vector<uint32_t> samplers; };
        Seen seen;
        auto unbound = make_mock_engine({.context = &seen, .complete = +[](void* context, const MockDispatch& d) {
            auto& out = *static_cast<Seen*>(context);
            out.images = d.images;
            out.samplers = d.samplers;
        }});
        const auto edges = unbound->compile_air(metallib, "phase2_sobel", local);
        auto zero_images = [&] {
            return std::ranges::count_if(seen.images, [](const MockDispatch::Image& image) {
                return image.width == 1 && image.height == 1 && !image.bytes.empty() &&
                       std::ranges::all_of(image.bytes, [](std::byte b) { return b == std::byte{0}; });
            });
        };
        REQUIRE(unbound->wait(unbound->dispatch(edges, {}, groups)));
        REQUIRE(zero_images() == 2);
        auto written = unbound->allocate_texture_2d(PixelFormat::r32_float, 19, 15);
        const std::array write_only{TextureBinding{7, written}};
        REQUIRE(unbound->wait(unbound->dispatch(edges, {}, groups, {.textures = write_only})));
        REQUIRE(zero_images() == 1);
        auto read = unbound->allocate_texture_2d(PixelFormat::r32_float, 19, 15);
        const std::array read_only{TextureBinding{2, read}};
        REQUIRE(unbound->wait(unbound->dispatch(edges, {}, groups, {.textures = read_only})));
        REQUIRE(zero_images() == 1);
        const auto blur = unbound->compile_air(metallib, "phase2_gaussian_sample", local);
        const std::array both{TextureBinding{2, read}, TextureBinding{7, written}};
        REQUIRE(unbound->wait(unbound->dispatch(blur, {}, groups, {.textures = both})));
        REQUIRE(!seen.samplers.empty() && zero_images() == 0);
        const auto default_word = seen.samplers.front();
        const std::array explicit_default{SamplerBinding{3, {}}};
        REQUIRE(unbound->wait(unbound->dispatch(blur, {}, groups, {.textures = both, .samplers = explicit_default})));
        REQUIRE(!seen.samplers.empty() && seen.samplers.front() == default_word);   // Metal's default sampler
    }

    const auto target = engine.allocate_texture_2d(PixelFormat::r32_float, 19, 15);
    const std::array images{TextureBinding{2, source}, TextureBinding{7, target}};
    const auto gaussian = engine.compile_air(metallib, "phase2_gaussian_sample", local);
    REQUIRE(engine.wait(engine.dispatch(gaussian, {}, groups, {.textures = images})));
    observed.clear();
    const std::array nearest{SamplerBinding{3, {}}};
    REQUIRE(engine.wait(engine.dispatch(gaussian, {}, groups, {.textures = images, .samplers = nearest})));
    check_mip_mode(2);
    const std::array linear{SamplerBinding{3, {.min_filter = SamplerFilter::linear,
                                             .mag_filter = SamplerFilter::linear}}};
    REQUIRE(engine.wait(engine.dispatch_threads(gaussian, {}, {19, 15, 1},
                                                {.textures = images, .samplers = linear})));

    check_mip_mode(2);
    const std::array mip_nearest{SamplerBinding{3, {.mip_filter = SamplerMipFilter::nearest}}};
    REQUIRE(engine.wait(engine.dispatch(gaussian, {}, groups, {.textures = images, .samplers = mip_nearest})));
    check_mip_mode(0);

    for (auto format : {PixelFormat::bgr10_xr, PixelFormat::bgra10_xr}) {
        auto xr = engine.allocate_texture_2d(format, 19, 15);
        const std::array input{TextureBinding{2, xr}, TextureBinding{7, target}};
        const auto before = engine.shader_cache_stats();
        REQUIRE(engine.wait(engine.dispatch(sobel, {}, groups, {.textures = input})));
        REQUIRE(engine.wait(engine.dispatch_threads(gaussian, {}, {19, 15, 1},
                                                    {.textures = input, .samplers = linear})));
        const auto after = engine.shader_cache_stats();
        REQUIRE(after.hits + after.misses > before.hits + before.misses);
        REQUIRE(engine.wait(engine.dispatch(sobel, {}, groups, {.textures = input})));
        REQUIRE(engine.wait(engine.dispatch_threads(gaussian, {}, {19, 15, 1},
                                                    {.textures = input, .samplers = linear})));
        REQUIRE(engine.shader_cache_stats().misses == after.misses);
        const std::array output{TextureBinding{2, source}, TextureBinding{7, xr}};
        expect_error([&] { engine.dispatch(sobel, {}, groups, {.textures = output}); });
    }

    // Drive every writable format through the actual compute descriptor table.
    const auto signed_rw = engine.compile_air(metallib, "phase2_texture_int", local);
    const auto unsigned_rw = engine.compile_air(metallib, "phase2_texture_uint", local);
    for (const auto& f : tex::format_table) {
        const auto format = PixelFormat(&f - tex::format_table);
        if (f.storage() && f.integer()) {
            const auto& pipeline = f.numeric == tex::Numeric::Uint ? unsigned_rw : signed_rw;
            const std::array rw{TextureBinding{11, engine.allocate_texture_2d(format, 19, 15)}};
            REQUIRE(engine.wait(engine.dispatch(pipeline, {}, groups, {.textures = rw})));
        } else if (f.storage()) {
            const std::array out{TextureBinding{2, source},
                                 TextureBinding{7, engine.allocate_texture_2d(format, 19, 15)}};
            REQUIRE(engine.wait(engine.dispatch(sobel, {}, groups, {.textures = out})));
        } else if (f.numeric == tex::Numeric::XR || (f.blocked() && f.texture_unit())) {
            const std::array input{TextureBinding{2, engine.allocate_texture_2d(format, 19, 15)},
                                   TextureBinding{7, target}};
            REQUIRE(engine.wait(engine.dispatch(gaussian, {}, groups, {.textures = input, .samplers = linear})));
        }
    }

    const auto feature = engine.compile_air(metallib, "phase2_feature_match", local);
    const std::array features{TextureBinding{2, source}, TextureBinding{5, source}, TextureBinding{7, target}};
    REQUIRE(engine.wait(engine.dispatch(feature, {}, groups, {.textures = features})));

    for (const auto [format, entry] : {std::pair{PixelFormat::r32_uint, "phase2_texture_uint"},
                                       std::pair{PixelFormat::r32_sint, "phase2_texture_int"}}) {
        const auto integer = engine.compile_air(metallib, entry, local);
        const std::array rw{TextureBinding{11, engine.allocate_texture_2d(format, 19, 15)}};
        REQUIRE(engine.wait(engine.dispatch(integer, {}, groups, {.textures = rw})));
    }

    setenv("PIANO_METAL_DIRECT_COMPUTE", "1", 1);
    auto frontend = NBDirectComputeEngine::create_if_enabled(Backend::mock);
    auto encoder = frontend->new_encoder();
    encoder.set_pipeline(frontend->new_pipeline(metallib, "phase2_gaussian_sample", local));
    encoder.set_texture(2, frontend->new_texture_2d(PixelFormat::rgba8_unorm, 19, 15));
    encoder.set_texture(7, frontend->new_texture_2d(PixelFormat::rgba16_float, 19, 15));
    encoder.set_sampler(3, Sampler{.normalized_coordinates = false});
    encoder.dispatch_threads({19, 15, 1}, local);
    REQUIRE(frontend->wait(encoder.commit()));
    unsetenv("PIANO_METAL_DIRECT_COMPUTE");
}

// set_bytes and copy_inline take a pointer of the caller, which can be into Device memory.
void client_bytes_test(std::span<const uint32_t> spirv)
{
    const GuardedDeviceMemory memory;
    std::vector<std::byte> source(1020), seen;
    for (size_t i = 0; i < source.size(); ++i) source[i] = std::byte((i * 131 + (i >> 8)) & 0xff);
    const std::span client(memory.put_last(source), source.size());
    const MockOptions options{.context = &seen, .complete = +[](void* out, const MockDispatch& dispatch) {
        const auto bytes = dispatch.arguments[0].bytes;
        static_cast<std::vector<std::byte>*>(out)->assign(bytes.begin(), bytes.end());
    }};
    const auto arrived = [&] {
        const bool same = seen.size() >= source.size() && std::equal(source.begin(), source.end(), seen.begin());
        seen.clear();
        return same;
    };
    const IovaWindow window{UINT64_C(0x101000000), 16 << 20};
    {
        Engine engine(make_mock(options), window);
        auto arguments = vector_args(engine);
        arguments[0] = {0, {}, 0, client.size(), {}, engine.copy_inline(client)};
        REQUIRE(engine.wait(engine.dispatch(engine.compile(spirv), arguments, {1, 1, 1})) && arrived());
    }
    const auto io = make_mock(options);
    const SharedTransport callbacks{io.get(),
        +[](void* context, unsigned method, const void* in, size_t size, void* out, size_t* length) {
            return static_cast<Transport*>(context)->call(method, in, size, out, length);
        },
        +[](void* context, unsigned token, bool coherent, uintptr_t* address, size_t* length) {
            return static_cast<Transport*>(context)->map_cpu(token, coherent, *address, *length);
        },
        +[](void* context, unsigned token, uintptr_t address) {
            return static_cast<Transport*>(context)->unmap_cpu(token, address);
        }, io};
    setenv("PIANO_METAL_DIRECT_COMPUTE", "1", 1);
    auto direct = NBDirectComputeEngine::create_if_enabled(callbacks, window);
    unsetenv("PIANO_METAL_DIRECT_COMPUTE");
    REQUIRE(direct);
    const auto pipeline = direct->new_pipeline(spirv);
    auto encoder = direct->new_encoder();
    encoder.set_pipeline(pipeline);
    encoder.set_bytes(0, client.data(), client.size());
    for (unsigned i : {1, 2}) encoder.set_buffer(i, direct->new_buffer(4096), 0, 4096);
    encoder.dispatch_threadgroups({1, 1, 1}, pipeline.threads_per_threadgroup());
    REQUIRE(direct->wait(encoder.commit()) && arrived());
}

void bridge_test(std::span<const uint32_t> spirv)
{
    // Shipped default: on for every process but WindowServer (direct_defaults_tests.cpp covers the table).
    REQUIRE(NBDirectComputeEngine::enabled(std::nullopt, "debug=0x14e"));
    REQUIRE(!NBDirectComputeEngine::enabled(std::nullopt, "debug=0x14e PIANO_METAL_DIRECT_COMPUTE=0"));
    REQUIRE(NBDirectComputeEngine::enabled(std::nullopt, "debug=0x14e PIANO_METAL_DIRECT_COMPUTE=1"));
    // A token that only ends in the knob name says nothing, in either direction.
    REQUIRE(NBDirectComputeEngine::enabled(std::nullopt, "PREFIX_PIANO_METAL_DIRECT_COMPUTE=0"));
    REQUIRE(!NBDirectComputeEngine::enabled(std::nullopt, "PREFIX_PIANO_METAL_DIRECT_COMPUTE=1 PIANO_METAL_DIRECT_COMPUTE=0"));
    REQUIRE(!NBDirectComputeEngine::enabled("0", "PIANO_METAL_DIRECT_COMPUTE=1"));
    REQUIRE(NBDirectComputeEngine::enabled("1", "PIANO_METAL_DIRECT_COMPUTE=0"));
    setenv("PIANO_METAL_DIRECT_COMPUTE", "0", 1);
    REQUIRE(!NBDirectComputeEngine::create_if_enabled(Backend::mock));
    setenv("PIANO_METAL_DIRECT_COMPUTE", "1", 1);
    auto direct = NBDirectComputeEngine::create_if_enabled(Backend::mock);
    REQUIRE(direct);

    const auto pipeline = direct->new_pipeline(spirv);
    auto encoder = direct->new_encoder();
    encoder.set_pipeline(pipeline);
    auto heap = direct->new_heap(16 * 1024);
    REQUIRE(heap.gpu_address() % 4096 == 0);
    expect_error([&] { heap.new_buffer(1, 32); });
    expect_error([&] { heap.new_buffer(4096, SIZE_MAX); });
    std::array<Buffer, 3> buffers;
    for (unsigned i = 0; i < buffers.size(); ++i) {
        buffers[i] = heap.new_buffer(i * 4096, 4096);
        REQUIRE(buffers[i].gpu_address() == heap.gpu_address() + i * 4096);
        encoder.set_buffer(i, buffers[i], 0, 4096);
    }

    expect_error([&] { encoder.dispatch_threadgroups({1, 1, 1}, {32, 1, 1}); });
    encoder.dispatch_threadgroups({1, 1, 1}, pipeline.threads_per_threadgroup());
    const std::array<float, 64> inline_values{};
    encoder.set_bytes(1, inline_values.data(), sizeof(inline_values));
    encoder.dispatch_threadgroups({1, 1, 1}, pipeline.threads_per_threadgroup());
    encoder.set_buffer(0, {}, 0, 0);
    encoder.dispatch_threadgroups({0, 1, 1}, pipeline.threads_per_threadgroup());
    auto fence = encoder.commit();
    REQUIRE(!direct->wait(fence, 0ns));
    REQUIRE(direct->wait(fence));
    expect_error([&] { encoder.commit(); });
    REQUIRE(direct->wait(direct->new_encoder().commit()));
}

void no_runtime_vulkan()
{
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const std::string_view image = _dyld_get_image_name(i);
        REQUIRE(image.find("vulkan") == std::string_view::npos);
        REQUIRE(image.find("MoltenVK") == std::string_view::npos);
    }
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3)
        return 2;
    const std::string_view name(argv[1]);
    try {
        no_runtime_vulkan();
        if (name == "cache")
            cache_test();
        else if (name == "bulk-blit")
            bulk_blit_test();
        else if (name == "concurrent-cache")
            concurrent_cache_test();
        else if (name == "allocator-rollback")
            allocator_rollback_test();
        else if (name == "lease-rollback")
            lease_rollback_test();
        else if (name == "shader-cache")
            shader_cache_test(argv[2]);
        else if (name == "air-pm4")
            air_pm4_test(argv[2]);
        else if (name == "air-sparse-bindings")
            air_sparse_bindings_test(argv[2]);
        else if (name == "air-writable-storage") {
            air_writable_storage_test(argv[2]);
            narrow_storage_test(argv[0]);
        } else if (name == "air-narrow-storage")
            narrow_storage_dispatch(argv[2]);
        else if (name == "air-dynamic")
            air_dynamic_test(argv[2]);
        else if (name == "air-remainder")
            air_remainder_test(argv[2]);
        else if (name == "air-texture-bindings")
            air_texture_test(argv[2]);
        else {
            const auto spirv = read_spirv(argv[2]);
            if (name == "depth-four")
                queue_test(spirv);
            else if (name == "backpressure")
                backpressure_test(spirv);
            else if (name == "batch-lifetime")
                batch_lifetime_test(spirv);
            else if (name == "ib-boundary")
                ib_boundary_test(spirv);
            else if (name == "pipeline-on" || name == "pipeline-off" || name == "pipeline-isolate")
                dispatch_order_test(spirv, name == "pipeline-on");
            else if (name == "import-intervals")
                import_interval_test(spirv);
            else if (name == "storage-guarded")
                guarded_extent_test(spirv);
            else if (name == "storage-inline")
                inline_extent_test(spirv);
            else if (name == "storage-extent")
                extent_test(spirv);
            else if (name == "descriptor-reuse") {
                descriptor_reuse_test(spirv);
                declared_descriptor_test(spirv);
            }
            else if (name == "loss")
                loss_test(spirv);
            else if (name == "fence-recovery")
                fence_recovery_test(spirv);
            else if (name == "ranges")
                range_test(spirv);
            else if (name == "local-buffer-24" || name == "local-buffer-32")
                local_buffer_test(spirv, name == "local-buffer-24" ? 24 : 32);
            else if (name == "private-memory-wave" || name == "private-memory-fiber")
                private_memory_test(spirv, name == "private-memory-wave");
            else if (name == "pm4")
                pm4_test(spirv);
            else if (name == "frontend-bridge")
                bridge_test(spirv);
            else if (name == "client-bytes")
                client_bytes_test(spirv);
            else if (name == "shared-host-import")
                for (bool coherent : {false, true})
                    shared_import_test(spirv, coherent);
            else if (name == "indirect")
                indirect_test(spirv);
            else
                return 2;
        }
        no_runtime_vulkan();
    } catch (const std::exception& error) {
        std::cerr << name << " failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
