/* SPDX-License-Identifier: MIT */
#pragma once

#include "DriverStats.hpp"
#include "NativeAdrenoABI.h"
#include "compiler.h"
#include "piano_a830_direct.hpp"

#include <IOKit/IOReturn.h>

#include <cstddef>
#include <span>
#include <vector>

// Host fixture shorthand. Kinds are copied by the receiving mock.
struct DMLayout { uint32_t root, count; const uint8_t* kinds; };

namespace piano::a830::detail {

// Where a SubmitJob record travels. IOKitLib sends a structure input of up to 4096 B in band (the cheapest: XNU copies it with
// the message) and a larger one out of line: PianoA830 then reads the record once from the structure input descriptor
// (NativeAdrenoEntry.h, fix-v6-kernel-ool-submit-1224; KC 678a9098 refused it silently with kIOReturnUnsupported, W-133). So a
// single job of any size the format allows is one call; a batch is a choice and stops growing before its record leaves the band
// (submit_job_in_band).
constexpr uint64_t submit_job_record_bytes(uint64_t buffers, uint64_t accesses, uint64_t pins)
{
    return NativeAdrenoAbiSubmitJobHeaderBytes + 24 * buffers + 24 * accesses + 8 * pins;
}
constexpr bool submit_job_in_band(uint64_t buffers, uint64_t accesses, uint64_t pins)
{
    return buffers <= NativeAdrenoAbiMaxBuffers && accesses <= NativeAdrenoAbiMaxAccesses && pins <= NativeAdrenoAbiMaxPins &&
           submit_job_record_bytes(buffers, accesses, pins) <= NativeAdrenoAbiInbandSubmitJobBytes;
}
static_assert(submit_job_in_band(1, NativeAdrenoAbiMaxAccesses, 322) && !submit_job_in_band(1, NativeAdrenoAbiMaxAccesses, 323),
              "a one-IB job with a full manifest carries 322 pins in band");

class Transport {
public:
    virtual ~Transport() = default;
    virtual IOReturn call(unsigned selector, const void* input, size_t input_bytes,
                          void* output, size_t* output_bytes) = 0;
    virtual IOReturn map_cpu(unsigned token, bool coherent, uintptr_t& address, size_t& bytes) = 0;
    virtual IOReturn unmap_cpu(unsigned token, uintptr_t address) = 0;
    virtual mach_port_t connection() const noexcept { return MACH_PORT_NULL; }
    virtual void abandon() noexcept {}
    virtual bool synthetic_clock() const noexcept { return false; }

    template <class Request, class Reply>
    IOReturn request(unsigned method, const Request& request, Reply& reply)
    {
        size_t bytes = sizeof(reply);
        auto status = call(method, &request, sizeof(request), &reply, &bytes);
        if (method == NativeAdrenoMethodSubmitJob && status == kIOReturnSuccess && bytes >= sizeof(reply))
            driver_stats::note_submit_job(); // the kernel accepted one job (render or compute)
        return status == kIOReturnSuccess && bytes < sizeof(reply) ? kIOReturnUnderrun : status;
    }

    template <class Reply>
    IOReturn query(unsigned method, Reply& reply)
    {
        size_t bytes = sizeof(reply);
        auto status = call(method, nullptr, 0, &reply, &bytes);
        return status == kIOReturnSuccess && bytes < sizeof(reply) ? kIOReturnUnderrun : status;
    }

    template <class Request>
    IOReturn send(unsigned method, const Request& request)
    {
        return call(method, &request, sizeof(request), nullptr, nullptr);
    }

    // SubmitJob: one packed record (NativeAdrenoEncodeSubmitJob) of the commands, the pins and the transient charge, encoded once
    // behind framing_bytes of headroom for the transport's own header (call_framed): on the stack up to the in-band size, else in
    // a heap buffer (such a record travels out of line, and the kernel reads it from its structure input descriptor).
    IOReturn submit_job(const NativeAdrenoSubmitCommands& commands, std::span<const uint64_t> pins, uint64_t transient_bytes,
                        NativeAdrenoAbiSubmitReply& reply)
    {
        if (pins.size() > NativeAdrenoAbiMaxPins)
            return kIOReturnBadArgument;
        const auto bytes = NativeAdrenoAbiSubmitJobBytes(commands.buffer_count, commands.access_count, uint32_t(pins.size()));
        if (bytes > NativeAdrenoAbiMaxSubmitJobBytes)
            return kIOReturnBadArgument;
        alignas(uint64_t) std::byte inband[framing_bytes + NativeAdrenoAbiInbandSubmitJobBytes];
        std::vector<std::byte> large;
        std::byte* framed = inband;
        if (framing_bytes + bytes > sizeof(inband)) {
            large.resize(framing_bytes + size_t(bytes));
            framed = large.data();
        }
        if (NativeAdrenoEncodeSubmitJob(commands, pins.data(), uint32_t(pins.size()), transient_bytes,
                                        framed + framing_bytes, bytes) != bytes)
            return kIOReturnBadArgument;
        size_t reply_bytes = sizeof(reply);
        const auto status = call_framed(NativeAdrenoMethodSubmitJob, framed, size_t(bytes), &reply, &reply_bytes);
        if (status == kIOReturnSuccess && reply_bytes >= sizeof(reply))
            driver_stats::note_submit_job(); // the kernel accepted one job (render or compute)
        return status == kIOReturnSuccess && reply_bytes < sizeof(reply) ? kIOReturnUnderrun : status;
    }

protected:
    static constexpr size_t framing_bytes = 8;
    // framed[framing_bytes, framing_bytes + input_bytes) is the input; the bytes in front are the transport's to fill.
    virtual IOReturn call_framed(unsigned selector, std::byte* framed, size_t input_bytes, void* output, size_t* output_bytes)
    {
        return call(selector, framed + framing_bytes, input_bytes, output, output_bytes);
    }
};

// cpu_unmap fails IOConnectUnmapMemory64 (Transport::unmap_cpu) and lease_unmap the BoCpuUnmap selector: the two stages of a
// CPU lease's release, before BoFree. Their status is MockOptions::fault_status (default kIOReturnIOError).
enum class MockFault { none, bo_map, cpu_map, free_bo, submit_reply, wait_error, cpu_unmap, lease_unmap };

// What the mock kernel holds for the client, updated under the transport's lock: the leak and rollback ledger of the lease
// fixture. A call the kernel refuses as malformed (an unmap of a token not mapped, a second BoCpuUnmap, BoFree under a lease)
// counts as misuse.
struct MockLedger {
    unsigned objects = 0;        // BOs allocated or imported, not freed
    unsigned leases = 0;         // BoCpuMap tokens not released by BoCpuUnmap
    unsigned cpu_maps = 0;       // IOConnectMapMemory64 views not unmapped
    unsigned map_calls = 0, unmap_calls = 0, lease_unmap_calls = 0, free_calls = 0;
    unsigned injected = 0;       // the faults returned
    unsigned misuse = 0;
    unsigned abandons = 0;
};

enum class MockStage : uint32_t { compute = 1, vertex, fragment };

struct MockLayoutKey {
    uint64_t submission = 0, generation = 0;
    uint32_t bind = UINT32_MAX; // Every bind in the selected submission.
    MockStage stage = MockStage::compute;
    uint32_t set = 0, root = 0;
};

struct MockLayout {
    MockLayoutKey key;
    std::vector<uint8_t> kinds;
    bool sentinel = true;
};

struct MockLayoutSlot {
    uint32_t index = 0, kind = 0;
    std::array<uint32_t, 16> words{};
    uint64_t data_address = 0, data_handle = 0, data_offset = 0, data_bytes = 0;
    uint64_t flag_address = 0, flag_handle = 0, flag_offset = 0, flag_bytes = 0;
};

struct MockLayoutResult {
    MockLayoutKey key;
    uint64_t address = 0;
    std::vector<MockLayoutSlot> slots;
};

struct MockDispatch {
    struct Argument {
        std::span<std::byte> bytes;
        bool read_only = false;
    };
    struct Image {
        std::span<const std::byte> bytes;
        uint32_t width;
        uint32_t height;
        uint32_t row_bytes;
        uint32_t format;
        uint64_t address;
        uint32_t format_word;
        uint32_t layers;
        uint64_t layer_stride;
        uint32_t type, depth, mips;
        uint64_t flag_address = 0;
        uint32_t slot = 0; // Its descriptor's index in the dispatch's descriptor heap.
        bool srgb = false; // The texture unit converts: sRGB to linear at a read, linear to sRGB at a store.
    };
    Size local{};
    Size groups{};
    Size indirect_driver_groups{};
    unsigned shared_field = 0;
    uint64_t private_memory_bytes = 0;
    uint64_t private_memory_address = 0;
    bool private_per_wave = false;
    bool blit = false;
    bool dependency_barrier = false;
    bool pipelined = false;
    std::array<Argument, buffer_slots> arguments{};
    std::array<uint64_t, buffer_slots> acceleration_structures{};
    struct Resident { uint64_t address; std::span<const std::byte> bytes; uint64_t guest; }; // guest: the shader's address
    std::vector<Resident> residents;
    std::array<std::span<const uint32_t>, PIANO_DIRECT_LOOKUP_COUNT> lookups{};
    std::span<const uint32_t> linear_views; // The dispatch's linear-view set, when it reads one.
    std::span<const uint32_t> clamp_views;  // Its ASTC LDR/sRGB sampled-result clamp set.
    std::vector<Image> images;
    std::vector<uint32_t> samplers;
    std::vector<uint32_t> sampler_slots; // Each sampler's descriptor index in the heap.
    std::vector<uint32_t> sampler_lods;
    uint64_t ibo_heap = 0;
    std::vector<std::array<uint64_t, 2>> ibos; // GPU address and byte extent.
    std::array<uint32_t, PIANO_DIRECT_AIR_DATA_DWORDS> air_data{};
    std::span<const uint32_t> blob_prefix;
    std::vector<MockLayoutResult> layouts;
};

// Tests use the same wire records as IOKit, including the CPU-map lease.
// A compute IB inside a job of another queue: that queue's fake kernel hands it over as a job of one IB, whose fence it keeps
// to itself. `active` is set around each such call.
struct MockNested {
    bool active = false;
    bool drop = false; // The outer job was discarded: end the inner one without running it.
};

struct MockOptions {
    MockNested* nested = nullptr;
    unsigned max_jobs = max_compute_depth;
    MockFault fault = MockFault::none;
    unsigned fail_on = 1;
    bool raytracing = true;
    bool cached_coherent = false;
    void* context = nullptr;
    // Optional fixture action on the decoded bindings after the mock retires
    // the dispatch. The transport never executes or interprets shader ISA.
    void (*complete)(void*, const MockDispatch&) = nullptr;
    uint64_t window_bytes = UINT64_C(4) << 30;
    uint64_t window_start = UINT64_C(0x100000000); // Base of the advertised client VA window.
    uint64_t max_bo_bytes = 0; // Zero uses the board limit for the selected aperture.
    unsigned fault_count = 1;   // consecutive faults from the fail_on-th attempt at the fault point
    IOReturn fault_status = 0;  // status for wait_error, cpu_unmap and lease_unmap (0: kIOReturnIOError)
    unsigned discard_on_submit = 0; // Mark this accepted job discarded and skip its execution.
    MockFault fault2 = MockFault::none;  // a second, independent fault point (its own attempt count, one fault)
    unsigned fail_on2 = 1;
    MockLedger* ledger = nullptr;
    bool execute_endpoints = false; // Use the native-style clock and require endpoint packets.
    IOReturn timestamp_error = kIOReturnSuccess;
    bool poison_on_reuse = false; // Host replay: fill every private mapping before the encoder writes it.
    unsigned timestamp_failures = 0;
    std::span<const uint64_t> endpoint_ticks;
    // Owned defaults plus an optional per-attempt host lookup. Lookup returns
    // owned snapshots so retries and multiple roots cannot borrow fixture data.
    std::vector<MockLayout> layouts;
    std::vector<MockLayout> (*layout_for_attempt)(void*, uint64_t) = nullptr;
    void (*observe_layout)(void*, const MockLayoutResult&) = nullptr;
    unsigned reject_on = 0;
    uint32_t submit_pin_limit = NativeAdrenoAbiMaxPins;
    bool sparse = true;           // A kernel with sparse objects (NativeAdrenoParamsSparse).
    unsigned busy_binds = 0;      // BoBind answers Busy this often first.
};

std::shared_ptr<Transport> make_iokit(bool required);
std::shared_ptr<Transport> open_plugin_iokit(mach_port_t service);
std::shared_ptr<Transport> borrow_iokit(mach_port_t connection);
std::shared_ptr<Transport> make_callbacks(SharedTransport callbacks);
uint64_t native_recovery_count();
std::shared_ptr<Transport> make_mock(MockOptions options = {});

} // namespace piano::a830::detail

namespace piano::a830::detail {
std::unique_ptr<Engine> make_mock_engine(MockOptions options);
}
