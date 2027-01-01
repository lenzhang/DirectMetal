/* SPDX-License-Identifier: MIT */
#include "GpuTiming.hpp"
#include "DirectBundleHost.hpp"
#include "GopDisplayHold.h"
#include "NativeGOPWire.h"
#include "NativeAdrenoEntry.h"   // PianoA830's entry routing: the kernel model runs the kernel's code
#include "NativeAdrenoScanout.h"
#include "render/DirectRenderMock.hpp"
#include "present/DirectScanoutPlanner.hpp"

#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurface.h>
#include <Metal/Metal.h>
#include <mach/mach_time.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <objc/runtime.h>
#include <algorithm>
#include <atomic>
#ifdef PIANO_BUNDLE_STENCIL_AUDIT
#include <IOSurface/IOSurface.h>
#include <cstdio>
#include <cstdlib>

extern "C" uint64_t IOSurfaceGetProtectionOptions(IOSurfaceRef);
#endif
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <deque>
#include <map>
#include <new>
#include <mutex>
#include <pthread.h>
#include <set>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <span>
#include <vector>


namespace {
using namespace piano::a830;
constexpr uint32_t tunnelSelector = 17;
constexpr uint32_t tunnelMagic = 0x4e544e4c;
constexpr uint32_t handoff = 0x7000;
constexpr uint32_t scanoutToken = 0x5343;

// The bundle's scanout service may still be parked in WAIT_SWAP during C++
// static teardown. Its simulated kernel must outlive interposed IOKit calls.
[[clang::no_destroy]] std::mutex mutex;
[[clang::no_destroy]] std::condition_variable offered;
[[clang::no_destroy]] std::condition_variable fenceGate;
[[clang::no_destroy]] std::condition_variable displayHoldChanged;
bool fenceWaiting, fenceReleased;
IOReturn retireWaitReturn = kIOReturnSuccess;
DirectHostStats stats;
DirectHostCompletion completion;
DirectHostMode mode;
// The kernel's work for a host content model (DirectHostKernelDraw, DirectHostKernelDispatch): every render draw and
// compute dispatch of the submissions since record_kernel(true), each with its submission's ordinal. The submit path
// runs under `mutex`; the compute completion callback runs inside it on the same thread.
bool kernelRecording;
[[clang::no_destroy]] std::vector<DirectHostKernelDraw> kernelDraws;
[[clang::no_destroy]] std::vector<DirectHostKernelDispatch> kernelDispatches;
uint64_t kernelSequence = 0;
thread_local uint64_t kernelOrdinal = 0;
bool displayHoldsEnabled;
IOReturn refuseHolds = kIOReturnSuccess;
unsigned holdRequests;
bool knowsShownSurfaces = true;
unsigned shownRequests;
unsigned failAllocAfterBlits = UINT32_MAX;
bool busyBinds = false, deferFrees = false;
unsigned refusedBinds = 0;
IOReturn failSubmits = kIOReturnSuccess;
unsigned outOfLineCalls = 0, outOfLineRefused = 0;
// Which PianoA830 entry the simulated kernel runs: the fixed one (NativeAdrenoEntry.h, the default) or KC 678a9098's.
DirectHostKernelEntry kernelEntry = DirectHostKernelEntry::descriptor;
gophold::Table displayHolds;
uint64_t lastIssuedFence;
[[clang::no_destroy]] std::unique_ptr<render::test::GraphicsMock> gpu;
std::optional<NGPSwap> swap;
struct Pending {
    uint64_t fence;
    uint64_t order; // Last sixteen four-bit operation IDs within this job.
    DMTrace trace{};
    uint64_t logicalID = 0;
    size_t acceptance = 0;
    unsigned passes = 1;
    std::chrono::steady_clock::time_point end{};   // when the job is done (piano_phase3_host_gpu_timeline)
    uint64_t transientBytes = 0;
    bool sideCompute = false; // a job of the compute engine
};
uint32_t gpuNsPerJob, gpuNsPerDraw, allocNsPerMiB, freeNsPerMiB;
std::atomic<void (*)()> afterFenceWait{nullptr};
std::chrono::steady_clock::time_point gpuIdleAt;
// NativeAdrenoAbiBoFreeReply: the BOs whose free the kernel took while a job could reach them, and when that job is done.
struct KeptFree {
    uint64_t handle;
    std::chrono::steady_clock::time_point end;
};
[[clang::no_destroy]] std::deque<KeptFree> keptFrees;
NativeAdrenoAbiProgress progressPage{.generation = 1};
[[clang::no_destroy]] std::deque<Pending> pending;
[[clang::no_destroy]] std::map<uint64_t, uint64_t> boIova;
// The kernel's side of a surface import (NativeAdrenoSurfaceSync): the IOSurface a BO names and the
// last submitted job that writes each surface.
[[clang::no_destroy]] std::map<uint64_t, uint64_t> boSurface;
[[clang::no_destroy]] std::map<uint64_t, uint64_t> surfaceWriter;
// How often a submitted job's named write moved a surface's seed, and the fence of the job that did last.
[[clang::no_destroy]] std::map<uint64_t, std::pair<unsigned, uint64_t>> surfaceSeed;
// The display's own surfaces, by the kernel's code: each imported surface's part (NativeAdrenoSurfaceSync's record of it).
NativeAdrenoScanout scanoutChains;
[[clang::no_destroy]] std::map<uint64_t, NativeAdrenoScanoutUse> scanoutUses;

bool surfaceImported(uint64_t id)
{
    return std::ranges::any_of(boSurface, [id](const auto& bo) { return bo.second == id; });
}
[[clang::no_destroy]] std::map<uint64_t, uint32_t> boToken;
[[clang::no_destroy]] std::map<uint32_t, std::pair<uintptr_t, size_t>> cpuMaps;
// The bytes of every allocated or imported BO (dumpIbTree's address table).
[[clang::no_destroy]] std::map<uint64_t, uint64_t> boBytes;
[[clang::no_destroy]] std::set<uint64_t> allocatedBOs;   // not the imports
[[clang::no_destroy]] std::vector<DirectHostFenceEvent> fenceEvents;
[[clang::no_destroy]] std::vector<uint8_t> commandStream;
bool recordStream;
using namespace render::test;
struct TraceRecord {
    DMTrace meta;
    DMTracePayload payload;
    std::vector<std::byte> bytes;
};
[[clang::no_destroy]] std::vector<TraceRecord> dmRecords;
[[clang::no_destroy]] std::vector<detail::MockLayout> dmLayouts;
[[clang::no_destroy]] std::vector<detail::MockLayoutResult> dmObservedLayouts;
uint64_t dmAttempt = 0;
size_t dmCopied = 0;
bool dmEnabled, dmLossAllowed, dmLost, dmVmLoss, dmFull;
[[clang::no_destroy]] std::set<uint64_t> dmDiscardedFences;
alignas(16384) std::array<std::byte, scanoutWidth * scanoutHeight * 4> scanout;

// As NativeAdrenoUserClient::noteSurfaces: a complete manifest names the job's writes, any other
// job may write every import it pins. A write the job names moves the surface's seed, once for the job.
void noteSurfaceWrites(const NativeAdrenoSubmitCommands& commands, std::span<const uint64_t> pins, uint64_t fence)
{
    if (boSurface.empty())
        return;
    const auto wrote = [&](uint64_t handle) {
        if (const auto found = boSurface.find(handle); found != boSurface.end()) {
            surfaceWriter[found->second] = fence;
            scanoutChains.wrote(scanoutUses[found->second], true);
        }
    };
    for (unsigned i = 0; i < commands.access_count; ++i) {
        if (!(commands.accesses[i].pages_and_flags & NativeAdrenoAccessFlagWrite))
            continue;
        if (const auto found = boSurface.find(commands.accesses[i].handle); found != boSurface.end())
            if (auto& [moves, job] = surfaceSeed[found->second]; job != fence) {
                ++moves;
                job = fence;
            }
    }
    if (commands.manifest_flags & NativeAdrenoManifestFlagComplete) {
        for (unsigned i = 0; i < commands.access_count; ++i)
            if (commands.accesses[i].pages_and_flags & NativeAdrenoAccessFlagWrite)
                wrote(commands.accesses[i].handle);
        return;
    }
    for (const auto pin : pins)
        wrote(pin);
}

void spendForLargeBO(uint64_t bytes, uint32_t nsPerMiB)
{
    if (bytes <= 32u << 20 || !nsPerMiB)
        return;
    const auto now = [] { return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID); };
    for (const auto end = now() + (bytes >> 20) * nsPerMiB; now() < end;) {}
}

// The BO is gone from the kernel. Returns the bytes of an allocated one.
uint64_t noteFreed(uint64_t handle)
{
    boIova.erase(handle);
    boToken.erase(handle);
    if (const auto bo = boSurface.find(handle); bo != boSurface.end()) {
        const auto id = bo->second;
        boSurface.erase(bo);
        if (!surfaceImported(id))
            scanoutUses.erase(id);
    }
    const auto bytes = boBytes[handle];
    boBytes.erase(handle);
    if (!allocatedBOs.erase(handle))
        return 0;
    stats.liveBytes -= bytes;
    ++stats.boFrees;
    return bytes;
}

// NativeAdrenoUserClient::reclaimRetired, at every call and reading: the kernel finishes the frees it took, in order.
void finishKeptFrees()
{
    if (deferFrees)
        return;
    const auto now = std::chrono::steady_clock::now();
    for (; !keptFrees.empty() && keptFrees.front().end <= now && !(dmLost && dmVmLoss); keptFrees.pop_front()) {
        const NativeAdrenoAbiBoFree request{keptFrees.front().handle};
        if (gpu->call(NativeAdrenoMethodBoFree, &request, sizeof(request), nullptr, nullptr) != kIOReturnSuccess)
            return;
        noteFreed(request.handle);
        __atomic_store_n(&progressPage.reclaimed, progressPage.reclaimed + 1, __ATOMIC_RELEASE);
    }
}

// The job's place in the GPU's time and its declared temporary bytes. A finished job's charge is gone, as in the kernel.
void noteJob(Pending& job, const void* payload, size_t bytes)
{
    static uint32_t drawsBefore = 0;
    const auto draws = gpu->stats().draws, added = draws - std::exchange(drawsBefore, draws);
    const auto now = std::chrono::steady_clock::now();
    gpuIdleAt = std::max(gpuIdleAt, now) + std::chrono::nanoseconds(gpuNsPerJob + uint64_t(gpuNsPerDraw) * added);
    job.end = gpuIdleAt;
    ++stats.submits;
    NativeAdrenoAbiSubmitJob head{};
    uint64_t pinsOffset = 0;
    if (NativeAdrenoSubmitJobLayout(payload, bytes, head, pinsOffset))
        job.transientBytes = head.transient_bytes;
    stats.transientBytes += job.transientBytes;
    uint64_t charged = 0;
    for (const auto& entry : pending)
        if (entry.end > now)
            charged += entry.transientBytes;
    stats.peakTransientBytes = std::max(stats.peakTransientBytes, charged);
}

size_t appendTrace(DMTrace meta, DMTracePayload payload, DMTraceKind kind, std::vector<std::byte> bytes = {})
{
    constexpr size_t maxRecords = 16384, maxBytes = 16 * 1024 * 1024;
    if (dmFull)
        return 0;
    if (dmRecords.size() == maxRecords || bytes.size() > maxBytes - dmCopied) {
        dmFull = true;
        kind = DMTraceKind::limit;
        payload.flags |= DMTraceCaptureLimit;
        bytes.clear();
    }
    meta.kind = uint32_t(kind);
    payload.version = 1;
    payload.headerBytes = sizeof(DMTracePayload);
    payload.capturedBytes = bytes.size();
    dmCopied += bytes.size();
    dmRecords.push_back({meta, payload, std::move(bytes)});
    return dmRecords.size();
}

void traceWaitFailure(uint64_t fence, IOReturn status)
{
    const auto job = std::ranges::find(pending, fence, &Pending::fence);
    if (job != pending.end() && job->acceptance) {
        appendTrace(job->trace, {.status = status, .logicalID = job->logicalID,
                    .fence = job->fence, .parent = job->acceptance}, DMTraceKind::completion);
        job->acceptance = 0;
    }
}

std::pair<DMTrace, size_t> recordAttempt(unsigned method, IOReturn status, SubmissionTrace& trace)
{
    const DMTrace meta{.seq = dmAttempt, .engine = uint32_t(trace.engine), .method = method, .tag = trace.tag};
    const DMTracePayload payload{.flags = trace.flags, .status = status, .logicalID = trace.logical_id,
                                 .manifestFlags = trace.manifest_flags};
    const auto attempt = appendTrace(meta, payload, DMTraceKind::attempt);
    const auto first = dmRecords.size();
    for (auto& slice : trace.slices) {
        auto range = meta;
        range.handle = slice.handle;
        range.offset = slice.offset;
        range.length = slice.length;
        auto data = payload;
        data.flags = slice.flags;
        data.cpuTag = slice.cpu_tag;
        data.iova = slice.address;
        data.parent = slice.parent ? first + slice.parent : attempt;
        data.parentOffset = slice.parent_offset;
        data.pagesAndFlags = slice.pages_and_flags;
        const auto kind = slice.kind == TraceKind::ib ? DMTraceKind::ib :
                          slice.kind == TraceKind::upload ? DMTraceKind::upload : DMTraceKind::manifest;
        appendTrace(range, data, kind, std::move(slice.bytes));
    }
    return {meta, attempt};
}

void recordLayouts(DMTrace meta, uint64_t logicalID, uint64_t fence, size_t acceptance)
{
    for (const auto& result : dmObservedLayouts) {
        const auto& key = result.key;
        DMTracePayload data{.logicalID = logicalID, .fence = fence, .iova = result.address, .parent = acceptance,
                            .generation = key.generation, .root = key.root, .bind = key.bind,
                            .stage = uint32_t(key.stage), .set = key.set};
        const auto root = appendTrace(meta, data, DMTraceKind::layout);
        for (const auto& slot : result.slots) {
            data.parent = root;
            data.slot = slot.index;
            data.slotKind = slot.kind;
            data.dataAddress = slot.data_address;
            data.dataHandle = slot.data_handle;
            data.dataOffset = slot.data_offset;
            data.dataBytes = slot.data_bytes;
            data.flagAddress = slot.flag_address;
            data.flagHandle = slot.flag_handle;
            data.flagOffset = slot.flag_offset;
            data.flagBytes = slot.flag_bytes;
            const auto bytes = std::as_bytes(std::span(slot.words));
            auto slotMeta = meta;
            slotMeta.offset = uint64_t(slot.index) * bytes.size();
            slotMeta.length = bytes.size();
            appendTrace(slotMeta, data, DMTraceKind::slot, {bytes.begin(), bytes.end()});
        }
    }
}

#ifdef PIANO_BUNDLE_STENCIL_AUDIT
// The sandbox can deny IOSurfaceCreate. Use page-owned CF backing for the
// two single-plane Direct gates if the host cannot supply a real surface.
CFDictionaryRef mockSurface(IOSurfaceRef surface)
{
    if (!surface || CFGetTypeID(surface) != CFDictionaryGetTypeID())
        return nullptr;
    auto dict = reinterpret_cast<CFDictionaryRef>(surface);
    return CFDictionaryContainsKey(dict, CFSTR("pianoHostBacking")) ? dict : nullptr;
}

uint64_t surfaceNumber(CFDictionaryRef dict, CFStringRef key)
{
    int64_t value = 0;
    if (auto number = static_cast<CFNumberRef>(CFDictionaryGetValue(dict, key)))
        CFNumberGetValue(number, kCFNumberSInt64Type, &value);
    return value > 0 ? uint64_t(value) : 0;
}

void setSurfaceNumber(CFMutableDictionaryRef dict, CFStringRef key, int64_t value)
{
    auto number = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &value);
    CFDictionarySetValue(dict, key, number);
    CFRelease(number);
}

IOSurfaceRef hostCreateSurface(CFDictionaryRef properties)
{
    if (auto surface = IOSurfaceCreate(properties)) {
        ++stats.surfacesCreated;
        return surface;
    }
    if (!std::getenv("PIANO_PHASE3_HOST_SURFACE_FALLBACK") || CFDictionaryContainsKey(properties, kIOSurfacePlaneInfo))
        return nullptr;
    const uint64_t pitch = surfaceNumber(properties, kIOSurfaceBytesPerRow);
    const uint64_t rows = surfaceNumber(properties, kIOSurfaceHeight);
    constexpr uint64_t page = 4096;
    if (!rows || !pitch || pitch > (INT64_MAX - page) / rows)
        return nullptr;
    const auto bytes = pitch * rows;
    const auto rounded = (bytes + page - 1) & ~(page - 1);
    void* pages = nullptr;
    if (posix_memalign(&pages, page, rounded))
        return nullptr;
    std::memset(pages, 0, rounded);
    auto data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, static_cast<const UInt8*>(pages), bytes, kCFAllocatorMalloc);
    if (!data) {
        std::free(pages);
        return nullptr;
    }
    auto mock = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, properties);
    CFDictionarySetValue(mock, CFSTR("pianoHostBacking"), data);
    CFRelease(data);
    static std::atomic<uint32_t> next{1};
    setSurfaceNumber(mock, CFSTR("pianoHostID"), next.fetch_add(1));
    setSurfaceNumber(mock, kIOSurfaceAllocSize, bytes);
    static std::atomic_flag announced;
    if (!announced.test_and_set())
        std::fputs("mock IOSurface: using host pages because IOSurfaceCreate failed\n", stderr);
    return reinterpret_cast<IOSurfaceRef>(mock);
}

void* hostSurfaceAddress(IOSurfaceRef surface)
{
    auto mock = mockSurface(surface);
    if (!mock)
        return IOSurfaceGetBaseAddress(surface);
    auto data = static_cast<CFDataRef>(CFDictionaryGetValue(mock, CFSTR("pianoHostBacking")));
    return const_cast<UInt8*>(CFDataGetBytePtr(data));
}

size_t hostSurfaceWidth(IOSurfaceRef surface)
{
    auto mock = mockSurface(surface);
    return mock ? surfaceNumber(mock, kIOSurfaceWidth) : IOSurfaceGetWidth(surface);
}

size_t hostSurfaceHeight(IOSurfaceRef surface)
{
    auto mock = mockSurface(surface);
    return mock ? surfaceNumber(mock, kIOSurfaceHeight) : IOSurfaceGetHeight(surface);
}

size_t hostSurfacePitch(IOSurfaceRef surface)
{
    auto mock = mockSurface(surface);
    return mock ? surfaceNumber(mock, kIOSurfaceBytesPerRow) : IOSurfaceGetBytesPerRow(surface);
}

size_t hostSurfaceSize(IOSurfaceRef surface)
{
    auto mock = mockSurface(surface);
    return mock ? surfaceNumber(mock, kIOSurfaceAllocSize) : IOSurfaceGetAllocSize(surface);
}

OSType hostSurfaceFormat(IOSurfaceRef surface)
{
    auto mock = mockSurface(surface);
    return mock ? surfaceNumber(mock, kIOSurfacePixelFormat) : IOSurfaceGetPixelFormat(surface);
}

IOSurfaceID hostSurfaceID(IOSurfaceRef surface)
{
    auto mock = mockSurface(surface);
    return mock ? surfaceNumber(mock, CFSTR("pianoHostID")) : IOSurfaceGetID(surface);
}

size_t hostSurfacePlanes(IOSurfaceRef surface)
{
    return mockSurface(surface) ? 0 : IOSurfaceGetPlaneCount(surface);
}

Boolean hostSurfaceInUse(IOSurfaceRef surface)
{
    return mockSurface(surface) ? false : IOSurfaceIsInUse(surface);
}

void hostSurfaceIncrementUse(IOSurfaceRef surface)
{
    if (!mockSurface(surface))
        IOSurfaceIncrementUseCount(surface);
}

void hostSurfaceDecrementUse(IOSurfaceRef surface)
{
    if (!mockSurface(surface))
        IOSurfaceDecrementUseCount(surface);
}

uint64_t hostProtectionOptions(IOSurfaceRef surface)
{
    return mockSurface(surface) ? 0 : IOSurfaceGetProtectionOptions(surface);
}

kern_return_t hostSurfacePurgeable(IOSurfaceRef surface, uint32_t state, uint32_t* previous)
{
    auto mock = mockSurface(surface);
    if (!mock)
        return IOSurfaceSetPurgeable(surface, state, previous);
    const auto key = CFSTR("pianoHostPurgeable");
    if (previous)
        *previous = uint32_t(surfaceNumber(mock, key));
    if (state != kIOSurfacePurgeableKeepCurrent)
        setSurfaceNumber(const_cast<CFMutableDictionaryRef>(mock), key, state);
    return kIOSurfaceSuccess;
}
#endif

uint64_t fnv1a64(const uint8_t* bytes, size_t count)
{
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < count; ++i)
        hash = (hash ^ bytes[i]) * UINT64_C(0x100000001b3);
    return hash;
}

template<class T>
void appendPod(std::vector<uint8_t>& out, const T& value)
{
    const auto* raw = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), raw, raw + sizeof(T));
}

void appendSubmitStream(uint64_t fence, const uint8_t* ibBytes, uint32_t length)
{
    commandStream.push_back(uint8_t('S'));
    appendPod(commandStream, fence);
    appendPod(commandStream, length);
    if (ibBytes && length)
        commandStream.insert(commandStream.end(), ibBytes, ibBytes + length);
}

// PIANO_PHASE3_HOST_IB_TREE_OUT=FILE: every submitted job's command stream as the GPU reads it, appended to FILE before
// the job reaches the fake kernel: its primary buffers and every buffer they call (CP_INDIRECT_BUFFER and its chain form),
// depth first. Records: 'J' u64 job, u32 buffers, u32 BOs, then per GPU-mapped BO u64 iova, u64 bytes; 'I' u32 depth,
// u64 iova, u32 dwords, u8 mapped, then the words.
// tooling/metal/c179/direct/tools/ib_tree_diff.py compares two builds' files word for word and classifies the differences.
void dumpIbTree(const NativeAdrenoSubmitCommands& request)
{
    static FILE* const file = [] {
        const char* path = std::getenv("PIANO_PHASE3_HOST_IB_TREE_OUT");
        return path && *path ? std::fopen(path, "ab") : nullptr;
    }();
    if (!file)
        return;
    struct Mapped {
        uint64_t iova;
        uintptr_t cpu;
        size_t bytes;
    };
    std::vector<Mapped> maps;
    for (const auto& [handle, iova] : boIova) {
        const auto token = boToken.find(handle);
        if (token == boToken.end())
            continue;
        const auto map = cpuMaps.find(token->second);
        if (map != cpuMaps.end())
            maps.push_back({iova, map->second.first, map->second.second});
    }
    std::ranges::sort(maps, {}, &Mapped::iova);
    const auto resolve = [&](uint64_t iova, uint64_t bytes) -> const uint32_t* {
        auto it = std::ranges::upper_bound(maps, iova, {}, &Mapped::iova);
        if (it == maps.begin())
            return nullptr;
        --it;
        const uint64_t offset = iova - it->iova;
        if (offset > it->bytes || bytes > it->bytes - offset)
            return nullptr;
        return reinterpret_cast<const uint32_t*>(it->cpu + offset);
    };
    static uint64_t job = 0;
    const auto put = [&](const auto& value) { std::fwrite(&value, sizeof(value), 1, file); };
    std::vector<std::pair<uint64_t, uint64_t>> extents;
    for (const auto& [handle, iova] : boIova)
        if (const auto size = boBytes.find(handle); size != boBytes.end())
            extents.emplace_back(iova, size->second);
    std::ranges::sort(extents);
    std::fputc('J', file);
    put(job++);
    put(request.buffer_count);
    put(uint32_t(extents.size()));
    for (const auto& [iova, size] : extents) {
        put(iova);
        put(size);
    }
    const auto walk = [&](const auto& self, uint64_t iova, uint32_t dwords, uint32_t depth) -> void {
        const uint32_t* words = resolve(iova, uint64_t(dwords) * 4);
        std::fputc('I', file);
        put(depth);
        put(iova);
        put(dwords);
        std::fputc(words ? 1 : 0, file);
        if (!words)
            return;
        std::fwrite(words, sizeof(uint32_t), dwords, file);
        constexpr uint32_t indirectBuffer = 0x3f, indirectBufferChain = 0x57;
        for (uint32_t i = 0; i < dwords;) {
            const uint32_t header = words[i];
            if (header >> 28 == 7) {
                const uint32_t count = header & 0x3fff, opcode = (header >> 16) & 0x7f;
                if ((opcode == indirectBuffer || opcode == indirectBufferChain) && count >= 3 && i + 3 < dwords &&
                    depth < 8)
                    self(self, uint64_t(words[i + 2]) << 32 | words[i + 1], words[i + 3] & 0xfffff, depth + 1);
                i += 1 + count;
            } else if (header >> 28 == 4) {
                i += 1 + (header & 0x7f);
            } else {
                ++i;
            }
        }
    };
    for (uint32_t i = 0; i < request.buffer_count && i < NativeAdrenoAbiMaxBuffers; ++i)
        walk(walk, request.buffers[i].iova, uint32_t(request.buffers[i].bytes / 4), 0);
    std::fflush(file);
}

void appendWaitStream(uint64_t fence, uint64_t tailFence, uint32_t inFlightBefore,
                      uint32_t retiredNow, uint32_t inFlightAfter, uint8_t timedOut)
{
    commandStream.push_back(uint8_t('W'));
    appendPod(commandStream, fence);
    appendPod(commandStream, tailFence);
    appendPod(commandStream, inFlightBefore);
    appendPod(commandStream, retiredNow);
    appendPod(commandStream, inFlightAfter);
    commandStream.push_back(timedOut);
}

IOReturn retain(io_object_t object)
{
    return object == hostService ? kIOReturnSuccess : IOObjectRetain(object);
}

IOReturn release(io_object_t object)
{
    return object == hostService ? kIOReturnSuccess : IOObjectRelease(object);
}

IOReturn registryID(io_registry_entry_t service, uint64_t* identifier)
{
    if (service != hostService)
        return IORegistryEntryGetRegistryEntryID(service, identifier);
    *identifier = hostService + 1;
    return kIOReturnSuccess;
}

io_service_t matchingService(mach_port_t main, CFDictionaryRef matching)
{
    auto name = matching ? CFDictionaryGetValue(matching, CFSTR(kIONameMatchKey)) : nullptr;
    auto type = matching ? CFDictionaryGetValue(matching, CFSTR(kIOProviderClassKey)) : nullptr;
    if ((name && (CFEqual(name, CFSTR("NativeAdrenoGpu")) || CFEqual(name, CFSTR("AGXAccelerator")))) ||
        (type && CFEqual(type, CFSTR("AGXAccelerator")))) {
        CFRelease(matching);
        return hostService;
    }
    return IOServiceGetMatchingService(main, matching);
}

// OpenGL finds its renderer by enumerating the IOAccelerator services and reading each one's IOGLBundleName
// (traced on this Mac: IOServiceMatching("IOAccelerator"), IOServiceGetMatchingServices, then Removable and
// IOGLBundleName = "AppleMetalOpenGLRenderer" per service; the Metal-based renderer then matches the service's
// registry ID with a Metal device's). While a Direct host case has handed the GL renderer the Direct device,
// the host's accelerator service answers that enumeration: one IOAccelerator, the GL renderer's bundle.
io_iterator_t glAcceleratorIterator = 0;
bool glAcceleratorListed = false;
id glDeviceOverride = nil; // the Direct device a host case handed OpenGL's renderer (see MTLCopyAllDevices)

kern_return_t hostMatchingServices(mach_port_t main, CFDictionaryRef matching, io_iterator_t* iterator)
{
    auto type = matching ? CFDictionaryGetValue(matching, CFSTR(kIOProviderClassKey)) : nullptr;
    if (glDeviceOverride && iterator && type && CFEqual(type, CFSTR("IOAccelerator"))) {
        CFRelease(matching);
        glAcceleratorListed = false;
        glAcceleratorIterator = glAcceleratorIterator ? glAcceleratorIterator : io_iterator_t(0x3000);
        *iterator = glAcceleratorIterator;
        return KERN_SUCCESS;
    }
    return IOServiceGetMatchingServices(main, matching, iterator);
}

io_object_t hostIteratorNext(io_iterator_t iterator)
{
    if (iterator != glAcceleratorIterator)
        return IOIteratorNext(iterator);
    // The service appears once; the host's registry ID answer (hostService + 1) is the Direct device's.
    const io_object_t next = glAcceleratorListed ? 0 : hostService;
    glAcceleratorListed = true;
    return next;
}

boolean_t hostIteratorValid(io_iterator_t iterator)
{
    return iterator == glAcceleratorIterator ? true : IOIteratorIsValid(iterator);
}

CFTypeRef hostGLProperty(io_registry_entry_t entry, CFStringRef key, CFAllocatorRef allocator, IOOptionBits options)
{
    if (glDeviceOverride && entry == hostService) {
        if (CFEqual(key, CFSTR("IOGLBundleName")))
            return CFSTR("AppleMetalOpenGLRenderer");
        return nullptr; // Removable and anything else: absent
    }
    return IORegistryEntryCreateCFProperty(entry, key, allocator, options);
}

// The kernel's GL surface client on a second connection of type 0 (PianoGLSurfaceClient: Query 20,
// Register 21, Unregister 22, README "Windowed OpenGL on Piano"). A case binds window surfaces as SkyLight
// would (piano_phase3_host_gl_bind); Register resolves both send rights to IOSurfaces like the kernel does.
constexpr io_connect_t hostGLConnection = 0x2001;
struct HostGLEntry {
    uint32_t width = 0, height = 0, flags = 0;
    uint64_t mode = 0, generation = 0;
    uint32_t ids[2] = {};
    bool inUse = false;
};
[[clang::no_destroy]] std::map<uint32_t, HostGLEntry> hostGLEntries;
DirectHostGLBrokerStats hostGLStats;
bool hostGLRefuseOpen = false;
uint64_t hostGLNextGeneration = 1;

IOReturn hostGLCall(const uint64_t* input, uint32_t inputCount, uint64_t* output, uint32_t* outputCount,
                    uint32_t selector)
{
    std::lock_guard lock(mutex);
    switch (selector) {
    case 20: {
        ++hostGLStats.queries;
        if (inputCount != 1 || !outputCount || *outputCount < 4 || !output || !input[0] || input[0] > UINT32_MAX)
            return kIOReturnBadArgument;
        const auto entry = hostGLEntries.find(uint32_t(input[0]));
        const bool found = entry != hostGLEntries.end();
        output[0] = found;
        output[1] = found ? entry->second.width : 0;
        output[2] = found ? entry->second.height : 0;
        output[3] = found ? (entry->second.mode ? entry->second.mode : entry->second.flags) : 0;
        *outputCount = 4;
        return kIOReturnSuccess;
    }
    case 21: {
        ++hostGLStats.registers;
        if (inputCount != 4 || !outputCount || *outputCount < 1 || !output || !input[0] || input[0] > UINT32_MAX ||
            !input[1] || input[1] > UINT32_MAX || !input[2] || input[2] > UINT32_MAX)
            return kIOReturnBadArgument;
        uint32_t ids[2] = {};
        bool inUse = false;
        for (unsigned i = 0; i < 2; ++i) {
            IOSurfaceRef surface = IOSurfaceLookupFromMachPort(mach_port_t(input[1 + i]));
            if (!surface) {
                ++hostGLStats.badPorts;
                return kIOReturnBadArgument;
            }
            ids[i] = IOSurfaceGetID(surface);
            inUse |= IOSurfaceIsInUse(surface);
            CFRelease(surface);
        }
        auto& entry = hostGLEntries[uint32_t(input[0])];
        entry.ids[0] = ids[0];
        entry.ids[1] = ids[1];
        entry.inUse = inUse;
        entry.mode = input[3];
        entry.generation = hostGLNextGeneration++;
        output[0] = entry.generation;
        *outputCount = 1;
        return kIOReturnSuccess;
    }
    case 22: {
        ++hostGLStats.unregisters;
        if (inputCount != 2 || !input[0] || input[0] > UINT32_MAX || !input[1])
            return kIOReturnBadArgument;
        const auto entry = hostGLEntries.find(uint32_t(input[0]));
        // A stale generation succeeds without changing the entry.
        if (entry != hostGLEntries.end() && entry->second.generation == input[1]) {
            ++hostGLStats.removed;
            entry->second.generation = 0;
            entry->second.mode = 0;
            entry->second.ids[0] = entry->second.ids[1] = 0;
        }
        return kIOReturnSuccess;
    }
    default:
        return kIOReturnUnsupported;
    }
}

IOReturn hostScalarCall(mach_port_t connection, uint32_t selector, const uint64_t* input, uint32_t inputCount,
                        uint64_t* output, uint32_t* outputCount)
{
    if (connection != hostGLConnection)
        return IOConnectCallScalarMethod(connection, selector, input, inputCount, output, outputCount);
    return hostGLCall(input, inputCount, output, outputCount, selector);
}

IOReturn openService(io_service_t service, task_port_t owner, uint32_t type, io_connect_t* connection)
{
    if (service == hostService && type == 0) {
        std::lock_guard lock(mutex);
        ++hostGLStats.opens;
        if (hostGLRefuseOpen || !connection)
            return kIOReturnUnsupported;
        *connection = hostGLConnection;
        return kIOReturnSuccess;
    }
    if (service != hostService)
        return type == NativeAdrenoPluginOpenType ? kIOReturnBadArgument : IOServiceOpen(service, owner, type, connection);
    std::lock_guard lock(mutex);
    ++stats.openAttempts;
    if (service != hostService || type != NativeAdrenoPluginOpenType || !connection || stats.opens != stats.closes)
        return kIOReturnBadArgument;
    ++stats.opens;
    *connection = hostConnection;
    return kIOReturnSuccess;
}

size_t hostDirectory(int name, char* result, size_t length)
{
    if (name != _CS_DARWIN_USER_CACHE_DIR && name != _CS_DARWIN_USER_TEMP_DIR)
        return confstr(name, result, length);
    const auto* directory = std::getenv("PIANO_PHASE3_HOST_TMP");
    const size_t required = directory ? std::strlen(directory) + 1 : 0;
    if (result && length && required)
        strlcpy(result, directory, length);
    return required;
}

IOReturn closeService(io_connect_t connection)
{
    if (connection == hostGLConnection) {
        std::lock_guard lock(mutex);
        ++hostGLStats.closes;
        return kIOReturnSuccess;
    }
    if (connection != hostConnection)
        return IOServiceClose(connection);
    std::lock_guard lock(mutex);
    ++stats.closes;
    fenceGate.notify_all();
    return kIOReturnSuccess;
}

template<class T>
IOReturn reply(void* output, size_t* length, const T& value)
{
    if (!output || !length || *length < sizeof(T))
        return kIOReturnBadArgument;
    std::memcpy(output, &value, sizeof(T));
    *length = sizeof(T);
    return kIOReturnSuccess;
}

IOReturn call(io_connect_t connection, uint32_t selector, const void* input, size_t length,
              void* output, size_t* outputLength)
{
    if (connection != hostConnection)
        return IOConnectCallStructMethod(connection, selector, input, length, output, outputLength);
    // IOKit's rule (IOKitLib's IOConnectCallMethod and XNU's is_io_connect_method, k27 iokit/Kernel/IOUserClient.cpp): a
    // structure input of up to sizeof(io_struct_inband_t) (4096 B) travels in band; a larger one out of line, and the driver
    // then sees a non-NULL structureInput (the empty MIG buffer), structureInputSize 0 and the bytes in
    // structureInputDescriptor.
    static const unsigned char migInband[4096] = {};
    const bool descriptor = length > sizeof(migInband);
    const void* structureInput = descriptor ? static_cast<const void*>(migInband) : input;
    const size_t structureInputSize = descriptor ? 0 : length;
    if (descriptor) {
        std::lock_guard lock(mutex);
        ++outOfLineCalls;
    }
    if (selector != tunnelSelector || !input || length < 8)
        return kIOReturnBadArgument;
    uint32_t method = 0;
    const void* payload = nullptr;
    size_t bytes = 0;
    if (kernelEntry == DirectHostKernelEntry::kc678a9098) {
        // KC 678a9098's entry: the tunnel only on structureInput of at least 8 bytes, the out-of-line path only for a NULL
        // structureInput with a descriptor, which XNU never passes. An out-of-line call reaches the selector table, where the
        // tunnel selector the tablet's WindowServer was admitted on has no method: kIOReturnUnsupported, no line, no job.
        if (!structureInput || structureInputSize < 8)
            return descriptor ? kIOReturnUnsupported : kIOReturnBadArgument;
        std::array<uint32_t, 2> header;
        std::memcpy(header.data(), structureInput, sizeof(header));
        if (header[0] != tunnelMagic)
            return kIOReturnBadArgument;
        method = header[1];
        payload = static_cast<const char*>(input) + sizeof(header);
        bytes = length - sizeof(header);
    } else {
        // The fixed entry: the same routing code AGXDeviceUserClient::externalMethod runs.
        const auto route = NativeAdrenoEntryRouteOf(selector, structureInput, structureInputSize, descriptor, &method);
        if (route == NativeAdrenoRouteOutOfLine) {
            uint32_t header[2] = {};
            std::memcpy(header, input, sizeof(header));   // the descriptor's one readBytes(0, 8)
            NativeAdrenoOutOfLineSpan span{};
            if (NativeAdrenoEntrySpan(selector, length, header, &span) != NativeAdrenoEntryNone) {
                std::lock_guard lock(mutex);
                ++outOfLineRefused;
                return kIOReturnBadArgument;
            }
            method = span.method;
            payload = static_cast<const char*>(input) + span.offset;
            bytes = size_t(span.bytes);
        } else if (route == NativeAdrenoRouteTunnel || route == NativeAdrenoRouteProbe) {
            payload = static_cast<const char*>(input) + NativeAdrenoTunnelHeaderBytes;
            bytes = length - NativeAdrenoTunnelHeaderBytes;
        } else {
            return kIOReturnBadArgument;   // this host speaks the tunnel only
        }
    }
    if (method == UINT32_MAX)
        return kIOReturnSuccess;

    std::shared_ptr<void> waited;   // ends after `lock`
    if (auto* hook = afterFenceWait.load(std::memory_order_acquire); hook && method == NativeAdrenoMethodWaitFence) {
        NativeAdrenoAbiWaitFence wait{};
        std::memcpy(&wait, payload, std::min(bytes, sizeof(wait)));
        if (wait.timeout_ns)
            waited = std::shared_ptr<void>(nullptr, [=](void*) { hook(); });
    }
    std::unique_lock lock(mutex);
    ++stats.kernelCalls;
    if (method == handoff + NGP_METHOD_HOLD) {
        ++holdRequests;
        if (refuseHolds != kIOReturnSuccess)
            return refuseHolds;
        if (!displayHoldsEnabled)
            return kIOReturnUnsupported;
        if (bytes != sizeof(NGPHold) || !output || !outputLength || *outputLength < sizeof(NGPHold))
            return kIOReturnBadArgument;
        NGPHold hold{};
        std::memcpy(&hold, payload, sizeof(hold));
        if (!hold.ticket) {
            hold.ticket = displayHolds.take(&displayHolds, mach_absolute_time());
            if (!hold.ticket)
                return kIOReturnNoResources;
        } else if (!displayHolds.finish(&displayHolds, hold.ticket, mach_absolute_time())) {
            return kIOReturnNotFound;
        } else {
            displayHoldChanged.notify_all();
        }
        return reply(output, outputLength, hold);
    }
    if (method == handoff + NGP_METHOD_SURFACE_SHOWN) {
        ++shownRequests;
        if (!knowsShownSurfaces)
            return kIOReturnUnsupported;
        if (refuseHolds == kIOReturnNotPrivileged)   // the kernel's one test of the caller, before either request
            return refuseHolds;
        NGPSurface surface{};
        if (bytes != sizeof(surface))
            return kIOReturnBadArgument;
        std::memcpy(&surface, payload, sizeof(surface));
        if (!surfaceImported(surface.surface_id))
            return kIOReturnNotFound;
        surface.shown = scanoutChains.handOver(scanoutUses[surface.surface_id]);
        return reply(output, outputLength, surface);
    }
    if (method >= handoff && method <= handoff + NGP_METHOD_COMPLETE_SWAP) {
        if (mode != DirectHostMode::scanout)
            return kIOReturnUnsupported;
        switch (method - handoff) {
        case NGP_METHOD_MODE:
            return reply(output, outputLength, NGPMode{NGP_VERSION, NGP_BGRX8888, scanoutWidth, scanoutHeight,
                                                        scanoutWidth * 4, scanout.size()});
        case NGP_METHOD_WAIT_SWAP:
            if (!offered.wait_for(lock, std::chrono::milliseconds(10), [] { return swap.has_value(); }))
                return kIOReturnTimeout;
            return reply(output, outputLength, *swap);
        case NGP_METHOD_COMPLETE_SWAP: {
            NGPComplete value{};
            if (!swap || bytes != sizeof(value))
                return kIOReturnBadArgument;
            std::memcpy(&value, payload, sizeof(value));
            if (value.sequence != swap->sequence)
                return kIOReturnBadArgument;
            ++stats.swaps;
            stats.scanoutSuccess += value.status == 0;
            std::memcpy(&stats.pixel, scanout.data(), sizeof(stats.pixel));
            swap.reset();
            return kIOReturnSuccess;
        }
        default: return kIOReturnUnsupported;
        }
    }
    const bool timeoutWait = method == NativeAdrenoMethodWaitFence &&
        (mode == DirectHostMode::timeout || (mode == DirectHostMode::timeout_once && !stats.waits));
    if (method == NativeAdrenoMethodWaitFence && bytes == sizeof(NativeAdrenoAbiWaitFence)) {
        NativeAdrenoAbiWaitFence wait{};
        std::memcpy(&wait, payload, sizeof(wait));
        stats.waitTimeoutNs = wait.timeout_ns;
        ++stats.waits;
        if (dmEnabled && wait.timeout_ns && timeoutWait)
            traceWaitFailure(wait.fence, kIOReturnTimeout);
    }
    if (timeoutWait) {
        if (recordStream && bytes == sizeof(NativeAdrenoAbiWaitFence)) {
            NativeAdrenoAbiWaitFence wait{};
            std::memcpy(&wait, payload, sizeof(wait));
            const uint64_t tailFence = pending.empty() ? 0 : pending.back().fence;
            const uint32_t beforeCount = uint32_t(pending.size());
            fenceEvents.push_back({wait.fence, tailFence, beforeCount, beforeCount, 0, 0, 0, 1, 1});
            appendWaitStream(wait.fence, tailFence, beforeCount, 0, beforeCount, 1);
        }
        return kIOReturnTimeout;
    }
    if (method == NativeAdrenoMethodWaitFence && bytes == sizeof(NativeAdrenoAbiWaitFence)) {
        NativeAdrenoAbiWaitFence wait{};
        std::memcpy(&wait, payload, sizeof(wait));
        if (dmDiscardedFences.contains(wait.fence))
            return NativeAdrenoAbiFenceDiscarded;
    }
    if (method == NativeAdrenoMethodWaitFence &&
        ((dmLost && !(dmVmLoss && mode == DirectHostMode::retire_event)) || mode == DirectHostMode::offline))
        return dmVmLoss ? kIOReturnNotResponding : kIOReturnOffline;
    if (method == NativeAdrenoMethodWaitFence && mode == DirectHostMode::retire_event) {
        NativeAdrenoAbiWaitFence wait{};
        if (bytes != sizeof(wait))
            return kIOReturnBadArgument;
        std::memcpy(&wait, payload, sizeof(wait));
        if (stats.closes)
            return kIOReturnAborted;
        if (!wait.timeout_ns)
            ++stats.retirePolls;
        if (!fenceReleased) {
            if (!wait.timeout_ns)
                return kIOReturnTimeout;
            ++stats.retireWaiters;
            fenceGate.notify_all();
            const auto duration = std::chrono::nanoseconds(wait.timeout_ns);
            const bool woken = fenceGate.wait_for(lock, duration, [] {
                return fenceReleased || (dmLost && !dmVmLoss) || stats.closes || retireWaitReturn != kIOReturnSuccess;
            });
            --stats.retireWaiters;
            if (!woken)
                return kIOReturnTimeout;
            if (retireWaitReturn != kIOReturnSuccess)
                return std::exchange(retireWaitReturn, kIOReturnSuccess);
            ++stats.retireWakeups;
        }
        if (stats.closes)
            return kIOReturnAborted;
        if (dmDiscardedFences.contains(wait.fence))
            return NativeAdrenoAbiFenceDiscarded;
        if (dmLost)
            return kIOReturnNotResponding;
    }
    if (method == NativeAdrenoMethodWaitFence &&
        (mode == DirectHostMode::hold_fence || mode == DirectHostMode::stage1_window)) {
        fenceWaiting = true;
        fenceGate.notify_all();
        NativeAdrenoAbiWaitFence held{};
        if (bytes == sizeof(held)) {
            std::memcpy(&held, payload, sizeof(held));
            if (!held.timeout_ns && !fenceReleased)
                return kIOReturnTimeout;
        }
        if (!fenceGate.wait_for(lock, std::chrono::seconds(5), [] { return fenceReleased || dmLost; })) {
            if (dmEnabled && bytes == sizeof(NativeAdrenoAbiWaitFence)) {
                NativeAdrenoAbiWaitFence wait{};
                std::memcpy(&wait, payload, sizeof(wait));
                traceWaitFailure(wait.fence, kIOReturnTimeout);
            }
            return kIOReturnTimeout;
        }
        if (dmLost)
            return dmVmLoss ? kIOReturnNotResponding : kIOReturnOffline;
    }
    if (method == NativeAdrenoMethodSubmitJob && mode == DirectHostMode::legacy) {
        ++stats.legacy;
        return reply(output, outputLength, NativeAdrenoAbiSubmitReply{stats.legacy});
    }
    if (method == NativeAdrenoMethodWaitFence && mode == DirectHostMode::legacy)
        return kIOReturnSuccess;
    if (method == NativeAdrenoMethodGetTimestamp && mode == DirectHostMode::legacy)
        return reply(output, outputLength, NativeAdrenoAbiTimestamp{detail::timing::mock_counter_now()});

    if (method == NativeAdrenoMethodWaitFence && (gpuNsPerJob || gpuNsPerDraw) && bytes == sizeof(NativeAdrenoAbiWaitFence)) {
        NativeAdrenoAbiWaitFence wait{};
        std::memcpy(&wait, payload, sizeof(wait));
        if (const auto job = std::ranges::find(pending, wait.fence, &Pending::fence); job != pending.end()) {
            const auto now = std::chrono::steady_clock::now(), end = job->end;
            if (end > now) {
                if (!wait.timeout_ns)
                    return kIOReturnTimeout;
                ++stats.sleepingWaits;
                lock.unlock();
                std::this_thread::sleep_until(std::min(end, now + std::chrono::nanoseconds(wait.timeout_ns)));
                lock.lock();
                if (std::chrono::steady_clock::now() < end)
                    return kIOReturnTimeout;
            }
        }
    }

    finishKeptFrees();
    if (method == NativeAdrenoMethodBoFree && bytes == sizeof(NativeAdrenoAbiBoFree)) {
        // NativeAdrenoUserClient::freeBo: a mapped BO stays while a job of the connection is unfinished or the loss gate is
        // closed. A caller with room for the reply is done with it; another one asks again.
        NativeAdrenoAbiBoFree request{};
        std::memcpy(&request, payload, sizeof(request));
        const bool busy = (gpuNsPerJob || gpuNsPerDraw) && gpuIdleAt > std::chrono::steady_clock::now();
        if (boIova.contains(request.handle) && (deferFrees || busy || (dmLost && dmVmLoss))) {
            if (!output || !outputLength || *outputLength != sizeof(NativeAdrenoAbiBoFreeReply))
                return kIOReturnBusy;
            stats.freesRefused += busy;
            keptFrees.push_back({request.handle, busy ? gpuIdleAt : std::chrono::steady_clock::time_point{}});
            return reply(output, outputLength, NativeAdrenoAbiBoFreeReply{progressPage.reclaimed + keptFrees.size()});
        }
    }

    const bool submit = method == NativeAdrenoMethodSubmitJob;
    // The SubmitJob record, decoded as the kernel reads it (a malformed one stays undecoded and the kernel refuses it).
    NativeAdrenoSubmitCommands submitCommands{};
    std::vector<uint64_t> submitPins;
    bool submitDecoded = false;
    if (submit) {
        NativeAdrenoAbiSubmitJob head{};
        uint64_t pinsOffset = 0;
        if (NativeAdrenoSubmitJobLayout(payload, bytes, head, pinsOffset)) {
            NativeAdrenoDecodeSubmitJob(payload, head, submitCommands);
            submitPins.resize(head.pin_count);
            std::memcpy(submitPins.data(), static_cast<const std::byte*>(payload) + pinsOffset,
                        submitPins.size() * sizeof(uint64_t));
            submitDecoded = true;
        }
    }
    if (submitDecoded)
        dumpIbTree(submitCommands);
    const bool traced = dmEnabled && submit;
    SubmissionTrace trace;
    if (traced) {
        ++dmAttempt;
        dmObservedLayouts.clear();
    }
    // The pad1 loss gate rejects VM access but still permits an unmapped BO's
    // backing to be released (above). This distinction decides whether failed imports leak.
    if (dmLost && dmVmLoss && method == NativeAdrenoMethodBoMap)
        return kIOReturnNotReady;
    if (kernelRecording && submit)
        kernelOrdinal = ++kernelSequence;
    if (method == NativeAdrenoMethodWaitFence && bytes == sizeof(NativeAdrenoAbiWaitFence) && !pending.empty()) {
        NativeAdrenoAbiWaitFence wait{};
        std::memcpy(&wait, payload, sizeof(wait));
        // The host has no hardware advancing fence memory. A zero-time query
        // observes the oldest render job as complete unless a fixture holds it.
        if (!wait.timeout_ns && pending.front().fence == wait.fence &&
            !pending.front().sideCompute)
            gpu->retire_fence(uint32_t(wait.fence));
    }
    if (method == NativeAdrenoMethodBoBind && busyBinds) {
        ++refusedBinds;
        return kIOReturnBusy;
    }
    if (method == NativeAdrenoMethodBoAlloc && stats.blits >= failAllocAfterBlits)
        return kIOReturnNoResources;
    if (submit && failSubmits != kIOReturnSuccess)
        return failSubmits;
    const auto status = dmLost && submit ? (dmVmLoss ? kIOReturnNotResponding : kIOReturnOffline) :
        traced ? gpu->submit_traced(method, payload, bytes, output, outputLength, trace) :
                 gpu->call(method, payload, bytes, output, outputLength);
    const auto [traceMeta, attemptIndex] = traced ? recordAttempt(method, status, trace)
                                                  : std::pair<DMTrace, size_t>{};
    if (submit && status == kIOReturnBusy)
        ++stats.busy;
    if (status != kIOReturnSuccess)
        return status;
    if (method == NativeAdrenoMethodBoAlloc && bytes == sizeof(NativeAdrenoAbiBoAlloc)) {
        NativeAdrenoAbiBoAlloc request{};
        std::memcpy(&request, payload, sizeof(request));
        stats.boAllocatedBytes += request.bytes;
        if (output && outputLength && *outputLength >= sizeof(NativeAdrenoAbiBoAllocReply)) {
            NativeAdrenoAbiBoAllocReply reply{};
            std::memcpy(&reply, output, sizeof(reply));
            boBytes[reply.handle] = request.bytes;
            allocatedBOs.insert(reply.handle);
            stats.liveBytes += request.bytes;
            stats.peakLiveBytes = std::max(stats.peakLiveBytes, stats.liveBytes);
            lock.unlock();
            spendForLargeBO(request.bytes, allocNsPerMiB);
            lock.lock();
        }
        ++stats.boAllocs;
    }
    if (method == NativeAdrenoMethodBoImport) {
        ++stats.boImports;
        if (bytes == sizeof(NativeAdrenoAbiBoImport) && output && outputLength &&
            *outputLength >= sizeof(NativeAdrenoAbiBoAllocReply)) {
            NativeAdrenoAbiBoImport req{};
            NativeAdrenoAbiBoAllocReply rep{};
            std::memcpy(&req, payload, sizeof(req));
            std::memcpy(&rep, output, sizeof(rep));
            if (req.surface_id)
                boSurface[rep.handle] = req.surface_id;
            boBytes[rep.handle] = req.bytes;
        }
    }
    if (method == NativeAdrenoMethodBoMap) {
        ++stats.boMaps;
        if (bytes == sizeof(NativeAdrenoAbiBoMap) && output && outputLength && *outputLength >= sizeof(NativeAdrenoAbiBoMapReply)) {
            NativeAdrenoAbiBoMap req{};
            NativeAdrenoAbiBoMapReply rep{};
            std::memcpy(&req, payload, sizeof(req));
            std::memcpy(&rep, output, sizeof(rep));
            boIova[req.handle] = rep.iova;
        }
    }
    if (method == NativeAdrenoMethodBoCpuMap && bytes == sizeof(NativeAdrenoAbiBoCpuMap) &&
        output && outputLength && *outputLength >= sizeof(NativeAdrenoAbiBoCpuMapReply)) {
        NativeAdrenoAbiBoCpuMap req{};
        NativeAdrenoAbiBoCpuMapReply rep{};
        std::memcpy(&req, payload, sizeof(req));
        std::memcpy(&rep, output, sizeof(rep));
        boToken[req.handle] = rep.token;
    }
    if (method == NativeAdrenoMethodBoCpuUnmap && bytes == sizeof(NativeAdrenoAbiBoCpuUnmap)) {
        NativeAdrenoAbiBoCpuUnmap req{};
        std::memcpy(&req, payload, sizeof(req));
        boToken.erase(req.handle);
    }
    if (method == NativeAdrenoMethodBoFree && bytes == sizeof(NativeAdrenoAbiBoFree)) {
        NativeAdrenoAbiBoFree req{};
        std::memcpy(&req, payload, sizeof(req));
        if (const auto freed = noteFreed(req.handle)) {
            lock.unlock();
            spendForLargeBO(freed, freeNsPerMiB);
            lock.lock();
        }
    }
    if (method == NativeAdrenoMethodGetDeviceInfo) {
        auto* info = static_cast<NativeAdrenoAbiDeviceInfo*>(output);
        info->gmem_bytes = 12 << 20;
        info->gmem_base = 0x4000000;
        if (!std::getenv("PIANO_PHASE3_HOST_DESKTOP_ROWS"))
            info->flags |= NativeAdrenoDeviceDesktopTiles | NativeAdrenoDeviceScaledTiles;
        if (const auto* value = std::getenv("PIANO_PHASE3_HOST_VA_WINDOW")) {
            const auto window = std::strtoull(value, nullptr, 0);
            if (window >= 4096 && window <= info->va_size && !(window & 4095))
                info->va_size = window;
        }
    }
    if (submit) {
        uint64_t order = unsigned(DirectHostOp::compute);
        unsigned jobPasses = 1;
        // A job of the compute engine carries no manifest. Compute work between passes is an IB of the render queue's job.
        const bool computeSubmit = !submitCommands.manifest_flags;
        if (computeSubmit) {
            ++stats.compute;
        } else {
            const auto result = gpu->stats();
            jobPasses = result.last_ib_count;
            order = 0;
            unsigned renders = 0, computes = 0;
            for (unsigned i = 0; i < jobPasses; ++i) {
                const bool blit = result.last_blit_ibs[i], compute = result.last_compute_ibs[i];
                order = (order << 4) | unsigned(compute ? DirectHostOp::compute : blit ? DirectHostOp::blit : DirectHostOp::render);
                renders += !blit && !compute;
                computes += compute;
            }
            stats.joinedComputes += computes;
            stats.blits += renders + computes < jobPasses;
            stats.renderJobs += renders != 0;
            stats.renders += renders;
        }
        if (kernelRecording && !computeSubmit) {
            for (auto& draw : gpu->take_draw_records()) {
                DirectHostKernelDraw record{};
                record.target = draw.target;
                record.ordinal = kernelOrdinal;
                record.targetPitch = draw.target_pitch;
                record.opcode = draw.opcode;
                record.vertices = draw.vertices;
                record.arguments = draw.arguments;
                record.depthFormat = draw.depth_format;
                record.separateStencil = draw.separate_stencil;
                record.samples = draw.samples;
                record.blendReadsDest = draw.blend_reads_dest;
                record.writeMask = draw.write_mask;
                for (unsigned i = 0; i < 4; i++) {
                    record.scissor[i] = draw.scissor[i];
                    record.viewport[i] = draw.viewport[i];
                }
                record.sampledCount = uint8_t(std::min<size_t>(draw.sampled.size(), std::size(record.sampled)));
                for (unsigned i = 0; i < record.sampledCount; i++)
                    record.sampled[i] = draw.sampled[i].first;
                record.samplerCount = uint8_t(std::min<size_t>(draw.samplers.size(), std::size(record.samplers)));
                for (unsigned i = 0; i < record.samplerCount; i++)
                    std::ranges::copy(draw.samplers[i], record.samplers[i]);
                kernelDraws.push_back(record);
            }
        }
        NativeAdrenoAbiSubmitReply submitted{};
        std::memcpy(&submitted, output, sizeof(submitted));
        lastIssuedFence = submitted.fence;
        if (submitDecoded)
            noteSurfaceWrites(submitCommands, submitPins, submitted.fence);
        const uint32_t beforeCount = uint32_t(pending.size());
        size_t acceptance = 0;
        if (traced) {
            acceptance = appendTrace(traceMeta, {.logicalID = trace.logical_id, .fence = submitted.fence,
                                                 .parent = attemptIndex}, DMTraceKind::acceptance);
            recordLayouts(traceMeta, trace.logical_id, submitted.fence, acceptance);
        }
        pending.push_back({submitted.fence, order, traceMeta, trace.logical_id, acceptance, jobPasses});
        pending.back().sideCompute = computeSubmit;
        noteJob(pending.back(), payload, bytes);
        if (pending.size() > stats.peakInFlight)
            stats.peakInFlight = unsigned(pending.size());
        if (recordStream && computeSubmit && submitDecoded) {
            const auto& req = submitCommands;
            uint32_t ibBytes = 0;
            uint64_t ibHash = 0;
            const uint8_t* ibData = nullptr;
            if (req.buffer_count > 0) {
                const auto& primary = req.buffers[0];
                const auto iovaIt = boIova.find(primary.handle);
                const auto tokIt = boToken.find(primary.handle);
                if (iovaIt != boIova.end() && tokIt != boToken.end()) {
                    const auto mapIt = cpuMaps.find(tokIt->second);
                    if (mapIt != cpuMaps.end() && primary.iova >= iovaIt->second) {
                        const uint64_t off = primary.iova - iovaIt->second;
                        if (off <= mapIt->second.second && primary.bytes <= mapIt->second.second - off) {
                            ibData = reinterpret_cast<const uint8_t*>(mapIt->second.first) + off;
                            ibBytes = uint32_t(primary.bytes);
                            ibHash = fnv1a64(ibData, ibBytes);
                        }
                    }
                }
            }
            fenceEvents.push_back({submitted.fence, submitted.fence, beforeCount, uint32_t(pending.size()),
                                   0, ibBytes, ibHash, 0, 0});
            appendSubmitStream(submitted.fence, ibData, ibBytes);
        }
    }
    if (method == NativeAdrenoMethodWaitFence) {
        NativeAdrenoAbiWaitFence wait{};
        std::memcpy(&wait, payload, sizeof(wait));
        const uint64_t tailFence = pending.empty() ? 0 : pending.back().fence;
        const uint32_t beforeCount = uint32_t(pending.size());
        uint32_t retiredNow = 0;
        const bool known = std::ranges::find(pending, wait.fence, &Pending::fence) != pending.end();
        while (known && !pending.empty()) {
            const auto job = pending.front();
            pending.pop_front();
            stats.retired += job.passes;
            ++retiredNow;
            stats.order = job.passes < 16 ? (stats.order << (4 * job.passes)) | job.order : job.order;
            if (job.acceptance)
                appendTrace(job.trace, {.logicalID = job.logicalID, .fence = job.fence, .parent = job.acceptance},
                            DMTraceKind::completion);
            if (job.fence == wait.fence)
                break;
        }
        if (retiredNow)
            fenceGate.notify_all(); // hostSurfaceLock: the job's pixels are in the surface now.
        if (recordStream) {
            fenceEvents.push_back({wait.fence, tailFence, beforeCount, uint32_t(pending.size()),
                                   retiredNow, 0, 0, 1, 0});
            appendWaitStream(wait.fence, tailFence, beforeCount, retiredNow, uint32_t(pending.size()), 0);
        }
    }
    return status;
}

IOReturn mapMemory(io_connect_t connection, uint32_t token, task_port_t owner,
                   mach_vm_address_t* address, mach_vm_size_t* bytes, IOOptionBits options)
{
    if (connection != hostConnection)
        return IOConnectMapMemory64(connection, token, owner, address, bytes, options);
    if (mode == DirectHostMode::scanout && token == scanoutToken) {
        *address = uintptr_t(scanout.data());
        *bytes = scanout.size();
        return kIOReturnSuccess;
    }
    if (token == NativeAdrenoProgressType) {
        *address = uintptr_t(&progressPage);
        *bytes = sizeof(progressPage);
        return kIOReturnSuccess;
    }
    uintptr_t pointer = 0;
    size_t length = *bytes;
    const auto status = gpu->map_cpu(token, (options & kIOMapCacheMask) == kIOMapCopybackCache, pointer, length);
    if (status == kIOReturnSuccess) {
        std::lock_guard lock(mutex);
        cpuMaps[token] = {pointer, length};
    }
    *address = pointer;
    *bytes = length;
    return status;
}

IOReturn unmapMemory(io_connect_t connection, uint32_t token, task_port_t owner, mach_vm_address_t address)
{
    if (connection != hostConnection)
        return IOConnectUnmapMemory64(connection, token, owner, address);
    if (token == NativeAdrenoProgressType || (mode == DirectHostMode::scanout && token == scanoutToken))
        return kIOReturnSuccess;
    {
        std::lock_guard lock(mutex);
        cpuMaps.erase(token);
    }
    return gpu->unmap_cpu(token, address);
}

void* loadImage(const char* path, int flags)
{
    if (path && std::string_view(path).ends_with("libvulkan_freedreno.dylib")) {
        std::lock_guard lock(mutex);
        ++stats.icdLoads;
    }
    return dlopen(path, flags);
}

void completeCompute(void*, const detail::MockDispatch& dispatch)
{
    if (dispatch.blit) {
        ++stats.inlineBlits;
        stats.dispatchesAtLastInlineBlit = stats.dispatches;
        return;
    }
    ++stats.dispatches;
    if (completion)
        completion(dispatch);
    if (kernelRecording) {
        DirectHostKernelDispatch record{};
        record.ordinal = kernelOrdinal;
        record.dependencyBarrier = dispatch.dependency_barrier;
        record.pipelined = dispatch.pipelined;
        for (unsigned i = 0; i < 3; i++) {
            record.groups[i] = dispatch.groups[i];
            record.local[i] = dispatch.local[i];
        }
        record.imageCount = uint8_t(std::min<size_t>(dispatch.images.size(), std::size(record.images)));
        for (unsigned i = 0; i < record.imageCount; i++) {
            const auto& image = dispatch.images[i];
            record.images[i] = {image.address, image.width, image.height, image.mips};
        }
        kernelDispatches.push_back(record);
    }
    stats.dependencyBarriers += dispatch.dependency_barrier;
    stats.pipelinedDispatches += dispatch.pipelined;
    stats.cachedReadDispatches += !dispatch.ibos.empty();
    if (dispatch.private_memory_bytes) {
        ++stats.scratchDispatches;
        stats.scratchChanges += stats.scratchAddress != dispatch.private_memory_address;
        stats.scratchAddress = dispatch.private_memory_address;
    }
    if (mode != DirectHostMode::scanout || !swap)
        return;
    const auto& args = dispatch.arguments;
    present::FrameParams params{};
    if (args[3].bytes.size() != sizeof(params))
        throw std::runtime_error("scanout uniform layout");
    std::memcpy(&params, args[3].bytes.data(), sizeof(params));
    bool success = false;
    if (swap->format == NGP_BGRX8888) {
        success = present::reference_opaque_bgra8(args[0].bytes, args[1].bytes, params);
    } else {
        const auto table = args[2].bytes;
        if (table.size() != 65536 * 4)
            throw std::runtime_error("scanout half table");
        auto codes = std::vector<uint32_t>(65536);
        std::memcpy(codes.data(), table.data(), table.size());
        success = present::reference_rgba16f_to_bgrx8(args[0].bytes, args[1].bytes, codes, params);
    }
    if (!success)
        throw std::runtime_error("scanout reference rejected decoded dispatch");
}
} // namespace

void piano_phase3_host_gl_bind(uint32_t sid, uint32_t width, uint32_t height, uint32_t flags)
{
    std::lock_guard lock(mutex);
    auto& entry = hostGLEntries[sid];
    entry.width = width;
    entry.height = height;
    entry.flags = flags;
}

void piano_phase3_host_gl_refuse_open(bool refuse)
{
    std::lock_guard lock(mutex);
    hostGLRefuseOpen = refuse;
}

void piano_phase3_host_gl_broker(uint32_t sid, uint32_t ids[2], uint64_t* generation, bool* inUse,
                                 DirectHostGLBrokerStats* totals)
{
    std::lock_guard lock(mutex);
    const auto entry = hostGLEntries.find(sid);
    if (ids) {
        ids[0] = entry != hostGLEntries.end() ? entry->second.ids[0] : 0;
        ids[1] = entry != hostGLEntries.end() ? entry->second.ids[1] : 0;
    }
    if (generation)
        *generation = entry != hostGLEntries.end() ? entry->second.generation : 0;
    if (inUse)
        *inUse = entry != hostGLEntries.end() && entry->second.inUse;
    if (totals)
        *totals = hostGLStats;
}

void piano_phase3_host_completion(DirectHostCompletion callback)
{
    std::lock_guard lock(mutex);
    completion = callback;
}

namespace {
void setupMock(DirectHostMode setting, unsigned rejectOn)
{
    mode = setting;
    detail::MockOptions options{.raytracing = mode != DirectHostMode::no_rt, .complete = completeCompute};
    if (mode == DirectHostMode::discard_first_compute)
        options.discard_on_submit = 1;
    if (mode == DirectHostMode::single_slot)
        options.max_jobs = 1;
    else if (mode == DirectHostMode::two_slot)
        options.max_jobs = 2;
    else if (mode == DirectHostMode::stage1_window)
        options.max_jobs = 13; // The render server's reserve plus shared ring slots.
    options.execute_endpoints = true;
    // The A830 snoops the CPU's caches (coherence level 2). The modes that hold a fence show what the
    // tablet reports while a job is outstanding, so they do too: retire_event as well, or an IOSurface
    // writer would take the non-snooping path (submit_queued refuses, the worker drains the fence
    // itself) and the retirement executor whose wait these cases test would never wait.
    options.cached_coherent = mode == DirectHostMode::coherent_benchmark || mode == DirectHostMode::hold_fence ||
        mode == DirectHostMode::stage1_window || mode == DirectHostMode::retire_event;
    if (mode == DirectHostMode::benchmark || mode == DirectHostMode::coherent_benchmark)
        options.window_bytes = UINT64_C(10) << 30; // The board aperture in the Geekbench console.
    if (dmEnabled) {
        options.reject_on = rejectOn;
        options.layout_for_attempt = [](void*, uint64_t) {
            std::vector<detail::MockLayout> layouts;
            for (const auto& layout : dmLayouts)
                if (layout.key.submission == dmAttempt)
                    layouts.push_back(layout);
            return layouts;
        };
        options.observe_layout = [](void*, const detail::MockLayoutResult& result) {
            dmObservedLayouts.push_back(result);
        };
    }
    gpu = std::make_unique<GraphicsMock>(true, std::move(options));
}
} // namespace

void piano_phase3_host_setup(DirectHostMode setting)
{
    std::lock_guard lock(mutex);
    if (gpu || stats.openAttempts)
        throw std::logic_error("Direct host mock already configured");
    setupMock(setting, 0);
}

bool dmHostSetup(DirectHostMode setting, unsigned rejectOn, bool loss)
{
    std::lock_guard lock(mutex);
    if (gpu || stats.openAttempts ||
        (loss && setting != DirectHostMode::hold_fence && setting != DirectHostMode::retire_event))
        return false;
    dmEnabled = true;
    dmLossAllowed = loss;
    setupMock(setting, rejectOn);
    return true;
}

static bool notifyLoss(bool vm)
{
    std::lock_guard lock(mutex);
    if (!dmLossAllowed || dmLost || stats.opens != stats.closes + 1)
        return false;
    dmLost = true;
    dmVmLoss = vm;
    for (auto& job : pending)
        if (job.acceptance) {
            appendTrace(job.trace, {.status = vm ? kIOReturnNotResponding : kIOReturnOffline, .logicalID = job.logicalID,
                        .fence = job.fence, .parent = job.acceptance}, DMTraceKind::completion);
            job.acceptance = 0;
        }
    fenceGate.notify_all();
    return true;
}

bool dmNotifyLoss()
{
    return notifyLoss(false);
}

bool dmNotifyVmLoss()
{
    return notifyLoss(true);
}

bool dmReviveVm()
{
    std::lock_guard lock(mutex);
    if (!dmLost || !dmVmLoss)
        return false;
    // The reset publishes every lost fence's exact discard before reopening VM
    // access. The next WaitFence can therefore release the old submission.
    // Retire the base compute mock's jobs too. Userland still sees the exact
    // discards below, but BoFree must no longer find a terminated job's handle.
    for (const auto& job : pending) {
        dmDiscardedFences.insert(job.fence);
        if (mode != DirectHostMode::retire_event) {
            NativeAdrenoAbiWaitFence drain{job.fence, 1};
            gpu->call(NativeAdrenoMethodWaitFence, &drain, sizeof(drain), nullptr, nullptr);
        }
    }
    pending.clear();
    gpu->discard_pending();
    dmLost = dmVmLoss = false;
    fenceReleased = true;
    fenceGate.notify_all();
    return true;
}

bool dmHoldNextFence()
{
    std::lock_guard lock(mutex);
    if (!dmLossAllowed || dmLost)
        return false;
    fenceWaiting = fenceReleased = false;
    return true;
}

size_t dmTrace(size_t index, DMTrace* meta, void* out, size_t capacity)
{
    std::lock_guard lock(mutex);
    if (index >= dmRecords.size())
        return 0;
    const auto& entry = dmRecords[index];
    if (meta)
        *meta = entry.meta;
    auto payload = entry.payload;
    const auto required = sizeof(payload) + entry.bytes.size();
    if (out && capacity) {
        if (capacity < required)
            payload.flags |= DMTraceShortBuffer;
        std::memcpy(out, &payload, std::min(capacity, sizeof(payload)));
        if (capacity > sizeof(payload) && !entry.bytes.empty())
            std::memcpy(static_cast<std::byte*>(out) + sizeof(payload), entry.bytes.data(),
                        std::min(capacity - sizeof(payload), entry.bytes.size()));
    }
    return required;
}

bool dmExpectLayoutKeyed(const DMLayoutKey* key, uint32_t count, const uint8_t* kinds)
{
    std::lock_guard lock(mutex);
    if (!dmEnabled || !key || key->stage < 1 || key->stage > 3 || key->set >= 5 ||
        (key->stage == 1 && key->set > PIANO_DIRECT_STORAGE_SET) ||
        (key->submission && key->submission <= dmAttempt) ||
        count > (UINT32_MAX / 64) - key->sentinel || (count && !kinds))
        return false;
    const std::span slots(kinds, count);
    if (std::ranges::any_of(slots, [](uint8_t kind) { return kind > 4; }))
        return false;
    const uint64_t attempt = key->submission ? key->submission : dmAttempt + 1;
    std::erase_if(dmLayouts, [](const auto& layout) { return layout.key.submission <= dmAttempt; });
    for (const auto& entry : dmLayouts)
        if (entry.key.submission == attempt && entry.key.bind == key->bind &&
            uint32_t(entry.key.stage) == key->stage && entry.key.set == key->set)
            return false;
    detail::MockLayout layout{
        .key = {attempt, key->generation, key->bind, detail::MockStage(key->stage), key->set, key->root},
        .sentinel = key->sentinel
    };
    if (!slots.empty())
        layout.kinds.assign(slots.begin(), slots.end());
    dmLayouts.push_back(std::move(layout));
    return true;
}

void dmExpectLayout(uint32_t root, uint32_t count, const uint8_t* kinds)
{
    const DMLayoutKey key{.submission = 0, .generation = 0, .root = root, .bind = UINT32_MAX,
                          .stage = 1, .set = root, .sentinel = root == 0};
    if (!dmExpectLayout(key, count, kinds))
        throw std::invalid_argument("invalid Direct host layout expectation");
}

void piano_phase3_host_stats(DirectHostStats* output)
{
    std::lock_guard lock(mutex);
    finishKeptFrees();
    const auto result = gpu->stats();
    stats.draws = result.draws;
    std::memcpy(stats.fragmentDescriptor, result.fragment_descriptor.data(), sizeof(stats.fragmentDescriptor));
    stats.binDraws = result.bin_draws;
    stats.tiles = result.tiles;
    stats.resolves = result.resolves;
    stats.linearCopies = result.linear_copies;
    stats.importedWrites = result.imported_writes;
    stats.liveBOs = result.live_bos;
    stats.liveImports = result.live_imports;
    stats.liveImportBytes = result.live_import_bytes;
    stats.passes = result.passes;
    stats.batchedJobs = result.batched_jobs;
    stats.refusedLeft = unsigned(keptFrees.size());
    *output = stats;
}

void piano_phase3_host_after_fence_wait(void (*hook)())
{
    afterFenceWait.store(hook, std::memory_order_release);
}

void piano_phase3_host_gpu_timeline(uint32_t nsPerJob, uint32_t nsPerDraw)
{
    std::lock_guard lock(mutex);
    gpuNsPerJob = nsPerJob;
    gpuNsPerDraw = nsPerDraw;
    gpuIdleAt = {};
}

void piano_phase3_host_large_bo_cost(uint32_t allocNs, uint32_t freeNs)
{
    std::lock_guard lock(mutex);
    allocNsPerMiB = allocNs;
    freeNsPerMiB = freeNs;
}

void piano_phase3_host_samples_per_draw(uint64_t samples)
{
    gpu->set_samples_per_draw(samples);
}

void piano_phase3_host_defer_frees(bool enabled)
{
    std::lock_guard lock(mutex);
    deferFrees = enabled;
    finishKeptFrees();
}

unsigned piano_phase3_host_busy_binds(bool enabled)
{
    std::lock_guard lock(mutex);
    busyBinds = enabled;
    return std::exchange(refusedBinds, 0);
}

size_t piano_phase3_host_sparse_pages(uint64_t address, uint64_t* out, size_t capacity)
{
    const auto pages = gpu->bindings(address);
    for (size_t i = 0; i < std::min(capacity, pages.size()); ++i)
        out[i] = pages[i].memory ? pages[i].memory + uint64_t(pages[i].page) * 4096 : 0;
    return pages.size();
}

bool piano_phase3_host_gpu_bytes(uint64_t address, void* bytes, size_t count, bool write)
{
    if (write)
        return gpu->write_live_iova_for_test(address, {static_cast<const std::byte*>(bytes), count});
    const auto words = gpu->read_words(address, count / 4);
    if (count % 4 || words.size() != count / 4)
        return false;
    std::memcpy(bytes, words.data(), count);
    return true;
}

void piano_phase3_host_reset_peaks()
{
    std::lock_guard lock(mutex);
    stats.peakLiveBytes = stats.liveBytes;
    stats.peakTransientBytes = 0;
}

void piano_phase3_host_offer(const void* pixels, uint64_t bytes, uint64_t pitch, uint32_t format)
{
    std::lock_guard lock(mutex);
    swap = NGPSwap{stats.swaps + 1, uintptr_t(pixels), bytes, pitch, scanoutWidth, scanoutHeight, format, 1};
    offered.notify_one();
}

bool piano_phase3_host_second_open_refused()
{
    try {
        return !detail::open_plugin_iokit(hostService);
    } catch (const std::logic_error&) {
        return true;
    }
}

bool piano_phase3_host_wait_for_fence()
{
    std::unique_lock lock(mutex);
    return fenceGate.wait_for(lock, std::chrono::seconds(5), [] {
        return fenceWaiting || (stats.retireWaiters && retireWaitReturn == kIOReturnSuccess);
    });
}

unsigned piano_phase3_host_surface_seed_moves(uint32_t surfaceID)
{
    std::lock_guard lock(mutex);
    const auto found = surfaceSeed.find(surfaceID);
    return found == surfaceSeed.end() ? 0 : found->second.first;
}

// IOSurfaceLock of any image in this process, as the kernel answers it for any process: it waits
// for the last submitted job that writes an import of the surface.
IOReturn hostSurfaceLock(IOSurfaceRef surface, IOSurfaceLockOptions options, uint32_t* seed)
{
#ifdef PIANO_BUNDLE_STENCIL_AUDIT
    const bool host = mockSurface(surface);
    const uint64_t id = hostSurfaceID(surface);
#else
    const bool host = false;
    const uint64_t id = IOSurfaceGetID(surface);
#endif
    {
        std::unique_lock lock(mutex);
        const auto writer = surfaceWriter.find(id);
        const uint64_t fence = writer == surfaceWriter.end() ? 0 : writer->second;
        const auto outstanding = [&] {
            return !dmLost && std::ranges::find(pending, fence, &Pending::fence) != pending.end();
        };
        if (outstanding()) {
            ++stats.surfaceLockWaits;
            fenceGate.wait(lock, [&] { return !outstanding(); });
        }
    }
    return host ? kIOReturnSuccess : IOSurfaceLock(surface, options, seed);
}

void piano_phase3_host_release_fence()
{
    std::lock_guard lock(mutex);
    fenceReleased = true;
    fenceGate.notify_all();
}

bool piano_phase3_host_release_waiting_fence()
{
    std::unique_lock lock(mutex);
    if (!fenceGate.wait_for(lock, std::chrono::seconds(2), [] {
            return stats.retireWaiters && retireWaitReturn == kIOReturnSuccess;
        }))
        return false;
    fenceReleased = true;
    fenceGate.notify_all();
    return true;
}

bool piano_phase3_host_interrupt_fence_wait(int status)
{
    std::lock_guard lock(mutex);
    if (!stats.retireWaiters || retireWaitReturn != kIOReturnSuccess)
        return false;
    retireWaitReturn = IOReturn(status);
    fenceGate.notify_all();
    return true;
}

void piano_phase3_host_enable_display_holds()
{
    std::lock_guard lock(mutex);
    displayHoldsEnabled = true;
}

void piano_phase3_host_kernel_entry(DirectHostKernelEntry entry)
{
    std::lock_guard lock(mutex);
    kernelEntry = entry;
}

void piano_phase3_host_display_hold_stats(DirectHostDisplayHolds* out)
{
    std::lock_guard lock(mutex);
    *out = {displayHolds.stats.taken, displayHolds.stats.ended, displayHolds.stats.failed, outOfLineCalls, outOfLineRefused};
}

void piano_phase3_host_refuse_display_holds(int status)
{
    std::lock_guard lock(mutex);
    refuseHolds = IOReturn(status);
}

unsigned piano_phase3_host_display_hold_requests()
{
    std::lock_guard lock(mutex);
    return holdRequests;
}

void piano_phase3_host_admit_surface(uint32_t surfaceID, unsigned lane)
{
    std::lock_guard lock(mutex);
    scanoutChains.admit(lane, surfaceImported(surfaceID) ? &scanoutUses[surfaceID] : nullptr);
}

void piano_phase3_host_end_scanout(unsigned lane)
{
    std::lock_guard lock(mutex);
    scanoutChains.end(lane);
}

void piano_phase3_host_foreign_write(uint32_t surfaceID)
{
    std::lock_guard lock(mutex);
    if (surfaceImported(surfaceID))
        scanoutChains.wrote(scanoutUses[surfaceID], false);
}

void piano_phase3_host_knows_shown_surfaces(bool knows)
{
    std::lock_guard lock(mutex);
    knowsShownSurfaces = knows;
}

unsigned piano_phase3_host_shown_surface_requests()
{
    std::lock_guard lock(mutex);
    return shownRequests;
}

void piano_phase3_host_fail_allocations(unsigned afterBlits)
{
    std::lock_guard lock(mutex);
    failAllocAfterBlits = afterBlits;
}

void piano_phase3_host_fail_submits(int status)
{
    std::lock_guard lock(mutex);
    failSubmits = IOReturn(status);
}

bool piano_phase3_host_swap_fence(uint64_t* fence, uint64_t timeoutMs)
{
    return piano_phase3_host_swap_fence_at(fence, timeoutMs, 0);
}

bool piano_phase3_host_swap_fence_at(uint64_t* fence, uint64_t timeoutMs, uint64_t submittedAt)
{
    std::unique_lock lock(mutex);
    if (!submittedAt)
        submittedAt = mach_absolute_time();
    gophold::Verdict verdict = gophold::Verdict::wait;
    if (!displayHoldChanged.wait_for(lock, std::chrono::milliseconds(timeoutMs), [&] {
            verdict = displayHolds.check(submittedAt, mach_absolute_time(), UINT64_MAX);
            return verdict != gophold::Verdict::wait;
        }))
        return false;
    if (verdict != gophold::Verdict::go)
        return false;   // dropped (the kernel's swap_begin_gated drops it; it never samples a fence)
    *fence = lastIssuedFence;
    return true;
}

void piano_phase3_host_record_stream(bool enabled)
{
    std::lock_guard lock(mutex);
    recordStream = enabled;
    fenceEvents.clear();
    commandStream.clear();
}

void piano_phase3_host_capture_ranges(bool enabled)
{
    std::lock_guard lock(mutex);
    if (gpu)
        gpu->set_capture_snapshots(enabled);
}

void piano_phase3_host_record_kernel(bool enabled)
{
    std::lock_guard lock(mutex);
    kernelDraws.clear();
    kernelDispatches.clear();
    kernelSequence = 0;
    kernelRecording = enabled;
    if (gpu)
        gpu->set_record_draws(enabled, /* logical_tiles */ true);
}

size_t piano_phase3_host_kernel_draws(DirectHostKernelDraw* out, size_t capacity)
{
    std::lock_guard lock(mutex);
    const size_t count = std::min(capacity, kernelDraws.size());
    std::copy(kernelDraws.begin(), kernelDraws.begin() + count, out);
    return kernelDraws.size();
}

size_t piano_phase3_host_kernel_dispatches(DirectHostKernelDispatch* out, size_t capacity)
{
    std::lock_guard lock(mutex);
    const size_t count = std::min(capacity, kernelDispatches.size());
    std::copy(kernelDispatches.begin(), kernelDispatches.begin() + count, out);
    return kernelDispatches.size();
}

size_t piano_phase3_host_violations(DirectHostViolation* out, size_t capacity, bool clear)
{
    std::lock_guard lock(mutex);
    if (!gpu)
        return 0;
    const auto all = gpu->violations();
    for (size_t i = 0; i < std::min(capacity, all.size()); ++i) {
        const auto& source = all[i];
        auto& entry = out[i];
        entry = DirectHostViolation{};
        entry.fence = source.fence;
        entry.logicalID = source.logical_id;
        entry.handle = source.handle;
        entry.iova = source.iova;
        entry.bytes = source.bytes;
        std::snprintf(entry.kind, sizeof(entry.kind), "%s", source.kind.c_str());
        std::snprintf(entry.reason, sizeof(entry.reason), "%s", source.reason.c_str());
        std::snprintf(entry.detail, sizeof(entry.detail), "%s", source.detail.c_str());
    }
    if (clear)
        gpu->clear_violations();
    return all.size();
}

size_t piano_phase3_host_events(DirectHostFenceEvent* out, size_t capacity)
{
    std::lock_guard lock(mutex);
    const size_t n = std::min(capacity, fenceEvents.size());
    if (out && n)
        std::memcpy(out, fenceEvents.data(), n * sizeof(DirectHostFenceEvent));
    return fenceEvents.size();
}

// OpenGL's renderer asks MTLCopyAllDevices for the system's devices and draws on the one it picks. A Direct
// host case hands it the Direct device under test instead: set here, answered to callers inside Apple's
// renderer image only, so the host's own calls still see Apple's devices.
static unsigned glDeviceHanded = 0;

void piano_phase3_host_gl_device(void* device)
{
    glDeviceOverride = (id)device;
}

unsigned piano_phase3_host_gl_device_handed()
{
    return glDeviceHanded;
}

size_t piano_phase3_host_command_stream(uint8_t* out, size_t capacity)
{
    std::lock_guard lock(mutex);
    const size_t n = std::min(capacity, commandStream.size());
    if (out && n)
        std::memcpy(out, commandStream.data(), n);
    return commandStream.size();
}

bool glRendererCaller(const void* caller)
{
    const auto address = reinterpret_cast<uintptr_t>(caller);
    const uint32_t count = _dyld_image_count();
    for (uint32_t i = 0; i < count; ++i) {
        const char* name = _dyld_get_image_name(i);
        if (!name || !strstr(name, "AppleMetalOpenGLRenderer"))
            continue;
        const auto* header = reinterpret_cast<const struct mach_header_64*>(_dyld_get_image_header(i));
        if (!header)
            return false;
        const auto* command = reinterpret_cast<const uint8_t*>(header + 1);
        uintptr_t slide = 0;
        for (uint32_t c = 0; c < header->ncmds; ++c, command += reinterpret_cast<const load_command*>(command)->cmdsize) {
            const auto* segment = reinterpret_cast<const segment_command_64*>(command);
            if (segment->cmd != LC_SEGMENT_64)
                continue;
            if (!strcmp(segment->segname, "__TEXT"))
                slide = reinterpret_cast<uintptr_t>(header) - segment->vmaddr;
            if (address >= slide + segment->vmaddr && address < slide + segment->vmaddr + segment->vmsize)
                return true;
        }
        return false;
    }
    return false;
}

NSArray<id<MTLDevice>>* hostCopyAllDevices()
{
    if (!glDeviceOverride || !glRendererCaller(__builtin_return_address(0)))
        return MTLCopyAllDevices();
    ++glDeviceHanded;
    // MTLCopyAllDevices answers an array the caller owns.
    return [[NSArray alloc] initWithObject:glDeviceOverride];
}

// dmFailAllocationAfter: a thread-local count of C++ allocations before an injected std::bad_alloc.
// The interposer's own call to operator new is not interposed.
namespace {
thread_local int dmAllocationsBeforeFailure = -1;
thread_local bool dmAllocationFailureThrown = false;
}
static void* hostOperatorNew(std::size_t bytes)
{
    if (dmAllocationsBeforeFailure >= 0 && dmAllocationsBeforeFailure-- == 0) {
        dmAllocationFailureThrown = true;
        throw std::bad_alloc();
    }
    return ::operator new(bytes);
}
void dmFailAllocationAfter(int skip)
{
    dmAllocationFailureThrown = false;
    dmAllocationsBeforeFailure = skip;
}
bool dmAllocationFailureHit()
{
    dmAllocationsBeforeFailure = -1;
    return std::exchange(dmAllocationFailureThrown, false);
}
__attribute__((used, section("__DATA,__interpose")))
static const void* const bind_operator_new[] = {reinterpret_cast<const void*>(&hostOperatorNew),
    reinterpret_cast<const void*>(static_cast<void* (*)(std::size_t)>(&::operator new))};

// What a driver call costs in this fake kernel is not the driver's: compositor-cost.sh takes it off.
namespace {
uint64_t threadInstructions()
{
    uint64_t counts[2]{};
    thread_selfcounts(1, counts, sizeof(counts));
    return counts[0];
}
std::atomic<uint64_t> kernelInstructions[2];
// One read. A pair of them around a call costs two, of which the span between them holds one.
uint64_t readCost()
{
    static const uint64_t cost = [] {
        uint64_t least = UINT64_MAX;
        for (int i = 0; i < 64; ++i) {
            const auto begin = threadInstructions();
            least = std::min(least, threadInstructions() - begin);
        }
        return least;
    }();
    return cost;
}
}
extern "C" void piano_phase3_host_kernel_instructions(uint64_t output[2])
{
    output[0] = kernelInstructions[0].load();
    output[1] = kernelInstructions[1].load();
}
static IOReturn countedCall(io_connect_t connection, uint32_t selector, const void* input, size_t length,
                            void* output, size_t* outputLength)
{
    const auto cost = readCost();
    const auto begin = threadInstructions();
    const auto result = call(connection, selector, input, length, output, outputLength);
    kernelInstructions[pthread_main_np() ? 0 : 1] += threadInstructions() - begin + cost;
    return result;
}

// A host surface has no compression: '&BGA' answers as the tablet's IOSurface does, with a type that is not zero.
extern "C" uint32_t IOSurfaceGetCompressionTypeOfPlane(IOSurfaceRef surface, size_t plane);
static uint32_t hostSurfaceCompression(IOSurfaceRef surface, size_t plane)
{
    return IOSurfaceGetPixelFormat(surface) == '&BGA' ? 1 : IOSurfaceGetCompressionTypeOfPlane(surface, plane);
}

#define INTERPOSE(replacement, system) \
    __attribute__((used, section("__DATA,__interpose"))) \
    static const void* const bind_##system[] = {reinterpret_cast<const void*>(&replacement), reinterpret_cast<const void*>(&system)}
INTERPOSE(hostCopyAllDevices, MTLCopyAllDevices);
INTERPOSE(retain, IOObjectRetain);
INTERPOSE(release, IOObjectRelease);
INTERPOSE(registryID, IORegistryEntryGetRegistryEntryID);
INTERPOSE(matchingService, IOServiceGetMatchingService);
INTERPOSE(openService, IOServiceOpen);
INTERPOSE(closeService, IOServiceClose);
INTERPOSE(countedCall, IOConnectCallStructMethod);
INTERPOSE(hostScalarCall, IOConnectCallScalarMethod);
INTERPOSE(mapMemory, IOConnectMapMemory64);
INTERPOSE(unmapMemory, IOConnectUnmapMemory64);
INTERPOSE(loadImage, dlopen);
INTERPOSE(hostDirectory, confstr);
INTERPOSE(hostMatchingServices, IOServiceGetMatchingServices);
INTERPOSE(hostIteratorNext, IOIteratorNext);
INTERPOSE(hostIteratorValid, IOIteratorIsValid);
INTERPOSE(hostGLProperty, IORegistryEntryCreateCFProperty);
INTERPOSE(hostSurfaceLock, IOSurfaceLock);
INTERPOSE(hostSurfaceCompression, IOSurfaceGetCompressionTypeOfPlane);
#ifdef PIANO_BUNDLE_STENCIL_AUDIT
INTERPOSE(hostCreateSurface, IOSurfaceCreate);
INTERPOSE(hostSurfaceAddress, IOSurfaceGetBaseAddress);
INTERPOSE(hostSurfaceWidth, IOSurfaceGetWidth);
INTERPOSE(hostSurfaceHeight, IOSurfaceGetHeight);
INTERPOSE(hostSurfacePitch, IOSurfaceGetBytesPerRow);
INTERPOSE(hostSurfaceSize, IOSurfaceGetAllocSize);
INTERPOSE(hostSurfaceFormat, IOSurfaceGetPixelFormat);
INTERPOSE(hostSurfaceID, IOSurfaceGetID);
INTERPOSE(hostSurfacePlanes, IOSurfaceGetPlaneCount);
INTERPOSE(hostSurfaceInUse, IOSurfaceIsInUse);
INTERPOSE(hostSurfaceIncrementUse, IOSurfaceIncrementUseCount);
INTERPOSE(hostSurfaceDecrementUse, IOSurfaceDecrementUseCount);
INTERPOSE(hostProtectionOptions, IOSurfaceGetProtectionOptions);
INTERPOSE(hostSurfacePurgeable, IOSurfaceSetPurgeable);
#endif
