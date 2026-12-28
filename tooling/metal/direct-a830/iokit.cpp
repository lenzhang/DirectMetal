/* SPDX-License-Identifier: MIT */
#include "iokit.hpp"
#include "transport.hpp"
#include "NativeAdrenoDirectShared.h"
#include "render/DirectRenderEngine.hpp"

#include <IOKit/IOKitLib.h>
#include <sys/sysctl.h>

#include <cerrno>
#include <charconv>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace {
std::atomic<io_connect_t> borrowed_connection;
}
extern "C" io_connect_t piano_direct_connection(void)
{
    return borrowed_connection.load();
}

namespace piano::a830::detail {
namespace {

constexpr uint32_t tunnel_magic = 0x4e544e4c;

void require_direct_connection_enabled()
{
    const char* compute = std::getenv(native_adreno_direct_compute_knob);
    if (!native_adreno_direct_master_enabled() ||
        (compute && std::strcmp(compute, "0") == 0 && !native_adreno_direct_rt_requested()))
        throw std::logic_error("PianoA830 Direct is disabled");
}

class ConnectionSlot {
public:
    ConnectionSlot()
    {
        State expected = State::free;
        if (!state_.compare_exchange_strong(expected, State::claimed))
            throw std::logic_error("a PianoA830 direct connection is already claimed or abandoned");
    }

    ~ConnectionSlot()
    {
        if (!poisoned())
            state_.store(State::free);
    }

    ConnectionSlot(const ConnectionSlot&) = delete;
    ConnectionSlot& operator=(const ConnectionSlot&) = delete;

    void poison() noexcept { state_.store(State::poisoned); }
    bool poisoned() const noexcept { return state_.load() == State::poisoned; }

private:
    enum class State { free, claimed, poisoned };
    static inline std::atomic<State> state_{State::free};
};

class IOKitTransport final : public Transport {
public:
    IOKitTransport(io_service_t service, bool owned) : owned_(owned)
    {
        if (owned_) {
            IOReturn status = IOServiceOpen(service, mach_task_self(), NativeAdrenoPluginOpenType, &connection_);
            if (status != kIOReturnSuccess)
                throw std::system_error(status, std::system_category(), "PianoA830 IOServiceOpen");
        } else {
            connection_ = service;
        }

        constexpr std::array probe{tunnel_magic, UINT32_MAX};
        for (unsigned selector = 0; selector < 256; ++selector) {
            if (IOConnectCallStructMethod(connection_, selector, probe.data(), sizeof(probe),
                                          nullptr, nullptr) == kIOReturnSuccess) {
                tunnel_ = selector;
                break;
            }
        }
        if (!owned_)
            borrowed_connection.store(connection_);
    }

    ~IOKitTransport() override
    {
        if (owned_) {
            if (IOServiceClose(connection_) != kIOReturnSuccess)
                slot_.poison();
        } else if (!slot_.poisoned()) {
            borrowed_connection.store(IO_OBJECT_NULL);
        }
    }

    void abandon() noexcept override
    {
        // Abandoned work may still access the reserved addresses after
        // teardown, even if closing an owned connection succeeds.
        slot_.poison();
    }

    mach_port_t connection() const noexcept override { return connection_; }

    IOReturn call(unsigned selector, const void* input, size_t input_bytes,
                  void* output, size_t* output_bytes) override
    {
        // Every fixed record fits in band with the tunnel header; SubmitJob comes through call_framed.
        alignas(uint64_t) std::array<std::byte, 4096> wire;
        if (input_bytes > wire.size() - framing_bytes)
            return kIOReturnBadArgument;
        if (input_bytes)
            std::memcpy(wire.data() + framing_bytes, input, input_bytes);
        return call_framed(selector, wire.data(), input_bytes, output, output_bytes);
    }

    IOReturn call_framed(unsigned selector, std::byte* framed, size_t input_bytes,
                         void* output, size_t* output_bytes) override
    {
        if (auto* stats = render::RenderResidencyScope::worker_stats()) {
            ++stats->kernel_calls;
            if (selector == NativeAdrenoMethodSubmitJob)
                ++stats->kernel_submits;
            else if (selector == NativeAdrenoMethodWaitFence)
                ++stats->kernel_waits;
            else if (selector == NativeAdrenoMethodGetTimestamp || selector == NativeAdrenoMethodGetStatus)
                ++stats->kernel_polls;
        }
        if (!tunnel_)
            return IOConnectCallStructMethod(connection_, selector, framed + framing_bytes, input_bytes,
                                             output, output_bytes);
        // In band up to 4096 bytes with the header; IOKit sends a larger SubmitJob record out of line (the kernel reads it from
        // its structure input descriptor, NativeAdrenoEntry.h).
        const std::array header{tunnel_magic, uint32_t(selector)};
        static_assert(sizeof(header) == framing_bytes);
        std::memcpy(framed, header.data(), sizeof(header));
        return IOConnectCallStructMethod(connection_, *tunnel_, framed,
                                         input_bytes + sizeof(header), output, output_bytes);
    }

    IOReturn map_cpu(unsigned token, bool coherent, uintptr_t& address, size_t& bytes) override
    {
        if (auto* stats = render::RenderResidencyScope::worker_stats())
            ++stats->kernel_calls;
        mach_vm_address_t mapped = 0;
        mach_vm_size_t length = bytes;
        uint32_t options = kIOMapAnywhere |
            (coherent ? kIOMapCopybackCache : kIOMapWriteCombineCache);
        IOReturn status = IOConnectMapMemory64(connection_, token, mach_task_self(),
                                               &mapped, &length, options);
        if (status == kIOReturnSuccess) {
            address = mapped;
            bytes = length;
        }
        return status;
    }

    IOReturn unmap_cpu(unsigned token, uintptr_t address) override
    {
        if (auto* stats = render::RenderResidencyScope::worker_stats())
            ++stats->kernel_calls;
        return IOConnectUnmapMemory64(connection_, token, mach_task_self(), address);
    }

private:
    ConnectionSlot slot_;
    io_connect_t connection_ = IO_OBJECT_NULL;
    bool owned_;
    std::optional<unsigned> tunnel_;
};

class CallbackTransport final : public Transport {
public:
    explicit CallbackTransport(SharedTransport table) : table_(std::move(table))
    {
        if (!table_.call || !table_.map_cpu || !table_.unmap_cpu)
            throw std::invalid_argument("incomplete PianoA830 transport callbacks");
    }

    IOReturn call(unsigned selector, const void* input, size_t input_bytes,
                  void* output, size_t* output_bytes) override
    {
        return table_.call(table_.context, selector, input, input_bytes, output, output_bytes);
    }

    IOReturn map_cpu(unsigned token, bool coherent, uintptr_t& address, size_t& bytes) override
    {
        return table_.map_cpu(table_.context, token, coherent, &address, &bytes);
    }

    IOReturn unmap_cpu(unsigned token, uintptr_t address) override
    {
        return table_.unmap_cpu(table_.context, token, address);
    }

private:
    SharedTransport table_;
};
} // namespace

std::shared_ptr<SubmitQueues> SubmitQueues::of(const std::shared_ptr<Transport>& transport)
{
    // The compute engine and the renderer submit on one connection.
    [[clang::no_destroy]] static std::mutex mutex;
    [[clang::no_destroy]] static std::map<const Transport*, std::weak_ptr<SubmitQueues>> connections;
    std::lock_guard lock(mutex);
    std::erase_if(connections, [](const auto& entry) { return entry.second.expired(); });
    auto& known = connections[transport.get()];
    auto queues = known.lock();
    if (!queues)
        known = queues = std::make_shared<SubmitQueues>(transport);
    return queues;
}

SubmitQueues::Lease SubmitQueues::take(uint64_t last)
{
    std::lock_guard lock(mutex_);
    const auto lease = [&](std::vector<Slot>::iterator slot) {
        auto taken = std::make_shared<const uint64_t>(slot->id);
        slot->lease = taken;
        std::rotate(slot, slot + 1, slots_.end());
        return taken;
    };
    const auto unused = [](const Slot& slot) { return slot.lease.expired(); };
    if (const auto slot = std::ranges::find(slots_, last, &Slot::id); slot != slots_.end() && unused(*slot))
        return lease(slot);
    if (const auto transport = all_created_ ? nullptr : transport_.lock()) {
        NativeAdrenoAbiQueueReply created{};
        const auto status = transport->request(NativeAdrenoMethodCreateQueue, NativeAdrenoAbiQueue{}, created);
        if (status == kIOReturnSuccess && created.queue) {
            slots_.push_back({created.queue, {}});
            return lease(slots_.end() - 1);
        }
        // Out of ids, or a kernel without queues: do not ask before every job.
        all_created_ = status == kIOReturnNoResources || status == kIOReturnUnsupported;
    }
    if (const auto slot = std::ranges::find_if(slots_, unused); slot != slots_.end())
        return lease(slot);
    // Every id has work in flight. The jobs go to queue 0 with a lease of their own.
    return std::make_shared<const uint64_t>(0);
}

SubmitQueues::Lease SubmitQueue::lease(SubmitQueues& queues)
{
    std::lock_guard lock(mutex_);
    auto lease = lease_.lock();
    if (!lease) {
        lease_ = lease = queues.take(last_);
        last_ = *lease;
    }
    return lease;
}

namespace {
thread_local std::shared_ptr<SubmitQueue> running_queue;
}

SubmitQueueScope::SubmitQueueScope(std::shared_ptr<SubmitQueue> queue)
    : previous_(std::exchange(running_queue, std::move(queue)))
{
}

SubmitQueueScope::~SubmitQueueScope() { running_queue = std::move(previous_); }

SubmitQueues::Lease SubmitQueueScope::lease(SubmitQueues& queues)
{
    return running_queue ? running_queue->lease(queues) : nullptr;
}

std::shared_ptr<Transport> make_iokit(bool required)
{
    require_direct_connection_enabled();
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault,
                                                       IOServiceNameMatching("NativeAdrenoGpu"));
    if (!service) {
        if (required)
            throw std::runtime_error("PianoA830 NativeAdrenoGpu service is unavailable");
        return {};
    }
    struct ServiceLease {
        io_service_t service;
        ~ServiceLease() { IOObjectRelease(service); }
    } lease{service};
    return std::make_shared<IOKitTransport>(service, true);
}

std::shared_ptr<Transport> borrow_iokit(io_connect_t connection)
{
    require_direct_connection_enabled();
    if (!connection)
        throw std::invalid_argument("an open PianoA830 connection is required");
    // A resource can outlive its frontend engine. Keep the reservation
    // claimed through its arena's last transport reference.
    return std::make_shared<IOKitTransport>(connection, false);
}

std::shared_ptr<Transport> open_plugin_iokit(mach_port_t service)
{
    if (!native_adreno_direct_master_enabled() || !service)
        throw std::invalid_argument("PianoA830 Direct is disabled or has no accelerator service");
    return std::make_shared<IOKitTransport>(service, true);
}

std::shared_ptr<Transport> make_callbacks(SharedTransport callbacks)
{
    require_direct_connection_enabled();
    return std::make_shared<CallbackTransport>(std::move(callbacks));
}

uint64_t native_recovery_count()
{
    constexpr char key[] = "machdep.piano_gpu_recovery";
    size_t length = 0;
    if (sysctlbyname(key, nullptr, &length, nullptr, 0) < 0)
        throw std::system_error(errno, std::generic_category(), key);
    std::string snapshot(length, '\0');
    if (sysctlbyname(key, snapshot.data(), &length, nullptr, 0) < 0)
        throw std::system_error(errno, std::generic_category(), key);
    snapshot.resize(length);
    if (const auto end = snapshot.find_first_of(std::string_view("\n\0", 2));
        end != std::string::npos)
        snapshot.resize(end);

    std::istringstream line(snapshot);
    for (std::string field; line >> field;) {
        if (field != "recoveries")
            continue;
        std::string value;
        line >> value;
        uint64_t count = 0;
        auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), count);
        if (error == std::errc{} && end == value.data() + value.size())
            return count;
        break;
    }
    throw std::runtime_error("PianoA830 recovery snapshot has no recovery count");
}

} // namespace piano::a830::detail
