/* SPDX-License-Identifier: MIT */

// Kernels whose buffers are not what the driver would like (mediaanalysisd lost its command buffers to "invalid GPU buffer
// binding"). Metal reports no error for any of them: a buffer may start at any byte (MPS binds 16-bit elements at odd
// indices), and a slot with nothing at it reads zeros and drops writes. Each runs between two good dispatches, and every
// case is reported before the test fails.
// A function a library does not have is an answer, not a failure: Espresso asks for elementwise_add_f16_pack4 on every system.

namespace dm257Fixture {

struct Seen {
    size_t a, b;                // the bytes of each slot
    const std::byte *from, *to; // and where they are
    bool zeroA;                 // the first slot is zeros throughout
};
std::vector<Seen> seen;

} // namespace dm257Fixture

static void dm257(id<MTLDevice> device, char** argv)
{
    using namespace dm257Fixture;
    reachFixture::open(argv);
    NSString* executable = [@(argv[1]) stringByAppendingPathComponent:@"Contents/MacOS/NativeAdrenoMetal"];
    void* plugin = dlopen(executable.fileSystemRepresentation, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL);
    const auto lost = plugin ? reinterpret_cast<uint64_t (*)()>(dlsym(plugin, "_ZN5piano6direct19total_failure_countEv")) : nullptr;
    require(lost, "dm257 the failure count");
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@R"(#include <metal_stdlib>
        using namespace metal;
        constant bool twice [[function_constant(0)]];
        kernel void halves(device const half* a [[buffer(0)]], device half* b [[buffer(1)]], uint i [[thread_position_in_grid]])
        { b[i] = a[i] + 1; }
        kernel void bytes(device const uchar* a [[buffer(0)]], device uchar* b [[buffer(1)]], uint i [[thread_position_in_grid]])
        { b[i] = a[i] + 1; }
        kernel void constants(constant ushort& a [[buffer(0)]], device ushort* b [[buffer(1)]], uint i [[thread_position_in_grid]])
        { b[i] = a; }
        kernel void special(device float* b [[buffer(0)]]) { b[0] = twice ? 2 : 1; })" options:nil error:&error];
    require(library, error.localizedDescription.UTF8String ?: "dm257 library");
    const auto kernel = [&](NSString* name) {
        auto state = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
        require(state, error.localizedDescription.UTF8String ?: "dm257 kernel");
        return state;
    };
    id<MTLComputePipelineState> halves = kernel(@"halves"), bytes = kernel(@"bytes"), constants = kernel(@"constants");
    constexpr NSUInteger size = 4096;
    auto from = [device newBufferWithLength:size options:shared], to = [device newBufferWithLength:size options:shared];
    std::memset(from.contents, 0x5a, size);
    auto queue = [device newCommandQueue];

    using Encoder = id<MTLComputeCommandEncoder>;
    const auto at = [from, to](NSUInteger a, NSUInteger b) {
        return ^(Encoder encoder) {
            [encoder setBuffer:from offset:a atIndex:0];
            [encoder setBuffer:to offset:b atIndex:1];
        };
    };
    struct Case {
        const char* name;
        id<MTLComputePipelineState> state;
        void (^bind)(Encoder);
        size_t a, b;                 // the bytes the shader may reach; 0: a view of zeros or a place for dropped writes
        reachFixture::Counts counted;
    };
    const reachFixture::Counts offset{{"offset_kernel_buffer", 1}}, unbound{{"unbound_kernel_buffer", 1}};
    const Case cases[] = {
        {"halves at an odd index", halves, at(2, 0), size, size, offset},
        {"halves at odd indices, read and written", halves, at(6, 10), size - 4, size - 8, offset},
        {"the last half", halves, at(size - 2, 0), 4, size, offset},
        {"bytes at odd offsets", bytes, at(1, 3), size, size, offset},
        {"a constant at an odd index", constants, at(2, 0), size, size, offset},
        {"no buffer to read", halves, ^(Encoder encoder) { [encoder setBuffer:to offset:0 atIndex:1]; }, 0, size, unbound},
        {"a nil buffer", halves, ^(Encoder encoder) {
            [encoder setBuffer:nil offset:0 atIndex:0];
            [encoder setBuffer:to offset:0 atIndex:1];
        }, 0, size, unbound},
        {"no buffer to write", halves, ^(Encoder encoder) { [encoder setBuffer:from offset:0 atIndex:0]; }, size, 0, unbound},
        {"no buffer at all", halves, ^(Encoder) {}, 0, 0, unbound},
        {"a buffer bound at its end", halves, at(size, 0), 0, size, unbound},
        {"a buffer bound past its end", halves, at(size + 4096, 0), 0, size, unbound},
        {"written past its end", halves, at(0, size + 2), size, 0, unbound},
        {"an odd index and no buffer", halves, ^(Encoder encoder) { [encoder setBuffer:from offset:2 atIndex:0]; }, size, 0,
            {{"offset_kernel_buffer", 1}, {"unbound_kernel_buffer", 1}}},
        {"inline bytes past their end", constants, ^(Encoder encoder) {
            const uint32_t value = 7;
            [encoder setBytes:&value length:4 atIndex:0];
            [encoder setBufferOffset:4 atIndex:0];
            [encoder setBuffer:to offset:0 atIndex:1];
        }, 0, size, unbound},
        {"a buffer past its end at a slot of no use", halves, ^(Encoder encoder) {
            at(0, 0)(encoder);
            [encoder setBuffer:from offset:size atIndex:9];
            [encoder setBuffer:from offset:2 atIndex:10];
        }, size, size, {}},
    };
    auto callback = symbol<decltype(&piano_phase3_host_completion)>("piano_phase3_host_completion");
    callback(+[](const detail::MockDispatch& d) {
        const auto a = d.arguments[0].bytes, b = d.arguments[1].bytes;
        seen.push_back({a.size(), b.size(), a.data(), b.data(),
                        std::ranges::all_of(a, [](std::byte one) { return one == std::byte{0}; })});
    });
    unsigned wrong = 0;
    for (const auto& test : cases) @autoreleasepool {
        const auto report = [&](const std::string& what) {
            std::fprintf(stderr, "dm257 %s: %s\n", test.name, what.c_str());
            ++wrong;
        };
        const uint64_t failed = lost();
        const auto before = reachFixture::counts();
        seen.clear();
        auto commands = [queue commandBuffer];
        const auto encode = [&](id<MTLComputePipelineState> state, void (^bind)(Encoder)) {
            auto encoder = [commands computeCommandEncoder];
            [encoder setComputePipelineState:state];
            bind(encoder);
            [encoder dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
            [encoder endEncoding];
        };
        encode(halves, at(0, 0));
        encode(test.state, test.bind);
        encode(halves, at(0, 0));
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted || commands.error)
            report(commands.error.localizedDescription.UTF8String ?: "the command buffer failed");
        else if (lost() != failed)
            report("a failure was counted");
        else if (seen.size() != 3)
            report(std::to_string(seen.size()) + " dispatches");
        else {
            const auto &good = seen[0], &one = seen[1];
            if (test.a ? one.a != test.a : !one.a || one.a > 256 || !one.zeroA)
                report("the first slot has " + std::to_string(one.a) + " bytes");
            if (test.b ? one.b != test.b : !one.b || one.b > 256)
                report("the second slot has " + std::to_string(one.b) + " bytes");
            // A view of zeros is no part of a buffer of the app, and nothing writes what another slot reads as zeros.
            if ((!test.a && one.from >= good.from && one.from < good.from + good.a) ||
                (!test.b && ((one.to >= good.to && one.to < good.to + good.b) || (one.to < one.from + one.a && one.from < one.to + one.b))))
                report("a slot with nothing shares its memory");
            const auto found = reachFixture::counts(before);
            if (found != test.counted) {
                report("the counters");
                for (const auto& [key, value] : found)
                    std::fprintf(stderr, "  %s=%lld\n", key.c_str(), value);
            }
        }
    }
    callback(nullptr);

    // What Apple's driver answers for a name the library does not have; a name it has is specialized as ever.
    const uint64_t failed = lost();
    auto values = [MTLFunctionConstantValues new];
    const bool yes = true;
    [values setConstantValue:&yes type:MTLDataTypeBool atIndex:0];
    error = nil;
    id<MTLFunction> missing = [library newFunctionWithName:@"elementwise_add_f16_pack4" constantValues:values error:&error];
    if (missing || ![error.domain isEqualToString:MTLLibraryErrorDomain] || error.code != MTLLibraryErrorFunctionNotFound ||
        ![error.localizedDescription isEqualToString:@"Function elementwise_add_f16_pack4 was not found in the library"] ||
        lost() != failed) {
        std::fprintf(stderr, "dm257 a missing function: %s code %ld, %llu failures counted\n",
                     error.localizedDescription.UTF8String ?: "no error", long(error.code), (unsigned long long)(lost() - failed));
        ++wrong;
    }
    require(![library newFunctionWithName:@"elementwise_add_f16_pack4" constantValues:values error:nil], "dm257 without an error pointer");
    error = nil;
    require([library newFunctionWithName:@"special" constantValues:values error:&error] && !error, "dm257 a function of the library");
    require(!wrong, ("dm257 " + std::to_string(wrong) + " wrong").c_str());
    printf("dm257: %zu bindings between two good dispatches, no command buffer lost\n", std::size(cases));
}
