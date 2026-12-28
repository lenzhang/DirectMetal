/* SPDX-License-Identifier: MIT */
// Layout comes from the AIR compiler, including padded vectors, sparse IDs,
// by-value struct arrays and pointer members with a distinct pointee layout.
@interface NAMDirectArgumentEncoder : NAMDirectObject <MTLArgumentEncoder> {
@public
    struct piano_argument_layout layout;
}
@end

static NAMDirectArgumentEncoder* directEncoder(id<MTLDevice> device, struct piano_argument_layout layout)
{
    if (!layout.layout)
        return nil;
    auto* encoder = [NAMDirectArgumentEncoder new];
    encoder.device = device;
    encoder->layout = layout;
    return encoder;
}

@implementation NAMDirectArgumentEncoder {
    id<MTLBuffer> _destination;
    NSUInteger _base;
}
- (void)dealloc { piano_argument_release(layout.layout); }
- (NSUInteger)encodedLength { return layout.bytes; }
- (NSUInteger)alignment { return layout.alignment; }
- (void)setArgumentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset
{
    [self setArgumentBuffer:buffer startOffset:offset arrayElement:0];
}
- (void)setArgumentBuffer:(id<MTLBuffer>)buffer startOffset:(NSUInteger)offset arrayElement:(NSUInteger)element
{
    _destination = nil;
    if (!buffer || buffer.device != self.device || !buffer.contents || offset > buffer.length ||
        !layout.bytes || element >= (buffer.length - offset) / layout.bytes)
        return;
    _base = offset + element * layout.bytes;
    _destination = buffer;
}
- (void*)address:(NSUInteger)index constant:(BOOL)constant
{
    uint64_t offset;
    if (!_destination || index > UINT32_MAX ||
        !piano_argument_place(layout.layout, uint32_t(index), constant, &offset, nullptr))
        return nullptr;
    return static_cast<std::byte*>(_destination.contents) + _base + offset;
}
- (void*)constantDataAtIndex:(NSUInteger)index { return [self address:index constant:YES]; }
- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index
{
    struct piano_argument_layout child{};
    uint64_t offset;
    if (index > UINT32_MAX || !piano_argument_place(layout.layout, uint32_t(index), false, &offset, &child))
        return nil;
    return directEncoder(self.device, child);
}
- (void)write:(uint64_t)value atIndex:(NSUInteger)index
{
    if (auto* address = [self address:index constant:NO]) // the app's argument buffer, which can be no-copy
        piano::a830::copy_to_mapped(address, &value, sizeof(value));
    else
        directCount(gDirectReach.argumentsDropped);
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    [self write:buffer && buffer.device == self.device && offset <= buffer.length ?
                buffer.gpuAddress + offset : 0 atIndex:index];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])buffers
           offsets:(const NSUInteger[])offsets withRange:(NSRange)range
{
    for (NSUInteger i = 0; i < range.length && i <= NSUIntegerMax - range.location; ++i)
        [self setBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
#define DIRECT_ARGUMENT_SETTERS(Name) \
- (void)set##Name:(id<MTL##Name>)resource atIndex:(NSUInteger)index \
{ \
    [self write:resource && resource.device == self.device ? resource.gpuResourceID._impl : 0 atIndex:index]; \
} \
- (void)set##Name##s:(const id<MTL##Name> __unsafe_unretained[])resources withRange:(NSRange)range \
{ \
    for (NSUInteger i = 0; i < range.length && i <= NSUIntegerMax - range.location; ++i) \
        [self set##Name:resources[i] atIndex:range.location + i]; \
}
DIRECT_ARGUMENT_SETTERS(Texture)
DIRECT_ARGUMENT_SETTERS(SamplerState)
DIRECT_ARGUMENT_SETTERS(RenderPipelineState)
DIRECT_ARGUMENT_SETTERS(ComputePipelineState)
DIRECT_ARGUMENT_SETTERS(IndirectCommandBuffer)
DIRECT_ARGUMENT_SETTERS(AccelerationStructure)
DIRECT_ARGUMENT_SETTERS(VisibleFunctionTable)
DIRECT_ARGUMENT_SETTERS(IntersectionFunctionTable)
#undef DIRECT_ARGUMENT_SETTERS
@end

static id<MTLArgumentEncoder> directDescriptorEncoder(id<MTLDevice> device, NSArray<MTLArgumentDescriptor*>* arguments)
{
    return makeMetal<id<MTLArgumentEncoder>>(nullptr, MTLLibraryErrorDomain, [&] {
        std::vector<piano_argument_spec> specs;
        for (MTLArgumentDescriptor* arg in arguments)
            specs.push_back({u32(arg.dataType), u32(arg.index), u32(arg.arrayLength), u32(arg.constantBlockAlignment)});
        return directEncoder(device, piano_argument_layout(specs.data(), specs.size(), nullptr, 0,
                                                            nullptr, 0, nullptr, 0));
    });
}

@implementation NAMDirectFunction (ArgumentBuffers)
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)index
{
    return [self newArgumentEncoderWithBufferIndex:index reflection:nullptr];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)index
                                                 reflection:(MTLAutoreleasedArgument*)reflection
{
    if (reflection)
        *reflection = nil;
    return makeMetal<id<MTLArgumentEncoder>>(nullptr, MTLLibraryErrorDomain, [&] {
        const auto values = computeConstants(self);
        std::vector<piano_direct_function_constant> constants;
        for (const auto& value : values)
            constants.push_back({value.index, value.metal_data_type,
                reinterpret_cast<const uint8_t*>(value.bytes.data()), value.bytes.size(),
                value.name.data(), value.name.size()});
        auto* encoder = directEncoder(self.device, piano_argument_layout(nullptr, 0,
            self.libraryBytes.bytes, self.libraryBytes.length, (self.entryName ?: self.name).UTF8String,
            u32(index), constants.data(), constants.size()));
        if (reflection && encoder) {
            for (NAMDirectArgument* arg in directFunctionStageReflection(self))
                if (arg.type == MTLArgumentTypeBuffer && arg.index == index)
                    *reflection = arg;
        }
        return encoder;
    });
}
@end

// The live textures that have an argument-buffer ID, by heap and by the memory they lie in. It holds no reference. What an
// encoder pays follows the textures it can reach, not the textures alive.
class DirectArgumentTextures {
public:
    // Strong references, taken under the lock: they must go after it, because the last one runs -dealloc and remove().
    using Found = std::vector<NAMDirectTexture*>;

    void add(NAMDirectTexture* texture)
    {
        const uint64_t id = [texture argumentID];
        const auto range = [texture directRange];
        const auto* key = (__bridge const void*)texture;
        std::lock_guard lock(_mutex);
        const auto [entry, fresh] = _entries.try_emplace(key, Entry{texture, range, (__bridge const void*)texture.heap, id});
        if (!fresh)
            return;
        _names.emplace(id, key);
        if (range.surface)
            _surfaces[range.surface].push_back(key);
        _gpu.insert(range.gpu, range, key);
        _host.insert(range.host, range, key);
        if (entry->second.heap)
            _heaps[entry->second.heap].insert(key);
    }
    // From -dealloc, before the texture's ID, range and heap go.
    void remove(const void* key)
    {
        std::lock_guard lock(_mutex);
        const auto found = _entries.find(key);
        if (found == _entries.end())
            return;
        const auto& [texture, range, heap, id] = found->second;
        _names.erase(id);
        if (range.surface)
            drop(_surfaces, range.surface, [&](auto& twins) { std::erase(twins, key); return twins.empty(); });
        _gpu.erase(range.gpu, range, key);
        _host.erase(range.host, range, key);
        if (heap)
            drop(_heaps, heap, [&](auto& members) { members.erase(key); return members.empty(); });
        _entries.erase(found);
    }
    // Adds the textures on `memory` that `wanted` takes: it is asked with a texture's address, once for each way
    // the texture shares the memory. The same bytes can have two GPU addresses (two buffers without a copy
    // over them), so host addresses count as well (DirectRange::overlaps).
    void sharing(const DirectRange& memory, auto wanted, Found& found) const
    {
        std::lock_guard lock(_mutex);
        if (const auto twins = _surfaces.find(memory.surface); memory.surface && twins != _surfaces.end())
            for (const auto* key : twins->second)
                take(key, wanted, found);
        const auto on = [&](const void* key) {
            if (_entries.at(key).range.overlaps(memory))
                take(key, wanted, found);
        };
        _gpu.near(memory.gpu, memory, on);
        _host.near(memory.host, memory, on);
    }
    void inHeap(id<MTLHeap> heap, auto wanted, Found& found) const
    {
        std::lock_guard lock(_mutex);
        if (const auto members = _heaps.find((__bridge const void*)heap); members != _heaps.end())
            for (const auto* key : members->second)
                take(key, wanted, found);
    }
    // The live texture of a handle, for the statistics.
    NAMDirectTexture* named(uint64_t id) const
    {
        Found found;   // goes after the lock
        std::lock_guard lock(_mutex);
        if (const auto key = _names.find(id); key != _names.end())
            take(key->second, [](auto...) { return true; }, found);
        return found.empty() ? nil : found.front();
    }

private:
    struct Entry { __weak NAMDirectTexture* texture; DirectRange range; const void* heap; uint64_t id; };
    // Textures by the address of their first byte in one address space, apart by the power of two that is above their
    // length: a search goes back by less than twice the length of what it looks for.
    class Places {
    public:
        void insert(uint64_t base, const DirectRange& range, const void* key)
        {
            if (const uint64_t length = span(range); base && length)
                _bySize[std::bit_width(length)].emplace(base + range.offset, key);
        }
        void erase(uint64_t base, const DirectRange& range, const void* key)
        {
            const uint64_t length = span(range);
            if (!base || !length)
                return;
            auto& places = _bySize[std::bit_width(length)];
            const auto [place, end] = places.equal_range(base + range.offset);
            places.erase(std::find_if(place, end, [&](const auto& one) { return one.second == key; }));
        }
        void near(uint64_t base, const DirectRange& range, auto&& each) const
        {
            const uint64_t length = span(range), start = base + range.offset;
            if (!base || !length)
                return;
            const uint64_t last = start + std::min(length - 1, UINT64_MAX - start);
            for (unsigned size = 1; size < _bySize.size(); ++size) {
                const uint64_t before = UINT64_MAX >> (64 - size);   // the longest of this size, less one
                for (auto place = _bySize[size].lower_bound(start - std::min(start, before));
                     place != _bySize[size].end() && place->first <= last; ++place)
                    each(place->second);
            }
        }

    private:
        static uint64_t span(const DirectRange& range)
        {
            uint64_t slices, all;
            return !range.length ? 0 : __builtin_mul_overflow(range.stride, std::max<uint64_t>(1, range.layers) - 1, &slices) ||
                                       __builtin_add_overflow(slices, range.length, &all) ? UINT64_MAX : all;
        }
        std::array<std::multimap<uint64_t, const void*>, 65> _bySize;
    };

    static void drop(auto& map, auto key, auto emptied)
    {
        if (const auto found = map.find(key); emptied(found->second))
            map.erase(found);
    }
    void take(const void* key, auto wanted, Found& found) const
    {
        const auto& entry = _entries.at(key);
        if (!wanted(key))
            return;
        if (NAMDirectTexture* texture = entry.texture)   // nil: its -dealloc waits for the lock
            found.push_back(texture);
    }

    mutable std::mutex _mutex;
    std::unordered_map<const void*, Entry> _entries;
    std::unordered_map<uint64_t, const void*> _names;   // by ID
    std::unordered_map<IOSurfaceID, std::vector<const void*>> _surfaces;
    Places _gpu, _host;
    std::unordered_map<const void*, std::unordered_set<const void*>> _heaps;
};
static DirectArgumentTextures& directArgumentTextures()
{
    static auto* textures = new DirectArgumentTextures;   // never destroyed: objects outlive the exit handlers
    return *textures;
}
static void directForgetArgumentTexture(NAMDirectTexture* texture)
{
    directArgumentTextures().remove((__bridge const void*)texture);
}
static MTLResourceID directArgumentID(NAMDirectTexture* texture)
{
    if (!texture->_hasArgumentID.load(std::memory_order_acquire)) {
        directArgumentTextures().add(texture);
        texture->_hasArgumentID.store(true, std::memory_order_release);
    }
    return {[texture argumentID]};
}

// Unlike resources, samplers have no useResource call: every live one that has an ID is in the table. The registration
// is weak, so that obtaining an ID never extends the object's lifetime. The table is made again when another sampler
// takes an ID: only then can an ID in it have lost its slot.
struct DirectSamplerTable {
    std::vector<native::ArgumentResources::State> kernels;
    decltype(render::IndirectResources::samplers) draws;
};
struct DirectArgumentSamplers {
    std::mutex mutex;
    NSHashTable<NAMDirectSampler*>* live = [NSHashTable weakObjectsHashTable];
    std::shared_ptr<const DirectSamplerTable> table;
};
static DirectArgumentSamplers& directArgumentSamplers()
{
    static auto* samplers = new DirectArgumentSamplers;   // never destroyed: objects outlive the exit handlers
    return *samplers;
}
static native::Sampler directArgumentSampler(MTLSamplerDescriptor* desc);
static std::shared_ptr<const DirectSamplerTable> directSamplerTable()
{
    auto& samplers = directArgumentSamplers();
    std::lock_guard lock(samplers.mutex);
    if (!samplers.table) {
        auto table = std::make_shared<DirectSamplerTable>();
        for (NAMDirectSampler* one in samplers.live.allObjects) {
            const auto sampler = directArgumentSampler(one.descriptor);
            const auto word = native::sampler_word(sampler);
            table->kernels.push_back({[one argumentID], sampler});
            // A cubic heap sampler: the engine follows it with its linear twin, which the shader
            // takes where the image it samples is not a cubic view (decided per sampled pair).
            table->draws.push_back({[one argumentID],
                tex::sampler_slot(tex::pack_sampler(word, false, &sampler, true)), word});
        }
        samplers.table = std::move(table);
    }
    return samplers.table;
}

@implementation NAMDirectSampler (ArgumentBuffers)
- (MTLResourceID)gpuResourceID
{
    auto& samplers = directArgumentSamplers();
    std::lock_guard lock(samplers.mutex);
    if (![samplers.live containsObject:self]) {
        [samplers.live addObject:self];
        samplers.table = nullptr;
    }
    return {[self argumentID]};
}
@end
@implementation NAMDirectTexture (ArgumentBuffers)
- (MTLResourceID)gpuResourceID { return directArgumentID(self); }
@end
@implementation NAMDirectComputePipeline (ArgumentBuffers)
- (MTLResourceID)gpuResourceID { return directPipelineID(self); }
@end
@implementation NAMDirectRenderPipeline (ArgumentBuffers)
- (MTLResourceID)gpuResourceID { return directPipelineID(self); }
@end

static native::Buffer directResidentHeap(id<MTLHeap> heap);

static native::Sampler directArgumentSampler(MTLSamplerDescriptor* desc)
{
    auto reduction = native::SamplerReduction::weighted_average;
    if (@available(macOS 26.0, iOS 26.0, *))
        reduction = native::SamplerReduction(desc.reductionMode);
    return {
        .min_filter = native::SamplerFilter(desc.minFilter),
        .mag_filter = native::SamplerFilter(desc.magFilter),
        .address_s = native::SamplerAddress(desc.sAddressMode),
        .address_t = native::SamplerAddress(desc.tAddressMode),
        .normalized_coordinates = bool(desc.normalizedCoordinates),
        .border_color = native::SamplerBorderColor(desc.borderColor),
        .compare = native::SamplerCompare(desc.compareFunction),
        .reduction = reduction,
        .mip_filter = native::SamplerMipFilter(desc.mipFilter),
        .min_lod = desc.lodMinClamp,
        .max_lod = desc.lodMaxClamp,
        .address_r = native::SamplerAddress(desc.rAddressMode),
        .max_anisotropy = u32(desc.maxAnisotropy),
    };
}

static DirectRange directHeapRange(id heap);   // none for another object
static DirectRange directAllocationRange(id allocation)
{
    return [allocation isKindOfClass:NAMDirectResource.class] ? [(NAMDirectResource*)allocation directRange]
        : directHeapRange(allocation);
}
// The textures `declared` names, in the order of their IDs, so that equal sets make equal tables (HandleTables).
static std::vector<std::pair<uint64_t, NAMDirectTexture*>> directNamedTextures(NSSet* declared)
{
    std::vector<std::pair<uint64_t, NAMDirectTexture*>> result;
    for (id object in declared)
        if ([object isKindOfClass:NAMDirectTexture.class])
            result.emplace_back([object argumentID], object);   // the application may take the ID until the commit
    std::ranges::sort(result, {}, &decltype(result)::value_type::first);
    return result;
}

// Whether the lookup has another texture of the same heap or of the same buffer: Metal reaches this one then too
// (measured on an M5), the driver only the part of the allocation that was declared.
static bool directSiblingFound(NAMDirectTexture* texture, auto found)
{
    DirectArgumentTextures::Found siblings;
    if (id<MTLHeap> heap = texture.heap)
        directArgumentTextures().inHeap(heap, [](auto...) { return true; }, siblings);
    else if (id<MTLBuffer> buffer = texture.buffer)
        directArgumentTextures().sharing(directAllocationRange(buffer), [](auto...) { return true; }, siblings);
    return std::ranges::any_of(siblings, [&](NAMDirectTexture* one) {
        return one.heap == texture.heap && one.buffer == texture.buffer && found([one argumentID]);
    });
}

// PFR1 comment, indexed by the original encoder even when observed after "end".
// Only a live object's capture-local number may leave the process. Neither an
// argument word nor an address is a recorder ID. Zero means no identity.
struct DirectLookupRecord {
    uint32_t encoder;
    char stage;

    void note(const char* state, uint32_t slot = UINT32_MAX, uint64_t offset = 0,
              NAMDirectTexture* texture = nil) const noexcept
    {
        if (!encoder)
            return;
        directrecord::Recorder::shared().with([&](directrecord::Recorder& r) {
            if (r.currentEncoderUnlocked(encoder))
                r.lineUnlocked("# lookup %u %c %u %llu %u %s", encoder, stage, slot,
                               (unsigned long long)offset, r.refUnlocked(texture), state);
        });
    }
};

// Inspect candidate handles, never shader execution. A table hit says reachable only.
// A pointer can index complete records beyond the first. Keep the existing diagnostic
// work bound across those extra records, without displacing any fixed fields.
static void directCountUnreachable(const DirectArgumentHandles& handles, auto bound, auto found,
                                   std::atomic<uint64_t>& unreachable, DirectLookupRecord record = {})
{
    size_t extra = DirectArgumentHandles::most - handles.places.size();
    bool incomplete = handles.incomplete;
    for (const auto& place : handles.places) {
        const DirectBoundArguments at = bound(place.buffer);
        const std::byte* bytes = at.buffer ? static_cast<const std::byte*>(at.buffer.contents)
                                           : static_cast<const std::byte*>(at.bytes.bytes);
        const uint64_t length = at.buffer ? at.buffer.length : at.bytes.length;
        if (!bytes || at.offset > length || place.offset > length - at.offset ||
            length - at.offset - place.offset < sizeof(uint64_t)) {
            directCount(gDirectReach.unread);
            record.note("unread", place.buffer, place.offset);
            continue;
        }
        const uint64_t records = place.stride ? (length - at.offset) / place.stride : 1;
        if (!records) {
            directCount(gDirectReach.unread);
            record.note("unread", place.buffer, place.offset);
            continue;
        }
        if (place.stride && (length - at.offset) % place.stride)
            incomplete = true;   // trailing bytes cannot prove another complete record
        const size_t more = std::min<uint64_t>(records - 1, extra);
        extra -= more;
        incomplete |= more < records - 1;
        for (size_t i = 0; i <= more; ++i) {
            uint64_t id;
            const uint64_t offset = i * place.stride + place.offset;
            piano::a830::copy_from_mapped(&id, bytes + at.offset + offset, sizeof(id));
            if (id && found(id)) {
                if (record.encoder)
                    record.note("reachable", place.buffer, offset, directArgumentTextures().named(id));
                continue;
            }
            NAMDirectTexture* texture = id ? directArgumentTextures().named(id) : nil;
            // Beyond the first record the view can include unrelated padding.
            // Without a live ID we cannot attribute those bytes to a texture.
            if (i && !texture) {
                directCount(gDirectReach.unread);
                record.note("unread", place.buffer, offset);
            } else if (!id) {
                directCount(gDirectReach.empty);
                record.note("empty", place.buffer, offset);
            } else {
                directCount(unreachable);
                record.note("unreachable", place.buffer, offset, texture);
                if (texture && [texture directRange].surface)
                    directCount(gDirectReach.unreachableSurface);
                if (texture && directSiblingFound(texture, found))
                    directCount(gDirectReach.unreachableSibling);
            }
        }
    }
    if (const uint64_t skipped = handles.pointers + incomplete) {
        gDirectReach.unread.fetch_add(skipped, std::memory_order_relaxed);
        record.note("unread");
    }
}

static void directCountKernelLookups(const DirectKernelLookups& kernel)
{
    directCountUnreachable(*kernel.handles, [&](uint32_t index) {
        const auto found = std::ranges::find(kernel.buffers, index, &DirectKernelLookups::Bound::index);
        return found == kernel.buffers.end() ? DirectBoundArguments{} : found->at;
    }, [&](uint64_t id) {
        return kernel.found && std::ranges::binary_search(kernel.found->images, id, {}, &native::ArgumentResources::Image::id);
    }, gDirectReach.unreachableKernel, {kernel.recordId, 'k'});
}

// Adds a texture to what dispatch `index` of `encoder` finds. False when that is a copy or a companion, which is of this
// dispatch or this encoder: only the texture's own memory is the same for every other.
static bool directAddImage(NAMDirectEncoder* encoder, native::ArgumentResources& found, NAMDirectTexture* texture,
                           native::Engine& engine, std::vector<DirectTextureUpload>& uploads, size_t index)
{
    // A resident texture compute cannot address (no storage, no Direct format) leaves its ID out: a lookup falls to
    // the neutral zero image, as for an unbound texture, instead of failing every dispatch that declares its heap.
    if (!texture->backing || !directFormat(texture.pixelFormat))
        return true;
    std::optional<render::Blit> upload;
    bool writable = false;
    auto* bound = directKernelTexture(encoder, texture, directShaderWritesCoded(texture));
    found.images.push_back({[texture argumentID], [bound computeTexture:engine upload:upload writable:writable],
                            piano_argument_texture_flags(u32(bound.pixelFormat))});
    const bool own = bound == texture && !upload && !texture->layout->needs_linear_repack();
    if (upload)
        uploads.push_back({index, std::move(*upload)});
    return own;
}
// The tables a pipeline looks handles up in, one bit each: textures, samplers, function tables.
static unsigned directArgumentTables(const native::Pipeline& pipeline)
{
    return pipeline.uses_argument_table(0) | pipeline.uses_argument_table(1) << 1 | pipeline.uses_argument_table(2) << 2;
}
static void directSortImages(native::ArgumentResources& found)
{
    std::ranges::sort(found.images, {}, &native::ArgumentResources::Image::id);
    const auto twice = std::ranges::unique(found.images, {}, &native::ArgumentResources::Image::id);
    found.images.erase(twice.begin(), twice.end());
}

// What a dispatch finds through argument buffers: what the encoder names, and for a replay, after the commit, also what
// the commit found reachable. The commit adds that to a recorded dispatch (DirectResidency.inc). Dispatches with the same
// declarations before them share one, unless a texture is staged for each of them.
static std::shared_ptr<native::ArgumentResources> directArgumentResources(NAMDirectEncoder* encoder,
    const native::Pipeline& pipeline, NSSet* residency, const std::vector<NAMDirectTexture*>& reached,
    native::Engine& engine, std::vector<DirectTextureUpload>& uploads, size_t dispatchIndex)
{
    const unsigned tables = directArgumentTables(pipeline);
    if (!(tables & 3) && !residency.count)
        return nullptr;
    auto* once = directDeclaredOnce((id<NAMDirectDeclaredUses>)encoder);
    if (NSSet* declared = [(id<NAMDirectDeclaredUses>)encoder declared]; once->looked != declared) {
        once->looked = declared;
        once->shared = {};
    }
    const auto samplers = tables & 2 ? directSamplerTable() : nullptr;
    auto& shared = once->shared[tables];
    if (auto args = shared.found.lock(); args && shared.samplers == samplers)
        return args;
    auto args = std::make_shared<native::ArgumentResources>();
    for (id object in residency) {
        if ([object isKindOfClass:NAMDirectBuffer.class])
            args->buffers.push_back([(NAMDirectBuffer*)object computeBinding]);
        else if ([object isKindOfClass:NAMDirectIndirectCommandBuffer.class])
            args->records.push_back({[object recordsAddress], [[object directCommandStorage] computeBinding]});
        else if ([object isKindOfClass:NAMDirectTable.class] && tables & 4) {
            auto* table = (NAMDirectTable*)object;
            // Borrowed render slices expose a GPU address only. Keep the actual
            // shared CPU mapping alive until the batch captures the table.
            auto* buffer = (NAMDirectBuffer*)table.storage;
            args->tables.push_back({[table argumentID],
                {buffer->backing, static_cast<const std::byte*>(buffer.contents)}, buffer.length});
        } else if (directIsHeap(object))
            args->buffers.push_back(directResidentHeap(object));
    }
    bool own = true;
    if (tables & 1) {
        for (const auto& [name, texture] : directNamedTextures(residency))
            own &= directAddImage(encoder, *args, texture, engine, uploads, dispatchIndex);
        for (NAMDirectTexture* texture : reached)
            own &= directAddImage(encoder, *args, texture, engine, uploads, dispatchIndex);
        if (!reached.empty())
            directSortImages(*args);
    }
    if (samplers)
        args->samplers = samplers->kernels;
    if (own)
        shared = {args, samplers};
    return args;
}

// Converts the coded textures that the indirect commands of `encoder` find by name.
static void directConvertNamed(NAMDirectEncoder* encoder, NSSet* residency)
{
    @autoreleasepool {
        for (const auto& [name, texture] : directNamedTextures(residency))
            if (texture->backing)
                directKernelTexture(encoder, texture, directShaderWritesCoded(texture));
    }
}

// Residency is additive within one render encoder. Keep the declarations
// alongside the recorded commands. The render pass takes its own references
// before submitting the draw list, including any heap-backed image views.
static render::BufferView directRenderResidentHeap(id<MTLHeap> heap);
// Most passes declare nothing: the sets are made by the first declaration.
static NSArray<NSMutableSet*>* directDeclaredResources(NAMDirectRenderEncoder* encoder)
{
    NSArray<NSMutableSet*>* declared = objc_getAssociatedObject(encoder, &directStageResources);
    if (!declared) {
        declared = @[[NSMutableSet set], [NSMutableSet set]];
        objc_setAssociatedObject(encoder, &directStageResources, declared, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        [encoder declareArgumentResources:declared];
    }
    return declared;
}

// The replay of the pass's Resources entry: the sets the commit completed (DirectResidency.inc), nil when the pass
// declared nothing and takes no texture from an argument buffer (then only the samplers are passed on).
static void directReplayArgumentResources(piano_render_encoder* pass, NSArray<NSMutableSet*>* declared,
                                          DirectRenderDiagState& diag)
{
    const auto samplers = directSamplerTable();
    if (samplers->draws.empty() && !declared[0].count && !declared[1].count)
        return;
    std::unordered_map<const void*, render::SampledTexture> stagedImages;
    bool any = false;
    for (unsigned stage = 0; stage < 2; ++stage) {
        NSSet* residency = declared[stage];
        if (stage && [residency isEqualToSet:declared[0]]) {
            // useResource:usage: declares for both stages.
            diag.lookups[1] = diag.lookups[0];
            if (any)
                render::set_indirect_resources(pass, 1, diag.lookups[1]);
            continue;
        }
        auto args = std::make_shared<render::IndirectResources>();
        for (id object in residency) {
            if ([object isKindOfClass:NAMDirectBuffer.class])
                args->buffers.push_back([(NAMDirectBuffer*)object viewAt:0 length:0]);
            else if ([object isKindOfClass:NAMDirectIndirectCommandBuffer.class])
                args->records.push_back({[object recordsAddress], [[object directCommandStorage] viewAt:0 length:0]});
            else if (directIsHeap(object))
                args->buffers.push_back(directRenderResidentHeap(object));
        }
        for (auto [name, texture] : directNamedTextures(residency)) {
            // No storage to point at: leave its ID out, so the shader's lookup falls to
            // the neutral zero image, as for an unbound texture.
            if (!texture->layout || !texture->backing)
                continue;
            // The declaration of a video or PVRTC texture or of its heap has decoded it into its companion.
            if (directReadsCompanion(texture)) {
                @synchronized(texture) { texture = texture->_companion ? texture->_companion->sampled : nil; }
                if (!texture)
                    continue;
            }
            const void* key = (__bridge const void*)texture;
            auto staged = stagedImages.find(key);
            if (staged == stagedImages.end()) {
                auto& renderer = render::unwrap(gDirectDeviceState->backend->render);
                auto bo = render::unwrap(texture->backing.get());
                const auto length = texture.buffer
                    ? std::min<uint64_t>(texture.buffer.length, bo.size())
                    : bo.size();
                render::SampledTexture sampled{{std::move(bo), 0, length}, *texture->layout, {}};
                if (sampled.layout.needs_linear_repack()) {
                    auto padded = directLinearSamplingLayout(sampled.layout).subview(
                        sampled.layout.spec().format, {
                            .type = sampled.layout.spec().type,
                            .min_lod_clamp = sampled.layout.min_lod_clamp(),
                            .swizzle = sampled.layout.swizzle(),
                        });
                    if (directRenderRepackBatch) {
                        auto it = directRenderRepackBatch->staged.find(key);
                        if (it == directRenderRepackBatch->staged.end()) {
                            auto stagedShadow = allocateMetal(padded.size_bytes());
                            directRenderRepackBatch->uploads.push_back(
                                directLinearUpload(sampled.layout, sampled.storage.buffer,
                                                   padded, render::unwrap(stagedShadow.get())));
                            it = directRenderRepackBatch->staged.emplace(key, DirectRenderRepack{
                                std::move(stagedShadow), padded.mips().front().row_pitch, padded.size_bytes()}).first;
                        }
                        sampled.storage = {render::unwrap(it->second.shadow.get())};
                    } else {
                        auto shadow = renderer.allocate(padded.size_bytes());
                        renderer.blit(directLinearUpload(sampled.layout, sampled.storage.buffer, padded, shadow), "arg-repack");
                        sampled.storage = {std::move(shadow)};
                    }
                    sampled.layout = std::move(padded);
                } else if (auto upload = renderer.stage_a8(sampled)) {
                    if (directRenderRepackBatch)
                        directRenderRepackBatch->uploads.push_back(std::move(*upload));
                    else
                        renderer.blit(*upload, "arg-a8");
                }
                staged = stagedImages.emplace(key, std::move(sampled)).first;
            }
            args->images.push_back({name, staged->second,
                piano_argument_texture_flags(u32(texture.pixelFormat))});
        }
        args->samplers = samplers->draws;
        diag.lookups[stage] = args;
        any = !args->buffers.empty() || !args->records.empty() || !args->images.empty() || !args->samplers.empty();
        if (any)
            render::set_indirect_resources(pass, stage, std::move(args));
    }
}

// Before a draw of the replay: the handles its stages take from their buffers, once per state of pipeline and buffers.
static void directCountDrawLookups(DirectRenderDiagState& diag)
{
    for (unsigned stage = 0; stage < 2; ++stage) {
        const auto& handles = diag.pipeline->argumentHandles[stage];
        if (!std::exchange(diag.uncounted[stage], false) || !handles)
            continue;
        directCountUnreachable(*handles, [&](uint32_t index) -> DirectBoundArguments {
            const auto* entry = static_cast<const DirectBufferEntry*>(diag.buffers[stage].at(index));
            return entry ? DirectBoundArguments{entry->buffer, nil, entry->offset} : DirectBoundArguments{};
        }, [&](uint64_t id) {
            const auto& lookups = diag.lookups[stage];
            return lookups && std::ranges::binary_search(lookups->images, id, {}, &render::IndirectResources::Image::id);
        }, gDirectReach.unreachableDraw, {diag.recordId, stage ? 'f' : 'v'});
    }
}

@interface NAMDirectRenderEncoder (ArgumentBuffers)
- (void)declareIndirect:(id)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages;
@end

@implementation NAMDirectRenderEncoder (ArgumentBuffers)
- (void)declareIndirect:(id)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages
{
    if (!resource)
        return;
    if ([resource device] != self.device) {
        [self fail:@"foreign Direct indirect render resource"];
        return;
    }
    // The shaders reach a declared resource through argument buffers, and the replay may stage a
    // repacked or A8 copy of a declared texture before the draws. Storage shared with an attachment
    // (the same GPU range, host pages or IOSurface; a heap covers every texture placed in it) ends
    // the previous pass before this replay instead of continuing it (DirectRenderLink::readsAttachment).
    const DirectRange range = [resource isKindOfClass:NAMDirectResource.class]
        ? [(NAMDirectResource*)resource directRange]
        : directHeapRange(resource);
    // The textures of a sparse heap lie outside it.
    readsAttachment = readsAttachment || directOverlapsAny(attachmentRanges, range) ||
                      (directIsHeap(resource) && ((id<MTLHeap>)resource).type == MTLHeapTypeSparse);
    NSArray<NSMutableSet*>* declared = directDeclaredResources(self);
    if (stages & MTLRenderStageVertex) [declared[0] addObject:resource];
    if (stages & MTLRenderStageFragment) [declared[1] addObject:resource];
    [self.commandBuffer retainResource:resource usage:usage];
    if ([resource isKindOfClass:NAMDirectTexture.class] && directReadsCompanion((NAMDirectTexture*)resource)) {
        try {
            [self.commandBuffer retainResource:directShaderTexture(self, resource, usage & MTLResourceUsageWrite) usage:MTLResourceUsageRead];
        } catch (const std::exception& error) {
            [self fail:@(error.what())];
        }
    }
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages
{
    if (_recordId && resource)
        directRecordOp(_recordId, "use", {directRecObject(resource), directRecValue(usage)});
    if (stages & MTLRenderStageTile)
        directTileResource(self, resource, usage, false);
    if (stages & (MTLRenderStageObject | MTLRenderStageMesh))
        directMeshResource(self, resource, usage, false, stages);
    [self declareIndirect:resource usage:usage stages:stages];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{ [self useResource:resource usage:usage stages:MTLRenderStageVertex | MTLRenderStageFragment]; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained[])resources count:(NSUInteger)count
               usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages
{
    for (NSUInteger i = 0; i < count; ++i)
        [self useResource:resources[i] usage:usage stages:stages];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained[])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage
{ [self useResources:resources count:count usage:usage stages:MTLRenderStageVertex | MTLRenderStageFragment]; }
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages
{
    if (_recordId && heap)
        directRecordOp(_recordId, "useheap", {directRecObject(heap)});
    if (stages & MTLRenderStageTile)
        directTileResource(self, heap, MTLResourceUsageWrite, true);
    if (stages & (MTLRenderStageObject | MTLRenderStageMesh))
        directMeshResource(self, heap, MTLResourceUsageWrite, true, stages);
    [self declareIndirect:heap usage:MTLResourceUsageWrite stages:stages];
}
- (void)useHeap:(id<MTLHeap>)heap
{ [self useHeap:heap stages:MTLRenderStageVertex | MTLRenderStageFragment]; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])heaps count:(NSUInteger)count stages:(MTLRenderStages)stages
{
    for (NSUInteger i = 0; i < count; ++i)
        [self useHeap:heaps[i] stages:stages];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])heaps count:(NSUInteger)count
{ [self useHeaps:heaps count:count stages:MTLRenderStageVertex | MTLRenderStageFragment]; }
@end
