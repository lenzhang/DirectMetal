/* SPDX-License-Identifier: MIT */
// OpenCL on the Direct device.
//
// Apple's OpenCL is its OpenGL renderer (AppleMetalOpenGLRenderer) over Metal, as OpenGL is. For a program it sends the
// device, in this order (recorded with Apple's own driver, macOS 27.2.1):
//   newLibraryWithSource: with OpenCL C and the source language 1           directOpenCLArguments, DirectDynamicLibrary.inc
//   reflectionWithOptions: of each kernel, for the arguments as written      here
//   newFunctionWithPluginData:bitcodeType: 2, the kernel as Metal runs it    here, DirectGLCoreIR.inc, DirectGLConvert.inc
//   a compute pipeline, whose reflection carries the generator's return data DirectReflection.inc
// The last list tells the renderer where it finds each argument: its own three buffers come first.
//
// The compiler writes what an argument is into the AIR. The AIR reader of the pipelines does not know a kernel in this
// state (an argument by value is "air.constant" there), so this reads the description itself.

// What the renderer asks of a buffer argument's type besides the types of Metal's interface.
@interface NAMDirectKernelPointerType : NAMDirectPointerType {
@public
    BOOL _constantBuffer;
}
@end
@implementation NAMDirectKernelPointerType
- (BOOL)isConstantBuffer { return _constantBuffer; }
@end

@interface NAMDirectKernelReflection : NSObject
@property(nonatomic, copy) NSArray<MTLArgument*>* arguments;
@end
@implementation NAMDirectKernelReflection
- (NSArray*)bindings { return _arguments; }
@end

namespace directVisible {

// MTLArgumentType of an argument by value, which only OpenCL kernels have.
constexpr uint32_t argumentByValue = 22;

// "float4" and the like. Vectors of 8 and 16 have their numbers behind all the others. Anything else has none.
static MTLDataType namedType(const std::string& name)
{
    static constexpr struct { const char* name; unsigned first, wide; } scalars[] = {
        {"float", 3, 93}, {"half", 16, 95}, {"int", 29, 97}, {"uint", 33, 99}, {"short", 37, 101}, {"ushort", 41, 103},
        {"char", 45, 105}, {"uchar", 49, 107}, {"long", 81, 109}, {"ulong", 85, 111}};
    const size_t digits = name.find_first_of("0123456789");
    const std::string base = name.substr(0, digits), count = digits == std::string::npos ? "1" : name.substr(digits);
    for (const auto& scalar : scalars) {
        if (base != scalar.name)
            continue;
        if (count.size() == 1 && count[0] >= '1' && count[0] <= '4')
            return MTLDataType(scalar.first + unsigned(count[0] - '1'));
        return count == "8" ? MTLDataType(scalar.wide) : count == "16" ? MTLDataType(scalar.wide + 1) : MTLDataTypeNone;
    }
    return MTLDataTypeNone;
}

static bool imageType(const std::string& name, MTLTextureType& type, bool& depth)
{
    static constexpr struct { const char* name; MTLTextureType type; bool depth; } images[] = {
        {"texture1d", MTLTextureType1D, false}, {"texture1d_array", MTLTextureType1DArray, false},
        {"texture2d", MTLTextureType2D, false}, {"texture2d_array", MTLTextureType2DArray, false},
        {"texture2d_ms", MTLTextureType2DMultisample, false}, {"texture2d_ms_array", MTLTextureType2DMultisampleArray, false},
        {"texture3d", MTLTextureType3D, false}, {"texture_buffer", MTLTextureTypeTextureBuffer, false},
        {"depth2d", MTLTextureType2D, true}, {"depth2d_array", MTLTextureType2DArray, true},
        {"depth2d_ms", MTLTextureType2DMultisample, true}, {"depth2d_ms_array", MTLTextureType2DMultisampleArray, true}};
    const std::string base = name.substr(0, name.find('<'));
    for (const auto& image : images) {
        if (base == image.name) {
            type = image.type;
            depth = image.depth;
            return true;
        }
    }
    return false;
}

// One argument: {index, "air.buffer", "air.location_index", slot, count, access, key, value, ...}. nil for what a
// kernel is given that is no argument, as its thread's position. False if it is of no kind known here.
static bool kernelArgument(const Module& m, const MD& node, NAMDirectVisibleArgument* __strong& out)
{
    out = nil;
    const std::string kind = text(m, node, 1);
    if (text(m, node, 2) != "air.location_index")
        return kind != "air.buffer" && kind != "air.constant" && kind != "air.texture" && kind != "air.sampler";
    auto* argument = [NAMDirectVisibleArgument new];
    auto& binding = argument->binding;
    binding = {.index = uint32_t(integer(m, node, 3)), .used = true, .argument = true};
    std::string typeName;
    int64_t space = 0;
    bool record = false;
    for (size_t i = 5; i < node.ops.size(); ++i) {
        const std::string key = text(m, node, i);
        if (key == "air.read" || key == "air.sample")
            binding.access = uint32_t(MTLBindingAccessReadOnly);
        else if (key == "air.read_write")
            binding.access = uint32_t(MTLBindingAccessReadWrite);
        else if (key == "air.write")
            binding.access = uint32_t(MTLBindingAccessWriteOnly);
        else if (key == "air.arg_unused")
            binding.used = false;
        else if (key == "air.address_space")
            space = integer(m, node, ++i);
        else if (key == "air.arg_type_size")
            binding.data_size = uint64_t(integer(m, node, ++i));
        else if (key == "air.arg_type_align_size")
            binding.alignment = uint64_t(integer(m, node, ++i));
        else if (key == "air.arg_type_name")
            typeName = text(m, node, ++i);
        else if (key == "air.arg_name")
            argument->argumentName = [NSString stringWithUTF8String:text(m, node, ++i).c_str()];
        else if (key == "air.struct_type_info") {
            record = true;
            ++i;
        }
    }
    if (kind == "air.sampler") {
        binding.type = MTLBindingTypeSampler;
    } else if (kind == "air.texture") {
        MTLTextureType type;
        if (!imageType(typeName, type, binding.depth))
            return false;
        binding.type = MTLBindingTypeTexture;
        binding.texture_type = uint32_t(type);
        auto* reference = [NAMDirectTextureReferenceType new];
        reference->_textureType = type;
        reference->_access = MTLBindingAccess(binding.access);
        reference->_depthTexture = binding.depth;
        argument->_typeDescription = reference;
    } else if (kind == "air.buffer" || kind == "air.constant") {
        binding.type = kind == "air.constant" ? argumentByValue
            : space == 3 ? uint32_t(MTLBindingTypeThreadgroupMemory) : uint32_t(MTLBindingTypeBuffer);
        binding.data_type = uint32_t(record ? MTLDataTypeStruct : namedType(typeName));
        auto* pointer = [NAMDirectKernelPointerType new];
        pointer->_elementType = MTLDataType(binding.data_type);
        pointer->_access = MTLBindingAccess(binding.access);
        pointer->_alignment = binding.alignment;
        pointer->_dataSize = binding.data_size;
        pointer->_constantBuffer = kind == "air.buffer" && space == 2;
        argument->_typeDescription = pointer;
    } else {
        return false;
    }
    out = argument;
    return true;
}

// The arguments of a kernel as its source has them, nil if there is one that is not described here.
static NSArray<MTLArgument*>* kernelArguments(NAMDirectFunction* function)
{
    Module m;
    const MD* kernel = entry(m, function, "air.kernel");
    const MD* inputs = kernel ? operand(m, *kernel, 2) : nullptr;
    if (!inputs)
        return nil;
    NSMutableArray* arguments = [NSMutableArray array];
    for (size_t i = 0; i < inputs->ops.size(); ++i) {
        const MD* node = operand(m, *inputs, i);
        NAMDirectVisibleArgument* argument = nil;
        if (!node || !kernelArgument(m, *node, argument))
            return nil;
        if (argument)
            [arguments addObject:argument];
    }
    return arguments;
}

} // namespace directVisible

@implementation NAMDirectFunction (NAMDirectOpenCL)
// The renderer's question. Metal's own reflection of a function is its library's (reflectionForFunctionWithName:).
- (id)reflectionWithOptions:(NSUInteger)options
{
    (void)options;
    NSArray* arguments = self.functionType == MTLFunctionTypeKernel ? directVisible::kernelArguments(self) : nil;
    if (!arguments)
        return nil;
    directRegisterReflectionProtocols();
    auto* reflection = [NAMDirectKernelReflection new];
    reflection.arguments = arguments;
    return reflection;
}
- (id<MTLFunction>)newFunctionWithPluginData:(NSData*)data bitcodeType:(NSUInteger)kind
{
    if (kind != 2 || self.functionType != MTLFunctionTypeKernel || ![data isKindOfClass:NSData.class] || !data.length ||
        data.length > directGLLimit)
        return directGLRefuse("newFunctionWithPluginData", "invalid renderer variant");
    NSData* air = directFunctionBitcode(self);
    if (!air.length)
        return directGLRefuse("newFunctionWithPluginData", "the kernel has no AIR");
    return directGLFunction(self.device, air, nil, MTLFunctionTypeKernel, [data copy], "newFunctionWithPluginData",
                            self.entryName ?: self.name);
}
@end
