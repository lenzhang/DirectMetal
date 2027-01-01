/* SPDX-License-Identifier: MIT */

// Apple's own OpenCL on the Direct device (W-549). On a tablet clBuildProgram answered -11 and the log
// "module 'monolithic_metal' requires feature 'metal'": the device compiled OpenCL C as Metal source.
//   A. The arguments of a kernel as the renderer reads them, each answer beside that of Apple's driver on this Mac.
//   B. OpenCL.framework builds programs, makes kernels and runs them: a buffer, an image, local memory as an argument and
//      as a variable with a barrier, printf, calls of functions that are not to be inlined, and a program from its binary.
//      The host runs no shader: what it computes is for the tablet (tooling/native/piano-opencl-check of UniXNU-piano).
//   C. A program that is wrong gets the compiler's message in its build log.
#define CL_SILENCE_DEPRECATION 1
#import <OpenCL/opencl.h>

namespace dm261Fixture {

NSString* const kinds =
    @"typedef struct { float a; int b; float4 c; } Item;\n"
     "typedef enum { A, B } En; typedef union { int a; float b; } Un;\n"
     "kernel void buffers(global float* out, global const uint* in, constant float* c, constant Item* ci, float4 v,"
     " local uint* l, global Item* items, Item one, char b, float3 f3, global const float3* p3, ulong u, int unused,"
     " global void* any, global volatile int* vol, global int* restrict wr, global float8* f8, uint16 u16, global half* h,"
     " global En* en, En ev, global Un* un, global int (*arr)[4], local float4* l4, global size_t* z) {\n"
     " out[0] = in[0] + c[0] + v.x + l[0] + one.a + b + f3.x + p3[0].x + u + items[0].a + ci[0].a; vol[0] = 1; wr[0] = 2; }\n"
     "kernel void images(read_only image2d_t i2, write_only image2d_t w2, sampler_t s, read_only image3d_t i3,"
     " read_only image2d_array_t ia, read_only image1d_t i1, read_only image1d_array_t i1a, read_only image1d_buffer_t ib,"
     " read_only image2d_depth_t d, read_only image2d_array_depth_t da, global float4* out) {\n"
     " out[0] = read_imagef(i2, s, (float2)(0.5f)); write_imagef(w2, (int2)(0), out[1]); }\n";

long number(id object, const char* name)
{
    const SEL selector = sel_registerName(name);
    return [object respondsToSelector:selector] ? ((long (*)(id, SEL))objc_msgSend)(object, selector) : -1;
}
long flag(id object, const char* name)
{
    const SEL selector = sel_registerName(name);
    return [object respondsToSelector:selector] ? ((BOOL (*)(id, SEL))objc_msgSend)(object, selector) != NO : -1;
}

id<MTLLibrary> library(id<MTLDevice> device, NSString* source, NSError** error)
{
    auto* options = [MTLCompileOptions new];
    ((void (*)(id, SEL, NSInteger))objc_msgSend)(options, sel_registerName("setSourceLanguage:"), 1);
    ((void (*)(id, SEL, id))objc_msgSend)(options, sel_registerName("setAdditionalCompilerArguments:"),
                                          @"-cl-std=CL1.2 -D__IMAGE_SUPPORT__ -Dcl_khr_depth_images");
    return [device newLibraryWithSource:source options:options error:error];
}

NSArray<NSString*>* describe(id<MTLDevice> device, NSString* kernel)
{
    NSError* error = nil;
    id<MTLLibrary> built = library(device, kinds, &error);
    if (!built)
        throw std::runtime_error(std::string("dm261 OpenCL source: ") + error.localizedDescription.UTF8String);
    id function = [built newFunctionWithName:[@"__entry_" stringByAppendingString:kernel]];
    require(function, "dm261 no function for a kernel");
    const SEL ask = sel_registerName("reflectionWithOptions:");
    id reflection = ((id (*)(id, SEL, NSUInteger))objc_msgSend)(function, ask, 3);
    auto* lines = [NSMutableArray<NSString*> array];
    for (id argument in [reflection valueForKey:@"arguments"]) {
        const long type = number(argument, "type");
        const bool buffer = type == 0 || type == 22;
        id data = ((id (*)(id, SEL))objc_msgSend)(argument, sel_registerName("dataTypeDescription"));
        const bool pointer = data && number(data, "dataType") == MTLDataTypePointer;
        const bool texture = data && number(data, "dataType") == MTLDataTypeTexture;
        [lines addObject:[NSString stringWithFormat:@"%@: type %ld access %ld index %ld active %ld size %ld align %ld data %ld | "
            "%ld element %ld access %ld align %ld size %ld constant %ld texture %ld",
            [argument name], type, number(argument, "access"), number(argument, "index"), flag(argument, "isActive"),
            buffer ? number(argument, "bufferDataSize") : 0, buffer ? number(argument, "bufferAlignment") : 0,
            buffer ? number(argument, "bufferDataType") : 0, data ? number(data, "dataType") : -1,
            pointer ? number(data, "elementType") : 0, data ? number(data, "access") : 0,
            pointer ? number(data, "alignment") : 0, pointer ? number(data, "dataSize") : 0,
            pointer ? flag(data, "isConstantBuffer") : 0, texture ? number(data, "textureType") : 0]];
    }
    return lines;
}

void sameArguments(id<MTLDevice> device)
{
    id<MTLDevice> apple = MTLCreateSystemDefaultDevice();
    require(apple && apple != device, "dm261 needs Apple's driver beside the Direct device");
    unsigned compared = 0, different = 0;
    for (NSString* kernel in @[@"buffers", @"images"]) {
        NSArray<NSString*>* want = describe(apple, kernel);
        NSArray<NSString*>* have = describe(device, kernel);
        require(want.count > 10 && have.count == want.count, "dm261 the kernels differ in their number of arguments");
        for (NSUInteger i = 0; i < want.count; ++i, ++compared) {
            if (![want[i] isEqual:have[i]]) {
                ++different;
                printf("dm261 argument differs\n  Apple  %s\n  Direct %s\n", want[i].UTF8String, have[i].UTF8String);
            }
        }
    }
    printf("dm261 arguments: %u compared with Apple's driver, %u different\n", compared, different);
    require(!different, "dm261 an argument is not described as Apple's driver describes it");
}

void ok(cl_int status, const std::string& what)
{
    if (status)
        throw std::runtime_error("dm261 " + what + ": OpenCL status " + std::to_string(status));
}

std::string buildLog(cl_program program, cl_device_id device)
{
    std::string log(16384, '\0');
    size_t size = 0;
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log.size(), log.data(), &size);
    log.resize(size ? std::min(size, log.size()) - 1 : 0);
    return log;
}

void run(id<MTLDevice> device)
{
    auto handDevice = symbol<decltype(&::piano_phase3_host_gl_device)>("piano_phase3_host_gl_device");
    auto handed = symbol<decltype(&::piano_phase3_host_gl_device_handed)>("piano_phase3_host_gl_device_handed");
    require(handDevice && handed, "dm261 the host transport lacks the GL device hand-off");
    handDevice((__bridge void*)device);
    setenv("GLR_OVERRIDE_MTL_INDEX", "0", 1);

    cl_platform_id platform = nullptr;
    cl_device_id gpu = nullptr;
    cl_int status = 0;
    ok(clGetPlatformIDs(1, &platform, nullptr), "platform");
    ok(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &gpu, nullptr), "device");
    require(handed() > 0, "dm261 OpenCL did not take the Direct device");
    cl_context context = clCreateContext(nullptr, 1, &gpu, nullptr, nullptr, &status);
    ok(status, "context");
    cl_command_queue queue = clCreateCommandQueue(context, gpu, 0, &status);
    ok(status, "queue");

    std::vector<int> numbers(256, 1);
    cl_mem in = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 1024, numbers.data(), &status);
    ok(status, "buffer");
    cl_mem out = clCreateBuffer(context, CL_MEM_READ_WRITE, 4096, nullptr, &status);
    ok(status, "buffer");
    const cl_image_format format = {CL_RGBA, CL_FLOAT};
    cl_mem source = clCreateImage2D(context, CL_MEM_READ_ONLY, &format, 16, 16, 0, nullptr, &status);
    ok(status, "image");
    cl_mem target = clCreateImage2D(context, CL_MEM_WRITE_ONLY, &format, 16, 16, 0, nullptr, &status);
    ok(status, "image");
    const int seven = 7;
    const float four = 4;
    struct Argument {
        size_t size;
        const void* value;
    };
    const Argument input{sizeof in, &in}, output{sizeof out, &out}, memory{64, nullptr};
    const struct {
        const char* name;
        const char* source;
        std::vector<Argument> arguments;
    } programs[] = {
        {"buffers", "kernel void buffers(global const int* in, global int* out, int m, float f) { int i = get_global_id(0);"
                    " out[i] = mad24(in[i], m, 7) + clamp(i, 2, m) + popcount(i) + convert_int_rtz(sqrt(f) * 2.0f)"
                    " + (int)get_global_offset(0) + (int)get_global_size(0); }",
         {input, output, {sizeof seven, &seven}, {sizeof four, &four}}},
        {"image", "constant sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;"
                  "kernel void image(read_only image2d_t a, write_only image2d_t b, global float* out) {"
                  " int2 p = (int2)(get_global_id(0) % 16, get_global_id(0) / 16); float4 v = read_imagef(a, s, p);"
                  " write_imagef(b, p, v * 2.0f + get_image_width(a)); vstore4(v, get_global_id(0), out); }",
         {{sizeof source, &source}, {sizeof target, &target}, output}},
        {"group_argument", "kernel void group_argument(global const int* in, global int* out, local int* t) {"
                           " int l = get_local_id(0); t[l] = in[get_global_id(0)]; barrier(CLK_LOCAL_MEM_FENCE);"
                           " out[get_global_id(0)] = t[get_local_size(0) - 1 - l]; }", {input, output, memory}},
        {"group_variable", "kernel void group_variable(global const int* in, global int* out) { local int t[16];"
                           " int l = get_local_id(0); t[l] = in[get_global_id(0)]; barrier(CLK_LOCAL_MEM_FENCE);"
                           " out[get_global_id(0)] = t[get_local_size(0) - 1 - l]; }", {input, output}},
        {"prints", "kernel void prints(global int* out) { printf(\"%d\\n\", (int)get_global_id(0)); out[0] = 1; }", {output}},
        {"calls", "__attribute__((noinline)) int twice(int x) { return mul24(x, 2); }\n"
                  "__attribute__((noinline)) int more(global int* p, int x) { prefetch(p, 1); return twice(x) + p[x & 7]; }\n"
                  "kernel void calls(global const int* in, global int* out) { size_t i = get_global_id(0);"
                  " out[i] = more(out, in[i]) + (int)mad((float)i, 2.0f, 1.0f) + (int)(erf(0.1f * i) * 100) + atomic_inc(out); }",
         {input, output}},
    };
    const auto start = readStats();
    unsigned ran = 0;
    for (const auto& one : programs) {
        // From source, then from the binary of the first: what a program that keeps its binaries does.
        cl_program first = nullptr;
        for (const bool binary : {false, true}) {
            const std::string what = std::string(one.name) + (binary ? " from its binary" : "");
            cl_program program;
            if (binary) {
                size_t size = 0;
                ok(clGetProgramInfo(first, CL_PROGRAM_BINARY_SIZES, sizeof size, &size, nullptr), what + " binary size");
                require(size > 0, "dm261 a program has no binary");
                std::vector<unsigned char> bytes(size);
                unsigned char* into = bytes.data();
                ok(clGetProgramInfo(first, CL_PROGRAM_BINARIES, sizeof into, &into, nullptr), what + " binary");
                const unsigned char* from = bytes.data();
                cl_int loaded = 0;
                program = clCreateProgramWithBinary(context, 1, &gpu, &size, &from, &loaded, &status);
                ok(status ? status : loaded, what + " load");
            } else {
                program = first = clCreateProgramWithSource(context, 1, const_cast<const char**>(&one.source), nullptr, &status);
                ok(status, what + " source");
            }
            status = clBuildProgram(program, 1, &gpu, "", nullptr, nullptr);
            ok(status, what + " build: " + (status ? buildLog(program, gpu) : ""));
            cl_kernel kernel = clCreateKernel(program, one.name, &status);
            ok(status, what + " kernel");
            for (cl_uint i = 0; i < one.arguments.size(); ++i)
                ok(clSetKernelArg(kernel, i, one.arguments[i].size, one.arguments[i].value), what + " argument");
            const auto before = readStats();
            const size_t global = 256, local = 16;
            ok(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr), what + " run");
            ok(clFinish(queue), what + " finish");
            const auto after = readStats();
            require(after.dispatches > before.dispatches, "dm261 a kernel did not reach the Direct device as a dispatch");
            ++ran;
            clReleaseKernel(kernel);
            if (program != first)
                clReleaseProgram(program);
        }
        clReleaseProgram(first);
    }
    printf("dm261 OpenCL: %u kernels built and dispatched by Apple's OpenCL on the Direct device, %u dispatches\n", ran,
           readStats().dispatches - start.dispatches);

    const char* wrong = "kernel void wrong(global int* out) { out[0] = no_such_thing; }";
    cl_program program = clCreateProgramWithSource(context, 1, &wrong, nullptr, &status);
    ok(status, "source");
    status = clBuildProgram(program, 1, &gpu, "", nullptr, nullptr);
    const std::string log = buildLog(program, gpu);
    printf("dm261 wrong program: status %d, log: %s\n", status, log.c_str());
    require(status == CL_BUILD_PROGRAM_FAILURE && log.find("no_such_thing") != std::string::npos,
            "dm261 a wrong program did not get the compiler's message");
    clReleaseProgram(program);
    for (cl_mem object : {in, out, source, target})
        clReleaseMemObject(object);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
}

} // namespace dm261Fixture

static void dm261(id<MTLDevice> device, char** argv)
{
    (void)argv;
    dm261Fixture::sameArguments(device);
    dm261Fixture::run(device);
}
