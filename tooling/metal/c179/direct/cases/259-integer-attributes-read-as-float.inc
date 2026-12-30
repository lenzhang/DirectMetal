/* SPDX-License-Identifier: MIT */

// An integer vertex format behind an attribute the vertex function declares as float: Metal and OpenGL convert it, 5 is
// read as 5.0 and a missing w as 1.0. WPS Office's web pages lost all their text here: the coordinates of a glyph in
// Skia's atlas are two GL_UNSIGNED_SHORT without normalization, read as a vec2, and every glyph sampled texel (0, 0).
//   The host engine runs no shader, so the case reads what the fetch unit is told: VFD_DECODE's FORMAT stays the
//   integer one, and FLOAT is set where the function declares float or half and clear where it declares an integer.
//   A. Apple's OpenGL renderer on the Direct device. B. Metal, whose own rule takes 8 and 16 bits (32 bits only by GL).
namespace dm259Fixture {

struct Fetch {
    uint32_t format;
    bool toFloat;
    bool operator==(const Fetch&) const = default;
};

// The fetches of the last draw recorded since `start`, by location.
std::vector<Fetch> lastFetches(size_t start)
{
    const auto records = dm05Fixture::readTrace();
    dm195Fixture::DrawReader reader{records};
    for (size_t r = start; r < records.size(); ++r)
        if (const auto parent = records[r].payload.parent; records[r].meta.kind == uint32_t(DMTraceKind::ib) && parent &&
            records[parent - 1].meta.kind == uint32_t(DMTraceKind::attempt))
            reader.stream(r);
    require(!reader.result.empty(), "dm259 no draw was recorded");
    auto regs = reader.result.back().regs;
    std::vector<Fetch> found;
    for (uint32_t i = 0; i < (regs[REG_A6XX_VFD_CNTL_0] >> 8 & 0x3f); ++i) {
        const uint32_t word = regs[0xa090 + 2 * i]; // VFD_DECODE_INSTR
        found.push_back({word >> 20 & 0xff, bool(word >> 31)});
    }
    return found;
}

void expect(const std::string& what, const std::vector<Fetch>& found, Fetch wanted)
{
    if (std::find(found.begin(), found.end(), wanted) != found.end())
        return;
    std::string text = "dm259 " + what + ": no fetch of format " + std::to_string(wanted.format) + " with FLOAT " +
                       std::to_string(wanted.toFloat) + ", the draw has";
    for (const Fetch& fetch : found)
        text += " " + std::to_string(fetch.format) + "/" + std::to_string(fetch.toFloat);
    require(false, text.c_str());
}

void openGL(id<MTLDevice> device)
{
    auto handDevice = symbol<decltype(&::piano_phase3_host_gl_device)>("piano_phase3_host_gl_device");
    require(handDevice, "dm259 the host transport lacks the GL device hand-off");
    handDevice((__bridge void*)device);
    setenv("GLR_OVERRIDE_MTL_INDEX", "0", 1);
    const CGLPixelFormatAttribute attributes[] = {
        kCGLPFAAccelerated, kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
        (CGLPixelFormatAttribute)0};
    CGLPixelFormatObj format = nullptr;
    GLint count = 0;
    CGLContextObj context = nullptr;
    require(CGLChoosePixelFormat(attributes, &format, &count) == kCGLNoError && count > 0 &&
            CGLCreateContext(format, nullptr, &context) == kCGLNoError, "dm259 GL context");
    CGLDestroyPixelFormat(format);
    CGLSetCurrentContext(context);

    // Position is a vec2 of floats (format 0x67); `value` is the attribute under test.
    const auto program = [](const char* type) {
        const std::string vertex = std::string("#version 410 core\nin vec2 position; in ") + type +
            " value; out vec4 v;\nvoid main(){ v = vec4(value); gl_Position = vec4(position, 0.0, 1.0); }\n";
        const char* sources[] = {vertex.c_str(),
                                 "#version 410 core\nin vec4 v; out vec4 o;\nvoid main(){ o = v; }\n"};
        const GLuint made = glCreateProgram();
        for (const int stage : {0, 1}) {
            const GLuint shader = glCreateShader(stage ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
            glShaderSource(shader, 1, &sources[stage], nullptr);
            glCompileShader(shader);
            glAttachShader(made, shader);
        }
        glBindAttribLocation(made, 0, "position");
        glBindAttribLocation(made, 1, "value");
        glLinkProgram(made);
        GLint linked = 0;
        glGetProgramiv(made, GL_LINK_STATUS, &linked);
        require(linked, "dm259 GL program");
        return made;
    };
    const GLuint floats = program("vec4"), unsignedIntegers = program("uvec4"), signedIntegers = program("ivec4");
    GLuint array = 0, vertices = 0, framebuffer = 0, colour = 0;
    glGenVertexArrays(1, &array);
    glBindVertexArray(array);
    glGenBuffers(1, &vertices);
    glBindBuffer(GL_ARRAY_BUFFER, vertices);
    const std::vector<float> data(64, 1.0f);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(data.size() * 4), data.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 32, nullptr);
    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glGenRenderbuffers(1, &colour);
    glBindRenderbuffer(GL_RENDERBUFFER, colour);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 64, 64);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, colour);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "dm259 framebuffer");
    glViewport(0, 0, 64, 64);

    // a6xx_format of one to four components, unsigned or signed.
    const struct {
        const char* name;
        GLenum type;
        uint32_t formats[4];
        bool isSigned;
    } types[] = {
        {"GL_UNSIGNED_BYTE", GL_UNSIGNED_BYTE, {0x05, 0x11, 0x23, 0x33}, false},
        {"GL_BYTE", GL_BYTE, {0x06, 0x12, 0x24, 0x34}, true},
        {"GL_UNSIGNED_SHORT", GL_UNSIGNED_SHORT, {0x18, 0x46, 0x5b, 0x63}, false},
        {"GL_SHORT", GL_SHORT, {0x19, 0x47, 0x5c, 0x64}, true},
        {"GL_UNSIGNED_INT", GL_UNSIGNED_INT, {0x4b, 0x68, 0x72, 0x83}, false},
        {"GL_INT", GL_INT, {0x4c, 0x69, 0x73, 0x84}, true},
    };
    unsigned cases = 0;
    for (const auto& type : types)
        for (GLint components = 1; components <= 4; ++components)
            for (const bool toFloat : {true, false}) {
                glUseProgram(toFloat ? floats : type.isSigned ? signedIntegers : unsignedIntegers);
                if (toFloat)
                    glVertexAttribPointer(1, components, type.type, GL_FALSE, 32, (void*)8);
                else
                    glVertexAttribIPointer(1, components, type.type, 32, (void*)8);
                const size_t start = dm05Fixture::readTrace().size();
                glDrawArrays(GL_TRIANGLES, 0, 3);
                glFinish();
                require(glGetError() == GL_NO_ERROR, "dm259 GL error");
                const std::string what = std::string("OpenGL ") + type.name + " x" + std::to_string(components) +
                                         (toFloat ? " read as vec4" : " read as integers");
                expect(what, lastFetches(start), {type.formats[components - 1], toFloat});
                ++cases;
            }
    glDeleteFramebuffers(1, &framebuffer);
    glDeleteRenderbuffers(1, &colour);
    glDeleteBuffers(1, &vertices);
    glDeleteVertexArrays(1, &array);
    for (const GLuint made : {floats, unsignedIntegers, signedIntegers})
        glDeleteProgram(made);
    CGLSetCurrentContext(nullptr);
    CGLDestroyContext(context);
    printf("dm259 OpenGL: %u integer attributes fetched as the shader declares them\n", cases);
}

void metal(id<MTLDevice> device)
{
    auto queue = [device newCommandQueue];
    auto vertices = [device newBufferWithLength:256 options:shared];
    auto* describe = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64
                                                                    mipmapped:NO];
    describe.storageMode = MTLStorageModePrivate;
    describe.usage = MTLTextureUsageRenderTarget;
    auto target = [device newTextureWithDescriptor:describe];
    const struct {
        NSString* type;
        MTLVertexFormat format;
        Fetch fetch;
    } rows[] = {
        {@"float2", MTLVertexFormatUShort2, {0x46, true}}, {@"half2", MTLVertexFormatUShort2, {0x46, true}},
        {@"uint2", MTLVertexFormatUShort2, {0x46, false}}, {@"float2", MTLVertexFormatShort2, {0x47, true}},
        {@"short2", MTLVertexFormatShort2, {0x47, false}}, {@"float2", MTLVertexFormatUShort2Normalized, {0x43, true}},
    };
    for (const auto& row : rows) {
        NSError* error = nil;
        auto shaders = [device newLibraryWithSource:[NSString stringWithFormat:
            @"#include <metal_stdlib>\nusing namespace metal;\nstruct V { %@ a [[attribute(0)]]; };\n"
             "vertex float4 v(V in [[stage_in]]) { return float4(float2(in.a), 0, 1); }\n"
             "fragment float4 f() { return 1; }\n", row.type] options:nil error:&error];
        require(shaders != nil, "dm259 Metal source");
        auto* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [shaders newFunctionWithName:@"v"];
        desc.fragmentFunction = [shaders newFunctionWithName:@"f"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.vertexDescriptor.attributes[0].format = row.format;
        desc.vertexDescriptor.attributes[0].bufferIndex = 1;
        desc.vertexDescriptor.layouts[1].stride = 4;
        auto pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        require(pipeline != nil, "dm259 Metal pipeline");
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        const size_t start = dm05Fixture::readTrace().size();
        auto commands = [queue commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:pipeline];
        [encoder setVertexBuffer:vertices offset:0 atIndex:1];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusCompleted, "dm259 Metal command buffer");
        expect(std::string("Metal ") + row.type.UTF8String + " of vertex format " + std::to_string(row.format),
               lastFetches(start), row.fetch);
    }
    printf("dm259 Metal: %zu attributes fetched as the function declares them\n", std::size(rows));
}

} // namespace dm259Fixture

static void dm259(id<MTLDevice> device, char** argv)
{
    (void)argv;
    dm259Fixture::openGL(device);
    dm259Fixture::metal(device);
}
