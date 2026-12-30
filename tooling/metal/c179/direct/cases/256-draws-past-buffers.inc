/* SPDX-License-Identifier: MIT */

// Draws whose buffers do not hold what they name (issue #25: the icons of NetEase Cloud Music's playback bar).
//   A. A draw between two good ones. Metal reports no error for it and Turnip has none: vertex attributes, uniforms and
//      indices past the end of their buffer read 0, and a draw that cannot be made at all is not drawn. The command buffer
//      completes and has every other draw.
//   B. The same through Apple's OpenGL renderer on the Direct device, which passes a program's buffer offsets, sizes and
//      index counts to Metal as they are.
#define GL_SILENCE_DEPRECATION 1
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl.h>

namespace dm256Fixture {

using Fail = void (*)(id, SEL, NSString*, uint32_t, const char*);
Fail originalFail;
std::atomic<unsigned> failures;
char lastFailure[256];

void countFailure(id buffer, SEL selector, NSString* reason, uint32_t kind, const char* detail)
{
    ++failures;
    std::snprintf(lastFailure, sizeof(lastFailure), "%s", reason.UTF8String ?: "no reason");
    originalFail(buffer, selector, reason, kind, detail);
}

void metal(id<MTLDevice> device, char** argv)
{
    auto shaders = library(device, argv[2]);
    auto pipeline = renderPipeline(device, shaders, MTLPixelFormatBGRA8Unorm, false, false, false);
    auto other = renderPipeline(device, shaders, MTLPixelFormatRGBA8Unorm, false, false, false);
    auto queue = [device newCommandQueue];
    auto* describe = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64
                                                                    mipmapped:NO];
    describe.storageMode = MTLStorageModePrivate;
    describe.usage = MTLTextureUsageRenderTarget;
    auto target = [device newTextureWithDescriptor:describe];
    auto vertex = [device newBufferWithBytes:vertices.data() length:sizeof(vertices) options:shared];
    const std::array<uint32_t, 16> words{0, 1, 2};
    auto indices = [device newBufferWithBytes:words.data() length:sizeof(words) options:shared];
    auto arguments = [device newBufferWithLength:sizeof(MTLDrawIndexedPrimitivesIndirectArguments) options:shared];
    *static_cast<MTLDrawIndexedPrimitivesIndirectArguments*>(arguments.contents) = {3, 1, 0, 0, 0};
    require(pipeline && other && target && vertex && indices && arguments, "dm256 fixture");

    // The index buffers {address, MAX_INDICES} of the direct draws recorded since `start`.
    using IndexBuffer = std::pair<uint64_t, uint32_t>;
    const auto indexBuffers = [](size_t start) {
        std::vector<IndexBuffer> found;
        const auto records = dm05Fixture::readTrace();
        for (size_t r = start; r < records.size(); ++r) {
            if (records[r].meta.kind != uint32_t(DMTraceKind::ib))
                continue;
            std::vector<uint32_t> words(records[r].data.size() / 4);
            if (!words.empty())
                std::memcpy(words.data(), records[r].data.data(), words.size() * 4);
            for (size_t i = 0; i < words.size();) {
                const bool registers = pkt_is_type4(words[i]);
                const size_t count = registers ? type4_pkt_size(words[i]) : type7_pkt_size(words[i]);
                require(i + count < words.size(), "dm256 truncated PM4 packet");
                if (!registers && cp_type7_opcode(words[i]) == CP_DRAW_INDX_OFFSET && count == 7)
                    found.emplace_back(words[i + 5] | uint64_t(words[i + 6]) << 32, words[i + 7]);
                i += 1 + count;
            }
        }
        return found;
    };

    using Encoder = id<MTLRenderCommandEncoder>;
    const auto indexed = [indices](NSUInteger count, MTLIndexType type, NSUInteger offset) {
        return ^(Encoder encoder) {
            [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:count indexType:type indexBuffer:indices
                         indexBufferOffset:offset];
        };
    };
    const auto indirect = [indices, arguments](NSUInteger indexOffset, NSUInteger offset) {
        return ^(Encoder encoder) {
            [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt16 indexBuffer:indices
                         indexBufferOffset:indexOffset indirectBuffer:arguments indirectBufferOffset:offset];
        };
    };
    const auto bound = [](id<MTLBuffer> buffer, NSUInteger offset) {
        return ^(Encoder encoder) {
            [encoder setVertexBuffer:buffer offset:offset atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        };
    };
    struct Case {
        const char* name;
        bool drawn;
        void (^draw)(Encoder);
        std::optional<std::pair<NSUInteger, uint32_t>> indices = {}; // the first byte and the count the draw may read
    };
    const Case cases[] = {
        {"a vertex buffer that ends inside its first vertex", true, bound(vertex, sizeof(vertices) - 4)},
        {"a vertex buffer bound at its end", true, bound(vertex, sizeof(vertices))},
        {"a vertex buffer bound past its end", true, bound(vertex, sizeof(vertices) + 4096)},
        {"no vertex buffer", true, bound(nil, 0)},
        {"vertices past the buffer", true, ^(Encoder encoder) {
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 << 20 vertexCount:3];
        }},
        {"more indices than the buffer holds", true, indexed(1000, MTLIndexTypeUInt16, 0), {{0, 32}}},
        {"indices that start at the end", true, indexed(3, MTLIndexTypeUInt16, sizeof(words)), {{0, 0}}},
        {"indices that start past the end", true, indexed(3, MTLIndexTypeUInt32, sizeof(words) + 4096), {{0, 0}}},
        // Apple's device reads from the whole index at or below the offset.
        {"16-bit indices at an odd offset", true, indexed(3, MTLIndexTypeUInt16, 5), {{4, 3}}},
        {"32-bit indices at half an index", true, indexed(3, MTLIndexTypeUInt32, 6), {{4, 3}}},
        {"misaligned indices past the end", true, indexed(1000, MTLIndexTypeUInt32, 6), {{4, 15}}},
        {"half an index", true, indexed(3, MTLIndexTypeUInt32, sizeof(words) - 2), {{sizeof(words) - 4, 1}}},
        {"an indirect draw of misaligned indices", true, indirect(1, 0)},
        {"an indirect draw of indices past the end", true, indirect(sizeof(words), 0)},
        {"an indirect record past its buffer", false, indirect(0, 4)},
        {"a misaligned indirect record", false, indirect(0, 2)},
        {"a pipeline of another colour format", false, ^(Encoder encoder) {
            [encoder setRenderPipelineState:other];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }},
        {"a buffer past its end that no draw uses", false, ^(Encoder encoder) {
            [encoder setFragmentBuffer:vertex offset:sizeof(vertices) atIndex:20];
        }},
    };
    size_t drawn = 0;
    for (const auto& test : cases) {
        const auto before = readStats().draws;
        const unsigned failed = failures;
        const size_t start = dm05Fixture::readTrace().size();
        @autoreleasepool {
            auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            auto commands = [queue commandBuffer];
            auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
            const auto good = [&] {
                [encoder setRenderPipelineState:pipeline];
                [encoder setVertexBuffer:vertex offset:0 atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            };
            good();
            test.draw(encoder);
            good();
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            const std::string what = std::string("dm256 ") + test.name + ": ";
            require(commands.status == MTLCommandBufferStatusCompleted && !commands.error && failures == failed,
                    (what + (commands.error.localizedDescription.UTF8String ?: "the command buffer failed")).c_str());
            const auto count = readStats().draws - before;
            require(count == 2u + test.drawn, (what + std::to_string(count) + " draws").c_str());
            if (test.indices) {
                const auto& [first, readable] = *test.indices;
                const auto found = indexBuffers(start);
                const IndexBuffer expected{readable ? indices.gpuAddress + first : 0, readable};
                require(!found.empty() && std::ranges::count(found, expected) == long(found.size()),
                        (what + "another index range").c_str());
            }
        }
        drawn += test.drawn;
    }
    // Without a pipeline there is no draw; the pass still clears.
    @autoreleasepool {
        auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto commands = [queue commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusCompleted && !commands.error, "dm256 a draw without a pipeline");
    }
    printf("dm256 Metal: %zu cases between two good draws, %zu drawn, no command buffer lost\n", std::size(cases), drawn);
}

GLuint shader(GLenum kind, const char* text)
{
    const GLuint object = glCreateShader(kind);
    glShaderSource(object, 1, &text, nullptr);
    glCompileShader(object);
    return object;
}

void openGL(id<MTLDevice> device)
{
    auto handDevice = symbol<decltype(&::piano_phase3_host_gl_device)>("piano_phase3_host_gl_device");
    auto handed = symbol<decltype(&::piano_phase3_host_gl_device_handed)>("piano_phase3_host_gl_device_handed");
    require(handDevice && handed, "dm256 the host transport lacks the GL device hand-off");
    handDevice((__bridge void*)device);
    setenv("GLR_OVERRIDE_MTL_INDEX", "0", 1);
    const CGLPixelFormatAttribute attributes[] = {kCGLPFAAccelerated, kCGLPFANoRecovery, kCGLPFAColorSize,
                                                  (CGLPixelFormatAttribute)24, (CGLPixelFormatAttribute)0};
    CGLPixelFormatObj format = nullptr;
    GLint count = 0;
    CGLContextObj context = nullptr;
    require(CGLChoosePixelFormat(attributes, &format, &count) == kCGLNoError && count > 0 &&
            CGLCreateContext(format, nullptr, &context) == kCGLNoError, "dm256 GL context");
    CGLDestroyPixelFormat(format);
    CGLSetCurrentContext(context);
    GLuint target = 0, framebuffer = 0;
    glGenTextures(1, &target);
    glBindTexture(GL_TEXTURE_2D, target);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    glViewport(0, 0, 64, 64);
    const GLuint program = glCreateProgram();
    glAttachShader(program, shader(GL_VERTEX_SHADER, "#version 120\nattribute vec2 position; attribute vec4 colour; varying vec4 c;\n"
                                                     "void main(){ gl_Position = vec4(position, 0.0, 1.0); c = colour; }\n"));
    glAttachShader(program, shader(GL_FRAGMENT_SHADER, "#version 120\nvarying vec4 c;\nvoid main(){ gl_FragColor = c; }\n"));
    glBindAttribLocation(program, 0, "position");
    glBindAttribLocation(program, 1, "colour");
    glLinkProgram(program);
    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    require(linked, "dm256 GL program");
    glUseProgram(program);

    // The renderer rounds a small buffer up, so the ends of these are the ends of their Metal buffers.
    constexpr GLsizeiptr size = 32768;
    const std::vector<uint8_t> zeros(size);
    std::vector<GLuint> buffers;
    const auto fresh = [&](GLenum kind) {
        glGenBuffers(1, &buffers.emplace_back());
        glBindBuffer(kind, buffers.back());
        glBufferData(kind, size, zeros.data(), GL_STATIC_DRAW);
    };
    const auto at = [](GLintptr offset) { return reinterpret_cast<const void*>(offset); };
    const auto colourAt = [&](GLintptr offset, GLsizei stride) {
        fresh(GL_ARRAY_BUFFER);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, stride, at(offset));
        glDrawArrays(GL_TRIANGLES, 0, 3);
    };
    const auto elements = [&](GLsizei indices, GLenum type, GLintptr offset) {
        fresh(GL_ELEMENT_ARRAY_BUFFER);
        glDrawElements(GL_TRIANGLES, indices, type, at(offset));
    };
    struct Case {
        const char* name;
        std::function<void()> draw;
    };
    const Case cases[] = {
        {"a colour that ends past its buffer", [&] { colourAt(size - 8, 16); }},
        {"a colour at the end of its buffer", [&] { colourAt(size, 16); }},
        {"a colour past its buffer", [&] { colourAt(size + 4096, 16); }},
        {"vertices past their buffer", [&] { glDrawArrays(GL_TRIANGLES, 100000, 3); }},
        {"more indices than the buffer holds", [&] { elements(size / 2 + 3, GL_UNSIGNED_SHORT, 0); }},
        {"indices at the end of their buffer", [&] { elements(3, GL_UNSIGNED_SHORT, size); }},
        {"16-bit indices at an odd offset", [&] { elements(3, GL_UNSIGNED_SHORT, 1); }},
        {"32-bit indices at half an index", [&] { elements(3, GL_UNSIGNED_INT, 2); }},
        {"polygons as points", [&] {
            glPolygonMode(GL_FRONT_AND_BACK, GL_POINT);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        }},
    };
    for (const auto& test : cases) {
        fresh(GL_ARRAY_BUFFER);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, nullptr);
        glDisableVertexAttribArray(1);
        glClear(GL_COLOR_BUFFER_BIT);
        const unsigned failed = failures;
        const auto before = readStats();
        glDrawArrays(GL_TRIANGLES, 0, 3);
        test.draw();
        glDisableVertexAttribArray(1);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();
        const auto draws = readStats().draws - before.draws;
        require(failures == failed, ("dm256 GL " + std::string(test.name) + ": " + lastFailure).c_str());
        require(draws == 3, ("dm256 GL " + std::string(test.name) + ": " + std::to_string(draws) + " draws").c_str());
        require(glGetError() == GL_NO_ERROR, test.name);
    }
    glUseProgram(0);
    glDeleteProgram(program);
    glDeleteBuffers(GLsizei(buffers.size()), buffers.data());
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &framebuffer);
    glDeleteTextures(1, &target);
    CGLSetCurrentContext(nullptr);
    CGLDestroyContext(context);
    require(handed() > 0, "dm256 the GL renderer did not take the Direct device");
    printf("dm256 OpenGL: %zu cases between two good draws, no command buffer lost\n", std::size(cases));
}

} // namespace dm256Fixture

static void dm256(id<MTLDevice> device, char** argv)
{
    using namespace dm256Fixture;
    const auto method = class_getInstanceMethod(NSClassFromString(@"NAMDirectCommandBuffer"),
                                                sel_registerName("fail:accounting:detail:"));
    require(method, "dm256 the command buffer's failure method");
    originalFail = (Fail)method_setImplementation(method, (IMP)countFailure);
    std::shared_ptr<void> restore(nullptr, [=](void*) { method_setImplementation(method, (IMP)originalFail); });
    metal(device, argv);
    openGL(device);
}
