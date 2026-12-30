/* SPDX-License-Identifier: MIT */

// What NetEase Cloud Music's Chromium lost on Direct (issue #25, a tablet's log): Apple's OpenGL renderer over the Direct
// device, each case drawn between two good draws. None may lose its command buffer or its own draw.
//   - eight samples: the renderer names the sample positions of every MSAA pass, at eight samples the standard ones, and
//     the pass was refused ("custom sample positions on a pass of more than 4 samples") with its whole command buffer;
//   - a fragment shader that discards, by GLSL or by the renderer's own test around an aliased point: "Lowering(Fragment)";
//   - the renderer's answer to a refused pipeline, vertices processed in software: gl_VertexID then comes from a buffer it
//     calls `uchar` of size 4: "the translated GL function did not load as AIR", and a pipeline without a vertex function.
// A refused pipeline shows in no draw count (the renderer draws something else in its place), so refusals are counted.
namespace dm257Fixture {

using SetPositions = void (*)(id, SEL, const MTLSamplePosition*, NSUInteger);
SetPositions originalPositions;
std::vector<MTLSamplePosition> named;

void notePositions(id pass, SEL selector, const MTLSamplePosition* positions, NSUInteger count)
{
    if (positions && count == 8)
        named.assign(positions, positions + count);
    originalPositions(pass, selector, positions, count);
}

// The pipelines and shader variants the device refused, but for the pipeline a case takes away itself.
using MakePipeline = void* (*)(id, SEL, id, NSUInteger, void*, NSError* __autoreleasing*);
using MakeVariant = void* (*)(id, SEL, id, NSUInteger);
MakePipeline originalPipeline;
MakeVariant originalVariant;
std::atomic<unsigned> refused;
std::atomic<bool> takeAway;

void* makePipeline(id device, SEL selector, id descriptor, NSUInteger options, void* reflection, NSError* __autoreleasing* error)
{
    if (takeAway.exchange(false)) {
        if (error)
            *error = [NSError errorWithDomain:@"dm257" code:1 userInfo:nil];
        return nullptr;
    }
    void* made = originalPipeline(device, selector, descriptor, options, reflection, error);
    refused += !made;
    return made;
}

void* makeVariant(id function, SEL selector, id data, NSUInteger kind)
{
    void* made = originalVariant(function, selector, data, kind);
    refused += !made;
    return made;
}

GLuint program(const char* vertex, const char* fragment)
{
    const GLuint made = glCreateProgram();
    glAttachShader(made, dm256Fixture::shader(GL_VERTEX_SHADER, vertex));
    glAttachShader(made, dm256Fixture::shader(GL_FRAGMENT_SHADER, fragment));
    glBindAttribLocation(made, 0, "position");
    glLinkProgram(made);
    GLint linked = 0;
    glGetProgramiv(made, GL_LINK_STATUS, &linked);
    require(linked, "dm257 GL program");
    return made;
}

void openGL(id<MTLDevice> device)
{
    auto handDevice = symbol<decltype(&::piano_phase3_host_gl_device)>("piano_phase3_host_gl_device");
    auto handed = symbol<decltype(&::piano_phase3_host_gl_device_handed)>("piano_phase3_host_gl_device_handed");
    require(handDevice && handed, "dm257 the host transport lacks the GL device hand-off");
    handDevice((__bridge void*)device);
    setenv("GLR_OVERRIDE_MTL_INDEX", "0", 1);
    const CGLPixelFormatAttribute attributes[] = {kCGLPFAAccelerated, kCGLPFANoRecovery, kCGLPFAColorSize,
                                                  (CGLPixelFormatAttribute)24, (CGLPixelFormatAttribute)0};
    CGLPixelFormatObj format = nullptr;
    GLint count = 0;
    CGLContextObj context = nullptr;
    require(CGLChoosePixelFormat(attributes, &format, &count) == kCGLNoError && count > 0 &&
            CGLCreateContext(format, nullptr, &context) == kCGLNoError, "dm257 GL context");
    CGLDestroyPixelFormat(format);
    CGLSetCurrentContext(context);

    const char* place = "#version 120\nattribute vec2 position;\nvoid main(){ gl_Position = vec4(position, 0.0, 1.0); }\n";
    const char* number = "#version 120\n#extension GL_EXT_gpu_shader4 : require\nattribute vec2 position;\n"
                         "void main(){ gl_Position = vec4(position * float(gl_VertexID), 0.0, 1.0); }\n";
    const char* white = "#version 120\nvoid main(){ gl_FragColor = vec4(1.0); }\n";
    const char* blue = "#version 120\nvoid main(){ gl_FragColor = vec4(0.0, 0.0, 1.0, 1.0); }\n";
    const char* half = "#version 120\nvoid main(){ if (gl_FragCoord.x > 32.0) discard; gl_FragColor = vec4(1.0); }\n";
    const GLuint plain = program(place, white), discards = program(place, half), numbered = program(number, white);
    GLuint vertices = 0;
    glGenBuffers(1, &vertices);
    glBindBuffer(GL_ARRAY_BUFFER, vertices);
    const float corners[] = {-1, -1, 1, -1, 1, 1, -1, 1, 0, 0, .5f, .5f};
    glBufferData(GL_ARRAY_BUFFER, sizeof(corners), corners, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, nullptr);

    const struct {
        const char* name;
        GLuint program;
        GLenum mode;
        bool software = false; // The pipeline is refused once: the renderer turns to its software path.
    } cases[] = {
        {"triangles", plain, GL_TRIANGLES},
        {"a shader that discards", discards, GL_TRIANGLES},
        {"points", plain, GL_POINTS},
        {"points of a shader that discards", discards, GL_POINTS},
        {"numbered triangles", numbered, GL_TRIANGLES},
        {"a numbered fan", numbered, GL_TRIANGLE_FAN},
        {"a numbered line loop", numbered, GL_LINE_LOOP},
        {"numbered triangles in software", program(number, blue), GL_TRIANGLES, true},
    };
    for (const GLsizei samples : {1, 4, 8}) {
        GLuint framebuffer = 0, colour = 0;
        glGenFramebuffers(1, &framebuffer);
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
        glGenRenderbuffers(1, &colour);
        glBindRenderbuffer(GL_RENDERBUFFER, colour);
        if (samples > 1)
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA8, 64, 64);
        else
            glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 64, 64);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, colour);
        require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "dm257 framebuffer");
        glViewport(0, 0, 64, 64);
        for (const auto& test : cases) {
            const std::string what = "dm257 " + std::to_string(samples) + " samples, " + test.name + ": ";
            const unsigned failed = dm256Fixture::failures, refusals = refused;
            const auto before = readStats();
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(plain);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glUseProgram(test.program);
            takeAway = test.software;
            glDrawArrays(test.mode, 0, 6);
            takeAway = false;
            glUseProgram(plain);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFinish();
            const auto draws = readStats().draws - before.draws;
            require(dm256Fixture::failures == failed, (what + dm256Fixture::lastFailure).c_str());
            require(refused == refusals, (what + "a pipeline or a shader variant was refused").c_str());
            require(draws == 3, (what + std::to_string(draws) + " draws of 3").c_str());
            require(glGetError() == GL_NO_ERROR, (what + "GL error").c_str());
        }
        glDeleteFramebuffers(1, &framebuffer);
        glDeleteRenderbuffers(1, &colour);
    }
    glDeleteBuffers(1, &vertices);
    for (const GLuint made : {plain, discards, numbered})
        glDeleteProgram(made);
    CGLSetCurrentContext(nullptr);
    CGLDestroyContext(context);
    require(handed() > 0, "dm257 the GL renderer did not take the Direct device");

    // An eight-sample pass draws at the standard positions, so they must be what the renderer asked for.
    MTLSamplePosition standard[8];
    [device getDefaultSamplePositions:standard count:8];
    require(named.size() == 8, "dm257 the renderer names eight sample positions");
    for (unsigned i = 0; i < 8; ++i)
        require(named[i].x == standard[i].x && named[i].y == standard[i].y, "dm257 the renderer's positions are the standard ones");
    printf("dm257 OpenGL: %zu cases at 1, 4 and 8 samples, every draw made, nothing refused, no command buffer lost\n", std::size(cases));
}

} // namespace dm257Fixture

static void dm257(id<MTLDevice> device, char** argv)
{
    (void)argv;
    using namespace dm257Fixture;
    const auto fail = class_getInstanceMethod(NSClassFromString(@"NAMDirectCommandBuffer"),
                                              sel_registerName("fail:accounting:detail:"));
    const auto place = class_getInstanceMethod(object_getClass([MTLRenderPassDescriptor new]),
                                               @selector(setSamplePositions:count:));
    const auto pipeline = class_getInstanceMethod(object_getClass(device),
                                                  @selector(newRenderPipelineStateWithDescriptor:options:reflection:error:));
    const auto variant = class_getInstanceMethod(NSClassFromString(@"NAMDirectGLFunction"),
                                                 sel_registerName("newFunctionWithPluginData:bitcodeType:"));
    require(fail && place && pipeline && variant, "dm257 the methods it watches");
    originalPipeline = (MakePipeline)method_setImplementation(pipeline, (IMP)makePipeline);
    originalVariant = (MakeVariant)method_setImplementation(variant, (IMP)makeVariant);
    dm256Fixture::originalFail = (dm256Fixture::Fail)method_setImplementation(fail, (IMP)dm256Fixture::countFailure);
    originalPositions = (SetPositions)method_setImplementation(place, (IMP)notePositions);
    std::shared_ptr<void> restore(nullptr, [=](void*) {
        method_setImplementation(fail, (IMP)dm256Fixture::originalFail);
        method_setImplementation(place, (IMP)originalPositions);
        method_setImplementation(pipeline, (IMP)originalPipeline);
        method_setImplementation(variant, (IMP)originalVariant);
    });
    openGL(device);
}
