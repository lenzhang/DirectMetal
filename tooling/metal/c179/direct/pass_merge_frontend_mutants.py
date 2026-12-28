#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Source mutants of render pass continuation in the frontend, for test_pass_merge_frontend_mutants.sh.

    pass_merge_frontend_mutants.py count          prints how many mutants there are
    pass_merge_frontend_mutants.py list           prints "index<TAB>source file<TAB>name<TAB>bundle case" per mutant
    pass_merge_frontend_mutants.py apply SRC NAME prints the mutated SRC on stdout

Each mutant drops one rule that keeps the boundary between two render encoders (the adjacency and
fence-wait checks of endRenderEncoder:link: and the attachment-read checks that end an open pass before
a replay reads its attachments' storage) or adds a boundary the Maps frame must not have, and the
worker's drain before a CPU task, which a pattern fill after a direct indexed draw relies on. The next ones
break the display hold rules of commitAndWaitUntilSubmitted (W-180, W-220). The last ones break what a
pass, a bind and a texture work out once instead of on every call (WindowServer's main thread, about 60
passes a frame), what a command buffer knows about a resource it bound (dm-206), and what indirect
dispatches settle before the commit (dm-204). Source files are relative to tooling/metal/c179/direct. The
named bundle host case must fail against every mutant. A mutant whose text is not found exactly once
is an error, so a refactor cannot silently empty the list.
"""
import sys

C = "DirectCommands.inc"
A = "DirectArguments.inc"
CASE = "dm-126-render-pass-merge"
SHOWN = "dm-197-capture-submit-wait"
I = "DirectIndirect.inc"
WRITES = "dm-204-capture-wait-new-writes"
H = "DirectCommandArena.hpp"
BOUND = "dm-206-recorded-bindings"
# name, source file, old, new, bundle case
MUTANTS = [
    ("a wait for another command buffer's fence continues the pass", C,
     "} else if (previous && _fenceBoundaryEncoder > _lastRenderEncoder) {",
     "} else if (false) {", CASE),
    ("a task between passes continues the pass", C,
     "if (previous && _lastRenderTask + 1 != _tasks.count) {",
     "if (false) {", CASE),
    ("a wait in the first pass ends it (over-strict boundary)", C,
     "} else if (previous && _fenceBoundaryEncoder > _lastRenderEncoder) {",
     "} else if (previous && _fenceBoundaryEncoder >= _lastRenderEncoder) {", CASE),
    ("a fence update ends the pass (the 92 rule Maps never merged under)", C,
     "        use.updateEncoder = _encoderIndex;\n    }\n",
     "        use.updateEncoder = _encoderIndex;\n        _fenceBoundaryEncoder = _encoderIndex;\n    }\n",
     "dm-187-maps-frame-shape"),
    ("the worker runs a CPU task (a pattern fill) without draining the render work", C,
     "                        directDrainPendingRender(DirectDrainWhy::task);\n",
     "", "dm-128-fill-in-draw-command-buffer+hold"),
    ("an argument-declared alias of the attachment continues the pass", A,
     "    readsAttachment = readsAttachment || directOverlapsAny(attachmentRanges, range);\n"
     "    NSArray<NSMutableSet*>* declared",
     "    NSArray<NSMutableSet*>* declared", CASE),
    ("a bound buffer on the attachment's host pages continues the pass", "DirectRender.inc",
     "    if (!readsAttachment && held.untested(_ordinal, offset, rest))\n", "    if (false)\n", CASE),
    ("a client asks for a display hold at every submit", C,
     "const bool mayHold = _status < MTLCommandBufferStatusCommitted &&\n"
     "            !gDirectHoldNotPrivileged.load(std::memory_order_relaxed);",
     "const bool mayHold = _status < MTLCommandBufferStatusCommitted;", SHOWN),
    ("any refused display hold ends the requests", C,
     "        _displayHold = reply.ticket;\n    else if (status == kIOReturnNotPrivileged)\n",
     "        _displayHold = reply.ticket;\n    else\n", "dm-196-refused-display-hold"),
    ("a submit without a display hold does not wait", C,
     "            waitForSubmission = _displayHold == 0;\n",
     "            waitForSubmission = false;\n", "dm-33-submit-wait-queue-gating"),
    ("a picture for another reader is handed over on a display hold", C,
     "            if (toDisplay)\n", "            if (mayHold)\n", SHOWN),
    ("one display surface is enough for a hold", C,
     "        shown = directSurfaceShown(surface) && shown;\n",
     "        shown = directSurfaceShown(surface);\n", SHOWN),
    ("the kernel's no counts as a yes", C,
     "    return status == kIOReturnSuccess && answer.shown;\n",
     "    return status == kIOReturnSuccess;\n", SHOWN),
    ("a surface once shown stays a display surface", C,
     "    return status == kIOReturnSuccess && answer.shown;\n",
     "    static std::map<uint32_t, bool> known;\n"
     "    return status == kIOReturnSuccess && (known[surface] |= bool(answer.shown));\n", SHOWN),
    ("a kernel without shown surfaces is asked at every submit", C,
     "        gDirectShownUnsupported.store(true, std::memory_order_relaxed);\n", "        ;\n", SHOWN + "+real"),
    ("a client asks for its surfaces at every submit", C,
     "        gDirectShownUnsupported.store(true, std::memory_order_relaxed);\n"
     "    else if (status == kIOReturnNotPrivileged)\n"
     "        gDirectHoldNotPrivileged.store(true, std::memory_order_relaxed);\n",
     "        gDirectShownUnsupported.store(true, std::memory_order_relaxed);\n", SHOWN),
    ("a submitted write still counts as unsubmitted", C,
     "        gDirectDeviceState->unsubmittedWrites.erase(_unsubmittedWrites);\n", "        ;\n", SHOWN),
    ("only the caller's queue counts", C,
     "            add(writer.surfaces);\n",
     "            if (writer.queue == (__bridge const void*)_queue)\n                add(writer.surfaces);\n", SHOWN),
    ("a picture another queue draws is not waited for", C,
     "                writers.push_back(writer.submitted);\n", "                ;\n", SHOWN),
    ("a parked buffer of another queue is waited for", C,
     "(__bridge const void*)_queue && !writer.gated)", "(__bridge const void*)_queue)", SHOWN),
    ("a frame covered by a hold is handed over again", C,
     "                return writer.second.queue == (__bridge const void*)_queue;\n", "                return false;\n", SHOWN),
    ("the encoder does not learn its attachments' storage", "DirectRender.inc",
     "        attachmentRanges.push_back(storage);\n", "", CASE),
    ("a pass with an Unknown store action begins before its actions are set", "DirectRender.inc",
     "    if (inputs.deferredStore)\n", "    if (false)\n", "dm-96-gl-deferred-store"),
    ("an Unknown store action of a slot without a texture does not count", "DirectRender.inc",
     "            deferredStore |= store == MTLStoreActionUnknown;\n", "", "dm-96-gl-deferred-store"),
    ("a pass forgets its load actions", "DirectRender.inc",
     "            slot.load = input.loadAction;\n", "", CASE),
    ("a pass does not hold its attachments", "DirectRender.inc",
     "        arena->hold((__bridge CFTypeRef)object);\n", "        (void)arena;\n", BOUND),
    ("a pass does not hold what it binds", "DirectRender.inc",
     "    _arena->hold((__bridge CFTypeRef)object);\n", "", BOUND),
    ("a part of a buffer counts as the rest of it", "DirectRender.inc",
     "        if (rest)\n            held.track(offset, write);\n", "        held.track(offset, write);\n", BOUND),
    ("a tracked resource is tracked from every offset", H,
     "return from <= offset && (write || !writes);",
     "return from != UINT64_MAX && offset != UINT64_MAX && (write || !writes);", BOUND),
    ("a resource one encoder compared counts for the next", H,
     "if (testedBy == encoder && testedFrom <= offset)", "if (testedBy && testedFrom <= offset)", BOUND),
    ("a resource compared from one offset counts from every offset", H,
     "if (testedBy == encoder && testedFrom <= offset)", "if (testedBy == encoder)", BOUND),
    ("the end of a sampled pass leaves its sampling open", C,
     "        if (!_openSampling)\n", "        if (_openSampling)\n", "dm-147-stage-timestamps"),
    ("an acceleration encoder closes its sampling after it released the lock", "DirectRayEncoder.inc",
     "    [self.commandBuffer endAccelerationEncoder:^{",
     "    const DirectPassSamplingClose closeSampling{self.commandBuffer};\n    [self.commandBuffer endEncoder:^{",
     "dm-207-encoder-end-sampling"),
    ("an acceleration encoder leaves its sampling open", C,
     "        const DirectPassSamplingClose closeSampling{self};\n        [self endEncoder:builds];\n",
     "        [self endEncoder:builds];\n", "dm-207-encoder-end-sampling"),
    ("a completed buffer leaves its memory with the retired jobs", C,
     "        _retiredMemory = _renderCompletion->take_owners().memory;\n", "        ;\n",
     "dm-208-memory-back-at-completion"),
    ("a completed buffer keeps the memory of its retired jobs", C,
     "        _retiredMemory.clear();\n", "", "dm-208-memory-back-at-completion"),
    ("every level of a texture is drawn at its first", "DirectRender.inc",
     "    return level || slice ? [texture renderSurface:level slice:slice]\n                          : ", "    return ",
     BOUND),
    ("a pass with a sample buffer is not sampled", "DirectDevice.inc",
     "const bool sampled = directRenderPassHasSamples(descriptor);", "const bool sampled = false;",
     "dm-147-stage-timestamps"),
    ("the first declaration does not reach the recorded pass", "DirectRender.inc",
     "    _resources->declared = declared;\n", "", "dm-200-pass-declarations"),
    ("a texture keeps an empty storage range", "DirectMetal.inc",
     "    return backing ? _range.get([&] { return [self storageRange]; }) : DirectRange{};\n",
     "    return DirectRange{};\n", CASE),
    ("a texture a shader may write is kept as read-only", "DirectMetal.inc",
     "    return _storageWritable.get([&] { return [self storageWritableByShaders]; });\n", "    return false;\n",
     "dm-140-fragment-storage-texture"),
    ("a heap refusal leaves out the heap's state", "DirectDevice.inc",
     "        if (alignment)\n            [self appendPlacementDiagnostics:", "        if (false)\n            [self appendPlacementDiagnostics:",
     "dm-200-pass-declarations"),
    ("a texture bound for indirect dispatches is not written", I,
     "        [self.commandBuffer trackRange:[texture directRange] write:[texture shaderStorageWritable]];\n", "", WRITES),
    ("a buffer that indirect dispatches inherit is not written", I,
     "            [self.commandBuffer trackRange:[slot.buffer directRange] write:true];\n", "            continue;\n", WRITES),
    ("a bound coded texture is converted when the commands run", I,
     "        directKernelTexture(self, texture, true);\n", "", WRITES),
    ("a declared coded texture is converted when the commands run", I,
     "        directConvertDeclared(self, _indirectResources);\n", "        (void)0;\n", WRITES),
    ("the commands do not know what is converted", I,
     "        replay->_conversions = _conversions;\n", "", WRITES),
]


def main(argv):
    if len(argv) == 2 and argv[1] == "count":
        print(len(MUTANTS))
        return 0
    if len(argv) == 2 and argv[1] == "list":
        for i, (name, path, _, _, case) in enumerate(MUTANTS):
            print(f"{i}\t{path}\t{name}\t{case}")
        return 0
    if len(argv) == 4 and argv[1] == "apply":
        source, wanted = argv[2], argv[3]
        text = open(source).read()
        for name, _, old, new, _ in MUTANTS:
            if name == wanted:
                if text.count(old) != 1:
                    return 1
                sys.stdout.write(text.replace(old, new))
                return 0
        return 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
