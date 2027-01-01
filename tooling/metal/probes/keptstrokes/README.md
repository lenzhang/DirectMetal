# keptstrokes: earlier pen strokes stay while the next one is written

A command-line program for GitHub #44. It needs no pen and opens no window. About three seconds on an M5 Pro; allow a minute
on a tablet, whose shaders are compiled at the first run.

```sh
tooling/metal/probes/keptstrokes/build.sh /tmp/keptstrokes
/tmp/keptstrokes            # exit status: the number of parts that failed
```

| Part | What it does |
| --- | --- |
| `shaders` | 24 boxes, each added to a compressed texture by a draw that samples that texture while writing it, and shown by a draw that samples it while it is bound. Every pixel is compared with the CPU's. An Apple GPU cannot sample an attachment of its own pass, so both draws use framebuffer fetch there |
| `PencilKit` | three strokes in one live interaction of PencilKit's own renderer. Each frame lands in a texture of the program, and the first stroke must be in every frame of the other two. Nothing else holds that stroke: the renderer clears its kept texture once, and only the draw at the end of a stroke adds to it |

Read `PencilKit` first: it is the user's case. `gone in N of 120 frames` with N above 0 is the reported fault. If `shaders`
passes and `PencilKit` fails, the fault is not the order of these draws. `this macOS has no ...` means a private name of
PencilKit changed: the part says nothing about the GPU then.

Measured on an M5 Pro, macOS 27.2: both parts pass. On a tablet: not run yet.
