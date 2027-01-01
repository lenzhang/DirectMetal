# keptstrokes: earlier pen strokes stay while the next one is written

A command-line program for GitHub #44. It needs no pen, no window and no root. About ten seconds on an M5 Pro; allow a minute
on a tablet, whose shaders are compiled at the first run.

```sh
tooling/metal/probes/keptstrokes/build.sh /tmp/keptstrokes
/tmp/keptstrokes                                     # all parts; exit status: the number of parts that failed
/tmp/keptstrokes --fetch yes 0 2 3                   # the same with PencilKit told that the GPU has framebuffer fetch
/tmp/keptstrokes --bundle /path/NativeAdrenoMetal6.bundle 0 2 3     # with a driver that is not installed
```

| Part | What it does |
| --- | --- |
| `shaders` | 24 boxes, each added to a compressed texture by a draw that samples that texture while writing it, and shown by a draw that samples it while it is bound. Every pixel is compared with the CPU's. An Apple GPU cannot sample an attachment of its own pass, so both draws use framebuffer fetch there |
| `0`, `2`, `3` | three strokes in one live interaction of PencilKit's own renderer, in that blending mode. Each frame lands in textures of the program, and the first stroke must be in every frame of the other two. Nothing else holds that stroke: the renderer clears its kept textures once, and only the draw at the end of a stroke adds to them |

PencilKit's blending modes, from macOS 27.2's own classes: a plain `PKCanvasView` has mode 0, one picture. The drawing inside a
note (`PKTiledView` as PaperKit makes it, six-channel blending on and snapshots off) has mode 2: an *add* and a *multiply* layer
over the page. Mode 3 is the same for transparent layers. Dark mode goes back to 0.

`--bundle` changes the driver of this process only, PencilKit included: `MTLCreateSystemDefaultDevice` itself gives that
bundle's device. The program prints the driver image it loaded and stops with status 65 if that is not the one asked for. The
bundle has to have the name of the installed one (`NativeAdrenoMetal6.bundle`).

## What a failure means

PencilKit asks `supportsFamily:Apple1` and takes the answer for framebuffer fetch. With NO, its shader
`sixChannelBlend_fragment` takes the picture so far from two textures (slots 1 and 5), and PencilKit sets slot 1 to nil and never
sets slot 5. An unset texture reads zeros, in Metal and in this driver. The draw has no blending and covers the whole picture, so
what was there is replaced by the present stroke alone, and in mode 2 the multiply layer becomes zero: black.
Mode 0 uses other shaders, whose textures are set.

- `2` and `3` fail, and pass with `--fetch yes`: this is the cause, and no order or cache setting of the driver can cure it.
- `2` and `3` pass without `--fetch`: the explanation above is wrong on this GPU.
- `0` or `shaders` fail: the order of draws that sample their own attachments (W-571, bundle case 263).

Measured on an M5 Pro, macOS 27.2: all parts pass. With `--fetch no`, 0 passes, 2 and 3 lose the first stroke in 118 of 120
frames, and the page of 2 is black. (An Apple GPU cannot sample its own attachments, so the strokes are a little thinner there
with `--fetch no`; the loss does not come from that, as 0 shows.) On a tablet with the driver of 3c34c20 (Apple1 = NO):
`shaders` and `0` pass, 2 and 3 lose the first stroke in 118 of 120 frames; with `--fetch yes` all pass. That confirmed the cause,
and the driver answers Apple1 YES since.
