# formatwrites: shader writes to sRGB, extended-range and shared-exponent formats

A command-line program. It opens no window, asks for no permission and does not care whether the screen is locked. It takes
about three seconds on an M5 Pro; allow a minute on a tablet, whose shaders are compiled at the first run.

```sh
tooling/metal/probes/formatwrites/build.sh /tmp/formatwrites
/tmp/formatwrites            # every format; the last line is PASS or FAIL
/tmp/formatwrites --format BGRA8Unorm_sRGB
```

The rows of a format:

| Row | What it does |
| --- | --- |
| `Metal's table` | `MTLPixelFormatGetInfoForDevice` calls the format writable. MetalPerformanceShaders asks it and ends the program otherwise |
| `shader, private` / `shared` / `half` | a kernel stores 4096 colours, among them the light of every 8-bit sRGB code |
| `MPS blur, private` | `MPSImageGaussianBlur` from a texture of the format into another one, as Chess does |
| `window picture` | the same two into a drawable of a `CAMetalLayer` with `framebufferOnly = NO`; `SKIP` when the layer gives none |

Each result is copied to a buffer as bytes and compared with the CPU's: one code for the integer formats, the format's own step for
the float ones, and 1.2 % of light for the blur, whose weights are Apple's. `stored without the sRGB encoding` means the texture
unit wrote the light itself. Each format runs in a child process, so an assertion ends that format alone (`stopped by signal 6`).
The last six formats always worked: if one of them fails, look at the probe or the device first.

Measured on an M5 Pro, macOS 27.2: 15 formats, 0 failed. On a tablet: not run yet.
