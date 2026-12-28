<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
# 展示素材来源 · Capture notes

这七份素材来自 UniXNU-piano 的 `docs/media/`，保留已脱敏的原文件。截图记录的是对应日期的系统，不能用来判定本次候选版的帧率。两段 GIF 的帧率是采集速度。

All seven files are unchanged copies of the scrubbed captures on UniXNU-piano's `main` branch.
The installed builds predate this release candidate. GIF rates describe capture cadence.
The dates, methods and privacy edits below follow the upstream media log.

| Capture | Installed build · date | Scene and capture method |
| --- | --- | --- |
| [y12m-metal.jpg](y12m-metal.jpg) | v13.1y12m · 2026-11-26 | Metal 3D benchmark scene. Native display framebuffer readback, decoded to 8-bit colour and scaled to a 1600 px JPEG. Menu bar status area blurred. |
| [y12q-chrome-webgpu.jpg](y12q-chrome-webgpu.jpg) | v13.1y12q · 2026-11-27 | Chrome WebGPU on a local test page, default flags. Flip-source framebuffer readback, BGRA8, 3200 × 2136 → 1600 × 1068. Signed out, reviewed, EXIF/XMP/ICC and comments stripped. |
| [r5u6-05-chrome-webgl.jpg](r5u6-05-chrome-webgl.jpg) | w49-r5u6 · 2026-12-06 | Chrome WebGL 2 test page, 20,000 triangles. |
| [r5u6-07-stk-race.jpg](r5u6-07-stk-race.jpg) | w49-r5u6 · 2026-12-06 | SuperTuxKart race. The game used Vulkan over Metal on this build. |
| [r5u6-t1-testufo-chrome.jpg](r5u6-t1-testufo-chrome.jpg) | w49-r5u6 · 2026-12-06 | TestUFO in Chrome, settled for at least 30 s. The page reports 120 fps at 120 Hz. |
| [r5u6-g2-mission-control.gif](r5u6-g2-mission-control.gif) | w49-r5u6 · 2026-12-06 | Mission Control opening and closing, captured at 10.4 fps. |
| [r5u6-g4-stk-race.gif](r5u6-g4-stk-race.gif) | w49-r5u6 · 2026-12-06 | SuperTuxKart race, captured at 10.8 fps, 640 px wide. |

PianoSnap captured the December scenes with ScreenCaptureKit. The JPEGs come from
3200 × 2136 composited frames scaled to 1600 px wide. The GIFs use complete frames
from a burst, encoded through MP4 with a generated palette. Notification banners
were dismissed, network names were hidden and EXIF/IPTC metadata was removed.

Both racing captures show [SuperTuxKart](https://supertuxkart.net/) (GPL-3.0).
[TestUFO](https://www.testufo.com/) is the Blur Busters refresh test. Chrome,
macOS and other depicted interfaces and artwork belong to their respective owners.
The driver licence does not relicense the material shown on screen.

Verify the [capture digests](SHA256SUMS) from the repository root.

```sh
(cd docs/media && shasum -a 256 -c SHA256SUMS)
```
