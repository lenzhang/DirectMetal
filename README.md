<!-- SPDX-License-Identifier: GPL-2.0-or-later -->
<div align="center">

<strong>简体中文</strong> · <a href="README.en.md">English</a>

<h1>DirectMetal</h1>
<p><strong>Native Metal 3 / Metal 4 Userland Graphics &amp; Compute Driver for Qualcomm Adreno 830 on macOS arm64e</strong></p>
<p>
  <a href="VERSION"><img alt="v1.3.6" src="https://img.shields.io/badge/version-v1.3.6-1769aa"></a>
  <img alt="macOS 27.3 arm64e" src="https://img.shields.io/badge/macOS-27.3%20arm64e-252a34">
  <img alt="Adreno 830 / SM8750" src="https://img.shields.io/badge/Adreno%20830-SM8750-a62137">
  <img alt="Metal 3 / Metal 4" src="https://img.shields.io/badge/Metal%203-Metal%204-5551a6">
  <a href="NOTICE"><img alt="GPL-2.0-or-later &amp; MIT" src="https://img.shields.io/badge/licence-GPL--2.0--or--later%20%26%20MIT-087865"></a>
</p>
<p>
  <a href="#start">快速上手</a> · <a href="#design">架构</a> · <a href="#features">功能矩阵</a> · <a href="#results">实测数据</a> ·
  <a href="#build">源码构建</a> · <a href="#gallery">图集</a> · <a href="#faq">常见问题</a> · <a href="#credits">致谢与许可</a>
</p>

<a href="docs/media/y12m-metal.jpg"><img src="docs/media/y12m-metal.jpg" width="49%" alt="Metal 三维基准测试场景"></a>
<a href="docs/media/r5u6-07-stk-race.jpg"><img src="docs/media/r5u6-07-stk-race.jpg" width="49%" alt="SuperTuxKart 比赛画面"></a>
<br>
<sub>Metal 3D 演示 · SuperTuxKart（GPL-3.0） · <a href="docs/media/SOURCES.md">早期版本真机截图与来源</a></sub>

</div>

## 为什么使用 DirectMetal？

DirectMetal 将 Metal 渲染与计算命令直接提交给 Adreno 830，无需 Vulkan 运行时。
从窗口合成、浏览器绘图到 MLX 推理，这些工作负载共用同一套驱动。
排查着色器问题可以从编译服务入手，排查画面异常则可以沿着命令缓冲区追踪 PM4 提交和最终显示输出。

**v1.3.6** 适用于已安装 UniXNU-piano 且 A830 用户客户端接口为 **ABI 6** 的系统。
各路径的真机实测与主机验证范围见下文实测数据表。

- **Direct 运行时**生成 Gen8 PM4 指令包。内核只在两次提交之间切换四条硬件环形队列，GMEM 渲染时为每个分块重放状态。
- **着色器编译**由独立进程 `MTLCompilerService` 负责。它加载 `libpiano_a830_compiler.dylib`，可用多个 CPU 核心并行编译不同管线。大型着色器改用稀疏位集，降低峰值内存占用。
- DPU 可直接扫描输出符合条件的 **UBWC5 无损压缩表面**。升级期间，驱动会区分压缩帧和线性帧。PianoA830 可为对齐的内存建立 2 MiB SMMU 块映射，并标记 64 KiB 连续映射区间。
- 在 **MLX 预填充**阶段，编译器为 [8×8 `simdgroup_matrix` 运算](tooling/metal/direct-a830/README.md#metal-simd-group-matrix-products)生成指令。解码时，在保留边界检查的前提下，可将两个相邻的 16 位半字读取合并为一次[双分量 `ISAM` 读取](tooling/metal/direct-a830/README.md#storage-and-tile-optimizations)。

<a name="start"></a>

## 快速上手 · 更新已安装的驱动

**新驱动随 UniXNU-piano 的完整升级一起安装，一般不需要单独更换。** 桌面只加载开机信任缓存里有的驱动，而信任缓存由完整升级写入。
UniXNU-piano `v1.3.1` 及更早版本不检查这一点：在那些版本上单独换成别的版本的驱动，重启后会没有桌面，请不要运行下面的命令。`v1.3.2` 起会先检查，不受信任的包会被拒绝，不改动任何文件。

目标系统需要支持增强包的 `piano-update`（自 `v1.0.0` 系列起内置纯 POSIX `sh` 解包，无需额外安装 Python 3.11+ 或 `zstd`）。
从 [DirectMetal Releases](https://github.com/lenzhang/DirectMetal/releases/tag/v1.3.6) 下载 `directmetal-1.3.6-arm64e.tar.gz`、`directmetal.manifest.json` 和 `SHA256SUMS`，**放在同一目录** `./packs/`（旧版 `.tar.zst` 清单仍受兼容支持）。
清单未签名，请核对 `SHA256SUMS` 中**清单文件**的摘要。预检成功后，第三行才会执行安装。

```sh
METAL_SHA256="$(awk '$2 ~ /(^|\/)directmetal\.manifest\.json$/ {print $1}' ./packs/SHA256SUMS)" && test -n "$METAL_SHA256" &&
sudo piano-update install --pack directmetal --from ./packs --manifest-sha256 "$METAL_SHA256" --dry-run &&
sudo piano-update install --pack directmetal --from ./packs --manifest-sha256 "$METAL_SHA256"
```

更新器读取当前驱动的 `MetalPluginName`，核对 ABI、压缩包和各文件的摘要。
校验不通过即停止安装，重命名失败时会回滚已替换的文件。
更新不会写入 EFI 系统分区（ESP）、内核或信任缓存。装好后请重启平板；在此之前，已打开的程序仍用旧驱动。
已经没有桌面的，见 [UniXNU-piano 的修复方法](https://github.com/lenzhang/UniXNU-xiaomipad8pro/blob/main/docs/directmetal-directinfer.md)。
详见[增强包兼容性说明](docs/directmetal-directinfer.md)。

<a name="design"></a>

## 架构

```mermaid
flowchart TB
    A["WindowServer · CoreAnimation · RenderBox '_RB4'"] --> B
    W["WebKit · Chromium · MLX"] --> B
    B["NativeAdrenoMetal6.bundle"] -->|AIR| C["MTLCompilerService<br/>libpiano_a830_compiler.dylib<br/>AIR → NIR → Freedreno IR3"]
    B --> D["libpiano_a830_direct.dylib"]
    C -->|Adreno ISA| D
    D --> P["4-Ring PM4 · Sync Fence ABI<br/>NativeAdrenoABI.h"]
    D --> S["IOSurface · UBWC5"]
    P --> K["PianoA830.kext"]
    S --> G["NativeGopDisplay.kext"]
    K --> GPU["Adreno 830"]
    G --> DP["DPU · Display"]
```

| 层次 | 职责 |
| --- | --- |
| 应用与系统框架 | WindowServer 与 Core Animation 合成桌面，RenderBox 提供双平面 `'_RB4'` 表面。WebKit 和 Chromium 通过图形后端调用 Metal，MLX 提交计算内核。 |
| [Metal 前端](tooling/metal/c179/) | `NativeAdrenoMetal6.bundle` 实现设备查询、资源管理、命令编码和管线创建，保留 `'_RB4'` 表面的 RGB 颜色。 |
| [编译服务](tooling/metal/direct-a830/service/) | 将 AIR 转为 Mesa NIR，由 Freedreno IR3 生成 Adreno 指令，再将编译结果交还客户端。 |
| [Direct 运行时](tooling/metal/direct-a830/) | 将绘制、计算调度和复制命令编码为 PM4，通过[同步栅栏 ABI](package/PianoA830/adreno830/NativeAdrenoABI.h) 跟踪依赖。 |
| 内核与显示 | `PianoA830.kext` 负责地址映射、调度和完成通知，`NativeGopDisplay.kext` 通过 DPU 输出符合条件的表面。两个内核扩展均由已安装的系统提供。 |

<a name="features"></a>

## Metal 功能矩阵

✅ 已可用 · 🟡 有条件或部分支持 · ❌ 暂不支持

| 状态 | 功能 | 当前实现与限制 |
| :---: | --- | --- |
| ✅ | 渲染、计算与复制 | 直接提交 PM4，支持分块渲染、缓冲区和纹理复制。 |
| ✅ | 桌面输出 | 支持线性帧与符合条件的 UBWC5 压缩帧，显示引擎可直接读取压缩帧。 |
| ✅ | 浏览器图形 | WebKit 通过 Mac2、Chromium 的 ANGLE 通过 Mac1 启用 ES 3 / WebGL 2。图集另有 Chrome WebGPU 实测画面。 |
| ✅ | Metal 3 / Metal 4 核心路径 | `MTLGPUFamilyMetal3`、`MTLGPUFamilyMetal4`、`Apple1/2/3/6/7` 与 `Mac2` 返回真；默认启用 Argument Buffers Tier 2、Read-Write Textures Tier 2（含顶点、片元与计算阶段的 32 位 `R32Uint`/`R32Sint` 纹理原子操作及纯 `ShaderAtomic` 用途纹理）、间接命令缓冲区（ICB）、光栅化速率图（RRM）与 `MTL4CommandQueue`/`MTL4Compiler`；动态缓冲区指针采用 `CompactResidentTable` 紧凑循环，保留只读指针片元着色器的硬件 `EARLY_Z`/LRZ 与跨绘制常量块复用。 |
| ✅ | 网格与对象着色器（Mesh / Object） | 默认启用 `supportsMeshShaders`、`supportsMeshRenderDynamicLibraries` 与 `supportsFunctionPointersFromMesh`；支持直接、非整除部分对象线程组（`drawMeshThreads:` 边缘分块）与间接绘制，以及 Metal 3 / Metal 4 下 Object、Mesh、Fragment 三阶段的动态库与可见函数表（ICB 内网格绘制与网格顶点放大仍返回假）。 |
| ✅ | 稀疏堆、稀疏纹理与 Placement Sparse | 默认启用 `supportsSparseHeaps`、`supportsSparseTextures` 与 `supportsPlacementSparse`（64 KiB 页块，着色器 `sparse_color::resident()` 由硬件直接回答，支持 Metal 3 资源状态编码器与 Metal 4 队列页映射更新）。 |
| 🟡 | 光线追踪（Compute Raytracing） | 默认启用计算阶段 `supportsRaytracing`（BVH 构建、更新、复制、压缩、相交函数表与 Ray Query）；渲染阶段光线追踪（`supportsRaytracingFromRender`）与 `MTLHeap` 加速结构子分配仍返回假。 |
| 🟡 | Apple1 · 手写与地图 | 返回真。平板实测：书写时较早的笔迹在 360 帧里没有一帧消失，地图（卫星图、混合图、整个地球）的 2,196 个命令缓冲区全部成功。PencilKit 等框架以 Apple1 判断帧缓冲读取；返回假时，书写中较早的笔迹会消失。VectorKit 随之选择的显式 imageblock 片元着色器与 `imageblockSampleLength` 渲染通道已实现（数据存放在隐藏的无内存颜色附件中）。带自有 imageblock 的 tile 函数仍不可用。 |
| 🟡 | Apple4 / Apple5 · 背景模糊 | 两者均返回假。启用 Apple4 会使 Core Animation 选择计算着色器模糊，实测 **14.1 ms/帧**，片元着色器路径为 **4.1 ms/帧**。真机还出现过桌面花屏。 |
| 🟡 | Tile 函数 | tile 函数仅支持隐式 imageblock。片元函数可使用显式 imageblock，每 16 字节占用一个空闲颜色附件；通用 tile shader 仍不可用。 |
| ✅ | MLX | 支持 `simdgroup_matrix` 8×8 矩阵乘加、任意位宽整数归约与相邻半字双分量 `ISAM` 合并读取，吞吐量取决于模型及负载。 |
| ❌ | 连续可变刷新率（VRR） | 系统可切换固定刷新率模式，驱动未提供自适应同步范围。 |

详见[家族查询对照实验](tooling/metal/c179/README.md)与[设备能力实现](tooling/metal/c179/direct/DirectDevice.inc)。
主机测试能检查命令编码，最终像素仍需在真机上核对。

<a name="results"></a>

## 实测数据与基准测试

**测试平台**为 Qualcomm SM8750 / Adreno 830、macOS 27.3 arm64e，桌面参考模式为 **3200×2136、120 Hz**。
显示模式适用于桌面测试。MLX 分别统计预填充和解码阶段每秒处理的 token 数。

| 证据状态 | 负载与条件 | 结果 |
| --- | --- | --- |
| 真机实测 | UBWC 桌面直出，2026-12-27，上游 `83f410ef7` | 305 帧压缩画面，解码错误 0 次 |
| 真机实测 | 四环提交，三个应用同时绘制，仅在提交之间切换，2026-12-28，`6f8e8539f` | 42/42 张离屏图像正确，SMMU 故障 0 次。此前在提交中途切换曾导致 7 张图像出错。 |
| 主机验证 | MLX `affine_qmm_t`，bfloat16 gs64 b4，ISAM 变体，32×32×32 分块，`df4bef3b8` | 指令分析显示每块线程间数据交换从 160 次降至 0 次，寄存器数从 24 降至 19 |
| 编译器实测 | 单个大型 QuartzCore 模糊着色器，稀疏位集，`5c309fd77` | 峰值内存 **713 MB → 275 MB**。两种方式编译的 546 个函数生成的代码一致。 |
| 主机验证 | 模拟数据卷上的增强包更新器 | 覆盖 ABI 和摘要校验、预检、重命名失败回滚 |
| 主机验证 | 天气粒子类只读参数缓冲区多指针片元着色器（`CompactResidentTable`） | IR3 反汇编全局原子指令降至 **0 条**，硬件寄存器保持 `EARLY_Z`，连续 16 次绘制复用 **1 份**片元驱动 UBO |
| 主机验证 | Blender 4.2–5.3 视口多通道管线（`dm-254`：离屏 `RGBA16Float` + `Depth32Float_Stencil8` + VS/FS 32 位图像原子 + 间接 `[[base_instance]]` + 折线叠加） | 管线编译、反射、双通道渲染与读回复制 **0 错误** |
| 已报告，待复测 | 120 Hz 下拖动窗口，帧间隔中位数 | **p50 8.33 ms**。尚未测量从输入到显示的端到端延迟。 |
| 已报告，待复测 | 桌面模糊，10 层 | **4.62 ms** |
| 已报告，待复测 | 地图卫星视图（Apple1 为假时，未走显式 imageblock 路径） | **50.7–65.2 fps**，命令缓冲区（CB）错误 0 次 |
| 待 Batch G 验收 | MLX `Qwen3-0.6B-4bit` · 预填充 / 解码 | **378 tok/s**（预填充目标为原来的 2.7×）/ **82–84 tok/s** |
| 待 Batch G 验收 | MLX `Qwen2.5-3B-4bit` · 预填充 / 解码 | **84 / 22.4+ tok/s** |
| 待签名产物核对 | 编译器动态库拆分前后体积 | 估算 **34.8 MB → 6.6 MB** |
| 已报告，待复测 | 大型着色器编译，使用稀疏位集前后的峰值内存 | **2.4 GB → 490 MB** |

表中提交号均来自 UniXNU-piano。“已报告”行在此仓库中没有配套的原始测试日志。
Batch G 复测 MLX 时还需记录提示词长度、生成长度、批大小和温控状态。
仅凭指令数变化无法推算 2.7× 的加速比。编译器体积仅指动态库。

<a name="build"></a>

## 从源码构建与打包

### 1. 在 Apple 芯片 Mac 上构建

安装含 macOS SDK 和 Metal 工具链的 Xcode、Python 3.11+、Git、Homebrew 和 Rustup。
在干净的仓库根目录执行以下命令。首次构建需联网获取指定版本的源码、Python 构建包及 Cargo 依赖。

```sh
brew install bison flex llvm ninja pkgconf zstd
rustup toolchain install nightly-2026-11-15 --component rust-src
export PATH="$(brew --prefix llvm)/bin:$(brew --prefix flex)/bin:$HOME/.cargo/bin:$PATH"
bash tooling/pipeline/bundle.sh "$PWD/out/metal"
```

如需复用本地源码，可将 `DIRECT_A830_MESA_GIT` 指向含有
`cecc0e96d7193c72356a31abb0cc589e4fc0415e` 的 Mesa 裸仓库，将 `DIRECT_A830_TRANSLATOR_GIT` 指向含有
`624bab3918de5b978e1101517abca2b4fa426565` 的 metal2vulkan 仓库。两项均可单独设置。

[构建脚本](tooling/pipeline/bundle.sh)重新链接仓库内归档的前端，校验临时签名与包内路径，
确认未带入 Vulkan ICD，并用模拟设备运行 Core Animation 测试。

### 2. 打包已签名的插件

```sh
python3 tooling/release/pack-enhancement-packs.py \
  --metal out/metal/pure-direct/NativeAdrenoMetal6.bundle --dist ./packs
shasum -a 256 ./packs/directmetal.manifest.json
```

[打包脚本](tooling/release/pack-enhancement-packs.py)读取 [VERSION](VERSION)，纳入
[15 个已校验的着色器库](prebuilt/mac/README.md)。可使用 `--shaders DIR` 按文件名替换自行构建的着色器。
请保留签名包的原始内容。清单记录架构、ABI、压缩包摘要和每个文件的路径、大小与 SHA-256。
自行构建时，将最后一条命令的输出保存为 `SHA256SUMS`，并通过可信渠道传递。

### 3. 运行主机测试

```sh
python3 scripts/ci/check-tree.py
python3 tooling/release/test-directmetal-directinfer-packs.py
python3 tooling/metal/test-turnip-icd-key.py
python3 tooling/metal/test-ws-ledger.py
python3 tooling/metal/test-metal-host.py
```

仓库检查覆盖许可、头文件引用和二进制输入。打包测试使用模拟可执行文件和真实着色器。
后两项工具测试分别核对 Turnip 缓存键和 WindowServer 事件记录。
后者需要支持 AddressSanitizer 和 UndefinedBehaviorSanitizer 的 C++20 编译器。
最后一条命令依赖 Xcode，运行前端与跟踪测试。

改动 `tooling/metal/direct-a830/` 或发布前，还要运行引擎测试，失败数必须为 0。打包命令和 CI 都不运行这些测试：

```sh
DIRECT_A830_ARCH=arm64 tooling/metal/direct-a830/build.sh --test
DIRECT_A830_ARCH=arm64 tooling/metal/direct-a830/build.sh --render-test
```

## 仓库目录

| 路径 | 内容 |
| --- | --- |
| [tooling/metal/c179/](tooling/metal/c179/) | Metal 对象、编码器、能力查询与 Core Animation 测试 |
| [tooling/metal/direct-a830/](tooling/metal/direct-a830/) | AIR 转换、IR3 集成、PM4 生成、编译插件与计算内核测试样例 |
| [tooling/metal/nam-ssbo-range/](tooling/metal/nam-ssbo-range/) | 归档前端与历史桥接补丁，部分旧构建流程依赖父仓库的 Git 历史 |
| [package/PianoA830/](package/PianoA830/) · [PianoDpu/](package/PianoDpu/) · [NativeGopDisplay/](package/NativeGopDisplay/) | 共享 ABI、指令包解码器与显示头文件 |
| [tooling/pipeline/](tooling/pipeline/) · [tooling/release/](tooling/release/) · [prebuilt/mac/](prebuilt/mac/) | 插件构建、增强包工具与着色器输入 |
| [docs/](docs/) · [scripts/ci/](scripts/ci/) | 增强包说明、截图来源与发布检查 |

<a name="gallery"></a>

## 图集

| 调度中心 · 采集 10.4 fps | SuperTuxKart · 采集 10.8 fps |
| :---: | :---: |
| [![调度中心展开与收起](docs/media/r5u6-g2-mission-control.gif)](docs/media/r5u6-g2-mission-control.gif) | [![SuperTuxKart 赛道实况](docs/media/r5u6-g4-stk-race.gif)](docs/media/r5u6-g4-stk-race.gif) |
| **Chrome · WebGL 2 · 20,000 个三角形** | **Chrome · WebGPU · 默认设置** |
| [![WebGL 2 测试场景](docs/media/r5u6-05-chrome-webgl.jpg)](docs/media/r5u6-05-chrome-webgl.jpg) | [![Chrome WebGPU 测试](docs/media/y12q-chrome-webgpu.jpg)](docs/media/y12q-chrome-webgpu.jpg) |

<p align="center">
  <a href="docs/media/r5u6-t1-testufo-chrome.jpg"><img src="docs/media/r5u6-t1-testufo-chrome.jpg" width="60%" alt="Chrome · TestUFO · 120 Hz"></a>
</p>

Chrome 中的 TestUFO 稳定运行 30 秒后显示 120 fps、120 Hz。
这些画面采集于 11 月和 12 月的早期版本。GIF 标注的是录制帧率。
详见[采集说明与 SuperTuxKart 署名](docs/media/SOURCES.md)。

<a name="faq"></a>

## 常见问题

<details>
<summary>可以直接安装在普通 Mac 或其他 Adreno 设备上吗？</summary>

插件依赖 UniXNU-piano 提供的 A830 用户客户端、显示集成与系统信任策略。
增强包只能更新已安装的系统，无法安装内核驱动或引导 macOS。

</details>

<details>
<summary>插件不带 Vulkan ICD，为什么仓库中还有 Turnip？</summary>

Direct 复用 Mesa 的编译器和内存布局代码，自行生成 PM4。仓库也保留了桥接补丁与测试。
早期赛车截图中的游戏通过 Metal 运行 Vulkan，这描述的是游戏调用图形接口的路径。

</details>

<details>
<summary>更新失败或应用仍在使用旧驱动时，该检查什么？</summary>

先核对清单摘要、正在运行的 ABI 和系统信任状态。已经启动的进程可能仍映射着旧代码。
同一用户空间重启后仍保留增强包。完整系统更新会替换用户空间，届时可重新安装兼容的增强包。

</details>

<details>
<summary>增强包里有 MLX 模型或 DirectInfer 吗？</summary>

MLX 使用 Metal 计算路径。模型权重不随驱动分发，面向 CPU 与 Hexagon 的 DirectInfer 也单独打包。

</details>

<a name="credits"></a>

## 净室实现与再分发

驱动独立实现所需接口。仓库包含开源组件、接口声明、文本链接桩以及项目自行构建的着色器，
**不分发 Apple 实现代码或厂商固件**。SDK 与 Metal 工具链由构建者自行提供。
再分发时，请按各组件的许可条款保留许可证和版权声明，并按要求提供相应源码。

## 开源致谢与许可

- **UniXNU** 与 **UniXNU-piano** 提供底层平台、内核集成与真机验证。
- **yzddmr6 / onepluspad-2pro-macos** 为编译服务接口和能力配置提供了上游实现，详见[编译服务来源](tooling/metal/direct-a830/service/UPSTREAM)。
- **sqlsec / Snapdragon-Hackintosh** 与 **xiaomipad-8pro-mainline** 推进了骁龙平台适配和 Linux 主线移植。
- **Mesa Freedreno / Turnip** 提供 IR3、寄存器定义和内存布局代码。**Apple `mlx`** 提供验证计算路径的机器学习负载。
- 感谢 **NativeMetal**、**AdrenoMetal**、**metal2vulkan** 项目，以及参与开发、测试和文档工作的所有上游维护者与社区贡献者。

项目采用 [GPL-2.0-or-later](LICENSE)。各组件保留 [MIT](LICENSES/MIT.txt)、BSD 等原有许可。
详见 [NOTICE](NOTICE)、[组件许可证](LICENSES/)及[上游版本记录](tooling/metal/UPSTREAM)。
