# lw.PPOCR.C

[![技术报告 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25819316.svg)](https://doi.org/10.5281/zenodo.25819316)

[English](README.md) | 简体中文

轻量级纯 C OCR 运行时，支持 PP-OCRv6 Tiny、Small、Medium，以及多语言识别与文档处理。
原生运行时可直接加载项目支持的官方 ONNX 模型，也兼容 LWM。部署时无需 Python、
OpenCV 或 ONNX Runtime。[ONNX 加载范围](docs/onnx-runtime.md)

## 快速开始

| 我想做什么 | 从这里开始 |
|---|---|
| 双击体验基础 OCR | 从 [GitHub Releases](https://github.com/lxw112190/lw.PPOCR.C/releases) 下载 `*-ocr-demo.html`，在浏览器打开 |
| 体验新版文档处理 | 启动 [WinForms 文档工具](examples/csharp-document-winforms/README.md)，先选模式，再点「加载样图」和「运行」 |
| 集成到现有程序 | 查看 [C API](docs/c-api.md) 或[命令行示例](#c-命令行完整-ocr) |

Windows x64 源码体验需要 .NET 10 SDK、CMake、Visual Studio C++ 工具和 Git LFS。
在仓库根目录执行以下命令。首次获取模型和样图需要联网，识别在本机运行。

```powershell
git lfs pull
python -m pip install -r requirements-converter.txt
.\examples\csharp-document-winforms\Start-Demo.ps1 -FetchSamples
```

## v1.4.0 文档处理与多语言 OCR

[Windows 便携版](https://github.com/lxw112190/lw.PPOCR.C/releases/download/v1.4.0/lw.PPOCR.C-1.4.0-winforms-windows-x64-net48.zip)
新增 PP-DocLayoutV4、区域矫正和字符过滤。服务端可通过[文档 HTTP API](docs/http-api.md) 接入。
本版加速了 x64 CPU 上的版面分析和多语言识别，修复了多线程字符过滤后释放引擎时可能发生的崩溃。

当前源码包含 **18 个 ONNX 扩展模型**和一个 **Windows x64 WinForms 文档体验工具**，
可以离线体验文档处理与多语言 OCR。

| 功能 | 使用模型 | 输出 |
|---|---|---|
| 基础 OCR | PP-OCRv6 Tiny / Small / Medium 的 DET 和 REC，按需使用共享 CLS | 文字、置信度、检测框 |
| [整页扶正](models/extensions/README.md#document-orientation) | PP-LCNet_x1_0_doc_ori | 0° / 90° / 180° / 270° 整页方向 |
| [版面分析](models/extensions/README.md#page-layout-analysis) | PP-DocLayoutV3 | 区域类别、阅读顺序和多边形 |
| [版面分析与区域矫正](models/extensions/README.md#pp-doclayoutv4-and-region-rectification) | PP-DocLayoutV4 | 25 类区域、阅读顺序、四边形和矫正裁剪 |
| [CTC 字符白名单与黑名单](docs/c-api.md#ctc-character-allowlists-and-blocklists) | PP-OCR REC | 识别金额、编号等有字符约束的字段 |
| [表格分类与转 HTML](models/extensions/README.md#table-structure-and-text) | PP-LCNet_x1_0_table_cls 分类；SLANet_plus 解析结构，搭配 OCR 填字 | 有线或无线、单元格、合并结构及 HTML |
| [文档展平](models/extensions/README.md#document-unwarping) | UVDoc | 与原图同尺寸的展平图，可继续 OCR |
| [印章文字识别与效果图](models/extensions/README.md#seal-text-detection) | PP-OCRv4_mobile_seal_det 检测，搭配所选 REC | 印章文字轮廓、校正后的文字识别结果 |
| [11 种 PP-OCRv5 语言模型](models/extensions/multilingual.md) | 按语言或文字选择 REC，使用配套字典 | UTF-8 文本 |

| 入口 | 当前源码覆盖 |
|---|---|
| 原生 C API | 18 个扩展模型，包含 PP-DocLayoutV4、表格分类和表格结构识别 |
| WinForms 文档工具 | 从源码启动，提供八种模式，含 V4 版面分析与区域矫正 |
| 便携 WinForms | PP-OCRv6 字符过滤、V4 版面分析与区域矫正 |
| 离线 HTML 和浏览器 SDK | PP-OCRv6 OCR |

### 实测效果

**版面分析。** 蓝框标出文档区域，右侧列出类别、置信度和阅读顺序。样图共检出 13 个区域。

![WinForms 版面分析，左侧显示页面的区域轮廓，右侧列出类别和阅读顺序](docs/images/document-winforms-layout.png)

**表格转 HTML。** 左侧是无线表格原图，右侧是 SLANet_plus 与 EnglishV5 的实际导出结果。
在 WinForms 选择「表格转 HTML」和 `en`，加载样图后点击「运行」和「保存 HTML」。

![无线表格原图与实际导出的 HTML，对照可见 6 行 4 列及合计 235.80](docs/images/document-table-html.png)

[原生 API、模型指南与验证结果](models/extensions/README.md)

## 下载与兼容性

C ABI v1 与 WASM Host ABI v1 的稳定范围继续以 Tiny 为准。Small、Medium 和新文档扩展
按各自验证范围使用。上一版 ARM64 优化见 [v1.2.2 发布说明](docs/release-notes-v1.2.2.md)。

请从 [GitHub Releases](https://github.com/lxw112190/lw.PPOCR.C/releases) 按用途下载：

| 用途 | Release 文件 | 说明 |
|---|---|---|
| 双击使用离线 OCR | `*-ocr-demo.html` | Tiny，手机和通用场景首选 |
| 体验更大浏览器模型 | `*-ocr-demo-small.html` / `*-ocr-demo-medium.html` | Preview 附属产物；Small 按需选择；Medium 桌面优先 |
| 网页集成 OCR | `*-web-sdk.js` / `*-web-sdk-small.js` / `*-web-sdk-medium.js` | `LwPpocr` API 相同，内嵌模型不同 |
| 原生 C/C++ | `*-windows-x64-msvc.zip` / `*-linux-x86_64.tar.gz` | 默认内置 Tiny |
| 体验 OCR、字符过滤和版面矫正 | `*-winforms-windows-x64-net48.zip` | Windows 10/11 x64、.NET Framework 4.8，内置三档 OCR 模型及 PP-DocLayoutV4 |
| Android ARM64 | `*-android-arm64.aar` / `*-android-arm64-demo.apk` | Preview 附属产物；`arm64-v8a`、`minSdk 21`、Tiny |
| 桌面 Java/JNI | `*-java-jni-windows-x64.zip` / `*-java-jni-linux-x64.tar.gz` / `*-java-jni-macos-arm64.tar.gz` | Preview 附属产物；Java 8+ 控制台接入 |
| Node.js | `*-node-wasm.zip` | Node 18+ 原始 WASM 包，Tiny |
| 原生端切换模型 | `*-ppocrv6-{tiny,small,medium}-runtime.zip` | 带 manifest 和哈希的命名空间模型包 |

下载产物时请同时下载并验证校验文件。Android 的 `SHA256SUMS.txt` 同时覆盖 AAR 和 APK，
其他主要产物使用同名 `.sha256`。不要混用不同 Release 的二进制、SDK、模型或字典。
从 `0.1.x` 升级时应整体替换同一版本的配套文件，并重新编译 Native/Managed 调用方，
因为 LWM 仍是内部 Preview 格式。详见[开发包说明](docs/package.md)和
[模型选型矩阵](docs/supported-models.md)。本版变更见 [v1.4.0 发布说明](docs/release-notes-v1.4.0.md)，
发行验证见[发布检查清单](docs/release-readiness-v1.4.md)。
已批准的 1.0 稳定范围记录在
[`ci/stable-release-scope.json`](ci/stable-release-scope.json)；Small、Medium、
Android、Java/JNI、ARM64 和 LoongArch64 仍明确标记为 Preview。

## 主要功能

- 完整 OCR：文字检测（DET）→ 可选方向分类（CLS）→ 文字识别（REC）；
- 独立的 DET、CLS、REC 公共 C API；
- 纯 C11 核心，公共 ABI 不暴露 C++、STL 或第三方库类型；
- 支持标量、x86 SSE2/AVX2、AArch64 NEON 和 LoongArch LSX 运行时自动分派，
  不支持对应 SIMD 时自动回退；
- 完整 OCR 在 DET 后使用独立 CLS/REC worker 并行处理文字行；原生 64 位默认使用进程
  可用逻辑处理器数且最多 8 个，x86 与 WebAssembly 默认 1 个，可通过
  `lw_ocr_options.worker_count` 调整；
- 原生 64 位完整 OCR 默认按物理核心数选择最多 8 个算子线程。DET 先使用这笔预算，REC
  再按实际参与的行 worker 分配。原生 x64 可选最多 16 个逻辑处理器的配置。
  [x64 线程预算](docs/full-ocr-profile.md#native-x64-thread-budget)
- 输入为调用方已经解码的 BGR8 图像，核心库不绑定具体图片解码库；
- 提供 C 命令行示例、C# WinForms Demo、桌面 Java/JVM JNI 示例、原生 HTTP/Web Demo
  和单文件离线 WASM Demo；
- 单文件 WASM Demo 支持选择、拖拽或直接粘贴截图进行图片 OCR，也可在本地打开 PDF，按当前页或全部页面顺序 OCR，并导出分页 JSON；
- WinForms 测试工具支持拖放图片、切换模型目录和 OCR 工作器数量，并记录平均/P95耗时；
- 自定义 LWM v0.1 模型格式，加载时执行边界、结构和校验和检查；
- 调用方拥有输入和输出缓冲区，内存容量不足时返回明确错误，不在 ABI 两侧交叉释放内存。

## 处理流程

```text
PP-OCR ONNX 模型
        │
        ▼
纯 C ONNX 导入器 → 既有内部 IR
        │
旧 .lwm ─┤
        ▼
同一个纯 C 推理运行时
        │
        ├── DET 文字检测
        ├── CLS 方向分类（可选）
        └── REC 文字识别
```

完整 OCR 接口接收一张 BGR8 图片，返回按阅读顺序排列的文字行。每行包含四点坐标、
检测分数、识别分数、方向分类结果以及 UTF-8 文本在调用方文本缓冲区中的偏移和长度。

## 当前支持范围

- 模型：PP-OCRv6 Tiny（默认），Small/Medium（可选 preview，独立模型包与浏览器产物）；
- 精度与设备：FP32、CPU；
- 指令集：标量、x86 SSE2/AVX2、AArch64 NEON、LoongArch LSX；
- 线程模型：单个 OCR 句柄仍由调用方串行使用；句柄内部先以独立 CPU 预算执行 DET，
  再并行处理不同文字行。多个句柄也可以由应用自行并行调度；
- 首要平台：Windows x64、Linux x64；
- 手动客户构建工作流可生成原生 Linux ARM64 包，以及经 QEMU 验证的实验性 Linux
  LoongArch64 包；客户实体机验证仍是独立门槛；
- 兼容目标：Windows 7 x86；
- 模型格式：LWM v0.1，当前作为内部 Preview 格式使用。

平台支持分为源码兼容、CI 验证和实体机验证三个层次。不要仅凭某个平台能够编译，便认为
所有发行版和硬件都已经得到验证。具体说明请查看
[`docs/package.md`](docs/package.md) 和 [`docs/architecture.md`](docs/architecture.md)。
ARM64 的 NEON 路径覆盖 packed pointwise、常规 2×2 和 stride-2 3×3 卷积、
3×3/5×5 深度卷积以及 2×2 转置卷积。LoongArch64 通过 Linux HWCAP 检测 LSX/LASX，
有 LSX 时使用 LSX packed
pointwise Conv（LASX CPU 本轮也复用 LSX 内核），否则回退标量。两者都不能直接套用
amd64 的 SSE2/AVX2 性能数据，LoongArch 性能仍需客户实体机验证。
仓库还提供手动的
[ARM64 OCR 性能工作流](docs/arm64-performance.md)，用于采集原生 OCR 分阶段耗时、
算子耗时、线程扩展和 RSS。
另外提供手动的
[`Windows x64 OCR 性能分析`](docs/engine-comparison.md)，在 AVX2 runner 上采集
DET/CLS/REC 分阶段、算子、REC 宽度和 RSS，作为定向 x64 优化前的基线。

## 性能快照与口径

### BM1684 ARM64 真机

在同一台 8 核 Cortex-A53 盒子上配对比较源码构建 `88c2291` 与 `c097a5b`。
启用 CLS，REC 自适应宽度上限为 960，计时从 BGR 像素输入到 OCR 结果返回。
输入来自仓库自带的 500×500 样例及其变体。Tiny 和 Small 各做两轮配对，Medium 做一轮。

| 模型 | 行 workers | 输入数 | 完整 OCR 耗时 | 峰值 RSS |
|---|---:|---:|---:|---:|
| Tiny | 8（默认） | 4 | 4.15 → 3.58 秒 | 158.0 → 163.1 MiB |
| Small | 8（默认） | 2 | 6.71 → 5.45 秒 | 302.4 → 306.2 MiB |
| Medium | 4 | 1 | 26.77 → 23.19 秒 | 476.0 → 477.3 MiB |

每组的文本、坐标和分数校验值均一致。[完整数据与测试口径](docs/release-notes-v1.2.2.md#bm1684-full-ocr)

### Windows x64

本机 Windows x64 Release 构建（已包含 `ac59a3b` 引入的 compiled REC 常量共享）
在项目自带的 500×500 测试图上，
以最大 `REC target_width = 960`（自适应宽度上限）测量完整原生 OCR。
测试机器为 AMD Ryzen 7 7735H（8 核/16 线程）、Windows 10、15.24 GiB 内存，
实际后端为 AVX2。每组预热 1 次、测量 3 次，独立进程重复 3 轮；下表取各进程
OCR 平均耗时和进程峰值工作集的中位数：

这份源码构建快照启用了 resident REC widths 和实验 Conv3x3 dispatch，不是默认
tag 发行包的实测结果；下方链接的基线文档明确记录了这些开关。

| 模型 | 1 worker | 4 workers | 1 worker 峰值工作集 | 4 workers 峰值工作集 |
|---|---:|---:|---:|---:|
| Tiny | 112.68 ms | 54.09 ms | 84.3 MiB | 100.6 MiB |
| Small | 375.91 ms | 217.74 ms | 198.5 MiB | 233.8 MiB |
| Medium | 1,217.17 ms | 979.30 ms | 744.8 MiB | 763.2 MiB |

峰值工作集包含模型初始化和 benchmark 额外创建的 DET handle。各组均返回 16 行，
同一模型的文本校验值在 1/4 worker 间一致。这是本机快照，不是跨机器的耗时或内存保证。
[本机配置及修改前后配对测量](docs/performance-baseline.md#compiled-rec-packed-constant-sharing-snapshot-2026-09-25)
见性能文档；版本间比较另见[同机配对 x64 CI 对照](https://github.com/lxw112190/lw.PPOCR.C/actions/runs/36099882256)。

为保证新闻正文等长文字行的识别精度，C 完整 OCR Demo、离线 HTML、Java/JNI 和 C# Demo
使用 `REC target_width = 960` 作为最大宽度。完整 OCR 会按文字行宽高比自动选择
192/320/480/640/960，按宽度排序后成批执行，并且每个 worker 最多只保留两个具体宽度的
REC Session；独立 REC API 和公共 C ABI 默认值也是 960，如需复现旧的低延迟配置可显式
设置为 320。早期本机 fixed-960 与 adaptive-960 对比中，16 行样本单工作器降低 31.09%，
四工作器降低 17.39%；
长文字占比较高的文章样本分别降低 13.38% 和 5.61%，两组测试的 OCR 文本校验值均一致。

## 目录说明

```text
include/                     公共 C API
src/runtime/                 模型加载、校验、Shape/内存规划和图执行器
src/kernels/                 可移植的标量算子
src/simd/                    SSE2/AVX2、NEON、LSX 优化及 CPU 特性检测
src/ppocr/                   DET、CLS、REC 和完整 OCR 流程
converter/                   ONNX 到 LWM 的开发期转换工具
examples/                    C、C# WinForms、HTTP/Web 示例
models/                      示例模型、字典和测试图片
tests/                       ABI、算子、流水线、真实模型及安装包测试
docs/                        设计、API、模型和性能文档
```

## 编译环境

- CMake 3.20 或更高版本；
- 支持 C11 的编译器；
- 构建默认启用的 HTTP Demo 时，需要支持 C++11 的编译器；
- Python 3.9 或更高版本，用于模型转换和部分自动化测试；
- 转换工具依赖见 `requirements-converter.txt`。

Windows 推荐使用 Visual Studio 2022 的 MSVC 工具链；也可以在 VS Code 中配合 CMake 和
Ninja 使用。Linux 推荐 GCC 或 Clang。

## 编译与测试

### Windows（Visual Studio 生成器）

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

### Windows 或 Linux（Ninja）

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

Windows 上使用 MSVC + Ninja 时，请先打开“x64 Native Tools Command Prompt for VS 2022”，
或者先执行 Visual Studio 的开发环境初始化脚本。仅把 `cl.exe` 加入 `PATH` 不够，因为
编译器还需要标准库头文件、Windows SDK 头文件和链接库路径。

默认构建会生成：

- 静态和动态纯 C 库；
- `lw-recognize-ppm`、`lw-classify-ppm`、`lw-detect-ppm`、`lw-ocr-ppm` 示例；
- `lw-rec-benchmark` 与 `lw-ocr-benchmark` 基准程序；
- `lwm-inspect` 模型检查工具；
- `lw.PPOCR.C.HttpServer` 原生 HTTP 服务及 Web 测试页。

## 快速体验

### C 命令行完整 OCR

核心库接收 BGR8 像素。为了保持示例简单且不引入图片库，C 命令行 Demo 使用 P6 PPM：

```powershell
.\build\Release\lw-ocr-ppm.exe `
  .\build\models\det.lwm `
  .\build\models\cls.lwm `
  .\build\models\rec.lwm `
  .\build\models\ppocr_keys.txt `
  .\build\models\sample.ppm
```

该完整 OCR Demo 默认使用质量优先配置 `rec_max_width=960`，并在运行时按文字行
宽高比自适应选择 192/320/480/640/960。也可以显式传入 `192`、`320`、`480`、
`640` 或 `960` 做对比；例如最后追加 `320` 可复现较低宽度配置。公共 C API 和
独立 REC API 的默认 `target_width=960`，以保留常规长文本的识别细节。

使用 Ninja 时，程序通常位于 `build/bin/` 或 CMake 输出中显示的位置，不需要
`Release` 这一层目录。

已整理的 PP-OCRv6 模型输入由
[`models/ppocrv6-models.json`](models/ppocrv6-models.json) 统一登记，包含
Tiny、Small、Medium 的 DET/REC；三个变体共用 Tiny CLS，Small 和 Medium
共用 `PP-OCRv6_small_rec_dict.txt`。Tiny 仍是现有集成的默认模型；Small、
Medium 已成为可选 preview 变体，通过独立 Runtime Model Pack 和浏览器
SDK/HTML 发行。它们的 Native/Web 完整 OCR golden 已进入 Release 门禁，
但 LWM 格式仍是内部 Preview；C ABI v1/WASM Host ABI v1 已冻结。选择建议见
[`docs/supported-models.md`](docs/supported-models.md)，项目自有测试语料见
[`docs/full-ocr-golden-corpus.md`](docs/full-ocr-golden-corpus.md)。

### HTTP OCR 与 Web 页面

HTTP Demo 使用原生 C++ 和 vendored `cpp-httplib`，没有 .NET 运行时依赖：

```powershell
.\build\bin\lw.PPOCR.C.HttpServer.exe --host 127.0.0.1 --port 8787
```

浏览器打开 `http://127.0.0.1:8787/`，即可上传图片。新版 `/api/v1` 提供完整 OCR、单行识别、
字符框和字符过滤，以及版面分析、表格转 HTML、印章识别、文档展平与 Markdown 导出。
使用 `--model-root models` 指定仓库模型目录，即可在模型就绪后使用扩展功能。
请求格式、模型部署和兼容旧接口的方式见 [HTTP API](docs/http-api.md)。

### 单文件离线 WASM Demo

安装并激活 Emscripten SDK 后（确保 `emcmake` 已在 `PATH` 中），可以用 Ninja 生成一个自包含的离线页面：

```powershell
emcmake cmake -S . -B build-wasm -G Ninja -DCMAKE_BUILD_TYPE=Release -DLW_BUILD_HTTP_DEMO=OFF -DBUILD_TESTING=OFF
cmake --build build-wasm --target lw-ocr-js lw-ocr-html
```

Windows 下可在 emsdk 目录运行 `emsdk_env.bat`，或按 emsdk 文档使用对应的环境初始化脚本；不同安装位置无需修改上述构建命令。

构建会生成两个自包含的浏览器产物：

- `build-wasm/lw-ppocr.js` 是可复用的 JavaScript SDK，通过
  `LwPpocr.create()` 创建实例，支持 File、Blob、ImageData 和 Canvas 输入，浏览器允许时
  在 Worker 中执行，并返回带版本号的结构化结果；
- `build-wasm/ocr-demo.html` 内嵌同一份 SDK 和响应式示例界面，可以直接双击打开，不需要
  启动 HTTP 服务；默认还内嵌按需加载的 PDF.js，用于把本地 PDF 页面渲染为 Canvas。
  同时内嵌 PDF.js 6.3.289 的 `jbig2.wasm`、`openjpeg.wasm` 和 `qcms_bg.wasm`，
  支持离线渲染常见扫描 PDF 格式。PDF.js 不进入 `lw-ppocr.js`、纯 C Runtime 或公共 C ABI。

浏览器默认使用 Tiny。Tagged Release 还会在真实 OCR 与生命周期门禁通过后提供
独立命名的 Small、Medium SDK/HTML。手机优先选 Tiny；Small 应结合真实语料和目标设备
验证后再启用；Medium 因耗时和内存显著增加，定位为桌面优先的 preview。三者使用同一套 SDK API。
WASM 性能与内存回归的优化重点是 Tiny 和 Small；Medium 保留按需兼容性测试，
不作为浏览器性能目标，其可运行不代表达到 Tiny/Small 的耗时或内存水平。

单文件页面的图片入口包括文件选择、拖拽和 `Ctrl+V`/`⌘V` 粘贴截图。粘贴只会
准备本地预览，不会自动开始 OCR；剪贴板图片同样不会上传到网络。

页面支持选择输出阅读顺序：横排从左到右、竖排从右到左（传统古籍）、
竖排从左到右。该设置只调整结果顺序，不改变检测框坐标、置信度或模型推理。

对限制 Blob module Worker 的手机 WebView，PDF.js 会自动切到主线程兼容模式；缺少
`Blob.arrayBuffer()` 时改用 `FileReader`。页面会显示可复制的诊断报告，区分组件初始化、
文件读取、PDF 解析和页面渲染失败。桌面浏览器的手机视口测试只验证响应式布局，具体手机
兼容性仍以目标 Android/iOS 设备上的完整 CI 产物实测为准。

SDK 会按照 Runtime 返回的真实容量分配并复用输入/输出缓冲区。接入方法见
[`docs/web-sdk.md`](docs/web-sdk.md)，单 HTML 的直接使用与定制见
[`docs/standalone-html.md`](docs/standalone-html.md)，导出字段见
[`docs/ocr-export-schema.md`](docs/ocr-export-schema.md)。

大图可在界面的“原图上限(百万像素)”中按需调高，例如100表示1亿像素；默认仍为40。
C# 新构造重载会同步解码和原生 DET 上限，x64 允许配置至2亿，x86 保持最多4000万。
单个文字框裁剪仍限制1600万，调高上限不保证内存足够，详见[大图接入说明](docs/managed-demos.md#large-image-pixel-policy--大图像素上限)。

### Android ARM64 Native Preview

仓库现在提供实验性的 Android Native SDK，位于 android/，仅支持 arm64-v8a 和
minSdk 21。SDK 由 Kotlin/Java API、JNI 桥接和现有纯 C Runtime 组成，模型完全离线，
不申请网络或存储权限；示例 Demo 使用系统图片选择器。

本机不需要安装 Android Studio、SDK、NDK 或模拟器。GitHub Actions 会生成 AAR、
Demo APK，并检查 AArch64 ELF、native 依赖、模型 assets 和 APK 权限；同时编译纯
Java `demo-java` 的 Debug/Release 变体但不上传。CI 通过不代表
已经完成具体手机的 OCR、内存、温度和厂商 ROM 验证。详见 android/README.md。

### 桌面 Java/JVM JNI 示例

开发包现在还包含一个克制的 Java 8+ 控制台消费者示例，位于
`examples/java-jni/`，目前在 Windows x64、Linux x64 和 macOS ARM64 上由 CI 验证。它使用
标准库 `ImageIO` 读取 JPEG/PNG/BMP，通过 `lw_ppocr_java` 调用现有 C ABI，
保留只返回按阅读顺序排列文字的兼容 API，同时提供包含原图四点坐标、检测分数和
识别分数的不可变 `OcrResult`/`OcrLine` 详细结果 API。该示例不包含 UI、Android、
Maven 构件、native 自动加载或模型下载。详见
[`examples/java-jni/README.zh-CN.md`](examples/java-jni/README.zh-CN.md)。
同一个 workflow 还会发布带 SHA-256 校验的 Windows/Linux/macOS Java JNI bundle，
用于 CI 验证后的集成测试；正式 tagged release 会把同一份已验证内容重新打包为带版本号的 ZIP/TAR.GZ 资产。

### Node.js WASM 发行包

Emscripten 构建同时提供官方 Node.js 原始发行包，包含 `runtime.cjs`、
PP-OCRv6 Tiny 的 DET/CLS/REC 模型、字典、manifest 和校验文件，不需要
从单文件 HTML 中解析 Runtime，也不依赖 npm 运行时包：

```bash
cmake --build build-wasm --target lw-node-wasm-package
node tests/node/smoke.cjs \
  --package build-wasm/node-wasm \
  --sample build-wasm/models/sample.ppm
```

生成的 `lw.PPOCR.C-<version>-node-wasm.zip` 支持 Node.js 18 及以上版本。
Runtime 通过现有 WASM Host ABI 接收 BGR8 像素，JPEG/PNG 解码由应用自行负责；
需要并发时，请为每个 Node Worker 创建独立 Runtime 实例。manifest 会记录实际使用的
`wasm128` 或 scalar 后端。详见
[`docs/NODE_WASM_DISTRIBUTION.md`](docs/NODE_WASM_DISTRIBUTION.md)。

### C# WinForms Demo

WinForms Demo 面向 .NET Framework 3.5，通过 `DllImport` 直接调用公共 C ABI，并使用
`System.Drawing` 解码常见图片格式：

```powershell
cmake -S . -B build -DLW_BUILD_CSHARP_DEMOS=ON
cmake --build build --config Release --target lw-csharp-demos
```

项目文件位于 [`examples/csharp-winforms`](examples/csharp-winforms)。运行时请确保 EXE、
对应架构的 `lw_ppocr_c.dll` 和 `models` 目录来自同一次构建或同一个安装包。识别成功后可在
结果页复制纯文本，或保存 UTF-8 TXT 和与 Web Demo 一致的版本化 JSON；字段定义见
[`docs/ocr-export-schema.md`](docs/ocr-export-schema.md)。

## C API 使用要点

公共头文件为 [`include/lw_infer.h`](include/lw_infer.h)。推荐按以下顺序调用：

1. 调用对应的 `*_options_init` 初始化选项结构；
2. 使用 UTF-8 模型路径创建 DET、CLS、REC 或完整 OCR 句柄；
3. 首先使用空输出缓冲区查询需要的容量，或者按照 `*_get_info` 返回的上限分配；
4. 传入已解码的 BGR8 像素和调用方拥有的输出缓冲区；
5. 检查 `lw_status` 和 `lw_error`，不要依赖自然语言错误消息编写业务逻辑；
6. 使用对应的 `*_free` 释放句柄。

所有公开结构都带有 `struct_size`。调用初始化函数可以正确填写该字段并清零保留字段，
这也是以后扩展 ABI 时识别结构版本的重要基础。除非文档明确说明，同一个句柄不要在多个
线程中并发调用。

完整的字段、所有权和容量查询规则见 [`docs/c-api.md`](docs/c-api.md) 与
[`docs/full-ocr.md`](docs/full-ocr.md)。

## 模型转换

转换器属于开发工具，可以依赖 Python、ONNX、NumPy 和 protobuf；这些依赖不会进入部署端
纯 C 库。

```powershell
python -m pip install -r requirements-converter.txt
python converter/analyze_onnx.py `
  --json-output docs/ppocrv6-tiny-analysis.json `
  --markdown-output docs/SUPPORTED_OPS_V0.md
python -m unittest -v tests.test_analyze_onnx
```

模型、字典和第三方组件版本记录在 `dependencies.lock.json`，软件物料清单位于
`sbom.cdx.json`。请不要绕过转换器和加载器的格式、尺寸或校验和检查。

`opencv-python-headless` 只在完整 OCR 的透视裁剪测试中充当独立参考实现；纯 C 核心、
HTTP Demo 和正式发布包均不链接、加载或携带 OpenCV。

## 技术报告与引用

[技术报告 v1.0](https://doi.org/10.5281/zenodo.25819317) 介绍了引擎如何为不同长度的文字行选择识别宽度、动态分配任务，并在多个宽度间共享权重。报告汇总了 x64、ARM64 和 WebAssembly 的历史实验，包含未带来性能收益的方案。

[阅读 PDF](https://zenodo.org/records/25819317/files/lw.PPOCR.C-technical-report-v1.0.pdf) · [实验汇总 CSV](https://zenodo.org/records/25819317/files/experiments.csv) · [BibTeX](https://zenodo.org/records/25819317/files/citation.bib)

引用引擎设计或实验结果时，请使用以下文献。复现实验时，请同时注明实际使用的软件版本或提交号。

> Liang, Xianwei (2026). *lw.PPOCR.C:纯 C 轻量级 OCR 推理引擎的设计与实现* (v1.0). Zenodo. [https://doi.org/10.5281/zenodo.25819317](https://doi.org/10.5281/zenodo.25819317)

## 进一步阅读

- [架构和兼容性边界](docs/architecture.md)
- [WinForms 文档与多语言体验工具](examples/csharp-document-winforms/README.md)
- [原生文档与多语言扩展](models/extensions/README.md)
- [模型支持状态](docs/supported-models.md)
- [PP-OCRv6 Small 分析](docs/ppocrv6-small-analysis.md)
- [公共 C API](docs/c-api.md)
- [完整 OCR 流程](docs/full-ocr.md)
- [完整 OCR Golden Corpus](docs/full-ocr-golden-corpus.md)
- [LWM 格式兼容策略](docs/lwm-compatibility.md)
- [OCR 方向与阅读顺序契约](docs/ocr-orientation-contract.md)
- [DET 流程](docs/det-pipeline.md)
- [CLS 流程](docs/cls-pipeline.md)
- [REC 流程](docs/rec-pipeline.md)
- [图执行器](docs/graph-executor.md)
- [标量算子](docs/scalar-kernels.md)
- [性能基线与优化](docs/performance-baseline.md)
- [完整 OCR 分阶段与算子性能分析](docs/full-ocr-profile.md)
- [C 与 C# OCR 引擎同机配对对比方法](docs/engine-comparison.md)
- [Runtime 内存与性能开发设计（开发中）](docs/runtime-memory-performance-design.md)
- [项目详细开发设计与执行计划](docs/project-development-design.md)
- [Windows x64 OCR 性能分析工作流](docs/engine-comparison.md)
- [x64 三模型样图与上一发布版的耗时、内存对照 CI](docs/release-sample-ocr-comparison.md)
- [浏览器 JavaScript SDK](docs/web-sdk.md)
- [单文件离线 HTML 使用与定制](docs/standalone-html.md)
- [Node.js/WASM 发行包](docs/NODE_WASM_DISTRIBUTION.md)
- [Tiny Legacy Web 兼容版](docs/web-legacy.md)
- [开发包说明](docs/package.md)
- [C# 与 HTTP/Web Demo](docs/managed-demos.md)

## 许可证

项目使用 MIT License。第三方组件的版权与许可证说明见
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md) 和 [`licenses`](licenses)。

## 联系与支持

- 作者：天天代码码天天
- QQ：819069052
- QQ Group: C# 人工智能实践 | 群号: 758616458
- 项目地址：<https://github.com/lxw112190/lw.PPOCR.C>

如果项目对你有帮助，可以扫码支持维护：

<img src="docs/assets/sponsor.jpg" alt="捐赠二维码" width="240">
