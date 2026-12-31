# lw.PPOCR.C

[![Technical report DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25819316.svg)](https://doi.org/10.5281/zenodo.25819316)

[简体中文](README.zh-CN.md) | English

A lightweight pure-C OCR runtime for PP-OCRv6 Tiny, Small, and Medium, with
multilingual recognition and document processing. The native runtime loads
supported official ONNX models and remains compatible with LWM. Deployment
requires no Python, OpenCV, or ONNX Runtime. [ONNX model support](docs/onnx-runtime.md)

## Quick start

| I want to | Start here |
|---|---|
| Try offline OCR | Download `*-ocr-demo.html` from [GitHub Releases](https://github.com/lxw112190/lw.PPOCR.C/releases) and open it in your browser |
| Try document processing | Launch the [WinForms document demo](examples/csharp-document-winforms/README.md), select a mode, and run a sample |
| Integrate OCR | See the [C API](docs/c-api.md) or [build and CLI examples](#build-convert-and-test) |

The Windows x64 source demo requires the .NET 10 SDK, CMake, Visual Studio C++
tools, and Git LFS. Run these commands from the repository root. Model and
sample downloads require a connection. Inference runs locally.

```powershell
git lfs pull
python -m pip install -r requirements-converter.txt
.\examples\csharp-document-winforms\Start-Demo.ps1 -FetchSamples
```

## v1.4.0 documents and multilingual OCR

The [portable Windows demo](https://github.com/lxw112190/lw.PPOCR.C/releases/download/v1.4.0/lw.PPOCR.C-1.4.0-winforms-windows-x64-net48.zip)
now includes PP-DocLayoutV4, region rectification and character filters.
Native applications can also use the [document HTTP API](docs/http-api.md).
This version speeds up layout and multilingual recognition on x64 CPUs and
fixes a shutdown crash after parallel OCR with character filters.

The current source tree includes **18 ONNX extension models** and a **Windows
x64 WinForms document demo** for trying document processing and multilingual OCR
offline.

| Feature | Model | Output |
|---|---|---|
| Basic OCR | PP-OCRv6 Tiny / Small / Medium DET and REC, with optional shared CLS | Text, confidence, and detection boxes |
| [Page orientation](models/extensions/README.md#document-orientation) | PP-LCNet_x1_0_doc_ori | 0°, 90°, 180°, or 270° page orientation |
| [Page layout](models/extensions/README.md#page-layout-analysis) | PP-DocLayoutV3 | Region classes, reading order, and polygons |
| [Page layout and region rectification](models/extensions/README.md#pp-doclayoutv4-and-region-rectification) | PP-DocLayoutV4 | 25 classes, reading order, quadrilaterals, and corrected crops |
| [CTC character filtering](docs/c-api.md#ctc-character-allowlists-and-blocklists) | PP-OCR REC | Limit a recognition field to digits, identifiers, or another Unicode character set |
| [Table classification and HTML](models/extensions/README.md#table-structure-and-text) | PP-LCNet_x1_0_table_cls for classification; SLANet_plus for structure, plus OCR for cell text | Wired or wireless, cell geometry, merged cells, and HTML |
| [Document unwarping](models/extensions/README.md#document-unwarping) | UVDoc | Same-size flattened image ready for OCR |
| [Seal OCR and example](models/extensions/README.md#seal-text-detection) | PP-OCRv4_mobile_seal_det with the selected recognizer | Seal text contours and recognized text after rectification |
| [11 PP-OCRv5 language models](models/extensions/multilingual.md) | Language- or script-specific REC with a matching dictionary | UTF-8 text |

| Entry point | Coverage |
|---|---|
| Native C API | All 18 extension models, including PP-DocLayoutV4 and both table models |
| WinForms document demo | Eight modes, including V4 layout analysis with region rectification. Built from source. |
| Portable WinForms | PP-OCRv6 with character filters, V4 layout and region rectification |
| Offline HTML and browser SDK | PP-OCRv6 OCR |

### Output examples

**Page layout.** Blue outlines mark the detected regions. The result pane
shows classes, confidence, and reading order. The demo detected 13 regions
on this page.

![WinForms layout analysis, with region outlines on the left and classes and reading order on the right](docs/images/document-winforms-layout.png)

**Table to HTML.** The borderless table is on the left. On the right is the
actual HTML exported using SLANet_plus and EnglishV5. In WinForms, select the
table-to-HTML mode and `en`, load the sample, run OCR, and save the HTML.

![Source table and exported HTML, showing six rows, four columns, and the total of 235.80](docs/images/document-table-html.png)

[Native APIs, model guide, and validation](models/extensions/README.md)

## Downloads and compatibility

The stable C ABI v1 and WASM Host ABI v1 scope remains Tiny. Small, Medium,
and document extensions have separate validation coverage. For the previous
ARM64 performance update, see the [v1.2.2 release notes](docs/release-notes-v1.2.2.md).

Download from [GitHub Releases](https://github.com/lxw112190/lw.PPOCR.C/releases)
according to the integration target:

| Need | Release asset | Notes |
|---|---|---|
| Open an offline OCR page | `*-ocr-demo.html` | Tiny; recommended for phones and general use |
| Try a larger browser model | `*-ocr-demo-small.html` / `*-ocr-demo-medium.html` | Preview attachments; Small is opt-in; Medium is desktop-first |
| Embed OCR in a Web page | `*-web-sdk.js` / `*-web-sdk-small.js` / `*-web-sdk-medium.js` | Same `LwPpocr` API, different embedded models |
| Native C/C++ | `*-windows-x64-msvc.zip` / `*-linux-x86_64.tar.gz` | Tiny is bundled by default |
| Try OCR, character filters, and page layout in WinForms | `*-winforms-windows-x64-net48.zip` | Windows 10/11 x64, .NET Framework 4.8, bundled PP-OCRv6 and PP-DocLayoutV4 |
| Android ARM64 | `*-android-arm64.aar` / `*-android-arm64-demo.apk` | Preview attachment; `arm64-v8a`, `minSdk 21`, Tiny |
| Desktop Java/JNI | `*-java-jni-windows-x64.zip` / `*-java-jni-linux-x64.tar.gz` / `*-java-jni-macos-arm64.tar.gz` | Preview attachment; Java 8+ console integration |
| Node.js | `*-node-wasm.zip` | Raw Node 18+ WASM package, Tiny |
| Change native model variant | `*-ppocrv6-{tiny,small,medium}-runtime.zip` | Namespaced model pack with manifest and hashes |

Download checksum files with the selected assets and verify them before use.
The Android `SHA256SUMS.txt` covers both its AAR and APK; other primary assets
have a sidecar `.sha256`. Do not mix binaries, SDK files, models, or dictionaries
from different releases. When upgrading from a preview or 0.x build, replace
the complete matching set and rebuild native/managed consumers because LWM
remains an internal Preview format.
See the [package guide](docs/package.md) and
[model selection matrix](docs/supported-models.md). See the [v1.4.0 release notes](docs/release-notes-v1.4.0.md) for changes
and the [release checklist](docs/release-readiness-v1.4.md) for verification.
The approved stable scope is recorded in
[`ci/stable-release-scope.json`](ci/stable-release-scope.json); Small, Medium,
Android, Java/JNI, ARM64, and LoongArch64 remain explicitly Preview.

## Current milestone

The project currently provides:

- CI-gated PP-OCRv6 Tiny/Small/Medium runtime model packs, with Tiny as the
  default and Small/Medium as opt-in preview variants.
- Safe Conv + BatchNormalization folding during REC/CLS conversion.
- A bounds-checked C11 model loader, dynamic shape propagation, and reusable
  workspace planning.
- Public C APIs for recognition, fixed-batch direction classification,
  detection, and composed full OCR.
- Pure-C BGR preprocessing, perspective crop, UTF-8 CTC decoding, DB-style
  detection postprocessing, and reading-order quadrilateral output.
- FP32 CPU inference with scalar fallback and runtime-dispatched x86
  SSE2/AVX2, AArch64 NEON, and LoongArch LSX kernels. Full OCR can use a fixed
  DET operator pool and then recognize independent detected lines in parallel.
  Native builds derive the DET pool from the process CPU budget independently
  of the public CLS/REC line-worker setting; x86 and WebAssembly stay serial.
- Optional .NET Framework 3.5 WinForms, desktop Java/JVM JNI, native
  `cpp-httplib` HTTP/web, and offline single-file WebAssembly demos.

The WinForms and standalone browser Demos can copy recognized text and export
UTF-8 TXT or versioned JSON using the shared
[OCR result export schema](docs/ocr-export-schema.md).
WinForms also exposes a configurable source pixel limit (40 million by
default; x64 can opt into larger images). See [C# large-image policy](docs/managed-demos.md#large-image-pixel-policy--大图像素上限)
for the API overload, independent crop limit and memory considerations.
The standalone browser Demo can select, drag-and-drop, or paste clipboard
images directly for OCR. It also opens local image-based PDFs, recognizes the
current page or all pages sequentially, and exports page-aware schema v2 JSON.

The deployment core accepts decoded BGR8 pixels. Image decoding remains an
application concern, so the core itself stays dependency-free.

### Platform focus

- Primary targets: Windows x64 and Linux x64.
- A manual customer workflow builds native Linux ARM64 and an experimental
  QEMU-validated Linux LoongArch64 package; physical customer hardware remains
  a separate validation gate.
- Windows 7 x86 compatibility is preserved by design.
- The LWM v0.1 format is custom and remains an internal Preview format.

ARM64 uses NEON for packed pointwise Conv, packed regular 2×2 and stride-2
3×3 Conv, depthwise 3×3/5×5 Conv, and 2×2 ConvTranspose. LoongArch64 detects
LSX/LASX through Linux HWCAP, uses the LSX
packed pointwise kernel when available (including on LASX CPUs), and otherwise
falls back to scalar. See the [platform matrix](docs/platform-matrix.md) and
[development package guide](docs/package.md) before making compatibility or
performance claims; LoongArch performance still requires physical hardware.
The manual [ARM64 OCR performance workflow](docs/arm64-performance.md)
collects native stage, operator, thread-scaling, and RSS measurements.
The manual [Native x64 OCR Performance workflow](docs/engine-comparison.md)
collects Windows AVX2 stage, operator, REC-width, and RSS profiles before
targeted x64 optimization.

### Performance snapshot

#### BM1684 ARM64

The table compares source builds `88c2291` and `c097a5b` on one eight-core
Cortex-A53 device with CLS enabled and adaptive REC capped at 960. Latency
covers BGR pixels to OCR results. Inputs were derived from the bundled
500×500 sample. Tiny and Small used two paired rounds, and Medium used one.

| Model | Line workers | Inputs | Full OCR before → after | Peak RSS before → after |
|---|---:|---:|---:|---:|
| Tiny | 8 (default) | 4 | 4.15 → 3.58 s | 158.0 → 163.1 MiB |
| Small | 8 (default) | 2 | 6.71 → 5.45 s | 302.4 → 306.2 MiB |
| Medium | 4 | 1 | 26.77 → 23.19 s | 476.0 → 477.3 MiB |

Text, box, and score checksums matched in each pair. See the
[full benchmark and test scope](docs/release-notes-v1.2.2.md#bm1684-full-ocr).

#### Windows x64

A local Windows x64 Release build with compiled REC packed-constant sharing
(introduced in `ac59a3b`) measured native full OCR on the bundled 500×500 test
image with maximum `REC target_width = 960` (adaptive widths up to 960). The
host was an AMD Ryzen 7 7735H (8 cores/16 threads), Windows 10, with 15.24 GiB
RAM; the selected backend was AVX2. Each case used one warm-up, three measured
calls, and three fresh-process runs. The table reports medians of the
per-process OCR means and peak working sets:

This source-build snapshot enables resident REC widths and experimental
Conv3x3 dispatch; it is not a benchmark of the default tagged release archive.
The linked baseline records those options explicitly.

| Model | 1 worker | 4 workers | Peak WS, 1 worker | Peak WS, 4 workers |
|---|---:|---:|---:|---:|
| Tiny | 112.68 ms | 54.09 ms | 84.3 MiB | 100.6 MiB |
| Small | 375.91 ms | 217.74 ms | 198.5 MiB | 233.8 MiB |
| Medium | 1,217.17 ms | 979.30 ms | 744.8 MiB | 763.2 MiB |

Peak WS includes model initialization and the benchmark's standalone detector
handle. All cases returned 16 lines with stable text checksums for each model.
These are local measurements, not portable latency or memory guarantees. The
[local configuration and paired measurements](docs/performance-baseline.md#compiled-rec-packed-constant-sharing-snapshot-2026-09-25)
include the exact pre-change comparison; the separate
[paired x64 CI comparison](https://github.com/lxw112190/lw.PPOCR.C/actions/runs/36099882256)
is available for release-to-candidate comparisons.
Full OCR defaults to a CPU-topology-aware intra-op budget of up to eight
physical cores. DET uses that budget first, then REC shares it across
active line workers. Native x64 builds can opt into a budget of up to
16 logical processors for single-request latency. [x64 thread budget](docs/full-ocr-profile.md#native-x64-thread-budget)

Long-text clients such as the C full-OCR demo, offline HTML, Java/JNI, and C#
Demo use `REC target_width = 960` as a maximum to preserve wide-line detail.
Full OCR now selects 192/320/480/640/960 per detected line, sorts work by
width, and keeps at most two concrete REC sessions per worker. Standalone REC
and the public C ABI now default to 960; callers that need the historical faster
profile can explicitly request 320. In local fixed-960 versus adaptive-960 profiles,
the 16-line sample improved by 31.09% with one worker and 17.39% with four;
the long-line-heavy article sample improved by 13.38% and 5.61% respectively.
Both comparisons retained identical OCR text checksums.

For a paired Windows x64 comparison of the current code against the `v1.0.0`
release on the same sample, see the [three-model release benchmark workflow](docs/release-sample-ocr-comparison.md).

## Build, convert, and test

Requirements:

- Python 3.9 or newer;
- a C11 compiler and, for the default HTTP Demo, a C++11 compiler;
- packages pinned in `requirements-converter.txt`.

```powershell
python -m pip install -r requirements-converter.txt
python converter/analyze_onnx.py `
  --json-output docs/ppocrv6-tiny-analysis.json `
  --markdown-output docs/SUPPORTED_OPS_V0.md
python -m unittest -v tests.test_analyze_onnx
```

Or through CMake:

```powershell
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The normal build creates `build/models/rec.lwm`, `build/models/cls.lwm`,
`build/models/det.lwm`, static and shared pure-C
libraries, the `lw-recognize-ppm`, `lw-detect-ppm`, and `lw-ocr-ppm`
public-API Demos, the machine-readable
`lw-rec-benchmark` and `lw-ocr-benchmark`, the native
`lw.PPOCR.C.HttpServer` plus browser page, and
`lwm-inspect`. Inspect the converted model with:

```powershell
.\build\Release\lwm-inspect.exe .\build\models\rec.lwm
```

With a single-configuration generator such as Ninja, omit the `Release`
subdirectory.

The checked PP-OCRv6 model inputs are catalogued in
[`models/ppocrv6-models.json`](models/ppocrv6-models.json). It includes Tiny,
Small, and Medium DET/REC assets, with one shared Tiny CLS and one shared
Small/Medium REC dictionary. Tiny remains the default in existing integrations;
Small and Medium are opt-in preview variants distributed as separate runtime
model packs and browser SDK/HTML artifacts. Their native and browser full-OCR
goldens are Preview release gates; the C ABI v1 and WASM Host ABI v1 are frozen
while the LWM format remains an internal Preview format.
See the [model support and selection matrix](docs/supported-models.md) and the
project-owned [full-OCR corpus](docs/full-ocr-golden-corpus.md).

## Native HTTP Demo

The native server exposes full OCR, cropped-line recognition, character boxes
and filtering, plus document layout, table HTML, seal recognition, unwarping
and Markdown output through `/api/v1`. The browser UI uses the same routes.
See the [HTTP API and model setup](docs/http-api.md).

## Standalone browser OCR

Full PP-OCR can run entirely in the browser without a server. After activating
the Emscripten SDK, build one self-contained HTML file with:

```bash
emcmake cmake -S . -B build-wasm -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLW_BUILD_HTTP_DEMO=OFF \
  -DLW_BUILD_CSHARP_DEMOS=OFF \
  -DBUILD_TESTING=OFF
cmake --build build-wasm --target lw-ocr-js lw-ocr-html
```

The build produces two self-contained browser artifacts:

- `build-wasm/lw-ppocr.js` is the reusable JavaScript SDK. It exposes
  `LwPpocr.create()`, accepts File, Blob, ImageData, or Canvas input, runs in a
  Worker when available, and returns versioned structured results.
- `build-wasm/ocr-demo.html` embeds that exact SDK plus the responsive example
  UI and a lazy, offline PDF.js frontend. It can be opened directly without the
  native HTTP Demo. The HTML also embeds PDF.js 6.3.289's `jbig2.wasm`,
  `openjpeg.wasm`, and `qcms_bg.wasm` helpers for supported scanned-PDF
  formats; PDF.js is not included in `lw-ppocr.js` or the C runtime.

Tiny is the default browser profile. Tagged releases also provide explicitly
named Small and Medium SDK/HTML files after variant-specific real-OCR and
lifecycle gates. Tiny is recommended for phones; Small is opt-in after testing
the target corpus/device, and Medium is a desktop-first preview because of its
substantially higher latency and memory cost. All three expose the same SDK API.
WASM performance and heap regression work now targets Tiny and Small. Medium
remains an opt-in compatibility/testing variant, not a browser performance
target; its availability does not imply the Tiny/Small latency or heap profile.

The HTML Demo accepts screenshots through the normal file picker, drag-and-drop,
or `Ctrl+V`/`⌘V` image paste. Pasting only prepares a local image preview; it
does not start OCR automatically, and clipboard images are never uploaded.

The standalone page supports selectable reading order: horizontal
left-to-right, vertical right-to-left for traditional books, and vertical
left-to-right. This changes result ordering only; coordinates, scores, and
model inference remain unchanged.

For restrictive mobile WebViews, PDF.js automatically falls back from its Blob
module Worker to main-thread parsing and from `Blob.arrayBuffer()` to
`FileReader`. A visible diagnostic report distinguishes initialization, file
read, parse, and render failures. Phone support claims still require testing
the exact artifact on the target device; desktop viewport emulation only gates
responsive layout.

The SDK queries the Web ABI for actual output capacities and reuses buffers
across repeated OCR runs. See the [Browser JavaScript SDK](docs/web-sdk.md),
[standalone HTML usage](docs/standalone-html.md), and
[OCR result export schema](docs/ocr-export-schema.md).

## Node.js WASM distribution

The Emscripten build also provides an official raw Node.js package. It contains
`runtime.cjs`, the PP-OCRv6 Tiny models, the dictionary, a manifest, and
checksums; it does not depend on the standalone HTML demo or any npm runtime
package:

```bash
cmake --build build-wasm --target lw-node-wasm-package
node tests/node/smoke.cjs \
  --package build-wasm/node-wasm \
  --sample build-wasm/models/sample.ppm
```

The generated `lw.PPOCR.C-<version>-node-wasm.zip` supports Node.js 18 or
newer. The runtime accepts BGR8 pixels through the existing WASM Host ABI;
applications provide their own JPEG/PNG decoder and create separate Worker
instances for concurrency. The manifest records whether the build used
`wasm128` or the scalar fallback. See [Node/WASM distribution](docs/NODE_WASM_DISTRIBUTION.md).

## Android ARM64 Native Preview

The repository includes an experimental Android Native SDK under `android/`.
The preview targets `arm64-v8a` with `minSdk 21`, bundles the offline PP-OCRv6
Tiny official ONNX models, and exposes Kotlin and Java APIs over the existing pure-C runtime.
The demo is an offline image OCR workbench: choose an image, preview it, select
CLS and reading order, run OCR, inspect/highlight detection boxes, and copy,
share, or save TXT/JSON results. It uses the system media picker and requests
no camera, network, or storage permission. Camera/CameraX, PDF, video, and
batch processing are intentionally outside this preview.

The local machine does not need Android Studio, the Android SDK, the NDK, or an
emulator. GitHub Actions builds the Release AAR and a signed `demo-preview.apk`
and inspects the AArch64 ELF, native dependency closure, model assets, APK
permissions, and model manifest. CI also compiles the pure-Java `demo-java`
integration sample in Debug and Release; those Java APKs are not published. A
green CI build is not a physical-device OCR,
memory, thermal, or vendor-ROM validation; this preview has been separately
validated on an ARM64 device. See `android/README.md` for the SDK API, demo
workflow, artifact names, and upgrade limitations.

## Desktop Java/JVM JNI example

The development package also includes a deliberately small Java 8+ console
consumer under `examples/java-jni/`. It supports Windows x64, Linux x64, and
macOS ARM64, uses standard `ImageIO` for JPEG/PNG/BMP input, and calls the
existing C ABI through `lw_ppocr_java` without adding Java dependencies to the
core build.
It keeps a compatibility text-only API and also exposes immutable detailed
`OcrResult`/`OcrLine` values with source-image quadrilaterals and detection /
recognition scores. There is no UI, Android support, Maven artifact, automatic
native loader, or model download. See the bilingual
[`examples/java-jni/README.md`](examples/java-jni/README.md) and
[`examples/java-jni/README.zh-CN.md`](examples/java-jni/README.zh-CN.md).
The same workflow publishes SHA-256-checked Windows/Linux/macOS Java JNI bundles for
CI-verified integration testing. Tagged releases repackage those exact tested
bundles as versioned ZIP/TAR.GZ assets when the release workflow runs.

## Technical report and citation

[Technical report v1.0](https://doi.org/10.5281/zenodo.25819317) describes how the engine selects recognition widths, schedules text lines, and shares weights across widths. It reviews historical x64, ARM64, and WebAssembly experiments, including changes that did not improve performance. The report is in Chinese with an English abstract.

[Read the PDF](https://zenodo.org/records/25819317/files/lw.PPOCR.C-technical-report-v1.0.pdf) · [Experiment summaries (CSV)](https://zenodo.org/records/25819317/files/experiments.csv) · [BibTeX](https://zenodo.org/records/25819317/files/citation.bib)

Please cite the report when discussing the design or results. For reproducibility, also specify the software release or commit you used.

> Liang, Xianwei (2026). *lw.PPOCR.C:纯 C 轻量级 OCR 推理引擎的设计与实现* (v1.0). Zenodo. [https://doi.org/10.5281/zenodo.25819317](https://doi.org/10.5281/zenodo.25819317)

## Documentation

- [Supported operators and model analysis](docs/SUPPORTED_OPS_V0.md)
- [WinForms document and multilingual demo](examples/csharp-document-winforms/README.md)
- [Native document and multilingual extensions](models/extensions/README.md)
- [Supported model status](docs/supported-models.md) and
  [PP-OCRv6 Small analysis](docs/ppocrv6-small-analysis.md)
- [C API and ownership rules](docs/c-api.md)
- [Kernel scope and reference tests](docs/scalar-kernels.md)
- [REC, CLS, DET, and full-OCR pipelines](docs/rec-pipeline.md),
  [CLS](docs/cls-pipeline.md), [DET](docs/det-pipeline.md), and
  [full OCR](docs/full-ocr.md)
- [REC and full-OCR Golden corpora](docs/rec-golden-corpus.md),
- [LWM format compatibility policy](docs/lwm-compatibility.md),
- [OCR orientation and reading-order contract](docs/ocr-orientation-contract.md),
  [full-OCR corpus](docs/full-ocr-golden-corpus.md), and
  [graph-executor gates](docs/graph-executor.md)
- [Performance baseline, profile, and optimization notes](docs/performance-baseline.md),
  [full-OCR profile](docs/full-ocr-profile.md), and
  [kernel optimization](docs/kernel-optimization.md)
- [Correctness-gated full-OCR comparison with OpenCV DNN](docs/opencv-dnn-comparison.md)
- [Paired C vs C# OCR engine comparison methodology](docs/engine-comparison.md)
- [Runtime memory and performance development design (in progress, Chinese)](docs/runtime-memory-performance-design.md)
- [Project development design and execution plan](docs/project-development-design.md)
- [Native x64 OCR profile workflow](docs/engine-comparison.md)
- [Browser JavaScript SDK](docs/web-sdk.md) and
  [standalone HTML usage](docs/standalone-html.md)
- [Node.js/WASM distribution](docs/NODE_WASM_DISTRIBUTION.md)
- [Tiny Legacy Web compatibility build](docs/web-legacy.md)
- [Development package and managed demos](docs/package.md) and
  [C#/HTTP/web integration](docs/managed-demos.md)
- [Desktop Java/JVM JNI example](examples/java-jni/README.md)

## Runtime dependency boundary

The `converter/` tool is allowed to use Python, ONNX, NumPy, and protobuf in a
development environment. The deployment loader under `src/` is C11 only and
does not link or import any of them.

`opencv-python-headless` is used only as an independent perspective-crop oracle
by the full-OCR reference test. It is not linked, imported, or packaged by the
runtime.

## Project direction

```text
PP-OCR ONNX
    -> pure-C bounded ONNX importer -> existing internal IR
Legacy .lwm ------------------------> same pure-C runtime
    -> REC / CLS / DET / full OCR
```

Direct converter/model dependencies are recorded in `dependencies.lock.json`.
The pure-C libraries have no third-party deployment runtime dependency; the
optional native HTTP executable embeds the vendored header-only cpp-httplib.

## License

MIT
