# Third-party notices

The pure-C OCR libraries have no large third-party runtime dependency. The
repository also contains an optional HTTP Demo, development tools, and model
inputs with their own licenses.

## Optional HTTP Demo

The cross-platform native HTTP OCR Demo embeds `cpp-httplib` 0.48.0 under the
MIT license. Its vendored header is the Windows 7-compatible copy from the
referenced `lw.OpenCVDNN.PPOCR` repository. See
`licenses/cpp-httplib-MIT.txt`. This dependency belongs to the optional C++
HTTP executable; it is not linked into the pure-C OCR libraries.

## PP-OCRv6 tiny model assets

The ONNX model files, dictionary, and sample image under
`models/ppocrv6-tiny/` are derived from the PP-OCR/PaddleOCR ecosystem and are
included for direct runtime loading, converter development and reproducible analysis under the Apache
License 2.0. See `licenses/PaddleOCR-models-APACHE-2.0.txt`.

## Native ONNX importer reference

The bounded-reader approach was studied in `lxw112190/lw.PPOCR.Vulkan`
(`src/onnx_import.cpp`, Apache-2.0). The implementation in this repository is
written in C for our existing semantic IR; it does not include Vulkan's C++
graph/shader backend or link a protobuf library. Model bytes and upstream
licenses are unchanged. Small/Medium assets use the same PaddleOCR model
license as Tiny.

## Document OCR models, samples, and implementation references

The document and multilingual models originate from PaddlePaddle. Source
revisions and checksums are recorded in `models/extensions/*/manifest.json`.
The [extension model guide](models/extensions/README.md#sources-and-comparison-baseline)
records the distribution sources and pinned C# comparison baseline.

The C recognizer adapts the implicit bidirectional reordering algorithm from
`src/Sdcb.SimdPaddleOCR/PaddleOcrBidi.cs` in
[SimdPaddleOCR at `c24efb0`](https://github.com/sdcb/SimdPaddleOCR/tree/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4).
That Apache-2.0 repository also contains the test inputs used for the
documentation figures (`test/assets/v3/layout.jpg`, `table-wireless.png`,
and `seal.png`) and the Arabic recognition fixture (`rec/arabic.png`).
The PP-DocLayoutV4 reading-order and region-rectification implementation
follows PaddleX and the Apache-2.0 implementation in
[SimdPaddleOCR v3.0.0](https://github.com/sdcb/SimdPaddleOCR/tree/v3.0.0).
See `licenses/PaddleOCR-models-APACHE-2.0.txt` for the Apache License 2.0 text.

The HTTP Demo uses
[`stb_image` and `stb_image_write`](https://github.com/nothings/stb/tree/f0569113c93ad095470c54bf34a17b36646bbbb5)
for image decoding and encoding under the MIT license. The license is in
`examples/http-server/third_party/stb-LICENSE.txt`.

## Converter-only Python dependencies

- ONNX — Apache-2.0
- ONNX Runtime — MIT
- NumPy — BSD-3-Clause
- Pillow — HPND
- protobuf — BSD-3-Clause
- ml_dtypes — Apache-2.0
- typing_extensions — PSF-2.0

These packages are development/converter/test dependencies. They are not linked
into the pure-C deployment runtime.

## WASM build and browser-test dependencies

- Emscripten 4.0.15 — MIT and University of Illinois/NCSA Open Source License;
- Playwright for Python 1.62.0 — Apache-2.0;
- Chromium downloaded by Playwright — CI smoke-test browser under its upstream
  licenses and third-party notices.

Emscripten is the build toolchain for the standalone HTML artifact. Playwright
and Chromium run only in CI to open that artifact, execute real OCR repeatedly,
and check that WASM memory remains stable. They are not embedded in the HTML or
linked into the native runtime.

The default standalone HTML also embeds the legacy browser build of Mozilla
PDF.js 6.3.289 under the Apache License 2.0. PDF.js converts PDF pages to Canvas
pixels in the browser; it is not part of `lw-ppocr.js`, the native runtime, or
the public C ABI. The vendored distribution and license are under
`web/vendor/pdfjs/`. Configure with `LW_WEB_PDF=OFF` to omit it.

The same HTML embeds PDF.js's optional `jbig2.wasm`, `openjpeg.wasm`, and
`qcms_bg.wasm` helpers. Their upstream notices are preserved as
`web/vendor/pdfjs/LICENSE_JBIG2`, `LICENSE_OPENJPEG`, `LICENSE_QCMS`, and the
corresponding `LICENSE_PDFJS_*` files. These resources enable offline
CCITT/JBIG2, JPX/JPEG2000, and ICC rendering paths.

## Windows runtime files

Windows binary archives include the Microsoft Visual C++ Runtime and Universal
C Runtime app-local files selected by CMake from the installed Visual Studio
toolchain. Their redistribution and use are governed by the applicable
Microsoft Visual Studio license terms. They are packaging dependencies, not
source dependencies of the pure-C OCR runtime.
