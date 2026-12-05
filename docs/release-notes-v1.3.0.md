# lw.PPOCR.C v1.3.0

本版新增原生文档处理和多语言 OCR。Windows x64 WinForms 文档工具可以从源码启动，
提供对应的样图和七种体验模式。

This release adds native document processing and multilingual OCR. The
Windows x64 WinForms document demo offers seven modes and matching samples
when built from source.

| Capability / 能力 | Model and output / 模型与输出 |
| --- | --- |
| Document orientation / 整页扶正 | PP-LCNet, 0°/90°/180°/270° and source-coordinate OCR boxes |
| Page layout / 版面分析 | PP-DocLayoutV3, region types, reading order, and polygons |
| Table extraction / 表格识别 | PP-LCNet classification and SLANet_plus cells, merged spans, and HTML |
| Document unwarping / 文档展平 | UVDoc, same-size flattened BGR image |
| Seal OCR / 印章识别 | PP-OCRv4 seal detection, curve rectification, and text recognition |
| Multilingual recognition / 多语言识别 | 11 PP-OCRv5 REC models with their matching dictionaries |

The 17 ONNX models are available in the source tree. DocLayoutV3 uses Git LFS.
SLANet_plus requires preparing its encoder and decoder for the C runtime.
The portable WinForms release ZIP continues to contain the existing PP-OCRv6
demo. The new document tool uses .NET 10 and starts from source.

The approved stable Tiny C ABI v1 and WASM Host ABI v1 scope is unchanged.
Document extensions are available in native C and the source-built demo,
with Windows x64 and Linux x64 native CI coverage.

Small and Medium remain Preview. Tagged modern Tiny and Small browser assets
use compiled SIMD128 with Pointwise 2x16 and lazy REC fallback. Medium browser
and Node builds remain canonical, and Legacy remains scalar. The global
`LW_WASM_COMPILED_REC` default remains OFF.

[WinForms quick start / 启动说明](../examples/csharp-document-winforms/README.md) ·
[Model guide and validation / 模型与验证](../models/extensions/README.md)

[Release readiness / 发布检查](release-readiness-v1.3.md)
