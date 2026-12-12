# lw.PPOCR.C v1.4.0

## 中文

Windows 用户可下载 [WinForms 便携版](https://github.com/lxw112190/lw.PPOCR.C/releases/download/v1.4.0/lw.PPOCR.C-1.4.0-winforms-windows-x64-net48.zip)，解压后直接体验三种 PP-OCRv6 模型、字符过滤和 V4 版面分析。需要 Windows x64 和 .NET Framework 4.8。

- **版面分析与区域矫正**。PP-DocLayoutV4 提供 25 类区域、阅读顺序和四边形坐标，可将选定区域矫正后裁剪。
- **字段识别**。CTC 支持按请求设置字符白名单和黑名单，可返回字符对齐信息并估算字符框。
- **文档服务**。新增文档 HTTP API，保留原有 `/api/ocr`。SLANet_plus 支持直接加载 ONNX。
- **CPU 性能**。优化 x64 上的 DocLayoutV3/V4、UVDoc、表格、印章检测及 11 种 PP-OCRv5 多语言识别。独立多语言识别会按 CPU 预算并行执行，建议复用引擎。
- **稳定性**。修复多线程字符过滤时共享模型和字典的引用计数竞争，避免释放引擎时偶发崩溃。

## English

The portable WinForms ZIP includes three PP-OCRv6 models, character filters and V4 layout analysis. It runs on Windows x64 with .NET Framework 4.8.

- PP-DocLayoutV4 returns 25 region classes, reading order and quadrilaterals. Applications can rectify and crop selected regions.
- Per-request CTC allowlists and blocklists support constrained fields. Alignment data enables character box estimates.
- The document HTTP API adds `/api/v1/` routes alongside `/api/ocr`. SLANet_plus can load ONNX directly.
- Faster x64 CPU paths cover DocLayoutV3/V4, UVDoc, tables, seal detection and all 11 PP-OCRv5 language recognizers. Reuse standalone recognizers across lines to share the worker pool.
- Atomic model and dictionary reference counts fix an intermittent crash during shutdown after parallel recognition with character filters.

## Compatibility / 兼容性

Tiny 的稳定 C ABI v1 与 WASM Host ABI v1 保持不变。Small 和 Medium 仍为预览版。浏览器单文件提供基础 OCR。完整的 18 个扩展模型在源码仓库中，两个版面模型使用 Git LFS。

The stable Tiny C ABI v1 and WASM Host ABI v1 remain unchanged. Small and Medium remain Preview. The standalone HTML provides basic OCR. The source repository contains all 18 extension models, with both layout models stored in Git LFS.

Modern Tiny and Small browser assets use compiled SIMD128 with lazy REC fallback. Medium browser assets and Node.js use the canonical path. The global `LW_WASM_COMPILED_REC` build option stays OFF.

[HTTP API](https://github.com/lxw112190/lw.PPOCR.C/blob/v1.4.0/docs/http-api.md) · [C API](https://github.com/lxw112190/lw.PPOCR.C/blob/v1.4.0/docs/c-api.md) · [Models / 模型](https://github.com/lxw112190/lw.PPOCR.C/blob/v1.4.0/models/extensions/README.md)
