# PP-OCRv5 多语言识别 / Multilingual recognition

这 11 个模型负责文字行识别（REC）。已有裁剪好的文字行时，可直接做 REC。整张图片使用
PP-OCRv6 DET 定位文字行，按需使用共享 CLS，再将裁剪结果交给所选语言 REC。模型随源码提供，
每个目录下的 `inference.onnx` 和 `dict.txt` 成对使用，`manifest.json` 记录模型来源与哈希。

These 11 models recognize cropped text lines. For full images, use a
PP-OCRv6 detector and optional shared line-orientation classifier, then run
the selected REC model. Pair each `inference.onnx` with the `dict.txt` from the
same directory. Each `manifest.json` records model provenance and hashes.

## 选哪个模型 / Model selection

| WinForms 选项 / option | 语言或文字 / language or script | 模型目录 / model directory | 回归样例 / test text |
|---|---|---|---|
| `en` | 英文 / English | [`en_PP-OCRv5_mobile_rec`](en_PP-OCRv5_mobile_rec) | Hello, OCR 123! |
| `latin` | 拉丁文字 / Latin script | [`latin_PP-OCRv5_mobile_rec`](latin_PP-OCRv5_mobile_rec) | Café déjà vu! |
| `korean` | 韩文 / Korean | [`korean_PP-OCRv5_mobile_rec`](korean_PP-OCRv5_mobile_rec) | 안녕하세요 세계 |
| `arabic` | 阿拉伯文 / Arabic | [`arabic_PP-OCRv5_mobile_rec`](arabic_PP-OCRv5_mobile_rec) | مرحبا بكم في المدينة |
| `cyrillic` | 西里尔文字 / Cyrillic script | [`cyrillic_PP-OCRv5_mobile_rec`](cyrillic_PP-OCRv5_mobile_rec) | Привет мир |
| `eslav` | 东斯拉夫语 / East Slavic | [`eslav_PP-OCRv5_mobile_rec`](eslav_PP-OCRv5_mobile_rec) | Добрий день |
| `el` | 希腊文 / Greek | [`el_PP-OCRv5_mobile_rec`](el_PP-OCRv5_mobile_rec) | Καλημέρα κόσμε |
| `devanagari` | 天城文 / Devanagari script | [`devanagari_PP-OCRv5_mobile_rec`](devanagari_PP-OCRv5_mobile_rec) | भारत सरकार |
| `ta` | 泰米尔文 / Tamil | [`ta_PP-OCRv5_mobile_rec`](ta_PP-OCRv5_mobile_rec) | வணக்கம் |
| `te` | 泰卢固文 / Telugu | [`te_PP-OCRv5_mobile_rec`](te_PP-OCRv5_mobile_rec) | తెలుగు |
| `th` | 泰文 / Thai | [`th_PP-OCRv5_mobile_rec`](th_PP-OCRv5_mobile_rec) | สวัสดีครับ |

已知是英文时先选 `en`。包含拉丁文字变音符号的文档可以先试 `latin`。天城文和西里尔文字
是文字体系。用自己的文档验证对具体语言、版式和混排的识别效果。WinForms 由用户选定 REC，
整个输入使用所选模型。

For English, start with `en`. Try `latin` for Latin-script text with
diacritics. Devanagari and Cyrillic are scripts. Evaluate the model on your
documents when a specific language or mixed-script layout matters. WinForms
uses the selected recognizer for the entire input.

## 怎么调用 / How to use

- **WinForms**。在[文档体验工具](../../examples/csharp-document-winforms/README.md)选择「完整 OCR」，
  在模型下拉框选上表代号，再打开图片。`Tiny` 使用 PP-OCRv6。英文可从 `en` 开始。
- **C ABI**。对已裁好的 BGR8 文字行，使用 `lw_recognizer_create` 传入模型和字典，
  再调用 `lw_recognizer_recognize_bgr_u8`。完整 OCR 将相同的 REC 模型和字典路径传给
  `lw_ocr_create`。完整生命周期与缓冲区用法见 [C API](../../docs/c-api.md)。
- **WinForms**. Choose full OCR in the [document demo](../../examples/csharp-document-winforms/README.md)
  and select a model code from the table. `Tiny` selects the PP-OCRv6 recognizer.
- **C ABI**. Pass the matching model and dictionary to `lw_recognizer_create`
  and use `lw_recognizer_recognize_bgr_u8` for cropped lines. Use the same paths
  in `lw_ocr_create` for full images. See the [C API guide](../../docs/c-api.md).

在仓库根目录运行以下示例，使用已构建的工具和 P6 PPM 输入。将工具所在目录加入 PATH，
或替换成可执行文件的完整路径。

Run the examples from the repository root with the built executables on PATH
and P6 PPM input. You can also invoke the executables by path.

单行识别 / Cropped line:

```sh
lw-recognize-ppm models/extensions/en_PP-OCRv5_mobile_rec/inference.onnx models/extensions/en_PP-OCRv5_mobile_rec/dict.txt line.ppm
```

整图 OCR / Full image:

```sh
lw-ocr-ppm models/ppocrv6-tiny/det.onnx models/ppocrv6-tiny/cls.onnx models/extensions/en_PP-OCRv5_mobile_rec/inference.onnx models/extensions/en_PP-OCRv5_mobile_rec/dict.txt page.ppm 960
```

## 验证范围 / Validation

上表文字是本仓库完整 OCR 回归的预期结果，覆盖 11 个模型各一张标注图。阿拉伯文结果
以适合存储和显示的 UTF-8 逻辑顺序返回。当前使用原生 CPU 的通用 REC 执行器；新版文档
WinForms 与原生示例可以使用这些模型。

Each row shows the expected text for one labeled full-OCR regression fixture.
Arabic recognition returns UTF-8 in logical reading order. These models run
through the native CPU REC executor and are available in the source-built
WinForms document demo and native examples.

[完整 OCR 回归 / Full-OCR tests](../../tests/test_onnx_import.py) ·
[模型来源和 C/C# 对照 / Model provenance and C/C# comparison](README.md)
