# Document and multilingual model guide

Use these models with the lw.PPOCR.C native runtime. The
[Windows document demo](../../examples/csharp-document-winforms/README.md)
provides sample images and a graphical interface. Each model directory
includes its own manifest.

| Model directory | Use |
| --- | --- |
| `doc_ori` | Classify the orientation of an entire page for correction |
| `*_PP-OCRv5_mobile_rec` | Choose one of [11 language or script recognizers](multilingual.md) with its matching dictionary |
| `PP-DocLayoutV3` | Find layout regions, reading order, and masks. Fetch this ONNX through Git LFS. |
| `PP-DocLayoutV4` | Find 25 region classes, quadrilaterals, reading order, and page deformation. Fetch this ONNX through Git LFS. |
| `PP-LCNet_x1_0_table_cls` | Classify wired and wireless tables |
| `SLANet_plus` | Extract cell geometry and table structure for HTML export |
| `UVDoc` | Flatten curved documents to a same-size BGR8 image |
| `PP-OCRv4_mobile_seal_det` | Detect seal text polygons for rectification and recognition |

## CPU execution

Page orientation, table classification, SLANet_plus, UVDoc, both layout
models and seal detection use the native detector thread budget. Reuse each
handle across pages and run one request at a time per handle. Concurrent
handles have separate worker pools, so account for them when sizing a server.

Standalone PP-OCRv5 recognizers allocate their worker pool on first use,
using the same CPU budget. Full OCR divides that budget among active line
workers. Reuse recognizers across crops to avoid repeated pool setup.

On x64 CPUs with AVX2, eligible document convolutions and PP-OCRv5 line
projections process small blocks of pixels. Each participating thread uses
a 24 KiB input panel. The model files, image dimensions and public API stay
the same. Other CPUs retain the existing convolution implementations.

## PP-OCRv5 multilingual recognition

See the [11-model language guide / 多语言模型指南](multilingual.md) for selection
codes, matching dictionaries, WinForms and CLI examples, and labeled test
samples.

The orientation model and all eleven REC models import and execute through the C
runtime and have tensor-level ONNX Runtime parity tests. The pinned PP-OCRv5
models use the generic REC executor pending compiled-backend parity. Callers
select a language by passing its ONNX and matching `dict.txt` to
`lw_recognizer_create` or as the REC model and dictionary in `lw-ocr-ppm`.
All eleven languages have labeled smoke tests that exercise full OCR with the
shared line orientation model. Line orientation can still misclassify individual
words and short lines.

ArabicV5 returns UTF-8 in logical reading order. The full-image regression
tests the same recognition flow with DET and shared line orientation.

On Windows x64, all 11 upstream cropped line samples produced identical text
in C and the [C# reference](#sources-and-comparison-baseline) with the same BGR pixels, ONNX,
dictionary and fixed REC width of 960. Nine matched their upstream labels
exactly. Both fixed-width runs omitted the space before `2026` in the Korean
sample and the same virama in the Telugu sample. The reference’s adaptive 32-pixel width buckets restored the Korean space on this sample.

## Document orientation

The preview document orientation API accepts BGR8
pages and returns their clockwise orientation and confidence.

Pass the orientation model as the last argument after the REC width to
`lw-ocr-ppm` to classify, straighten, and recognize a page. The quadrilaterals
are returned in the source image with their corners kept in upright reading
order. The reported page orientation is independent of line-level CLS. The C runtime
and the C# reference agreed on all four rotations of the same
non-square BGR sample, with a maximum score difference of 0.00026. The C
`native_onnx_import` test checks that all four rotations preserve the 16 OCR
lines and map quadrilaterals back to the source image.

## Page layout analysis

Create a handle with `lw_document_layout_create`, then call
`lw_document_layout_run_bgr_u8` with a BGR8 page and byte stride. Allocate
300 rows of seven floats, one `int32_t` count, and 300 masks of 200×200
`int32_t` pixels. Each row contains the class ID, score, source-pixel box and
reading order. The mask grid uses model coordinates. Apply a score threshold
when displaying regions. Class IDs follow `label_list` in the model configuration.

`lw_document_layout_run_f32` accepts an already normalized 800×800 RGB NCHW
tensor and the model's height/width and scale metadata.

To inspect page regions from a P6 PPM image, run:

```sh
lw-detect-ppm models/extensions/PP-DocLayoutV3/inference.onnx page.ppm --layout
```

The example prints regions scoring at least 0.5 with class ID, score, reading
order and the source-pixel bounding box. Use `--layout-polygons` to append the
mask outline in source pixels. C callers can extract the same outline with
`lw_document_layout_mask_polygon`.

On the `layout.jpg` test page, C and the C# reference returned the same
13 region classes, reading-order values, and integer
boxes for the same BGR pixels and ONNX model. The maximum score difference was
0.000037. Nine polygons had identical raster masks. The four paragraph-title
polygons differed by one pixel on the right and bottom edges, with pixel IoU of
93.6% to 94.4%. The C helper uses the source box for these rectangular masks.

The native CI matrix runs `document_layout_reference`. To register it locally,
configure with `-DBUILD_TESTING=ON -DLW_TEST_DOCUMENT_LAYOUT=ON` and fetch the
Git LFS model. You can also run the reference check directly with a
shared-library build.
The test requires NumPy, OpenCV and ONNX Runtime.

```sh
python tests/test_document_layout_reference.py --library path/to/lw_ppocr_c.dll --model models/extensions/PP-DocLayoutV3/inference.onnx --sample models/ppocrv6-tiny/sample.jpg
```

## PP-DocLayoutV4 and region rectification

PP-DocLayoutV4 accepts a BGR page and predicts region classes, four corners per
region, reading order, and page deformation. The runtime loads the official
ONNX directly. Class IDs follow `label_list` in `PP-DocLayoutV4/inference.yml`.

1. Create a handle with `lw_document_layout_v4_create` and run
   `lw_document_layout_v4_run_bgr_u8`. Call `lw_document_layout_free` when done.
2. Pass the output to `lw_document_layout_v4_regions` for sorted, filtered
   regions. The Demo uses a confidence threshold of `0.5`.
3. Pass one region and the page deformation to `lw_document_layout_v4_rectify_bgr_u8`.
   Query the packed BGR size with a null output buffer, allocate it, and call
   again. The crop uses a plain mask when correction confidence is low. For
   quarter-turn pages it rotates the pixels exactly. For significant rotation,
   shear, or keystone it samples through a page homography. Pixels outside the
   region are white. The returned crops can feed OCR or table recognition.

```sh
git lfs pull --include="models/extensions/PP-DocLayoutV4/inference.onnx"
lw-detect-ppm models/extensions/PP-DocLayoutV4/inference.onnx page.ppm --layout-v4
lw-detect-ppm models/extensions/PP-DocLayoutV4/inference.onnx page.ppm --layout-v4 --rectify-region 1 crop.ppm
lw-ocr-ppm det.onnx cls.onnx rec.onnx ppocr_keys.txt crop.ppm 960
```

区域序号是命令输出中的 `index`。WinForms 中选择「版面分析 V4」，填入区域序号即可预览矫正后的裁剪图。填 `0` 则显示原图和所有区域轮廓。

Configure with `-DLW_TEST_DOCUMENT_LAYOUT_V4=ON` to compare the C runtime's six
output tensors with ONNX Runtime, then rectify a region on a 90° rotated page
and recognize its title. The
`document_layout_v4_geometry` test covers reading-order cycles, crop sizing,
lossless quarter turns, and perspective correction without loading the model.

## Seal text detection

**模型与流程。** `PP-OCRv4_mobile_seal_det` 检出原图上的文字轮廓，几何校正将弧形
文字展开为文字行，最后用所选 REC 模型和字典识别。图中实际使用 PP-OCRv6 Medium REC。
在 WinForms 中选择「印章识别」，加载样图或自己的印章图，选择识别模型后运行。
选择 `Tiny` 时使用 PP-OCRv6 Tiny REC。

**Model and pipeline.** `PP-OCRv4_mobile_seal_det` detects text polygons in
source coordinates. Geometric rectification flattens the curved crops before
the selected REC model and dictionary decode them. The figure uses PP-OCRv6
Medium REC. In WinForms, choose the seal OCR mode, load a sample or your own
image, select the recognizer, and run. The `Tiny` option selects PP-OCRv6 Tiny REC.

![印章文字检测轮廓和四行实际识别结果 / Seal text contours and four OCR outputs](../../docs/images/document-seal-ocr.png)

左侧编号与右侧识别行对应，百分比为识别置信度。The numbered contours match the
recognized lines. Percentages show recognition confidence.

[启动 WinForms / Launch WinForms](../../examples/csharp-document-winforms/README.md)

Create the detector with `lw_seal_detector_create` and pass BGR8 pixels to
`lw_seal_detector_detect_bgr_u8`. The callback receives each polygon and its
confidence. Copy the vertices during the callback if they are needed later.

```sh
lw-detect-ppm models/extensions/PP-OCRv4_mobile_seal_det/inference.onnx seal.ppm --seal
```

Pass `--seal-rec <rec-model> <dict>` to detect, rectify and recognize seal
text in one command. The output lists UTF-8 text, confidence and crop dimensions.

```sh
lw-detect-ppm models/extensions/PP-OCRv4_mobile_seal_det/inference.onnx seal.ppm --seal-rec models/ppocrv6-medium/rec.onnx models/ppocrv6-shared/PP-OCRv6_small_rec_dict.txt
```

C callers can pass each detected polygon to `lw_seal_rectify_bgr_u8`, then pass
the returned packed image to `lw_recognizer_recognize_bgr_u8`.

On Windows x64 the [PaddleOCR demo image](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/seal_text_det.png)
(640 × 640, SHA-256 `be29cb91999450742958c62ead08f93825b92e5fa4290c063cc7991259da6c24`)
produced four seal text polygons. An independent run with the same ONNX in
ONNX Runtime, using OpenCV contour approximation and Clipper round expansion
following the [PaddleOCR DB reference](https://github.com/PaddlePaddle/PaddleOCR/blob/main/ppocr/postprocess/db_postprocess.py),
also produced four. Matched polygon masks had IoU of 96.9% to 97.8%.
The C implementation traces the raster expansion at probability-map resolution,
so vertex counts and confidence scores can differ from the reference.

## Document unwarping reference

With the same UVDoc model and 1100 × 708 BGR pixels from the
`unwarp.jpg` test image,
the Windows x64 C and C# outputs preserve the source size. Their mean absolute
channel error is 0.006 on the 0–255 scale. No channel differs by more than one
level. The converters both truncate the scaled FP32 result. Feeding both
outputs to the same Tiny OCR yields 53 lines with matching quadrilaterals
at the CLI's printed precision. Of these, 52 have identical text. The remaining
line starts with `eimbipatize` on the C result and `cimbipatize` on the C# result.
Both runs used the same line orientation, with no crop rotation on this line.

## Table structure and text

For wired/wireless classification, load
`PP-LCNet_x1_0_table_cls/inference.onnx` with `lw_table_classifier_create`
and call `lw_table_classifier_classify_bgr_u8` on a cropped BGR8 table.
Label 0 means wired and label 1 means wireless. Release the handle with
`lw_document_orientation_free`. SLANet_plus provides cell geometry and
structure. The separate OCR model supplies the recognized cell text.

Load the bundled official SLANet_plus ONNX with
`lw_table_structure_create_onnx`. The importer reads the weights from the
ONNX `Loop` body and lowers its recurrent decoder to the C implementation.
The original split encoder/decoder API and CLI option remain available for
existing integrations.

```sh
lw-ocr-ppm det.lwm cls.lwm rec.lwm ppocr_keys.txt table.ppm --table-onnx models/extensions/SLANet_plus/inference.onnx
```

Pass a cropped table as the PPM input. The line beginning with `table_html=`
contains the HTML fragment. The native API supports assigning OCR lines in
source coordinates and formatting the result with escaped text.

The [PaddleOCR table demo image](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/table_recognition_v2.jpg)
produced 17 OCR lines and text-filled HTML on Windows x64. This smoke test
covers the combined pipeline. Table structure and cell accuracy still require
annotated evaluation.

With the same SLANet_plus assets and BGR input, the Windows x64 C demo and
the C# reference produced identical row and cell tags for the
wired and wireless fixtures. The wired example has 13 cells, including a cell
with `colspan="4"`. The wireless example has 24 cells. This comparison covers
the table structure and merge attributes. With the same C OCR lines and source
coordinates passed to both table mergers, the text matched in all 13 wired and
24 wireless cells. This isolates cell assignment from OCR text accuracy.
After aligning SLANet resize to nearest-even dimensions, the C floating-point
cell bounds were within one source pixel of the upstream integer bounds on both
fixtures. Truncating toward zero as the upstream decoder does matched all 37
cell bounds exactly. The C API retains the floating-point coordinates.

## Document unwarping

Use `lw_document_unwarper_create` and `lw_document_unwarper_run_bgr_u8` to
produce a same-size BGR8 image. The input and output buffers may alias.
Pass `--unwarp models/extensions/UVDoc/inference.onnx` after the normal
`lw-ocr-ppm` arguments. If page orientation is enabled, rotation runs first.
With UVDoc active, OCR coordinates refer to the flattened image.

The [PaddleOCR UVDoc demo photograph](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/doc_test.jpg)
(SHA-256 `782cc71a2730020ea8da815de3e40a964b7f150c183d1f8c01dd211de9dcbcc4`)
was resized to 640 × 412 and tested with PP-OCRv6 Tiny at REC width 960.
The CLI returned 54 lines before unwarping and 50 after it. This smoke test
validates execution and coordinate labeling. Accuracy requires a transcript.

## Sources and comparison baseline

The model manifests record the PaddlePaddle source revisions and SHA-256
checksums. The V4 model is the official ONNX distributed byte-for-byte in the
[DocLayoutV4 model package 1.0.0](https://www.nuget.org/packages/Sdcb.SimdPaddleOCR.Models.DocLayoutV4/1.0.0).
The earlier extension assets were obtained through the model packages
cataloged in [SimdPaddleOCR.Models at `16f58c95`](https://github.com/sdcb/SimdPaddleOCR.Models/tree/16f58c95c418205c259272bd3f52ac0e88c4152b).
The 11 PP-OCRv5 ONNX models and their matching dictionaries were taken from
the corresponding 1.0.0 model packages. The document orientation ONNX was
prepared using the model project's `tools/convert-orientation.py`.

The C# comparison baseline is
[SimdPaddleOCR at `c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4`](https://github.com/sdcb/SimdPaddleOCR/tree/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4/src/Sdcb.SimdPaddleOCR).
Model and source attribution is recorded in
[Third-party notices](../../THIRD-PARTY-NOTICES.md). The pinned
[sample directory](https://github.com/sdcb/SimdPaddleOCR/tree/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4/test/assets/v3)
contains the layout, table, seal, and unwarping inputs. The Arabic regression
fixture is based on `rec/arabic.png` from the same directory, scaled by 2 and
padded for full-image OCR.

| Feature | Reference files |
| --- | --- |
| Document orientation | `PaddleOcrDocumentOrientationClassifier.cs`, `PPOCRPreprocessDocument.cs` |
| PP-OCRv5 recognition | `PaddleOcrRecognizer.cs`, `PaddleOcrBidi.cs` |
| Layout | `LayoutPostprocess.cs`, `PPOCRPreprocessDocument.cs` |
| Table classification | `PaddleOcrTableClassifier.cs`, `PPOCRPreprocessDocument.cs` |
| Table structure and text | `PaddleOcrTableStructureRecognizer.cs`, `TableStructurePostprocess.cs`, `PPOCRPreprocessDocument.cs` |
| UVDoc | `PaddleOcrDocumentUnwarper.cs`, `PPOCRPreprocessDocument.cs` |
| Seal detection | `SealPostprocess.cs`, `PPOCRPreprocessDocument.cs` |
