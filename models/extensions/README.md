# Extension model assets

These model assets support feature parity with
[SimdPaddleOCR.Models](https://github.com/sdcb/SimdPaddleOCR.Models/tree/16f58c95c418205c259272bd3f52ac0e88c4152b).
The upstream manifests preserve model provenance and SHA-256 digests.

| Directory | Provenance |
| --- | --- |
| `doc_ori` | PP-LCNet_x1_0_doc_ori ONNX converted and published by SimdPaddleOCR.Models |
| `en_PP-OCRv5_mobile_rec` | Official PaddlePaddle ONNX extracted from the SimdPaddleOCR EnglishV5 1.0.0 NuGet resources, with the upstream dictionary and config |
| Other `*_PP-OCRv5_mobile_rec` directories | Arabic, Cyrillic, Devanagari, East Slavic, Greek, Korean, Latin, Tamil, Telugu and Thai ONNX extracted from their SimdPaddleOCR 1.0.0 NuGet resources and checked against the upstream SHA-256 manifests |
| `PP-LCNet_x1_0_table_cls` | SimdPaddleOCR TableClassification model. The preview C API returns label 0 for wired and 1 for wireless tables. |
| `PP-OCRv4_mobile_seal_det` | Upstream seal text detection ONNX. The C API and PPM demo return polygons in source coordinates. |
| `UVDoc` | Document unwarping ONNX imports and executes through the C tensor API. The BGR8 C API and OCR CLI support document unwarping. |
| `SLANet_plus` | Table structure, cell coordinates and text-filled HTML through the C API and PPM OCR demo. |
| `PP-DocLayoutV3` | Upstream layout model stored with Git LFS. The C ABI returns regions, reading order and masks. |

## Upstream implementation references

The C implementations were compared with
[SimdPaddleOCR at `c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4`](https://github.com/sdcb/SimdPaddleOCR/tree/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4/src/Sdcb.SimdPaddleOCR).
The reference source uses Apache-2.0. Model origins and checksums are in the
individual manifests.

| Feature | SimdPaddleOCR reference files |
| --- | --- |
| Document orientation | `PaddleOcrDocumentOrientationClassifier.cs`, `PPOCRPreprocessDocument.cs` |
| PP-OCRv5 recognition | `PaddleOcrRecognizer.cs`, `PaddleOcrBidi.cs` |
| Layout | `LayoutPostprocess.cs`, `PPOCRPreprocessDocument.cs` |
| Table classification | `PaddleOcrTableClassifier.cs`, `PPOCRPreprocessDocument.cs` |
| Table structure and text | `PaddleOcrTableStructureRecognizer.cs`, `TableStructurePostprocess.cs`, `PPOCRPreprocessDocument.cs` |
| UVDoc | `PaddleOcrDocumentUnwarper.cs`, `PPOCRPreprocessDocument.cs` |
| Seal detection | `SealPostprocess.cs`, `PPOCRPreprocessDocument.cs` |

The orientation model and all eleven REC models import and execute through the C
runtime and have tensor-level ONNX Runtime parity tests. The pinned PP-OCRv5
models use the generic REC executor pending compiled-backend parity. Callers
select a language by passing its ONNX and matching `dict.txt` to
`lw_recognizer_create` or as the REC model and dictionary in `lw-ocr-ppm`.
All eleven languages have labeled smoke tests that exercise full OCR with the
shared line orientation model. Line orientation can still misclassify individual
words and short lines.

ArabicV5 recognition returns logical UTF-8 text order. The C implementation
adapts the implicit bidirectional reordering in
[SimdPaddleOCR PaddleOcrBidi.cs](https://github.com/sdcb/SimdPaddleOCR/blob/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4/src/Sdcb.SimdPaddleOCR/PaddleOcrBidi.cs)
under Apache-2.0. The full OCR regression uses the upstream
[Arabic sample](https://github.com/sdcb/SimdPaddleOCR/blob/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4/test/assets/v3/rec/arabic.png),
scaled by 2 and padded before storing it as compressed PPM for the DET regression.

On Windows x64, all 11 upstream cropped line samples produced identical text
in C and SimdPaddleOCR at `c24efb0` when both used the same BGR pixels, ONNX,
dictionary and fixed REC width of 960. Nine matched their upstream labels
exactly. Both fixed-width runs omitted the space before `2026` in the Korean
sample and the same virama in the Telugu sample. SimdPaddleOCR's adaptive
32-pixel width buckets restored the Korean space on this sample.

The preview document orientation API accepts BGR8
pages and returns their clockwise orientation and confidence. Its preprocessing
follows SimdPaddleOCR.Models `tools/convert-orientation.py` at the revision
linked above.

Pass the orientation model as the last argument after the REC width to
`lw-ocr-ppm` to classify, straighten, and recognize a page. The quadrilaterals
are returned in the source image with their corners kept in upright reading
order. The reported page orientation is independent of line-level CLS. The C and
SimdPaddleOCR `c24efb0` classifiers agreed on all four rotations of the same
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

On the upstream `test/assets/v3/layout.jpg` page at SimdPaddleOCR `c24efb0`,
C and C# returned the same 13 region classes, reading-order values, and integer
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

## Seal text detection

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
(640 脳 640, SHA-256 `be29cb91999450742958c62ead08f93825b92e5fa4290c063cc7991259da6c24`)
produced four seal text polygons. An independent run with the same ONNX in
ONNX Runtime, using OpenCV contour approximation and Clipper round expansion
following the [PaddleOCR DB reference](https://github.com/PaddlePaddle/PaddleOCR/blob/main/ppocr/postprocess/db_postprocess.py),
also produced four. Matched polygon masks had IoU of 96.9% to 97.8%.
The C implementation traces the raster expansion at probability-map resolution,
so vertex counts and confidence scores can differ from the reference.

## Document unwarping reference

With the same UVDoc model and 1100 x 708 BGR pixels from the
[SimdPaddleOCR unwarp sample](https://github.com/sdcb/SimdPaddleOCR/blob/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4/test/assets/v3/unwarp.jpg),
the Windows x64 C and C# outputs preserve the source size. Their mean absolute
channel error is 0.006 on the 0–255 scale. No channel differs by more than one
level. The converters both truncate the scaled FP32 result. Feeding both
outputs to the same Tiny OCR yields 53 lines with matching quadrilaterals
at the CLI's printed precision. Of these, 52 have identical text. The remaining
line starts with `eimbipatize` on the C result and `cimbipatize` on the C# result.
Both runs used the same line orientation, with no crop rotation on this line.

## Table structure and text

Prepare the assets once with the Python ONNX tooling. Inference uses the C
runtime and does not need Python or ONNX Runtime.

```sh
python tools/prepare_slanet_assets.py models/extensions/SLANet_plus/inference.onnx build/slanet
lw-ocr-ppm det.lwm cls.lwm rec.lwm ppocr_keys.txt table.ppm --table build/slanet/encoder.onnx build/slanet/decoder.bin
```

Pass a cropped table as the PPM input. The line beginning with `table_html=`
contains the HTML fragment. The native API supports assigning OCR lines in
source coordinates and formatting the result with escaped text.

The [PaddleOCR table demo image](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/table_recognition_v2.jpg)
produced 17 OCR lines and text-filled HTML on Windows x64. This smoke test
covers the combined pipeline. Table structure and cell accuracy still require
annotated evaluation.

With the same SLANet_plus assets and BGR input, SimdPaddleOCR `c24efb0` and
the Windows x64 C demo produced identical row and cell tags for the upstream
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
was resized to 640 脳 412 and tested with PP-OCRv6 Tiny at REC width 960.
The CLI returned 54 lines before unwarping and 50 after it. This smoke test
validates execution and coordinate labeling. Accuracy requires a transcript.
