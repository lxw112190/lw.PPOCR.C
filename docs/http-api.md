# Native HTTP OCR API

Build `lw-http-ocr`, then start the server. The following example uses the
repository's model tree. Run `git lfs pull` first to fetch PP-DocLayoutV4.

```powershell
cmake --build build --config Release --target lw-http-ocr
.\build\bin\lw.PPOCR.C.HttpServer.exe --models models/ppocrv6-tiny --model-root models --www examples/http-server/www
```

Open `http://127.0.0.1:8787/` to use the browser Demo. A binary package can use
its bundled Tiny models with no flags. For the other models set `--model-root`
to a directory containing the same `ppocrv6-*`, `ppocrv6-shared`, and
`extensions` directories as the repository.

## Requests

- Send a compressed image as `multipart/form-data` under `file`, with text
  options as form fields. For raw `image/*` or `application/octet-stream`
  bodies, send options in the query string.
- JPEG, PNG, GIF, BMP and P6 PPM support is built in. Windows uses WIC for
  TIFF and can also use an installed WIC WebP codec. On other platforms CMake
  enables TIFF when libtiff is installed, and on any platform it enables WebP
  when libwebp is installed. JPEG, PNG, TIFF and WebP EXIF orientation is applied
  when present in supported metadata. For multi-frame images, the first frame
  is used.
- Booleans accept `true`, `false`, `1`, and `0`. Duplicate and unknown
  fields return 400. The v1 upload limit defaults to 20 MiB on 64-bit builds
  and 10 MiB on 32-bit builds. Decoded dimensions are limited to 40 million
  pixels. Set `OCR__MaxUploadBytes` and `OCR__MaxImagePixels` to adjust these
  limits within the native server's limits.
- Responses carry `X-Request-Id`. Inference responses include `page` and
  `timings`, with stage durations also available in `Server-Timing`. Binary
  unwarp responses report durations through the header.

```bash
curl -F file=@sample.jpg --form-string characters=true \
  http://127.0.0.1:8787/api/v1/ocr

curl -H 'Content-Type: image/jpeg' --data-binary @digits.jpg \
  'http://127.0.0.1:8787/api/v1/recognize?characterPreset=digits&blockedCharacters=0'
```

## Routes

| Method and path | Options and output |
| --- | --- |
| `POST /api/v1/ocr` | `model`, `language`, `orientation`, `unwarp`, `returnImage` and character options. Returns full text and lines with scores, boxes and line orientation. |
| `POST /api/v1/document` | `model`, `language`, `orientation`, `unwarp`, `returnImage`, `tables`, `seals`. Returns text, Markdown, layout metadata and regions in reading order. |
| `POST /api/v1/layout` | Returns PP-DocLayoutV4 regions and the page deformation. |
| `POST /api/v1/table` | `model`. Returns wired/wireless classification, cell geometry, structure HTML and filled HTML. |
| `POST /api/v1/seal` | `model`. Returns seal text and outline polygons. |
| `POST /api/v1/unwarp` | `format=png` (default), `jpeg`, or `json`. JSON includes a base64 JPEG. |
| `POST /api/v1/orientation` | Returns clockwise document rotation in degrees and confidence. |
| `POST /api/v1/detect` | `model`. Returns text-line polygons and detector scores. |
| `POST /api/v1/classify` | Classifies a cropped line and returns angle and confidence. |
| `POST /api/v1/recognize` | `model`, `language` and character options. Recognizes an already cropped line. |
| `GET /api/v1/system` | Runtime version, CPU, memory, limits and queue statistics. |
| `GET /api/v1/models` | Model IDs, installation and loading state, languages, character presets and defaults. |
| `POST /api/v1/models/{id}/load` | Loads a model and returns its state. |
| `GET /health/live`, `GET /health/ready` | Health and preload readiness. |

Geometry uses `polygon` and `bbox`. Page rotation maps results back to the
uploaded image after EXIF orientation. Unwarping switches to the flattened
coordinate space. Add `returnImage=true` to receive that image as JPEG in
`page.image`. Within a document region, nested results are relative to its
rectified crop.

## Character filtering and results

- `model` accepts `tiny`, `small`, and `medium`. `language` accepts `zh`
  or one of the [eleven PP-OCRv5 language IDs](../models/extensions/multilingual.md).
- `characterPreset` accepts `digits` or printable `ascii`. Supply
  `allowedCharacters` instead for a custom Unicode whitelist. Add
  `blockedCharacters` to exclude characters with either option. Filtering
  runs before CTC chooses tokens. A line with empty recognized text is omitted
  from the OCR response.
- `characters=true` returns token text, confidence and approximate
  perspective-mapped boxes. Each token follows the visual CTC order. The
  concatenated line text uses the recognizer's normal bidirectional ordering.
- Native clients can use `lw_recognizer_recognize_bgr_u8_with_options` and
  `lw_ocr_run_bgr_u8_with_options` with `lw_recognition_run_options` to
  replace or clear a handle's default filter for one call. The optional
  alignment callback receives the raw CTC spans. Use
  `lw_ctc_estimate_character_box` with a line quadrilateral and adjacent
  spans to estimate each character's source coordinates. Page OCR can call
  the callback concurrently for different lines.

## Configuration and errors

`OCR__DefaultModel`, `OCR__DefaultLanguage`, and `OCR__DefaultOrientation`
set request defaults. `OCR__Preload` accepts a comma-separated list of model
IDs or `all`. The native HTTP Demo serializes inference on a bounded queue
to reuse mutable model sessions. `OCR__MaxQueue` sets the waiting limit up to
the capacity of the HTTP worker pool.

If `OCR__ApiKey` is set, send `X-API-Key` or an `Authorization: Bearer`
header. Health endpoints remain accessible.

API errors use `application/problem+json` with `status`, `detail`, `code`,
and `traceId`. Invalid fields also carry `errors`. A full queue returns
503 with `Retry-After`. Existing `/api/ocr` and `/health` clients can keep
using the [legacy request and result schema](managed-demos.md).
