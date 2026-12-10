"""Check SLANet_plus coordinates against pinned SimdPaddleOCR fixtures."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as xml

import cv2
import numpy as np


def check_ocr_html(driver, ocr_models, assets, model, name, image, expected):
    ppm = Path(assets) / (name + ".ppm")
    assert cv2.imwrite(str(ppm), image)
    models = [str(ocr_models / name) for name in ("det.onnx", "cls.onnx", "rec.onnx",
                                                   "ppocr_keys.txt")]
    output = subprocess.check_output(
        [str(driver), *models, str(ppm), "--table-onnx", str(model)], encoding="utf-8")
    html = next(line.removeprefix("table_html=") for line in output.splitlines()
                if line.startswith("table_html="))
    rows = [row.findall("td") for row in xml.fromstring(html).findall("tr")]
    spans = [[int(cell.get("colspan", "1")) for cell in row] for row in rows]
    assert spans == expected["row_spans"], (name, spans)
    for position, text in expected.get("cell_text", {}).items():
        row, column = map(int, position.split(","))
        assert rows[row][column].text == text, (name, position, rows[row][column].text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("library", "model", "classifier", "samples", "ocr-driver", "ocr-models"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    fixture = Path(__file__).parent / "fixtures/slanet-upstream-boxes.json"
    golden = json.loads(fixture.read_text(encoding="utf-8"))
    library = ct.CDLL(str(args.library.resolve()))
    pointer, u32, u64 = ct.c_void_p, ct.c_uint32, ct.c_uint64
    create = library.lw_table_structure_create
    create.argtypes = [ct.c_char_p, pointer, u64, u32, u32, ct.POINTER(pointer), pointer]
    create_onnx = library.lw_table_structure_create_onnx
    create_onnx.argtypes = [ct.c_char_p, u32, u32, ct.POINTER(pointer), pointer]
    run = library.lw_table_structure_run_bgr_u8
    run.argtypes = [pointer, pointer, u64, u32, u32, u32, pointer, pointer,
                    u32, ct.POINTER(u32), pointer]
    release = library.lw_table_structure_free
    release.argtypes = [pointer]
    release.restype = None
    create_classifier = library.lw_table_classifier_create
    create_classifier.argtypes = [ct.c_char_p, ct.POINTER(pointer), pointer]
    classify = library.lw_table_classifier_classify_bgr_u8
    classify.argtypes = [pointer, pointer, u64, u32, u32, u32,
                         ct.POINTER(u32), ct.POINTER(ct.c_float), pointer]
    release_classifier = library.lw_document_orientation_free
    release_classifier.argtypes = [pointer]
    release_classifier.restype = None
    with tempfile.TemporaryDirectory() as assets:
        prepare = Path(__file__).resolve().parents[1] / "tools/prepare_slanet_assets.py"
        subprocess.run([sys.executable, str(prepare), str(args.model), assets], check=True)
        decoder = (Path(assets) / "decoder.bin").read_bytes()
        encoder = (Path(assets) / "encoder.onnx").as_posix().encode("utf-8")
        handle = pointer()
        assert create(encoder, decoder, len(decoder), 488, 488, ct.byref(handle), None) == 0
        classifier, direct = pointer(), pointer()
        try:
            assert create_onnx(str(args.model.resolve()).encode("utf-8"), 488, 488, ct.byref(direct), None) == 0
            path = str(args.classifier.resolve()).encode("utf-8")
            assert create_classifier(path, ct.byref(classifier), None) == 0
            for name, expected in golden.items():
                sample = args.samples / name
                assert hashlib.sha256(sample.read_bytes()).hexdigest() == expected["sha256"]
                image = cv2.imread(str(sample))
                height, width = image.shape[:2]
                label, score = u32(), ct.c_float()
                assert classify(classifier, image.ctypes.data, image.nbytes, width,
                                height, image.strides[0], ct.byref(label),
                                ct.byref(score), None) == 0
                reference = expected["classification"]
                assert label.value == reference["label"], (name, label.value)
                assert abs(score.value - reference["score"]) < 0.01, (name, score.value)
                scores = np.empty((501, 50), dtype=np.float32)
                corners = np.empty((501, 4, 2), dtype=np.float32)
                steps = u32()
                assert run(handle, image.ctypes.data, image.nbytes, width, height,
                           image.strides[0], scores.ctypes.data, corners.ctypes.data,
                           len(scores), ct.byref(steps), None) == 0
                direct_scores, direct_corners, direct_steps = np.empty_like(scores), np.empty_like(corners), u32()
                assert run(direct, image.ctypes.data, image.nbytes, width, height,
                           image.strides[0], direct_scores.ctypes.data, direct_corners.ctypes.data,
                           len(scores), ct.byref(direct_steps), None) == 0
                assert direct_steps.value == steps.value
                np.testing.assert_allclose(direct_scores[:steps.value], scores[:steps.value], rtol=0, atol=1e-6)
                np.testing.assert_allclose(direct_corners[:steps.value], corners[:steps.value], rtol=0, atol=1e-5)
                tags = scores[:steps.value].argmax(axis=1)
                eos = np.flatnonzero(tags == 49)
                assert eos.size, name
                tags = tags[:eos[0]]
                cells = corners[:len(tags)][np.isin(tags, (7, 48))]
                boxes = np.concatenate((cells.min(axis=1), cells.max(axis=1)), axis=1)
                # The C ABI returns floats. The upstream decoder truncates to
                # integers. Allow that quantization plus FP32 backend rounding.
                np.testing.assert_allclose(boxes, expected["boxes"], rtol=0, atol=1.25,
                                           err_msg=name)
                check_ocr_html(args.ocr_driver.resolve(), args.ocr_models.resolve(),
                               assets, args.model.resolve(), name, image, expected)
                print(f"{name}: {len(boxes)} cell bounds and OCR table HTML match")
        finally:
            release_classifier(classifier)
            release(direct)
            release(handle)


if __name__ == "__main__":
    main()
