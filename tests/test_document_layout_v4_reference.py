"""Exercise V4 reading order, region rectification and the official ONNX."""

import argparse
import ctypes as ct
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


Q = 300
P, U32, U64 = ct.c_void_p, ct.c_uint32, ct.c_uint64


class Output(ct.Structure):
    _fields_ = [
        ("detections", (ct.c_float * 10) * Q), ("count", ct.c_int32),
        ("indices", ct.c_int64 * Q), ("precedence", (ct.c_float * Q) * Q),
        ("successor", (ct.c_float * Q) * Q), ("deformation", ct.c_float * 5),
    ]


class Region(ct.Structure):
    _fields_ = [("class_id", U32), ("order", U32), ("score", ct.c_float),
                ("bounds", ct.c_int32 * 4), ("corners", (ct.c_float * 2) * 4)]


def check_geometry(library):
    raw = Output()
    for i, (query, top) in enumerate([(9, 2), (16, 13), (4, 24)]):
        raw.indices[i] = query
        raw.detections[i][:] = [22, 0.9, 2, top, 11, top, 11, top + 8, 2, top + 8]
    raw.count = 3
    # Break 16 → 4 → 9 → 16 at the weaker final edge.
    raw.successor[16][4], raw.successor[4][9], raw.successor[9][16] = 4, 3, 1
    decode = library.lw_document_layout_v4_regions
    decode.argtypes = [P, U32, U32, ct.c_float, P, U32, ct.POINTER(U32)]
    count = U32()
    regions = (Region * Q)()
    args = (ct.byref(raw), 24, 36, 0.5)
    assert decode(*args, None, 0, ct.byref(count)) == 0 and count.value == 3
    assert decode(*args, regions, 2, ct.byref(count)) != 0 and count.value == 3
    assert decode(*args, regions, Q, ct.byref(count)) == 0
    assert [regions[i].bounds[1] for i in range(3)] == [13, 24, 2]
    assert [regions[i].order for i in range(3)] == [1, 2, 3]
    raw.indices[0] = Q
    assert decode(*args, regions, Q, ct.byref(count)) != 0 and count.value == 0

    page = np.arange(24 * 36 * 3, dtype=np.uint16).astype(np.uint8).reshape(36, 24, 3)
    region = regions[0]
    region.bounds[:] = [2, 5, 16, 15]
    for corner, point in zip(region.corners, [(2, 5), (16, 5), (16, 15), (2, 15)]):
        corner[:] = point
    rectify = library.lw_document_layout_v4_rectify_bgr_u8
    rectify.argtypes = [P, U64, U32, U32, U32, P, P, P, U64,
                        ct.POINTER(U32), ct.POINTER(U32), ct.POINTER(U64), ct.POINTER(ct.c_int)]

    def crop(roll, confidence=1, shear=0, kx=0, ky=0):
        deform = (ct.c_float * 5)(roll, confidence, shear, kx, ky)
        w, h, size, method = U32(), U32(), U64(), ct.c_int()
        args = (page.ctypes.data, page.nbytes, 24, 36, 72, ct.byref(region), deform)
        dims = (ct.byref(w), ct.byref(h), ct.byref(size), ct.byref(method))
        assert rectify(*args, None, 0, *dims) == 0 and size.value != 0
        out = np.empty((h.value, w.value, 3), np.uint8)
        assert rectify(*args, out.ctypes.data, out.nbytes - 1, *dims) != 0
        assert rectify(*args, out.ctypes.data, out.nbytes, *dims) == 0
        return out, method.value

    expected = page[5:15, 2:16]
    for roll, confidence, turns in [(0, 1, 0), (90, 0.8, 0), (90, 1, 3), (180, 1, 2), (-90, 1, 1)]:
        pixels, method = crop(roll, confidence)
        assert method == int(turns != 0)
        np.testing.assert_array_equal(pixels, np.rot90(expected, turns))

    pixels, method = crop(0, shear=10)
    assert method == 2
    shear_x = np.tan(np.deg2rad(10)) * 24 / 36
    width = round(14 + 10 * shear_x)
    assert pixels.shape == (10, width, 3)
    expected = cv2.warpAffine(page, np.array([[1, shear_x, -2 - 5 * shear_x], [0, 1, -5]]),
                             (width, 10), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    # On the interior, compare resampling with OpenCV independently of raster edge rules.
    interior = np.zeros((10, width), dtype=np.uint8)
    cv2.fillConvexPoly(interior, np.rint([[0, 0], [14, 0], [14 + 10 * shear_x, 10],
                                         [10 * shear_x, 10]]).astype(np.int32), 1)
    mask = cv2.erode(interior, np.ones((3, 3), dtype=np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    np.testing.assert_allclose(pixels[mask], expected[mask], rtol=0, atol=5)

    pixels, method = crop(12, shear=6, kx=0.13, ky=-0.08)
    assert method == 2
    assert 120 <= pixels.shape[0] * pixels.shape[1] <= 260
    assert sum(np.all(pixels == 255, axis=2).flat) >= 4
    assert np.std(pixels) > 20
    print("V4 synthetic reading order, crop sizing, lossless quarter turns and homography passed")


def check_model(library, model, sample, driver, recognize):
    import onnxruntime as ort

    manifest = json.loads(model.with_name("manifest.json").read_text(encoding="utf-8"))
    expected_file = manifest["source"]["files"][model.name]
    assert model.stat().st_size == expected_file["bytes"], "Fetch the V4 model with git lfs pull"
    digest = hashlib.sha256()
    with model.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    assert digest.hexdigest() == expected_file["sha256"]

    create = library.lw_document_layout_v4_create
    create.argtypes = [ct.c_char_p, P, ct.POINTER(P), P]
    run = library.lw_document_layout_v4_run_f32
    run.argtypes = [P, P, U64, P, P, P, P]
    library.lw_document_layout_free.argtypes = [P]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    reference = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])

    image = cv2.imread(str(sample))
    assert image is not None, sample
    h, w = image.shape[:2]
    resized = cv2.resize(image, (800, 800), interpolation=cv2.INTER_CUBIC)
    rgb = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    shape = np.array([[800, 800]], np.float32)
    scale = np.array([[800 / h, 800 / w]], np.float32)
    expected = reference.run(None, {"image": rgb, "im_shape": shape, "scale_factor": scale})
    native, output = P(), Output()
    assert create(str(model.resolve()).encode("utf-8"), None, ct.byref(native), None) == 0
    try:
        args = (native, rgb.ctypes.data, rgb.size, shape.ctypes.data, scale.ctypes.data, ct.byref(output), None)
        assert run(*args) == 0
        actual = [np.asarray(getattr(output, field)).reshape(array.shape)
                  for (field, _), array in zip(Output._fields_, expected)]
        np.testing.assert_array_equal(actual[1], expected[1])
        confident = expected[0][:, 1] > 0.5
        assert np.count_nonzero(confident) >= 2
        np.testing.assert_array_equal(actual[0][:, 1] > 0.5, confident)
        np.testing.assert_array_equal(actual[0][confident, 0], expected[0][confident, 0])
        np.testing.assert_array_equal(actual[2][0, confident], expected[2][0, confident])
        np.testing.assert_allclose(actual[0][confident, 1:], expected[0][confident, 1:], rtol=0, atol=0.03)
        np.testing.assert_allclose(actual[3], expected[3], rtol=0, atol=0.025)
        np.testing.assert_allclose(actual[4], expected[4], rtol=0, atol=0.025)
        np.testing.assert_allclose(actual[5], expected[5], rtol=0, atol=0.003)
        print(f"V4 official ONNX matched all six output contracts and {np.count_nonzero(confident)} confident rows")
    finally:
        library.lw_document_layout_free(native)

    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp, "page.ppm")
        rectified = Path(tmp, "区域.ppm")
        assert cv2.imwrite(str(page), cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
        result = subprocess.run([str(driver.resolve()), str(model.resolve()), str(page), "--layout-v4",
                                 "--rectify-region", "1", str(rectified)], capture_output=True, check=True,
                                encoding="utf-8")
        assert "deformation roll=" in result.stdout and "regions=" in result.stdout
        assert " polygon=[" in result.stdout and " correction=quarter-turn" in result.stdout
        cropped = cv2.imdecode(np.frombuffer(rectified.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        assert cropped is not None and cropped.shape[1] > cropped.shape[0] > 1
        recognized = subprocess.check_output([str(recognize.resolve()),
            str(sample.with_name("rec.onnx")), str(sample.with_name("ppocr_keys.txt")), str(rectified)],
            encoding="utf-8")
        assert recognized.splitlines()[0] == "text=纯臻营养护发素", recognized
        print("V4 recognized the title after rectifying a 90-degree rotated page")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--driver", type=Path)
    parser.add_argument("--recognize", type=Path)
    args = parser.parse_args()
    if args.model is not None and None in (args.sample, args.driver, args.recognize):
        parser.error("--model requires --sample, --driver and --recognize")
    library = ct.CDLL(str(args.library.resolve()))
    check_geometry(library)
    if args.model is not None:
        check_model(library, args.model, args.sample, args.driver, args.recognize)


if __name__ == "__main__":
    main()
