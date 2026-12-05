"""Compare the PP-DocLayoutV3 BGR C ABI against OpenCV and ONNX Runtime."""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def check_image(run, handle, reference, image, name):
    height, width = image.shape[:2]
    padded = np.zeros((height, width + 4, 3), dtype=np.uint8)
    padded[:, :width] = image
    boxes = np.empty((300, 7), dtype=np.float32)
    count = np.empty(1, dtype=np.int32)
    masks = np.empty((300, 200, 200), dtype=np.int32)
    buffers = (width, height, padded.strides[0], boxes.ctypes.data, boxes.size,
               count.ctypes.data, masks.ctypes.data, masks.size, None)
    assert run(handle, padded.ctypes.data, 1, *buffers) != 0
    status = run(handle, padded.ctypes.data, padded.nbytes, *buffers)
    assert status == 0, (name, status)

    resized = cv2.resize(image, (800, 800), interpolation=cv2.INTER_CUBIC)
    rgb = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    rgb /= 255
    expected, expected_count, expected_masks = reference.run(None, {
        "im_shape": np.array([[800, 800]], dtype=np.float32),
        "image": rgb,
        "scale_factor": np.array([[800 / height, 800 / width]], dtype=np.float32),
    })
    confident = expected[:, 1] >= 0.5
    np.testing.assert_array_equal(count, expected_count)
    np.testing.assert_array_equal(boxes[:, 1] >= 0.5, confident)
    np.testing.assert_array_equal(boxes[confident][:, [0, 6]], expected[confident][:, [0, 6]])
    np.testing.assert_allclose(boxes[confident, 1], expected[confident, 1], atol=0.002, rtol=0)
    np.testing.assert_allclose(boxes[confident, 2:6], expected[confident, 2:6], atol=1.0, rtol=0)
    assert np.any(confident), f"{name}: fixture must exercise confident detections"
    difference = np.count_nonzero(masks[confident] != expected_masks[confident])
    assert difference <= 0.001 * expected_masks[confident].size, (name, difference)
    print(f"{name}: {confident.sum()} matching confident regions, {difference} mask pixel differences")


def report_fixture():
    """Two text columns and a ruled table, independent of the OCR sample."""
    image = np.full((960, 760, 3), 255, dtype=np.uint8)

    def label(text, x, y, size=0.57):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size,
                    (12, 12, 12), 1, cv2.LINE_AA)

    label("QUARTERLY OPERATING REPORT", 38, 62, 1)
    for row in range(18):
        label("Revenue and market activity", 38, 100 + 23 * row)
        label("Orders and cost overview", 404, 100 + 23 * row)
    for x in (38, 205, 370, 535, 710):
        cv2.line(image, (x, 550), (x, 790), (30, 30, 30), 2)
    for row in range(7):
        y = 550 + 40 * row
        cv2.line(image, (38, y), (710, y), (30, 30, 30), 2)
        if row < 6:
            for column, x in enumerate((50, 219, 383, 551)):
                label(str((row + 1) * 37 + column * 13), x, y + 26)
    label("Figure 1. Quarterly totals by product", 50, 829)
    return image


def check_polygon(library):
    pointer, u32 = ct.c_void_p, ct.c_uint32
    extract = library.lw_document_layout_mask_polygon
    extract.argtypes = [pointer, ct.c_uint64, u32, u32, pointer, pointer, u32, ct.POINTER(u32)]
    extract.restype = ct.c_int
    box = np.array([0, 0, 400, 600], dtype=np.float32)
    mask = np.zeros((200, 200), dtype=np.int32)
    count = u32()
    args = (mask.ctypes.data, mask.size, 400, 600, box.ctypes.data)
    assert extract(*args, None, 0, ct.byref(count)) == 0
    assert count.value == 4
    rectangle = np.empty((4, 2), dtype=np.float32)
    assert extract(*args, rectangle.ctypes.data, 4, ct.byref(count)) == 0
    np.testing.assert_array_equal(rectangle, [[0, 0], [400, 0], [400, 600], [0, 600]])

    mask.fill(1)
    assert extract(*args, rectangle.ctypes.data, 4, ct.byref(count)) == 0
    assert count.value == 4
    np.testing.assert_array_equal(rectangle, [[0, 0], [400, 0], [400, 600], [0, 600]])
    mask.fill(0)

    # The small hole puts occupancy below the early 95% shortcut.
    # Every fitted edge remains within one mask pixel of the source box.
    mask[1:40, 4:36] = 1
    mask[15:23, 15:23] = 0
    box[:] = [8, 0, 72, 120]
    assert extract(*args, rectangle.ctypes.data, 4, ct.byref(count)) == 0
    np.testing.assert_array_equal(rectangle, [[8, 0], [72, 0], [72, 120], [8, 120]])
    box[:] = [0, 0, 400, 600]
    mask.fill(0)

    # A clearly inset rectangle keeps its own edges.
    mask[30:140, 25:125] = 1
    assert extract(*args, rectangle.ctypes.data, 4, ct.byref(count)) == 0
    assert count.value == 4
    np.testing.assert_allclose(rectangle.min(axis=0), [50, 90], atol=0.01)
    np.testing.assert_allclose(rectangle.max(axis=0), [248, 417], atol=0.01)
    mask.fill(0)

    diamond = np.array([[65, 45], [105, 85], [65, 125], [25, 85]], dtype=np.int32)
    cv2.fillConvexPoly(mask, diamond, 1)
    assert extract(*args, rectangle.ctypes.data, 4, ct.byref(count)) == 0
    assert count.value == 4
    np.testing.assert_allclose(rectangle.min(axis=0), [50, 135], atol=0.01)
    np.testing.assert_allclose(rectangle.max(axis=0), [210, 375], atol=0.01)
    mask.fill(0)

    # A hollow component encloses more area than a denser solid component.
    mask[10:80, 10:80] = 1
    mask[11:79, 11:79] = 0
    mask[100:130, 100:130] = 1
    assert extract(*args, rectangle.ctypes.data, 4, ct.byref(count)) == 0
    assert count.value == 4
    np.testing.assert_array_equal(rectangle.min(axis=0), [20, 30])
    np.testing.assert_array_equal(rectangle.max(axis=0), [158, 237])
    mask.fill(0)

    # An inset ring has a rectangular external contour despite sparse pixels.
    # Keep its own bounds, including when there is no competing component.
    mask[25:100, 35:120] = 1
    mask[26:99, 36:119] = 0
    assert extract(*args, rectangle.ctypes.data, 4, ct.byref(count)) == 0
    assert count.value == 4
    np.testing.assert_array_equal(rectangle.min(axis=0), [70, 75])
    np.testing.assert_array_equal(rectangle.max(axis=0), [238, 297])
    mask.fill(0)

    # Concave foreground plus an isolated pixel outside the primary component.
    mask[40:80, 40:50] = 1
    mask[70:80, 40:85] = 1
    mask[5, 5] = 1
    assert extract(*args, None, 0, ct.byref(count)) == 0
    assert count.value > 4
    points = np.empty((count.value, 2), dtype=np.float32)
    assert extract(*args, points.ctypes.data, 2, ct.byref(count)) != 0
    assert count.value == len(points)
    assert extract(*args, points.ctypes.data, len(points), ct.byref(count)) == 0
    np.testing.assert_array_equal(points.min(axis=0), [80, 120])
    np.testing.assert_array_equal(points.max(axis=0), [168, 237])


def check_upstream_page(driver, model, sample):
    fixture = Path(__file__).parent / "fixtures/doclayout-upstream-regions.json"
    golden = json.loads(fixture.read_text(encoding="utf-8"))
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == golden["sha256"]
    image = cv2.imread(str(sample))
    with tempfile.TemporaryDirectory() as directory:
        ppm = Path(directory) / "layout.ppm"
        assert cv2.imwrite(str(ppm), image)
        output = subprocess.check_output(
            [str(driver.resolve()), str(model.resolve()), str(ppm), "--layout-polygons"],
            encoding="utf-8")
    pattern = re.compile(
        r"class=(\d+) score=([\d.]+) order=(\d+|-) box=\[([^\]]+)\] polygon=\[(.*)\]")
    rows = [pattern.fullmatch(line) for line in output.splitlines() if line.startswith("class=")]
    assert len(rows) == len(golden["regions"]), output
    for row, region in zip(rows, golden["regions"]):
        assert row is not None, output
        order = None if row[3] == "-" else int(row[3])
        assert (int(row[1]), order) == (region["ClassId"], region["Order"])
        box = list(map(int, row[4].split(",")))
        assert box == [region[k] for k in ("X1", "Y1", "X2", "Y2")]
        assert abs(float(row[2]) - region["Score"]) < 0.001
        polygon = np.array(re.findall(r"\(([\d.]+),([\d.]+)\)", row[5]), dtype=float)
        masks = [
            cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [np.rint(poly).astype(np.int32)], 1)
            for poly in (polygon, region["Polygon"])
        ]
        intersection = np.count_nonzero(masks[0] & masks[1])
        union = np.count_nonzero(masks[0] | masks[1])
        assert intersection / union >= 0.92, (region, polygon)
    print(f"Upstream layout page: {len(rows)} matched regions and polygons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, action="append", required=True)
    parser.add_argument("--upstream-sample", type=Path)
    parser.add_argument("--driver", type=Path)
    args = parser.parse_args()
    if bool(args.upstream_sample) != bool(args.driver):
        parser.error("--upstream-sample and --driver must be supplied together")
    if args.upstream_sample:
        check_upstream_page(args.driver, args.model, args.upstream_sample)
    library = ct.CDLL(str(args.library.resolve()))
    check_polygon(library)
    pointer, u32, u64 = ct.c_void_p, ct.c_uint32, ct.c_uint64
    create = library.lw_document_layout_create
    create.argtypes = [ct.c_char_p, ct.POINTER(pointer), pointer]
    release = library.lw_document_layout_free
    release.argtypes = [pointer]
    release.restype = None
    run = library.lw_document_layout_run_bgr_u8
    run.argtypes = [pointer, pointer, u64, u32, u32, u32, pointer, u64,
                    pointer, pointer, u64, pointer]
    images = []
    for sample in args.sample:
        image = cv2.imread(str(sample))
        if image is None:
            parser.error(f"unable to decode {sample}")
        images.append((sample.name, image))
    model_path = str(args.model.resolve())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    reference = ort.InferenceSession(model_path, sess_options=options,
                                     providers=["CPUExecutionProvider"])
    handle = pointer()
    status = create(model_path.encode("utf-8"), ct.byref(handle), None)
    assert status == 0 and handle.value, status
    try:
        for name, image in images:
            check_image(run, handle, reference, image, name)
        check_image(run, handle, reference, report_fixture(), "two-column report")
        name, image = images[0]
        check_image(run, handle, reference, cv2.resize(image, (620, 420)), f"non-square {name}")
    finally:
        release(handle)


if __name__ == "__main__":
    main()
