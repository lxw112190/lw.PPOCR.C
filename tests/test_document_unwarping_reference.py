"""Check UVDoc on the pinned SimdPaddleOCR document via the shared C ABI."""
import argparse
import ctypes as ct
import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "model", "sample"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.sample.read_bytes()).hexdigest()
    if digest != "782cc71a2730020ea8da815de3e40a964b7f150c183d1f8c01dd211de9dcbcc4":
        parser.error("sample SHA-256 does not match the pinned UVDoc document")

    image = cv2.imread(str(args.sample))
    height, width = image.shape[:2]
    padded = np.full((height, width + 4, 3), 117, dtype=np.uint8)
    padded[:, :width] = image
    target = np.full_like(padded, 117)

    library = ct.CDLL(str(args.library.resolve()))
    pointer, u32, u64 = ct.c_void_p, ct.c_uint32, ct.c_uint64
    create = library.lw_document_unwarper_create
    create.argtypes = [ct.c_char_p, ct.POINTER(pointer), pointer]
    run = library.lw_document_unwarper_run_bgr_u8
    run.argtypes = [pointer, pointer, u64, u32, u32, u32, pointer, u64, u32, pointer]
    release = library.lw_document_unwarper_free
    release.argtypes = [pointer]
    release.restype = None
    handle = pointer()
    assert create(str(args.model.resolve()).encode("utf-8"), ct.byref(handle), None) == 0
    try:
        def unwarp(output, source_bytes=padded.nbytes):
            return run(handle, padded.ctypes.data, source_bytes, width, height, padded.strides[0],
                       output.ctypes.data, output.nbytes, output.strides[0], None)

        assert unwarp(target, 1) != 0
        assert unwarp(target) == 0
        assert unwarp(padded) == 0
        np.testing.assert_array_equal(target, padded)
        assert np.all(target[:, width:] == 117)

        # Reuse the handle across landscape and portrait inputs, then return
        # to the original shape. Keep the original pixels after the alias test.
        reduced = cv2.resize(image, (160, 240), interpolation=cv2.INTER_AREA)
        reduced_output = np.empty_like(reduced)
        assert run(handle, reduced.ctypes.data, reduced.nbytes, 160, 240,
                   reduced.strides[0], reduced_output.ctypes.data, reduced_output.nbytes,
                   reduced_output.strides[0], None) == 0
        padded[:, :width] = image
        assert unwarp(padded) == 0
        np.testing.assert_array_equal(padded, target)
    finally:
        release(handle)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    reference = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    source = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
    source *= np.float32(1 / 255)
    output, = reference.run(None, {reference.get_inputs()[0].name: source})
    expected = np.clip(output[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    difference = np.abs(target[:, :width].astype(np.int16) - expected)
    assert difference.max() <= 2 and difference.mean() < 0.05
    print(f"UVDoc {width}x{height}: MAE {difference.mean():.5f}, max {difference.max()}")
    portrait = np.ascontiguousarray(reduced.transpose(2, 0, 1)[None], dtype=np.float32)
    portrait *= np.float32(1 / 255)
    output, = reference.run(None, {reference.get_inputs()[0].name: portrait})
    expected = np.clip(output[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    difference = np.abs(reduced_output.astype(np.int16) - expected)
    assert difference.max() <= 2 and difference.mean() < 0.05
    print(f"UVDoc 160x240: MAE {difference.mean():.5f}, max {difference.max()}")


if __name__ == "__main__":
    main()
