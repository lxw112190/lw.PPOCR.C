"""Extract the encoder and C decoder weights from the pinned SLANet_plus model."""
import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np
import onnx

SOURCE_SHA256 = "7790c0c13ce064782c9d22ebeb16b4da8216f83d3ba576da962c106ef58386da"
WEIGHTS = (
    ("linear_0.w_0", (96, 256)), ("linear_1.w_0", (256, 256)),
    ("linear_1.b_0", (256,)), ("linear_2.w_0", (256, 1)),
    ("Transpose.3", (146, 768)), ("gru_cell_0.b_0", (768,)),
    ("Transpose.5", (256, 768)), ("gru_cell_0.b_1", (768,)),
    ("linear_3.w_0", (256, 256)), ("linear_3.b_0", (256,)),
    ("linear_4.w_0", (256, 50)), ("linear_4.b_0", (50,)),
    ("linear_5.w_0", (256, 256)), ("linear_5.b_0", (256,)),
    ("linear_6.w_0", (256, 8)), ("linear_6.b_0", (8,)),
)


def prepare(model_path: Path, directory: Path) -> tuple[Path, Path]:
    payload = model_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("SLANet_plus ONNX SHA-256 differs from the pinned export")
    model = onnx.shape_inference.infer_shapes(onnx.load_model_from_string(payload))
    loop, = (node for node in model.graph.node if node.op_type == "Loop")
    body, = (attr.g for attr in loop.attribute if attr.name == "body")
    tensors = {tensor.name: tensor for tensor in body.initializer}
    blocks = []
    for name, shape in WEIGHTS:
        values = onnx.numpy_helper.to_array(tensors[name])
        if values.dtype.kind != "f" or values.dtype.itemsize != 4 or values.shape != shape:
            raise ValueError(f"Unexpected SLANet_plus weight type or shape for {name}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite SLANet_plus weight in {name}")
        blocks.append(values.astype("<f4", copy=False).tobytes())
    encoder = onnx.utils.Extractor(model).extract_model(
        [model.graph.input[0].name], ["p2o.pd_op.transpose.0.0"]
    )
    onnx.checker.check_model(encoder)
    directory.mkdir(parents=True, exist_ok=True)
    encoder_path = directory / "encoder.onnx"
    decoder_path = directory / "decoder.bin"
    weights = b"".join(blocks)
    decoder_path.write_bytes(struct.pack("<4sII", b"LWSL", 1, len(weights)) + weights)
    onnx.save(encoder, encoder_path)
    return encoder_path, decoder_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    for path in prepare(args.model, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
