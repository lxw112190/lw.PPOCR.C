"""Native ONNX import: official assets, ORT numerics and bounded rejection.

ONNX/ORT are test dependencies only; the C runtime does not link either.
Fixtures are generated in a temporary directory and never enter Git.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def run(command: list[str], *, success: bool = True) -> str:
    result = subprocess.run(command, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=300)
    if success != (result.returncode == 0):
        raise AssertionError(f"{command}: exit={result.returncode}\n"
                             f"{result.stdout}\n{result.stderr}")
    return result.stdout


def fixture(nodes=None, initializers=None):
    graph = helper.make_graph(
        nodes or [helper.make_node("Relu", ["input"], ["output"])],
        "bounded-native-import",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 48, "width"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 48, "width"])],
        initializer=initializers or [],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    # The public model loader has a minimum container size of 160 bytes.
    model.doc_string = "native parser fixture " * 10
    return model


def verify_grid_sample(driver: Path, directory: Path) -> None:
    grid = np.array([[-1.0, -1.0], [1.0, 1.0], [-1.25, 0.0], [0.25, -0.35],
                     [0.0, 0.0], [1.25, -0.25], [-2.0, -2.0], [2.5, 1.1]],
                    dtype=np.float32).reshape(1, 2, 4, 2)
    integers = ((np.arange(3 * 4 * 8, dtype=np.int64) * 17) % 257) - 128
    image = (integers.astype(np.float32) / np.float32(127)).reshape(1, 3, 4, 8)
    for align in (0, 1):
        node = helper.make_node("GridSample", ["input", "grid"], ["output"],
                                mode="bilinear", padding_mode="zeros", align_corners=align)
        graph = helper.make_graph(
            [node], "grid-sample",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 8])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 2, 4])],
            initializer=[onnx.numpy_helper.from_array(grid, "grid")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=8)
        model_path = directory / f"grid-sample-{align}.onnx"
        output = directory / f"grid-sample-{align}.f32"
        onnx.save(model, model_path)
        run([str(driver), str(model_path), "8", str(output), "4"])
        reference = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        expected = reference.run(None, {"input": image})[0]
        actual = np.fromfile(output, dtype="<f4").reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


def verify_resize_sizes(driver: Path, directory: Path) -> None:
    def resize(value: str, sizes: str, output: str):
        return helper.make_node("Resize", [value, "empty", "empty", sizes], [output],
                                mode="linear", coordinate_transformation_mode="align_corners")

    def tensor(name: str, values, dtype):
        return onnx.numpy_helper.from_array(np.array(values, dtype=dtype), name)

    nodes = [resize("input", "fixed", "small"), helper.make_node("Shape", ["input"], ["sizes"]),
             resize("small", "sizes", "output")]
    graph = helper.make_graph(
        nodes, "resize-sizes",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
        initializer=[tensor("empty", [], np.float32), tensor("fixed", [1, 3, 1, 3], np.int64)],
    )
    model_path = directory / "resize-sizes.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=8),
              model_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    reference = ort.InferenceSession(str(model_path), sess_options=options,
                                     providers=["CPUExecutionProvider"])
    for height, width in ((4, 8), (7, 11)):
        integers = ((np.arange(3 * height * width, dtype=np.int64) * 17) % 257) - 128
        image = (integers.astype(np.float32) / np.float32(127)).reshape(1, 3, height, width)
        output = directory / f"resize-{height}-{width}.f32"
        run([str(driver), str(model_path), str(width), str(output), str(height)])
        expected = reference.run(None, {"input": image})[0]
        actual = np.fromfile(output, dtype="<f4").reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


def verify_slanet_encoder(driver: Path, model_path: Path, directory: Path) -> list[float]:
    model = onnx.shape_inference.infer_shapes(onnx.load(model_path))
    # The decoder captures the sequence produced by this encoder transpose.
    features = "p2o.pd_op.transpose.0.0"
    encoder = onnx.utils.Extractor(model).extract_model([model.graph.input[0].name], [features])
    encoder_path = directory / "slanet-encoder.onnx"
    onnx.save(encoder, encoder_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    reference = ort.InferenceSession(str(encoder_path), sess_options=options,
                                     providers=["CPUExecutionProvider"])
    errors = []
    for height, width in ((96, 128), (128, 160)):
        integers = ((np.arange(3 * height * width, dtype=np.int64) * 17) % 257) - 128
        image = (integers.astype(np.float32) / np.float32(127)).reshape(1, 3, height, width)
        output = directory / f"slanet-{height}-{width}.f32"
        run([str(driver), str(encoder_path), str(width), str(output), str(height)])
        expected = reference.run(None, {model.graph.input[0].name: image})[0]
        actual = np.fromfile(output, dtype="<f4").reshape(expected.shape)
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-3)
        errors.append(float(np.max(np.abs(actual - expected))))
    return errors


def rejection_tests(inspect: Path, directory: Path) -> int:
    count = 0

    def check(name: str, payload: bytes, accepted: bool = False):
        nonlocal count
        path = directory / (name + ".onnx")
        path.write_bytes(payload)
        run([str(inspect), str(path)], success=accepted)
        count += 1

    base = fixture()
    check("valid", base.SerializeToString(), True)
    value = helper.make_tensor("embedded", TensorProto.FLOAT, [1], [0.5])
    constant = helper.make_node("Constant", [], ["bias"], value=value)
    add = helper.make_node("Add", ["input", "bias"], ["output"])
    check("tensor-constant", fixture([constant, add]).SerializeToString(), True)
    check("constant-duplicate-producer", fixture([constant, constant, add]).SerializeToString())
    add.attribute.append(helper.make_attribute("value", value))
    check("tensor-attribute-on-add", fixture([constant, add]).SerializeToString())
    for size in (0, 1, 159, 160, len(base.SerializeToString()) - 1):
        check(f"truncated-{size}", base.SerializeToString()[:size])
    check("varint-overflow", b"\x80" * 10 + b"\x00" * 200)
    check("wire-group", b"\x0b" + b"\x00" * 200)
    check("length-overflow", b"\x3a" + b"\xff" * 9 + b"\x01" + b"\x00" * 200)
    custom = fixture()
    custom.graph.node[0].domain = "custom.domain"
    check("custom-domain", custom.SerializeToString())
    unsupported = fixture([helper.make_node("UnknownOp", ["input"], ["output"])])
    check("unsupported-op", unsupported.SerializeToString())
    for operator in ("Conv", "BatchNormalization", "Mul", "Resize", "Reshape"):
        model = fixture([helper.make_node(operator, ["input"], ["output"])])
        check("arity-" + operator, model.SerializeToString())
    invalid = fixture()
    invalid.graph.node[0].attribute.append(helper.make_attribute("unknown", 1))
    check("unknown-attribute", invalid.SerializeToString())
    external = fixture(initializers=[
        helper.make_tensor("external", TensorProto.FLOAT, [1], [0.0])
    ])
    external.graph.initializer[0].ClearField("float_data")
    external.graph.initializer[0].data_location = TensorProto.EXTERNAL
    external.graph.initializer[0].external_data.add(key="location", value="../outside.bin")
    check("external-data", external.SerializeToString())
    for dtype, values, accepted in (
        (TensorProto.UINT8, [0, 255], True),
        (TensorProto.INT32, [-2147483648, 2147483647], True),
    ):
        tensor = helper.make_tensor("unused", dtype, [2], values)
        # Exercise packed typed payloads, not raw_data.
        check("typed-" + str(dtype), fixture(initializers=[tensor]).SerializeToString(), accepted)
    overflow = helper.make_tensor("unused", TensorProto.UINT8, [1], [0])
    overflow.int32_data[0] = 256
    check("uint8-overflow", fixture(initializers=[overflow]).SerializeToString())
    bad_float = helper.make_tensor("unused", TensorProto.FLOAT, [1], [float("nan")])
    check("nan", fixture(initializers=[bad_float]).SerializeToString())
    mask = helper.make_tensor("unused", TensorProto.FLOAT, [2], [float("inf"), -float("inf")])
    check("infinite-attention-mask", fixture(initializers=[mask]).SerializeToString(), True)
    model = fixture()
    model.opset_import[0].version = 999
    check("unknown-opset", model.SerializeToString())
    model = fixture()
    model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 1
    check("non-rgb-input", model.SerializeToString())
    model = fixture()
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 4
    check("wrong-output-shape", model.SerializeToString())
    model = fixture()
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.INT64
    check("wrong-output-type", model.SerializeToString())
    duplicate = fixture()
    duplicate.graph.node.add().CopyFrom(duplicate.graph.node[0])
    check("duplicate-producer", duplicate.SerializeToString())
    model = fixture()
    for _ in range(4096):
        model.graph.node.add().CopyFrom(model.graph.node[0])
    check("node-budget", model.SerializeToString())
    return count


def verify_document_rotation(args: argparse.Namespace, directory: Path) -> list[int]:
    header, width_height, maximum, pixels = args.sample.read_bytes().split(b"\n", 3)
    assert header == b"P6" and maximum == b"255"
    width, height = map(int, width_height.split())
    page = np.pad(np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3),
                  ((0, 0), (10, 10), (0, 0)), constant_values=255)
    height, width = page.shape[:2]
    tiny = args.root / "models/ppocrv6-tiny"
    model = args.root / "models/extensions/doc_ori/PP-LCNet_x1_0_doc_ori.onnx"
    results = []
    for turn in range(4):
        degrees = turn * 90
        rotated = np.rot90(page, -turn)
        h, w = rotated.shape[:2]
        path = directory / f"document-{degrees}.ppm"
        path.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + rotated.tobytes())
        output = run([str(args.ocr_driver), *(str(tiny / name) for name in
                     ("det.onnx", "cls.onnx", "rec.onnx", "ppocr_keys.txt")),
                     str(path), "960", str(model)])
        assert f"document_orientation={degrees} " in output, output
        assert f"upright={width}x{height}" in output, output
        assert f"lines=16 image={w}x{h}" in output, output
        lines = re.findall(r"^\d+ text=(.*?) rec=", output, re.MULTILINE)
        coords = np.array(re.findall(r"\(([-\d.]+),([-\d.]+)\)", output), dtype=float)
        assert len(lines) == 16 and coords.shape == (64, 2), output
        if turn == 0:
            reference_lines = lines
            x, y = coords.T
        expected = ((x, y), (height - 1 - y, x),
                    (width - 1 - x, height - 1 - y), (y, width - 1 - x))[turn]
        assert lines == reference_lines, output
        np.testing.assert_allclose(coords, np.column_stack(expected), rtol=0, atol=0.11)
        results.append(degrees)
    return results


def verify_character_filter(cli, directory):
    # A globally winning glyph can underflow every allowed Softmax probability.
    # Select against the permitted logits before Softmax and before CTC collapse.
    logits = np.array([[
        [0, 1000, 1, -2, 0, -1],
        [0, 1000, 1, -2, 0, -1],
        [5, 1000, 1, -2, 0, -1],
        [0, 1000, 2, -2, 0, -1],
        [0, 1000, 1, 10, 2, -1],
    ]], dtype=np.float32)
    graph = helper.make_graph([helper.make_node("Softmax", ["logits"], ["text"], axis=-1)],
        "masked-ctc", [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 48, "width"])],
        [helper.make_tensor_value_info("text", TensorProto.FLOAT, logits.shape)],
        [onnx.numpy_helper.from_array(logits, "logits")])
    model = directory / "masked-ctc.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)]), model)
    dictionary = directory / "masked-ctc.txt"
    dictionary.write_text("O\n0\nA𝄞\n你\n", encoding="utf-8")
    image = directory / "masked-ctc.ppm"
    image.write_bytes(b"P6\n32 16\n255\n" + bytes(32 * 16 * 3))
    command = [str(cli), str(model), str(dictionary), str(image)]
    for flags, text in [
        ([], "O"),
        (["--allow-chars", "0A𝄞你", "--block-chars", "A"], "00你"),
        (["--allow-chars", "A𝄞"], "A𝄞"),
        (["--allow-chars", "𝄞"], ""),
        (["--allow-chars", ""], ""),
        (["--block-chars", "O"], "00A𝄞"),
    ]:
        output = run([*command, *flags])
        assert output.splitlines()[0] == f"text={text}", (flags, output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", type=Path, required=True)
    parser.add_argument("--fine-rec-widths", action="store_true")
    parser.add_argument("--rec-driver", type=Path, required=True)
    parser.add_argument("--ocr-driver", type=Path, required=True)
    parser.add_argument("--recognize-cli", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = {"schema_version": 1, "models": {}, "rec_reference": []}
    with tempfile.TemporaryDirectory(prefix="lw-onnx-") as temporary:
        directory = Path(temporary)
        report["bounded_cases"] = rejection_tests(args.inspect, directory)
        verify_character_filter(args.recognize_cli, directory)
        verify_grid_sample(args.rec_driver, directory)
        verify_resize_sizes(args.rec_driver, directory)
        report["slanet_encoder_max_abs"] = verify_slanet_encoder(
            args.rec_driver, args.root / "models/extensions/SLANet_plus/inference.onnx", directory)
        report["document_rotations"] = verify_document_rotation(args, directory)
        extension_cases = [
            ("document-orientation", "doc_ori/PP-LCNet_x1_0_doc_ori.onnx", 224, 224),
            ("table-classification", "PP-LCNet_x1_0_table_cls/inference.onnx", 224, 224),
            ("seal-detection", "PP-OCRv4_mobile_seal_det/inference.onnx", 320, 320),
            ("document-unwarping", "UVDoc/inference.onnx", 256, 320),
        ]
        for language in ("en", "arabic", "cyrillic", "devanagari", "eslav", "el",
                         "korean", "latin", "ta", "te", "th"):
            extension_cases.append(
                (f"{language}-v5", f"{language}_PP-OCRv5_mobile_rec/inference.onnx", 48, 320)
            )
        for variant, name, height, width in extension_cases:
            model = args.root / "models/extensions" / name
            output = directory / f"{variant}.f32"
            run([str(args.rec_driver), str(model), str(width), str(output), str(height)])
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            reference = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
            integers = ((np.arange(3 * height * width, dtype=np.int64) * 17) % 257) - 128
            values = (integers.astype(np.float32) / np.float32(127)).reshape(1, 3, height, width)
            expected = reference.run(None, {reference.get_inputs()[0].name: values})[0]
            actual = np.fromfile(output, dtype="<f4").reshape(expected.shape)
            # GridSample magnifies tiny differences in predicted grid coordinates.
            atol = 1e-3 if variant == "document-unwarping" else 1e-4
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-3)
            if height == 48:
                entries = model.with_name("dict.txt").read_text(encoding="utf-8").splitlines()
                assert actual.shape[-1] == len(entries) + 2, variant
            report["models"][variant] = {"shape": list(actual.shape),
                                         "max_abs": float(np.abs(actual - expected).max())}
        cls = args.root / "models/ppocrv6-tiny/cls.onnx"
        labeled_lines = {
            "en": "Hello, OCR 123!",
            "latin": "Café déjà vu!",
            "el": "Καλημέρα κόσμε",
            "eslav": "Добрий день",
            "cyrillic": "Привет мир",
            "korean": "안녕하세요 세계",
            "arabic": "مرحبا بكم في المدينة",
            "th": "สวัสดีครับ",
            "devanagari": "भारत सरकार",
            "ta": "வணக்கம்",
            "te": "తెలుగు",
        }
        for language, expected in labeled_lines.items():
            fixture_path = args.root / "tests/fixtures" / f"{language}-v5-line.ppm.gz"
            image = directory / f"{language}.ppm"
            image.write_bytes(gzip.decompress(fixture_path.read_bytes()))
            rec = args.root / "models/extensions" / f"{language}_PP-OCRv5_mobile_rec"
            command = [str(args.ocr_driver), str(cls.with_name("det.onnx")), str(cls),
                       str(rec / "inference.onnx"), str(rec / "dict.txt"), str(image), "320"]
            output = run(command)
            actual = re.findall(r"^\d+ text=(.*?) rec=", output, re.MULTILINE)
            assert actual == [expected], (language, expected, actual)
            if language == "en":
                filtered = run([*command, "--allow-chars", "0123456789", "--block-chars", "2"])
                texts = re.findall(r"^\d+ text=(.*?) rec=", filtered, re.MULTILINE)
                assert texts and "1" in "".join(texts), filtered
                assert set("".join(texts)) <= set("013456789"), filtered
        report["labeled_language_lines"] = list(labeled_lines)
        report["models"]["cls"] = json.loads(run([str(args.inspect), str(cls)]))
        for variant in ("tiny", "small", "medium"):
            model_dir = args.root / "models" / ("ppocrv6-" + variant)
            for component in ("det", "rec"):
                model = model_dir / (component + ".onnx")
                report["models"][variant + "-" + component] = json.loads(
                    run([str(args.inspect), str(model)]))
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            reference = ort.InferenceSession(str(model_dir / "rec.onnx"), options,
                                            providers=["CPUExecutionProvider"])
            for width in (17, 192, 960):
                n = 3 * 48 * width
                values = ((((np.arange(n, dtype=np.int64) * 17) % 257) - 128)
                          .astype(np.float32) / np.float32(127)).reshape(1, 3, 48, width)
                expected = reference.run(None, {reference.get_inputs()[0].name: values})[0]
                output = directory / f"{variant}-{width}.f32"
                run([str(args.rec_driver), str(model_dir / "rec.onnx"), str(width), str(output)])
                actual = np.fromfile(output, dtype="<f4").reshape(expected.shape)
                # ORT folds BN and may use FMA; our importer preserves raw BN.
                # Bound both relative error and the absolute probability error.
                np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=2e-5)
                assert float(np.abs(actual - expected).max()) <= 1e-3
                report["rec_reference"].append({
                    "variant": variant, "width": width, "shape": list(actual.shape),
                    "max_abs": float(np.abs(actual - expected).max()),
                })
                print(f"ONNX {variant} width={width} max_abs="
                      f"{report['rec_reference'][-1]['max_abs']:.8g}", flush=True)
            dictionary = (model_dir / "ppocr_keys.txt" if variant == "tiny" else
                          args.root / "models/ppocrv6-shared/PP-OCRv6_small_rec_dict.txt")
            text = run([str(args.ocr_driver), str(model_dir / "det.onnx"), str(cls),
                        str(model_dir / "rec.onnx"), str(dictionary), str(args.sample)])
            assert "lines=16" in text or "lines: 16" in text, text
            texts = re.findall(r"^\d+ text=(.*?) rec=", text, re.MULTILINE)
            if variant == "tiny":
                filtered_page = run([str(args.ocr_driver), str(model_dir / "det.onnx"), str(cls),
                    str(model_dir / "rec.onnx"), str(dictionary), str(args.sample), "960",
                    "--allow-chars", "0123456789", "--block-chars", "0"])
                lines = re.findall(r"^\d+ text=(.*?) rec=", filtered_page, re.MULTILINE)
                assert len(lines) == 16 and sum(bool(line) for line in lines) >= 3, filtered_page
                assert set("".join(lines)) <= set("123456789"), filtered_page
            digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
            prefix = "native-fine-" if args.fine_rec_widths and variant == "small" else "web-"
            golden = json.loads((args.root / "ci" / (prefix + "ppocrv6-" + variant + ".json"))
                                .read_text(encoding="utf-8"))
            assert len(texts) == golden["expected_line_count"], text
            assert digest == golden["expected_text_sha256"], (variant, digest, texts)
            report["models"][variant + "-ocr"] = {
                "text_sha256": digest,
                "line_count": 16,
            }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
