"""Check the four seal lines from the pinned PaddleOCR sample through the C CLI."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image


SAMPLE_SHA256 = "be29cb91999450742958c62ead08f93825b92e5fa4290c063cc7991259da6c24"
EXPECTED = Counter(["5263647368706", "吗繁物", "发票专用章", "天津君和缘商贸有限公司"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.sample.read_bytes()).hexdigest() != SAMPLE_SHA256:
        parser.error("sample SHA-256 does not match the pinned PaddleOCR image")
    root = Path(__file__).resolve().parents[1]
    models = root / "models"
    with tempfile.TemporaryDirectory(prefix="lw-seal-") as temp:
        ppm = Path(temp) / "seal.ppm"
        with Image.open(args.sample) as image:
            image.convert("RGB").save(ppm)
        result = subprocess.run(
            [str(args.driver.resolve()),
             str(models / "extensions/PP-OCRv4_mobile_seal_det/inference.onnx"), str(ppm),
             "--seal-rec", str(models / "ppocrv6-medium/rec.onnx"),
             str(models / "ppocrv6-shared/PP-OCRv6_small_rec_dict.txt")],
            encoding="utf-8", capture_output=True, timeout=120, check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(f"seal recognition failed ({result.returncode})\n{result.stderr}")
    lines = Counter(re.findall(r"^\d+ text=(.*?) rec=", result.stdout, re.MULTILINE))
    if lines != EXPECTED or not re.search(r"^lines=4 polygons=4 ", result.stdout, re.MULTILINE):
        raise AssertionError(result.stdout)
    print("Seal recognition matched all four reference lines (detection order ignored).")


if __name__ == "__main__":
    main()
