"""Exercise the versioned HTTP contract against the native Demo."""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zlib


def request(base, path, image=None, media=None, method=None, authorized=True):
    headers = {"X-Request-Id": "v1-test"}
    if authorized:
        headers["X-API-Key"] = "local-test-key"
    if media:
        headers["Content-Type"] = media
    query = Request(base + path, data=image, headers=headers, method=method)
    try:
        response = urlopen(query, timeout=120)
    except HTTPError as error:
        response = error
    with response:
        status = response.code
        content = response.read()
        if "json" in response.headers.get_content_type():
            content = json.loads(content)
        return status, response.headers, content


def post(base, route, image, media, **options):
    status, headers, result = request(base, f"/api/v1/{route}?{urlencode(options)}", image, media)
    assert status == 200, (status, result)
    assert headers["X-Request-Id"] == "v1-test"
    assert "total;dur=" in headers["Server-Timing"]
    assert result["page"]["width"] > 0 and result["page"]["height"] > 0
    assert result["timings"]["totalMs"] >= result["timings"]["decodeMs"]
    return result


def check_geometry(item):
    polygon = item["polygon"]
    assert len(polygon) >= 4
    x, y = zip(*polygon)
    assert item["bbox"] == [min(x), min(y), max(x), max(y)]


def rotated_png():
    def chunk(name, content):
        return (struct.pack(">I", len(content)) + name + content
                + struct.pack(">I", zlib.crc32(name + content)))

    exif = b"II" + struct.pack("<HIHHHIHI", 42, 8, 1, 274, 3, 1, 6, 0) + b"\0\0"
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 24, 12, 8, 2, 0, 0, 0))
            + chunk(b"eXIf", exif) + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff" * 72) * 12))
            + chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser()
    for name in ("server", "models", "www", "sample", "model-root"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--document-samples", type=Path)
    args = parser.parse_args()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = dict(os.environ, OCR__ApiKey="local-test-key", OCR__DefaultModel="tiny",
               OCR__DefaultLanguage="zh", OCR__DefaultOrientation="false",
               OCR__Preload="table" if args.document_samples else "")
    process = subprocess.Popen(
        [str(args.server.resolve()), "--port", str(port), "--models", str(args.models.resolve()),
         "--model-root", str(args.model_root.resolve()), "--www", str(args.www.resolve()),
         "--ocr-workers", "2"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30
        while True:
            assert process.poll() is None, process.stdout.read().decode("utf-8", errors="replace")
            try:
                live, _, live_body = request(base, "/health/live", authorized=False)
                ready, _, ready_body = request(base, "/health/ready", authorized=False)
                assert (live, live_body) == (200, {"status": "ok"})
                if ready == 200:
                    assert ready_body == {"status": "ready"}
                    break
                assert (ready, ready_body) == (503, {"status": "starting"})
            except OSError:
                pass
            assert time.monotonic() < deadline, "HTTP Demo did not become ready"
            time.sleep(0.1)
        status, headers, problem = request(base, "/api/v1/models", authorized=False)
        assert (status, problem["code"], problem["traceId"], headers.get_content_type()) == (
            401, "unauthorized", "v1-test", "application/problem+json")
        assert request(base, "/api/ocr", method="POST", authorized=False)[0] == 401
        system = request(base, "/api/v1/system")[2]
        assert set(system) == {"server", "runtime", "hardware", "memory", "limits", "gate", "apiKeyRequired"}
        assert system["limits"]["maxImagePixels"] == 40_000_000 and system["server"]["ready"]
        models = request(base, "/api/v1/models")[2]
        assert models["characterPresets"] == ["digits", "ascii"]
        assert models["defaults"] == {"model": "tiny", "language": "zh", "orientation": False}
        assert len(models["languages"]) == 12
        assert set(models["languages"][0]) == {"code", "name", "nativeName"}
        if args.document_samples:
            assert next(model for model in models["models"] if model["id"] == "table")["status"] == "loaded"
        assert request(base, "/api/v1/models/tiny/load", method="POST")[2]["status"] == "loaded"
        assert request(base, "/api/v1/models/missing/load", method="POST")[0] == 404
        status, headers, problem = request(base, "/api/v1/ocr")
        assert (status, headers["Allow"], problem["code"]) == (405, "POST", "method_not_allowed")
        assert request(base, "/api/v1/detect", b"bad", "text/plain")[0] == 415
        assert request(base, "/api/v1/detect", b"bad", "image/jpeg")[2]["code"] == "image_decode_failed"
        status, _, problem = request(base, "/api/v1/ocr?unknown=true", b"bad", "image/jpeg")
        assert status == 400 and "unknown" in problem["errors"]
        status, _, problem = request(base, "/api/v1/recognize?characterPreset=digits&allowedCharacters=x",
                                     b"bad", "image/jpeg")
        assert status == 400 and "allowedCharacters" in problem["errors"]

        jpeg = args.sample.read_bytes()
        boundary = "multipart-v1-test"
        form = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"characters\"\r\n\r\ntrue\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.jpg\"\r\n"
                "Content-Type: image/jpeg\r\n\r\n").encode() + jpeg + f"\r\n--{boundary}--\r\n".encode()
        result = post(base, "ocr", form, f"multipart/form-data; boundary={boundary}")
        assert result["lines"][0]["text"] == "纯臻营养护发素"
        assert "".join(char["text"] for char in result["lines"][0]["characters"]) == result["lines"][0]["text"]
        for line in result["lines"]:
            check_geometry(line)
            for char in line["characters"]:
                check_geometry(char)
        filtered = post(base, "ocr", jpeg, "image/jpeg", CHARACTERPRESET="DIGITS", blockedCharacters="0")
        assert filtered["lines"]
        assert set(filtered["text"]) <= set("123456789\n")
        empty = post(base, "ocr", jpeg, "image/jpeg", allowedCharacters="X", blockedCharacters="X")
        assert empty["text"] == "" and empty["lines"] == []
        repeated = post(base, "ocr", jpeg, "image/jpeg", characterPreset="none", allowedCharacters="")
        assert repeated["text"] == result["text"]
        assert len(post(base, "detect", jpeg, "image/jpeg")["boxes"]) == len(result["lines"])
        assert post(base, "classify", jpeg, "image/jpeg")["angle"] in (0, 180)
        rotated = post(base, "classify", rotated_png(), "image/png")
        assert (rotated["page"]["width"], rotated["page"]["height"]) == (12, 24)
        rec = post(base, "recognize", jpeg, "image/jpeg", characters="1")
        assert "characters" in rec and rec["score"] >= 0

        if args.document_samples:
            samples = args.document_samples
            for model in ("small", "medium"):
                result = post(base, "ocr", jpeg, "image/jpeg", model=model)
                assert result["model"] == model and len(result["lines"]) == 16
            arabic = post(base, "recognize", (samples / "rec/arabic.png").read_bytes(), "image/png",
                          language="arabic", characters="true")
            assert arabic["model"] == arabic["language"] == "arabic"
            assert arabic["text"] and arabic["characters"]
            assert post(base, "orientation", jpeg, "image/jpeg")["degrees"] in (0, 90, 180, 270)
            table = post(base, "table", (samples / "table-wireless.png").read_bytes(), "image/png")
            assert len(table["cells"]) == 24 and "<table>" in table["html"]
            seal = post(base, "seal", (samples / "seal.png").read_bytes(), "image/png")
            assert seal["lines"], seal
            assert all(len(line["polygon"]) >= 4 for line in seal["lines"])
            unwarp = post(base, "unwarp", (samples / "unwarp.jpg").read_bytes(), "image/jpeg", format="json")
            assert unwarp["page"]["coordinateSpace"] == "unwarped"
            assert base64.b64decode(unwarp["image"]["data"]).startswith(b"\xff\xd8")
            status, headers, flattened = request(base, "/api/v1/unwarp?format=png", jpeg, "image/jpeg")
            assert status == 200 and headers.get_content_type() == "image/png" and flattened.startswith(b"\x89PNG")
            layout_jpeg = (samples / "layout.jpg").read_bytes()
            layout = post(base, "layout", layout_jpeg, "image/jpeg")
            assert layout["regions"], layout
            doc = post(base, "document", layout_jpeg, "image/jpeg", tables="false", seals="false")
            assert doc["regions"] and doc["text"] and doc["markdown"], doc
        print("HTTP v1 contract passed" + (" including document routes" if args.document_samples else ""))
    finally:
        process.terminate()
        logs = process.communicate(timeout=10)[0]
        if logs and sys.exc_info()[0] is not None:
            print(logs.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
