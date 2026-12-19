from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imagies import models
from imagies.images import DEFAULT_MAX_PIXELS, max_pixels_setting
from imagies.model_process import ModelProcess
from imagies.server import build_app


class FakeVisionWorker:
    def __init__(self):
        self.models = set()

    async def execute(self, operation, *args):
        if operation == "upscale":
            path, model, scale, tile = args
            assert path.is_file() and tile in (None, 64)
            self.models.add(model)
            factor = scale or 4
            with Image.open(path) as image:
                size = (round(image.width * factor), round(image.height * factor))
                return image.convert("RGBA").resize(size)
        paths, value = args
        assert all(path.is_file() for path in paths)
        if operation == "match":
            self.models.add("clip")
            return [
                {"matches": [{"query": value[0], "score": 0.7}], "pid": os.getpid()} for _ in paths
            ]
        assert value == pytest.approx(0.45)
        self.models.add("yolo")
        return [
            {"detections": [{"label": "test", "confidence": 0.8, "box": [0, 0, 0.5, 0.5]}]}
            for _ in paths
        ]

    def resident(self):
        return sorted(self.models)

    async def close(self):
        return None


def png(color: str = "red") -> bytes:
    with BytesIO() as out:
        Image.new("RGB", (64, 48), color).save(out, "PNG")
        return out.getvalue()


def test_images_roundtrip(tmp_path) -> None:
    with TestClient(build_app(tmp_path)) as client:
        first = client.post("/v1/images", content=png())
        second = client.post("/v1/images", content=png("blue"))
        assert first.status_code == second.status_code == 201
        image_id = first.json()["id"]
        edited = client.post(
            "/v1/images/transform",
            json={
                "image_id": image_id,
                "crop": [0, 0, 32, 16],
                "width": 20,
                "height": 20,
                "fit": "pad",
                "format": "webp",
            },
        )
        assert edited.status_code == 200, edited.text
        response = client.get("/v1/images/" + edited.json()["id"])
        assert response.headers["content-type"] == "image/webp"
        with Image.open(BytesIO(response.content)) as image:
            assert image.size == (20, 20)
        montage = client.post(
            "/v1/images/montage",
            json={
                "image_ids": [image_id, second.json()["id"]],
                "columns": 2,
                "cell_width": 40,
                "cell_height": 30,
            },
        )
        assert montage.status_code == 200, montage.text
        assert (montage.json()["width"], montage.json()["height"]) == (80, 30)
        assert client.delete("/v1/images/" + image_id).status_code == 204
        assert client.get("/v1/images/" + image_id).status_code == 404


def test_auth_and_bad_input(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("imagies.server.MAX_UPLOAD_BYTES", 1024)
    with TestClient(build_app(tmp_path, "test-token")) as client:
        assert client.get("/healthz").is_success
        assert client.get("/v1/engines").status_code == 401
        assert client.post("/v1/mcp").status_code == 401
        assert client.post("/v1/unload").status_code == 401
        assert client.get("/v1/upscalers").status_code == 401
        assert client.delete("/v1/upscalers/model").status_code == 401
        assert client.post("/v1/images/upscale", json={}).status_code == 401
        auth = {"Authorization": "Bearer test-token"}
        assert client.post("/v1/images", content=b"bad", headers=auth).status_code == 400
        assert client.post("/v1/images", content=b"x" * 1025, headers=auth).status_code == 413
        assert (
            client.post(
                "/v1/images/transform", json={"image_id": "../secret"}, headers=auth
            ).status_code
            == 422
        )
        image_id = client.post("/v1/images", content=png(), headers=auth).json()["id"]
        response = client.post(
            "/v1/images/transform",
            json={"image_id": image_id, "crop": [63, 0, 2, 10]},
            headers=auth,
        )
        assert response.status_code == 400
        assert (
            client.post(
                "/v1/images/match",
                json={"image_ids": [image_id], "queries": ["something"]},
                headers=auth,
            ).status_code
            == 404
        )


def test_mcp_and_analysis_contract(tmp_path) -> None:
    app = build_app(tmp_path, vision_worker=ModelProcess(FakeVisionWorker))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.post("/v1/unload").json() == {"unloaded": []}
        image_id = client.post("/v1/images", content=png()).json()["id"]
        payload = {"image_ids": [image_id], "queries": ["example"]}
        matched = client.post("/v1/images/match", json=payload).json()["images"][0]
        assert matched["image_id"] == image_id
        pid = matched["pid"]
        assert pid != os.getpid()
        result = client.post(
            "/v1/images/detect", json={"image_ids": [image_id], "confidence": 0.45}
        )
        assert result.json()["images"][0]["detections"][0]["box"] == [0, 0, 0.5, 0.5]
        reply = client.post(
            "/v1/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "match", "arguments": {"spec": payload}},
            },
            headers={"Accept": "application/json, text/event-stream"},
        )
        assert reply.status_code == 200, reply.text
        assert reply.json()["result"]["structuredContent"]["images"][0]["image_id"] == image_id
        assert client.post("/v1/unload").json() == {"unloaded": ["clip", "yolo"]}
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert client.post("/v1/unload").json() == {"unloaded": []}
        assert client.post("/v1/images/match", json=payload).json()["images"][0]["pid"] != pid


@pytest.mark.parametrize("mode", ["startup", "on-demand"])
def test_clip_download_timing_and_reuse(tmp_path, monkeypatch, mode) -> None:
    monkeypatch.setenv("IMAGIES_MODEL_DOWNLOAD", mode)
    monkeypatch.setattr(models, "_CLIP_FILES", ("config.json",))
    fetched = []

    def fetch(url, **_options):
        fetched.append(url)
        return BytesIO(b"{}")

    monkeypatch.setattr(models, "urlopen", fetch)
    app = build_app(tmp_path, vision_worker=ModelProcess(FakeVisionWorker))
    with TestClient(app, base_url="http://localhost") as client:
        assert len(fetched) == (1 if mode == "startup" else 0)
        image_id = client.post("/v1/images", content=png()).json()["id"]
        payload = {"image_ids": [image_id], "queries": ["example"]}
        reply = client.post(
            "/v1/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "match", "arguments": {"spec": payload}},
            },
            headers={"Accept": "application/json, text/event-stream"},
        )
        assert reply.json()["result"]["structuredContent"]["images"][0]["image_id"] == image_id
        assert len(fetched) == 1
        assert client.post("/v1/images/match", json=payload).is_success
        assert len(fetched) == 1


def mcp_call(client, name, arguments):
    return client.post(
        "/v1/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
        headers={"Accept": "application/json, text/event-stream"},
    )


def test_upscale_rest_and_mcp(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("IMAGIES_UPSCALERS", raising=False)
    app = build_app(
        tmp_path,
        vision_worker=ModelProcess(FakeVisionWorker),
        upscale_worker=ModelProcess(FakeVisionWorker),
    )
    with TestClient(app, base_url="http://localhost") as client:
        listed = client.get("/v1/upscalers").json()["upscalers"]
        assert [(item["id"], item["installed"]) for item in listed] == [
            ("realesrgan-x4plus", False)
        ]
        image_id = client.post("/v1/images", content=png()).json()["id"]
        result = client.post(
            "/v1/images/upscale", json={"image_id": image_id, "tile": 64, "format": "webp"}
        )
        assert result.status_code == 200, result.text
        assert (result.json()["width"], result.json()["height"]) == (256, 192)
        halved = client.post("/v1/images/upscale", json={"image_id": image_id, "scale": 2})
        assert (halved.json()["width"], halved.json()["height"]) == (128, 96)
        reply = mcp_call(client, "upscale", {"spec": {"image_id": image_id}})
        assert reply.status_code == 200, reply.text
        assert reply.json()["result"]["structuredContent"]["width"] == 256
        not_enabled = client.post(
            "/v1/images/upscale", json={"image_id": image_id, "model": "ultrasharp-4x"}
        )
        assert not_enabled.status_code == 404
        too_far = client.post("/v1/images/upscale", json={"image_id": image_id, "scale": 8})
        assert too_far.status_code == 422
        match = {"image_ids": [image_id], "queries": ["example"]}
        matched = client.post("/v1/images/match", json=match).json()["images"][0]
        assert client.delete("/v1/upscalers/model").json() == {"unloaded": ["realesrgan-x4plus"]}
        assert client.delete("/v1/upscalers/model").json() == {"unloaded": []}
        assert client.post("/v1/images/match", json=match).json()["images"][0] == matched
        assert client.post("/v1/images/upscale", json={"image_id": image_id}).is_success
        assert client.post("/v1/unload").json() == {"unloaded": ["clip", "realesrgan-x4plus"]}


def test_vision_and_upscale_reload_after_idle(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("IMAGIES_VISION_IDLE_TIMEOUT_SECONDS", "1")
    vision = ModelProcess(FakeVisionWorker)
    upscaler = ModelProcess(FakeVisionWorker)
    app = build_app(tmp_path, vision_worker=vision, upscale_worker=upscaler)
    with TestClient(app, base_url="http://localhost") as client:
        image_id = client.post("/v1/images", content=png()).json()["id"]
        match = {"image_ids": [image_id], "queries": ["example"]}
        pid = client.post("/v1/images/match", json=match).json()["images"][0]["pid"]
        assert client.post("/v1/images/upscale", json={"image_id": image_id}).is_success
        assert upscaler.resident == ["realesrgan-x4plus"]
        deadline = monotonic() + 5.0
        while (vision.resident or upscaler.resident) and monotonic() < deadline:
            sleep(0.02)
        assert client.delete("/v1/upscalers/model").json() == {"unloaded": []}
        assert client.post("/v1/unload").json() == {"unloaded": []}
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert client.post("/v1/images/match", json=match).json()["images"][0]["pid"] != pid
        assert client.post("/v1/images/upscale", json={"image_id": image_id}).is_success
        assert upscaler.resident == ["realesrgan-x4plus"]


def test_upscale_unload_refuses_inflight_request(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("IMAGIES_MODEL_DOWNLOAD", "on-demand")
    downloading = Event()
    resume = Event()

    def download(_directory, _names):
        downloading.set()
        assert resume.wait(timeout=5)

    monkeypatch.setattr("imagies.server.download_upscalers", download)
    app = build_app(tmp_path, upscale_worker=ModelProcess(FakeVisionWorker))
    with TestClient(app) as client, ThreadPoolExecutor() as executor:
        image_id = client.post("/v1/images", content=png()).json()["id"]
        request = executor.submit(client.post, "/v1/images/upscale", json={"image_id": image_id})
        try:
            assert downloading.wait(timeout=5)
            assert client.delete("/v1/upscalers/model").status_code == 409
            assert client.post("/v1/unload").status_code == 409
        finally:
            resume.set()
        assert request.result(timeout=5).is_success
        assert client.delete("/v1/upscalers/model").json() == {"unloaded": ["realesrgan-x4plus"]}


def test_upscale_pixel_limit(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("IMAGIES_MAX_PIXELS", str(64 * 48 * 4))
    app = build_app(tmp_path, upscale_worker=ModelProcess(FakeVisionWorker))
    with TestClient(app, base_url="http://localhost") as client:
        image_id = client.post("/v1/images", content=png()).json()["id"]
        native = client.post("/v1/images/upscale", json={"image_id": image_id})
        assert native.status_code == 400
        assert client.post("/v1/images/upscale", json={"image_id": image_id, "scale": 2}).is_success


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, DEFAULT_MAX_PIXELS),
        ("", DEFAULT_MAX_PIXELS),
        ("  ", DEFAULT_MAX_PIXELS),
        ("1", 1),
        ("100000000", 100_000_000),
        ("100_000_000", 100_000_000),
    ],
)
def test_max_pixels_setting(monkeypatch, value, expected) -> None:
    if value is None:
        monkeypatch.delenv("IMAGIES_MAX_PIXELS", raising=False)
    else:
        monkeypatch.setenv("IMAGIES_MAX_PIXELS", value)
    assert max_pixels_setting() == expected


@pytest.mark.parametrize("value", ["0", "-5", "abc", "1.5", "1e6"])
def test_max_pixels_setting_rejects(tmp_path, monkeypatch, value) -> None:
    monkeypatch.setenv("IMAGIES_MAX_PIXELS", value)
    with pytest.raises(ValueError, match="IMAGIES_MAX_PIXELS"):
        max_pixels_setting()
    with pytest.raises(ValueError, match="IMAGIES_MAX_PIXELS"):
        build_app(tmp_path, vision_worker=ModelProcess(FakeVisionWorker))


@pytest.mark.parametrize("value", ["", "none"])
def test_upscale_switch_off(tmp_path, monkeypatch, value) -> None:
    monkeypatch.setenv("IMAGIES_UPSCALERS", value)
    app = build_app(tmp_path, vision_worker=ModelProcess(FakeVisionWorker))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/v1/upscalers").json() == {"upscalers": []}
        assert "upscale" not in client.get("/v1/engines").json()["engines"]
        image_id = client.post("/v1/images", content=png()).json()["id"]
        assert client.post("/v1/images/upscale", json={"image_id": image_id}).status_code in (
            404,
            405,
        )
        reply = mcp_call(client, "upscale", {"spec": {"image_id": image_id}})
        assert reply.json()["result"]["isError"] is True
        assert "/v1/images/upscale" not in app.openapi()["paths"]
        assert client.delete("/v1/upscalers/model").status_code == 404


def test_upscale_switch_selects_models(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("IMAGIES_UPSCALERS", "ultrasharp-4x, nomos8k-dat-4x")
    app = build_app(tmp_path, vision_worker=ModelProcess(FakeVisionWorker))
    with TestClient(app, base_url="http://localhost") as client:
        listed = client.get("/v1/upscalers").json()["upscalers"]
        assert [(item["id"], item["commercial"]) for item in listed] == [
            ("ultrasharp-4x", False),
            ("nomos8k-dat-4x", True),
        ]
    monkeypatch.setenv("IMAGIES_UPSCALERS", "missing-model")
    with pytest.raises(ValueError, match="missing-model"):
        build_app(tmp_path)


@pytest.mark.parametrize("mode", ["startup", "on-demand"])
def test_upscale_download_timing(tmp_path, monkeypatch, mode) -> None:
    monkeypatch.setenv("IMAGIES_MODEL_DOWNLOAD", mode)
    monkeypatch.setenv("IMAGIES_UPSCALERS", "realesrgan-x4plus,nmkd-siax-4x")
    monkeypatch.setattr("imagies.server.download_clip", lambda root: root / "clip")
    fetched = []
    monkeypatch.setattr(
        "imagies.server.download_upscalers",
        lambda directory, names: fetched.append((directory, names)),
    )
    directory = tmp_path / "models" / "upscale"
    app = build_app(tmp_path, upscale_worker=ModelProcess(FakeVisionWorker))
    with TestClient(app, base_url="http://localhost") as client:
        startup = [(directory, ("realesrgan-x4plus", "nmkd-siax-4x"))]
        assert fetched == (startup if mode == "startup" else [])
        image_id = client.post("/v1/images", content=png()).json()["id"]
        spec = {"image_id": image_id, "model": "nmkd-siax-4x"}
        assert client.post("/v1/images/upscale", json=spec).is_success
        assert fetched[-1] == (directory, ("nmkd-siax-4x",))
