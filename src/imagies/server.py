from __future__ import annotations

import asyncio
import hmac
import logging
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from http import HTTPStatus
from pathlib import Path
from typing import Any

from anyio import create_task_group
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from imagies.constants import DATA_DIR, UPSCALE_DIR_NAME
from imagies.errors import ImageMissing, InvalidImage, ModelProcessError, ModelUnavailable
from imagies.generation import Generation, attach_generation
from imagies.images import (
    MAX_UPLOAD_BYTES,
    Asset,
    Detect,
    ImageId,
    Match,
    Montage,
    Store,
    Transform,
    Upscale,
)
from imagies.model_process import ModelProcess
from imagies.models import download_clip, model_download_mode
from imagies.upscale_models import (
    UPSCALERS,
    download_upscalers,
    enabled_upscalers,
    has_upscaler,
)
from imagies.vision import Vision, VisionWorker

_SERVICE_TAGS = ["Service"]
_IMAGE_TAGS = ["Images"]
_ANALYSIS_TAGS = ["Analysis"]
_VISION_IDLE_ENV = "IMAGIES_VISION_IDLE_TIMEOUT_SECONDS"
_DEFAULT_VISION_IDLE_TIMEOUT = 300
_VISION_IDLE_CHECK_INTERVAL = 1
_log = logging.getLogger(__name__)


def _vision_idle_timeout() -> int:
    value = os.environ.get(_VISION_IDLE_ENV, str(_DEFAULT_VISION_IDLE_TIMEOUT))
    try:
        timeout = int(value)
    except ValueError as exc:
        raise ValueError(f"{_VISION_IDLE_ENV} must be a positive integer") from exc
    if timeout <= 0:
        raise ValueError(f"{_VISION_IDLE_ENV} must be a positive integer")
    return timeout


class UnloadResult(BaseModel):
    unloaded: list[str] = Field(description="IDs of models and vision engines released.")


class UpscalerInfo(BaseModel):
    id: str
    architecture: str
    scale: int = Field(description="Native upscaling factor.")
    license: str = Field(description="SPDX license of the weights, or `unspecified`.")
    commercial: bool = Field(description="Whether the weight license allows commercial use.")
    description: str
    installed: bool = Field(description="Whether the weights are in the data volume.")


class UpscalerList(BaseModel):
    upscalers: list[UpscalerInfo] = Field(description="Enabled upscalers, default first.")


def build_app(
    data_dir: Path,
    auth_token: str = "",
    generation: Generation | None = None,
    *,
    vision_worker: ModelProcess | None = None,
    upscale_worker: ModelProcess | None = None,
) -> FastAPI:
    store = Store(data_dir / "images")
    vision = Vision(data_dir / "models")
    download_mode = model_download_mode()
    upscalers = enabled_upscalers()
    upscale_dir = vision.root / UPSCALE_DIR_NAME
    if generation is not None and download_mode:
        generation.enable_downloads(vision.root / "generation")
    vision_process = vision_worker or ModelProcess(VisionWorker, vision.root)
    upscale_process = upscale_worker or ModelProcess(VisionWorker, vision.root)
    idle_timeout = _vision_idle_timeout()
    vision_lock = asyncio.Lock()
    unload_lock = asyncio.Lock()
    active_operations = 0
    active_upscales = 0
    mcp = FastMCP(
        "imagies",
        stateless_http=True,
        json_response=True,
        streamable_http_path="/",
        transport_security=TransportSecuritySettings(
            allowed_hosts=[
                "localhost",
                "localhost:*",
                "127.0.0.1",
                "127.0.0.1:*",
                "[::1]",
                "[::1]:*",
                *(
                    host.strip()
                    for host in os.environ.get("IMAGIES_MCP_ALLOWED_HOSTS", "").split(",")
                    if host.strip()
                ),
            ],
            allowed_origins=["http://localhost:*", "http://127.0.0.1:*", "http://[::1]:*"],
        ),
    )

    async def unload_idle_vision() -> None:
        while True:
            await asyncio.sleep(_VISION_IDLE_CHECK_INTERVAL)
            await vision_process.stop_if_idle(idle_timeout)
            await upscale_process.stop_if_idle(idle_timeout)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            stack.push_async_callback(vision_process.stop)
            stack.push_async_callback(upscale_process.stop)
            if download_mode == "startup":
                await run_in_threadpool(download_clip, vision.root)
                if upscalers:
                    await run_in_threadpool(download_upscalers, upscale_dir, upscalers)
                if generation is not None:
                    await generation.prefetch()
            if generation is not None:
                await stack.enter_async_context(generation.run())
            await stack.enter_async_context(mcp.session_manager.run())
            async with create_task_group() as tasks:
                tasks.start_soon(unload_idle_vision)
                try:
                    yield
                finally:
                    tasks.cancel_scope.cancel()

    app = FastAPI(title="Imagies", version="0.4.0", lifespan=lifespan)

    @app.middleware("http")
    async def authorize(request: Request, call_next: Any) -> Response:
        if auth_token and request.url.path not in ("/healthz", "/health"):
            scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                supplied.encode(), auth_token.encode()
            ):
                return JSONResponse(
                    {"detail": "Bearer token required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)

    @app.exception_handler(InvalidImage)
    async def invalid_image(_request: Request, error: InvalidImage) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(ImageMissing)
    @app.exception_handler(ModelUnavailable)
    async def unavailable(_request: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(ModelProcessError)
    async def worker_failed(_request: Request, error: ModelProcessError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=HTTPStatus.SERVICE_UNAVAILABLE)

    def check_unloading() -> None:
        if unload_lock.locked():
            raise HTTPException(HTTPStatus.CONFLICT, "models are being unloaded")

    @asynccontextmanager
    async def model_operation(*, upscaling: bool = False) -> AsyncIterator[None]:
        nonlocal active_operations, active_upscales
        check_unloading()
        active_operations += 1
        active_upscales += upscaling
        try:
            yield
        finally:
            active_upscales -= upscaling
            active_operations -= 1

    @app.post(
        "/v1/unload",
        tags=_SERVICE_TAGS,
        summary="Unload all models",
        description="Stop resident generation, analysis and upscaling models and return their IDs.",
        responses={409: {"description": "A model is loading or processing a request."}},
    )
    async def unload_all() -> UnloadResult:
        check_unloading()
        if active_operations:
            raise HTTPException(HTTPStatus.CONFLICT, "a model is busy")
        async with unload_lock:
            unloaded = await generation.unload_resident() if generation is not None else []
            unloaded.extend(vision_process.resident or [])
            unloaded.extend(upscale_process.resident or [])
            await vision_process.stop()
            await upscale_process.stop()
        return UnloadResult(unloaded=unloaded)

    async def unload_upscaler() -> UnloadResult:
        check_unloading()
        if active_upscales:
            raise HTTPException(HTTPStatus.CONFLICT, "the upscaler is busy")
        async with unload_lock:
            unloaded = upscale_process.resident or []
            await upscale_process.stop()
        return UnloadResult(unloaded=unloaded)

    @app.get("/health", include_in_schema=False)
    @app.get(
        "/healthz", tags=_SERVICE_TAGS, description="Process health. No authentication required."
    )
    async def health() -> dict[str, str]:
        if generation is not None and not generation.ready:
            raise HTTPException(
                HTTPStatus.SERVICE_UNAVAILABLE, "image generation worker is offline"
            )
        return {"status": "ok"}

    @app.get(
        "/v1/engines",
        tags=_SERVICE_TAGS,
        description="List vision engines that can use installed weights or a configured download.",
    )
    async def engines() -> dict[str, list[str]]:
        return {
            "engines": vision.available(
                downloadable_clip=bool(download_mode),
                upscalers=upscalers,
                downloadable_upscalers=bool(download_mode),
            )
        }

    @app.get(
        "/v1/upscalers",
        tags=_SERVICE_TAGS,
        description="List the upscalers enabled by IMAGIES_UPSCALERS with their weight licenses.",
    )
    async def list_upscalers() -> UpscalerList:
        return UpscalerList(
            upscalers=[
                UpscalerInfo(
                    id=model,
                    architecture=UPSCALERS[model].architecture,
                    scale=UPSCALERS[model].scale,
                    license=UPSCALERS[model].license,
                    commercial=UPSCALERS[model].commercial,
                    description=UPSCALERS[model].description,
                    installed=has_upscaler(upscale_dir, model),
                )
                for model in upscalers
            ]
        )

    @app.post(
        "/v1/images",
        tags=_IMAGE_TAGS,
        status_code=201,
        description="Stage a PNG, JPEG or WebP still image up to 20 MiB as raw request bytes.",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    mime: {"schema": {"type": "string", "format": "binary"}}
                    for mime in (
                        "image/png",
                        "image/jpeg",
                        "image/webp",
                        "application/octet-stream",
                    )
                },
            }
        },
    )
    async def upload(request: Request) -> Asset:
        payload = bytearray()
        async for chunk in request.stream():
            if len(payload) + len(chunk) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "image exceeds the upload limit")
            payload.extend(chunk)
        return await run_in_threadpool(store.ingest, bytes(payload))

    @app.get(
        "/v1/images/{image_id}", tags=_IMAGE_TAGS, description="Download a staged image by ID."
    )
    async def download(image_id: ImageId) -> FileResponse:
        path = store.path(image_id)
        return FileResponse(path, media_type=f"image/{store.format(image_id)}")

    @app.delete(
        "/v1/images/{image_id}",
        tags=_IMAGE_TAGS,
        status_code=204,
        description="Delete a staged image.",
    )
    async def delete(image_id: ImageId) -> Response:
        store.path(image_id).unlink(missing_ok=True)
        return Response(status_code=204)

    @app.post(
        "/v1/images/transform",
        tags=_IMAGE_TAGS,
        description="Crop, resize and encode a staged image.",
    )
    @mcp.tool()
    async def transform(spec: Transform) -> Asset:
        """Crop, resize, or convert one staged image. Returns the new image ID and dimensions."""
        return await run_in_threadpool(store.transform, spec)

    @app.post(
        "/v1/images/montage",
        tags=_IMAGE_TAGS,
        description="Lay out staged still images in a single grid.",
    )
    @mcp.tool()
    async def montage(spec: Montage) -> Asset:
        """Arrange staged images into a grid in input order. Returns the staged grid image ID."""
        return await run_in_threadpool(store.montage, spec)

    @app.post(
        "/v1/images/match",
        tags=_ANALYSIS_TAGS,
        description="Rank text queries against each staged image with CLIP.",
    )
    @mcp.tool()
    async def match(spec: Match) -> dict[str, list[dict[str, Any]]]:
        """Rank text queries for each staged image by CLIP similarity."""
        paths = store.paths(spec.image_ids)
        async with model_operation():
            if download_mode:
                try:
                    await run_in_threadpool(download_clip, vision.root)
                except (OSError, ValueError) as exc:
                    _log.warning("CLIP weights unavailable", extra={"reason": str(exc)})
                    raise HTTPException(
                        HTTPStatus.SERVICE_UNAVAILABLE, "CLIP weights are unavailable"
                    ) from exc
            async with vision_lock:
                results = await vision_process.call("match", paths, spec.queries)
        return {
            "images": [
                {"image_id": image_id, **result}
                for image_id, result in zip(spec.image_ids, results, strict=True)
            ]
        }

    @app.post(
        "/v1/images/detect",
        tags=_ANALYSIS_TAGS,
        description="Return YOLO object labels, scores and normalized boxes.",
    )
    @mcp.tool()
    async def detect(spec: Detect) -> dict[str, list[dict[str, Any]]]:
        """Find objects in staged images. Returns labels, scores, and normalized boxes."""
        paths = store.paths(spec.image_ids)
        async with model_operation(), vision_lock:
            results = await vision_process.call("detect", paths, spec.confidence)
        return {
            "images": [
                {"image_id": image_id, **result}
                for image_id, result in zip(spec.image_ids, results, strict=True)
            ]
        }

    async def upscale(spec: Upscale) -> Asset:
        """Upscale one staged image with an AI model. Returns the new image ID and dimensions."""
        model = spec.model or upscalers[0]
        if model not in upscalers:
            raise ModelUnavailable(f"upscaler {model} is not enabled")
        factor = UPSCALERS[model].scale
        if spec.scale is not None and spec.scale > factor:
            raise InvalidImage(f"{model} upscales up to {factor}x")
        path = await run_in_threadpool(
            store.check_upscale, spec.image_id, factor, spec.scale or factor
        )
        async with model_operation(upscaling=True):
            if download_mode:
                try:
                    await run_in_threadpool(download_upscalers, upscale_dir, (model,))
                except (OSError, ValueError) as exc:
                    _log.warning(
                        "upscaler weights unavailable", extra={"model": model, "reason": str(exc)}
                    )
                    raise HTTPException(
                        HTTPStatus.SERVICE_UNAVAILABLE, f"{model} weights are unavailable"
                    ) from exc
            async with vision_lock:
                image = await upscale_process.call("upscale", path, model, spec.scale, spec.tile)
        return await run_in_threadpool(store.save, image, spec.format)

    if upscalers:
        app.delete(
            "/v1/upscalers/model",
            tags=_SERVICE_TAGS,
            description="Unload the resident upscaler and return its ID.",
            responses={409: {"description": "An upscale request is in progress."}},
        )(unload_upscaler)
        app.post(
            "/v1/images/upscale",
            tags=_IMAGE_TAGS,
            description="Upscale a staged image with an enabled AI upscaler.",
        )(upscale)
        mcp.tool()(upscale)
    if generation is not None:
        attach_generation(app, mcp, store, generation, model_operation)
    app.mount("/v1/mcp", mcp.streamable_http_app())
    return app


app = build_app(
    DATA_DIR,
    os.environ.get("IMAGIES_AUTH_TOKEN", ""),
    Generation() if os.environ.get("IMAGIES_GENERATION") == "1" else None,
)
