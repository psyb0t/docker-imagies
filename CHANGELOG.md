# Changelog

## [0.4.0]

- Unload the upscaler and CLIP and YOLO models after five idle minutes by default. Set `IMAGIES_VISION_IDLE_TIMEOUT_SECONDS` to change the timeout.
- Add `DELETE /v1/upscalers/model` to unload just the upscaler.

## [0.3.1]

- Add `IMAGIES_MAX_PIXELS` to set the largest image Imagies accepts or produces. The default rises from 16 million to 64 million pixels, so a 4x upscale now fits sources up to about 2000x2000.

## [0.3.0]

- Add `IMAGIES_MODEL_DOWNLOAD` for startup or first-use downloads of missing CLIP and generation weights.
- Add `POST /v1/unload` to release generation, CLIP, and YOLO memory while the API stays up.
- Add AI upscaling at `POST /v1/images/upscale` and the MCP `upscale` tool, with up to 4x output, an optional smaller `scale`, and tiling for large images. `GET /v1/upscalers` lists the enabled models with their weight licenses.
- Add nine downloadable upscalers: Real-ESRGAN x4plus (the default) and its anime model, NMKD Siax, Nomos8k DAT and HAT-L, Nomos2 HQ DAT2, 4x-UltraSharp, Remacri, and the Fooocus upscaler. UltraSharp, Remacri and Fooocus are for personal use only.
- Add `IMAGIES_UPSCALERS` to choose the offered upscalers. Set it to `none` to remove the upscale route and tool and skip upscaler downloads.
- Add `python -m imagies.models upscale [IDs | all]` to install upscaler weights, checked by SHA-256. `IMAGIES_MODEL_DOWNLOAD` also fetches the enabled upscalers.

## [0.2.1]

- Group the REST reference into Service, Images, Analysis and Generation.
- Package the Imagies skill and MCP bridge. Publish tagged releases to ClawHub and the MCP Registry, and include Glama maintainer metadata.

## [0.2.0]

- Ship editing, CLIP, YOLO and generation in both `latest` (CPU) and `latest-cuda` (NVIDIA). Switch from `latest-generation` or `latest-generation-cuda` to those tags and keep your mounted data.
- Describe each MCP tool and document the model, prompt and size arguments for image generation.
- Imagies uses fixed paths for data and generation weights. Mount existing storage at `/data` or mount just the generation weights at `/data/models/generation`. Replace the old path environment variables and the downloader's `--data-dir` option with mounts.

## [0.1.0]

- Added image staging, crop, resize, format conversion and grids.
- Added CLIP matching and YOLO object detection with local model files.
- Exposed editing and analysis over REST and streamable HTTP MCP.
- Added CPU and NVIDIA stable-diffusion.cpp image generation with model load, unload and cancel controls.
- Added OpenAI-compatible REST, MCP generation and a downloader for reusable model files.
- Switched vision builds to Torchbase and enabled CUDA CLIP matching in the NVIDIA images.
- Added CI for Python and the Go worker, default-branch Docker builds, and version tags that promote the images built for the same commit.
- Added a searchable documentation site with deployment guides, MCP examples, and a REST reference generated from FastAPI.
- Added engine-scoped routes for discovery, status, model selection, unload, and cancellation. Older Aigate versions can still use the legacy stable-diffusion.cpp routes.
