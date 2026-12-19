---
title: Deployment
description: Choose an Imagies Docker image, install local model weights, and configure authentication and persistent storage.
---

# Deployment

Both images target Linux x86-64 and include editing, vision and image generation. An NVIDIA build needs a compatible GPU and the NVIDIA Container Toolkit.

| Image tag | Build command | What it runs |
| --- | --- | --- |
| `latest` | `make build` | CPU CLIP, YOLO, upscaling and Stable Diffusion |
| `latest-cuda` | `make build-cuda` | CUDA CLIP, upscaling and Stable Diffusion, CPU YOLO |

```sh
docker run --rm --init \
  -p 127.0.0.1:8000:8000 \
  -v imagies:/data \
  psyb0t/imagies:latest
```

Pass `--gpus all` to a CUDA image. When upgrading from `latest-generation` or `latest-generation-cuda`, switch to `latest` or `latest-cuda` respectively and keep your existing storage.

## Storage mounts

Mount a named volume or a host directory at `/data`. Imagies saves staged images under `/data/images` and looks for model files under `/data/models`. Image staging and downloads need write access for container UID and GID `10001`.

To reuse an existing directory of generation weights, add this mount alongside the `/data` volume. Change the source to your host directory.

```sh
--mount "type=bind,source=$PWD/weights,target=/data/models/generation,readonly"
```

Use the same mount without `readonly` when running the model downloader.

## Model files

```sh
docker run --rm -v imagies:/data psyb0t/imagies:latest \
  python -m imagies.models clip

docker run --rm -v imagies:/data psyb0t/imagies:latest \
  python -m imagies.models generation-cpu
```

Use `generation-cuda` with the CUDA image to install its larger catalog. Gated models require accepting their terms and setting `HF_TOKEN`.

Set `IMAGIES_MODEL_DOWNLOAD=startup` to fetch missing CLIP, upscaler and generation weights before the API starts. Startup skips missing gated models when `HF_TOKEN` is unset. Set it to `on-demand` to fetch CLIP on the first match request, an upscaler on its first upscale request, or the selected generation model when a request first needs it. Both values use the files already on disk. Keep the variable unset to use the existing installation commands.

For YOLOv8 detection, mount your ONNX export at `/data/models/yolo/model.onnx` and put one class per line in `labels.txt`. The float32 input is NCHW and the output is the raw pre-NMS detection tensor.

## Upscaling

`IMAGIES_UPSCALERS` picks the upscalers the API offers, as a comma-separated list of IDs. Left unset, it enables `realesrgan-x4plus`. Set it to `none` to remove the upscale route and MCP tool; Imagies then downloads no upscaler weights. The first ID is the default for requests that name no model.

Every upscaler enlarges 4x. Pass a smaller `scale` in the request to get 2x or 3x. The ESRGAN models run on CPU at about half a minute per 256-pixel tile on four cores. DAT and HAT keep more detail but take two to three times longer, so run them on the CUDA image.

| ID | Architecture | Weights license | Good for |
| --- | --- | --- | --- |
| `realesrgan-x4plus` | ESRGAN | BSD-3-Clause | Photos and renders with noise, blur or JPEG artifacts. The default. |
| `realesrgan-x4plus-anime` | ESRGAN | BSD-3-Clause | Anime, cartoons and flat illustration. |
| `nmkd-siax-4x` | ESRGAN | WTFPL | Clean sources where fine texture matters. |
| `nomos8k-dat-4x` | DAT | CC-BY-4.0 | The most detail on photos. |
| `nomos2-hq-dat2-4x` | DAT | CC-BY-4.0 | The most detail on clean, undamaged photos. A newer DAT model. |
| `nomos8k-hat-l-4x` | HAT | CC-BY-4.0 | Photos with JPEG damage. The slowest model. |
| `ultrasharp-4x` | ESRGAN | CC-BY-NC-SA-4.0 | Sharp results on renders and compressed images. Non-commercial use only. |
| `remacri-4x` | ESRGAN | CC-BY-NC-SA-4.0 | Natural texture on photos and renders. Non-commercial use only. |
| `fooocus-4x` | ESRGAN | None published | The upscaler Fooocus ships for its SDXL renders. Personal use only. |

The CC-BY licenses require credit to the model author when you publish results. `GET /v1/upscalers` lists each enabled model with its license, whether that license allows commercial use, and whether the weights are installed.

The installer fetches the enabled upscalers by default. Name IDs, or pass `all`, to install others:

```sh
docker run --rm -v imagies:/data psyb0t/imagies:latest \
  python -m imagies.models upscale

docker run --rm -v imagies:/data psyb0t/imagies:latest \
  python -m imagies.models upscale nomos8k-dat-4x ultrasharp-4x
```

It writes the files to `/data/models/upscale` and checks each SHA-256 checksum before putting the file in place. An installed model still needs its ID in `IMAGIES_UPSCALERS` before the API offers it.

## Configuration

| Environment variable | Behavior |
| --- | --- |
| `IMAGIES_AUTH_TOKEN` | Optional shared bearer token. Set it before serving clients beyond loopback. |
| `IMAGIES_MCP_ALLOWED_HOSTS` | Comma-separated allowed MCP Host values. Include the port when the client sends one. |
| `IMAGIES_GENERATION` | Defaults to `1`. Set it to `0` to skip the worker and generation endpoints. |
| `IMAGIES_MODEL_DOWNLOAD` | Unset by default. Use `startup` or `on-demand` to fetch missing weights automatically. |
| `IMAGIES_UPSCALERS` | Comma-separated [upscaler IDs](#upscaling). Defaults to `realesrgan-x4plus`. Set it to `none` to turn upscaling off. An unknown ID stops startup. |
| `IMAGIES_VISION_IDLE_TIMEOUT_SECONDS` | Positive integer, default `300`. The upscaler and the CLIP and YOLO worker each release their models after this many seconds without inference. The next request reloads the required model. |
| `IMAGIES_MAX_PIXELS` | Largest image, in pixels, that Imagies accepts or produces: uploads, transforms, montages and upscale results. Defaults to `64000000`. Underscores are allowed (`100_000_000`). The upscale model may briefly hold four times this before scaling down. A value that is not a positive integer stops startup. |
| `IDLE_TIMEOUT` | Generation model idle timeout, default `5m`. |
| `LOAD_TIMEOUT` | Generation model load timeout, default `10m`. |
| `HF_TOKEN` | Optional downloader token for gated weights. |

Keep the data volume attached when you replace the container. All authenticated callers share the staged images. The service exposes health on `/healthz` without a token.
