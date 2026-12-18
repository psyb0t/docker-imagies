from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from imagies.generation_models import Asset, download_assets

UPSCALERS_ENV = "IMAGIES_UPSCALERS"
DEFAULT_UPSCALER = "realesrgan-x4plus"
_DISABLED = "none"
_GITHUB = "https://github.com"


@dataclass(frozen=True)
class Upscaler:
    id: str
    asset: Asset
    architecture: str
    license: str
    commercial: bool
    description: str
    rename_keys: tuple[tuple[str, str], ...] = ()
    scale: int = 4


def _github_asset(name: str, repo: str, tag: str, remote: str, size: int, sha256: str) -> Asset:
    return Asset(
        name,
        repo,
        tag,
        size,
        sha256,
        source=f"{_GITHUB}/{repo}/releases/download/{tag}/{remote}",
    )


UPSCALERS = {
    upscaler.id: upscaler
    for upscaler in (
        Upscaler(
            DEFAULT_UPSCALER,
            _github_asset(
                "realesrgan-x4plus.pth",
                "xinntao/Real-ESRGAN",
                "v0.1.0",
                "RealESRGAN_x4plus.pth",
                67040989,
                "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
            ),
            "ESRGAN",
            "BSD-3-Clause",
            True,
            "General photos and renders with noise, blur or JPEG artifacts.",
        ),
        Upscaler(
            "realesrgan-x4plus-anime",
            _github_asset(
                "realesrgan-x4plus-anime.pth",
                "xinntao/Real-ESRGAN",
                "v0.2.2.4",
                "RealESRGAN_x4plus_anime_6B.pth",
                17938799,
                "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
            ),
            "ESRGAN",
            "BSD-3-Clause",
            True,
            "Anime, cartoons and flat illustration.",
        ),
        Upscaler(
            "nmkd-siax-4x",
            Asset(
                "nmkd-siax-4x.pth",
                "gemasai/4x_NMKD-Siax_200k",
                "6a21e0d6db5fe699873c9d1a6ae05c7dfe038171",
                66957746,
                "560424d9f68625713fc47e9e7289a98aabe1d744e1cd6a9ae5a35e9957fd127e",
                remote_name="4x_NMKD-Siax_200k.pth",
            ),
            "ESRGAN",
            "WTFPL",
            True,
            "Clean sources where fine texture and detail matter.",
        ),
        Upscaler(
            "nomos8k-dat-4x",
            _github_asset(
                "nomos8k-dat-4x.safetensors",
                "Phhofm/models",
                "4xNomos8kDAT",
                "4xNomos8kDAT.safetensors",
                154152604,
                "1ddb1be06180daae8d583ef387c1020abed32085a0448bca624f4f4310949868",
            ),
            "DAT",
            "CC-BY-4.0",
            True,
            "Highest detail on photos. Slower transformer model, best on CUDA.",
        ),
        Upscaler(
            "nomos2-hq-dat2-4x",
            _github_asset(
                "nomos2-hq-dat2-4x.pth",
                "Phhofm/models",
                "4xNomos2_hq_dat2",
                "4xNomos2_hq_dat2.pth",
                140196334,
                "1f2be2b4786b5031776aed90e1818564f5576ab1e44da9355c7f3788ea25bdea",
            ),
            "DAT",
            "CC-BY-4.0",
            True,
            "Maximum detail on clean, undamaged photos. Slow, best on CUDA.",
        ),
        Upscaler(
            "nomos8k-hat-l-4x",
            _github_asset(
                "nomos8k-hat-l-4x.safetensors",
                "Phhofm/models",
                "4xNomos8kSCHAT",
                "4xNomos8kSCHAT-L.safetensors",
                165299372,
                "304d2d319cd75109ec1e479806d345825cd0ca580c536a2ef8b79e283e78525c",
            ),
            "HAT",
            "CC-BY-4.0",
            True,
            "Photos with JPEG damage. The slowest model, best on CUDA.",
        ),
        Upscaler(
            "ultrasharp-4x",
            Asset(
                "ultrasharp-4x.pth",
                "lokCX/4x-Ultrasharp",
                "1856559b50de25116a7c07261177dd128f1f5664",
                66961958,
                "a5812231fc936b42af08a5edba784195495d303d5b3248c24489ef0c4021fe01",
                remote_name="4x-UltraSharp.pth",
            ),
            "ESRGAN",
            "CC-BY-NC-SA-4.0",
            False,
            "Sharp general upscaling of renders and compressed images. Non-commercial.",
        ),
        Upscaler(
            "remacri-4x",
            Asset(
                "remacri-4x.pth",
                "FacehugmanIII/4x_foolhardy_Remacri",
                "cc321d560d74ac924feac463373b8fc4f59fee31",
                67025055,
                "e1a73bd89c2da1ae494774746398689048b5a892bd9653e146713f9df8bca86a",
                remote_name="4x_foolhardy_Remacri.pth",
            ),
            "ESRGAN",
            "CC-BY-NC-SA-4.0",
            False,
            "Natural texture on photos and renders. Non-commercial.",
        ),
        Upscaler(
            "fooocus-4x",
            Asset(
                "fooocus-4x.bin",
                "lllyasviel/misc",
                "71f7a66a7affe631c64af469fe647217d422cac0",
                33636613,
                "b2a66d21d2e44d2b59c53414419279763a423a61f05bc43d7c24e0489aeca5a3",
                remote_name="fooocus_upscaler_s409985e5.bin",
            ),
            "ESRGAN",
            "unspecified",
            False,
            "The Fooocus upscaler, tuned for its SDXL renders. No published license.",
            rename_keys=(("residual_block_", "RDB"),),
        ),
    )
}


def enabled_upscalers() -> tuple[str, ...]:
    """Return the upscaler IDs named in IMAGIES_UPSCALERS.

    Unset means the default model. An empty value or `none` disables upscaling.
    Raises ValueError for an unknown ID.
    """
    raw = os.environ.get(UPSCALERS_ENV)
    if raw is None:
        return (DEFAULT_UPSCALER,)
    names = tuple(dict.fromkeys(name.strip() for name in raw.split(",") if name.strip()))
    if names in ((), (_DISABLED,)):
        return ()
    unknown = [name for name in names if name not in UPSCALERS]
    if unknown:
        raise ValueError(
            f"{UPSCALERS_ENV} has unknown models {', '.join(unknown)}; "
            f"choose from {', '.join(UPSCALERS)} or {_DISABLED}"
        )
    return names


def upscaler_path(directory: Path, model: str) -> Path:
    return directory / UPSCALERS[model].asset.name


def has_upscaler(directory: Path, model: str) -> bool:
    path = upscaler_path(directory, model)
    return path.is_file() and path.stat().st_size == UPSCALERS[model].asset.size


def download_upscalers(directory: Path, models: tuple[str, ...]) -> Path:
    download_assets(directory, tuple(UPSCALERS[model].asset for model in models))
    return directory
