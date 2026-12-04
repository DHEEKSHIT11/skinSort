"""Is this upload clear enough to triage? Checked before the patient sends it (POST /photo-check).

Uses the same measurements as the data pipeline's image_stats step
(Data-Pipeline/scripts/preprocess/image_stats.py), so a photo is judged against the
statistics of the phone photos the model was trained on. Limits live in configs/intake.yaml.
The result names problems in plain words; it never contains a score or a diagnosis.
"""
import io
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml
from PIL import Image, ImageOps

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "intake.yaml"
SHARPNESS_SIDE = 512     # measured on a fixed-size copy, as in the data pipeline
DRAFT_SIDE = 1024        # JPEGs are decoded at reduced scale; every measure uses 512 px

MESSAGES = {
    "too_small": "The photo is very small. Move closer, or use your phone's main camera.",
    "too_dark": "The photo is too dark. Take it in good light, without a shadow over the spot.",
    "too_bright": "The photo is washed out. Avoid the flash and direct sunlight.",
    "low_contrast": "The photo looks flat or blank. Make sure the spot fills most of the picture.",
    "blurry": "The photo looks blurry. Hold the phone still and tap the spot on screen to focus.",
}


class UnreadablePhoto(ValueError):
    """The bytes are not an image we can open."""


def load_config(path: Optional[Path] = None) -> Dict[str, float]:
    return yaml.safe_load(Path(path or CONFIG_PATH).read_text())


def laplacian_variance(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian: low values mean little fine detail (blur)."""
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def measure(data: bytes) -> Dict[str, float]:
    """Size, brightness, contrast and sharpness of one photo."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.draft("L", (DRAFT_SIDE, DRAFT_SIDE))
            img = ImageOps.exif_transpose(img)    # phone photos store their rotation in EXIF
            width, height = img.size
            small = img.convert("L")
            small.thumbnail((SHARPNESS_SIDE, SHARPNESS_SIDE))
            pixels = np.asarray(small)
    except Exception as exc:
        raise UnreadablePhoto(str(exc)) from exc
    return {"width": width, "height": height, "brightness": float(pixels.mean()),
            "contrast": float(pixels.std()), "sharpness": laplacian_variance(pixels)}


def check_photo(data: bytes, cfg: Dict[str, float]) -> Dict[str, Any]:
    """{"ok": bool, "problems": [{"code", "message"}, ...]}, most important problem first."""
    m = measure(data)
    problems = []
    if min(m["width"], m["height"]) < cfg["min_side_px"]:
        problems.append("too_small")
    if m["brightness"] < cfg["min_brightness"]:
        problems.append("too_dark")
    elif m["brightness"] > cfg["max_brightness"]:
        problems.append("too_bright")
    if m["contrast"] < cfg["min_contrast"]:
        problems.append("low_contrast")
    elif m["sharpness"] < cfg["min_sharpness"]:      # a flat photo is also "blurry"; say it once
        problems.append("blurry")
    return {"ok": not problems,
            "problems": [{"code": code, "message": MESSAGES[code]} for code in problems]}
