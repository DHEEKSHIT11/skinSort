"""Photo-quality check for uploads (src/intake/quality.py) and POST /photo-check."""
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from src.intake.quality import MESSAGES, UnreadablePhoto, check_photo, load_config, measure
from src.serving import app as serving

CFG = load_config()


def jpeg(size=(600, 450), brightness=1.0, blur=0, flat=False, seed=0):
    """A photo-like test image: skin-toned gradient with fine texture and a darker spot.

    Blurring it removes the fine texture (low sharpness) but keeps the spot (contrast stays),
    which is how a real out-of-focus photo behaves.
    """
    w, h = size
    if flat:
        img = Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8))
    else:
        rng = np.random.default_rng(seed)
        base = np.linspace(110, 200, w)[None, :, None] * np.ones((h, 1, 3)) + rng.normal(0, 25, (h, w, 3))
        img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        ImageDraw.Draw(img).ellipse([w * 0.35, h * 0.3, w * 0.65, h * 0.7], fill=(90, 60, 50))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    pixels = np.clip(np.asarray(img).astype(np.float64) * brightness, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def codes(data):
    return [p["code"] for p in check_photo(data, CFG)["problems"]]


def test_config_has_every_limit():
    assert set(CFG) == {"min_side_px", "min_brightness", "max_brightness", "min_contrast", "min_sharpness"}


def test_clear_photo_passes():
    result = check_photo(jpeg(), CFG)
    assert result == {"ok": True, "problems": []}


def test_each_problem_is_detected():
    assert codes(jpeg(blur=6)) == ["blurry"]
    assert "too_dark" in codes(jpeg(brightness=0.25))
    assert "too_bright" in codes(jpeg(brightness=2.5))
    assert codes(jpeg(size=(160, 120))) == ["too_small"]
    assert codes(jpeg(flat=True)) == ["low_contrast"]        # flat: reported once, not also as blurry


def test_problems_come_with_plain_messages_and_no_score():
    result = check_photo(jpeg(blur=6), CFG)
    assert result["ok"] is False
    assert result["problems"] == [{"code": "blurry", "message": MESSAGES["blurry"]}]
    assert set(result) == {"ok", "problems"}


def test_measure_reports_original_size_and_rejects_non_images():
    m = measure(jpeg(size=(2000, 1500)))
    assert (m["width"], m["height"]) == (2000, 1500)        # reduced-scale decode keeps the true size
    try:
        measure(b"not an image")
    except UnreadablePhoto:
        pass
    else:
        raise AssertionError("expected UnreadablePhoto")


def test_photo_check_endpoint():
    client = TestClient(serving.app)
    ok = client.post("/photo-check", files={"photo": ("a.jpg", jpeg(), "image/jpeg")})
    assert ok.status_code == 200 and ok.json()["ok"] is True
    blurry = client.post("/photo-check", files={"photo": ("b.jpg", jpeg(blur=6), "image/jpeg")})
    assert blurry.status_code == 200 and blurry.json()["problems"][0]["code"] == "blurry"
    bad = client.post("/photo-check", files={"photo": ("c.jpg", b"nope", "image/jpeg")})
    assert bad.status_code == 400
