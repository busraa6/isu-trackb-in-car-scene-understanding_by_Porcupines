"""Robustness tests: label-preserving perturbations (metamorphic relation: the correct answer must not change).

Perturbations are applied to the image resized to 960x540; the seat crops stay fixed. This measures how much
the fixed-ROI method degrades "if the camera shifts slightly / the lighting changes".
Metrics: accuracy on the perturbed input and the share of features whose answer changes relative to the clean input (flip rate).
No randomness: every perturbation is deterministic and reproducible.
"""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _translate(dx, dy):
    def f(im):
        return im.transform(im.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR, fillcolor=None)
    return f


def _zoom(scale):
    def f(im):
        w, h = im.size
        cw, ch = w / scale, h / scale
        box = ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)
        return im.resize((w, h), Image.BICUBIC, box=box)
    return f


def _rotate(deg):
    return lambda im: im.rotate(deg, resample=Image.BILINEAR)


def _enhance(kind, factor):
    cls = {"brightness": ImageEnhance.Brightness, "contrast": ImageEnhance.Contrast, "color": ImageEnhance.Color}[kind]
    return lambda im: cls(im).enhance(factor)


def _warm(r=1.15, b=0.85):
    def f(im):
        a = np.asarray(im, dtype=np.float32) * np.array([r, 1.0, b], dtype=np.float32)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return f


def _blur(radius):
    return lambda im: im.filter(ImageFilter.GaussianBlur(radius))


def _noise(sigma, seed=0):
    def f(im):
        rng = np.random.default_rng(seed)
        a = np.asarray(im, dtype=np.float32) + rng.normal(0, sigma, (im.size[1], im.size[0], 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return f


def _jpeg(quality):
    def f(im):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return f


# group -> {name: transform}; shifts in 960x540 pixels (twice that on a real photo)
PERTURBATIONS = {
    "kamera": {
        "shift_x10": _translate(10, 0), "shift_x20": _translate(20, 0), "shift_y20": _translate(0, 20),
        "shift_xy40": _translate(40, 40), "zoom_1.10": _zoom(1.10), "rotate_3deg": _rotate(3),
    },
    "ışık/renk": {
        "dark_0.6": _enhance("brightness", 0.6), "bright_1.4": _enhance("brightness", 1.4),
        "contrast_0.6": _enhance("contrast", 0.6), "warm_wb": _warm(), "desat_0.5": _enhance("color", 0.5),
    },
    "sensör": {
        "blur_r2": _blur(2), "noise_s10": _noise(10), "jpeg_q20": _jpeg(20),
    },
}


def all_perturbations():
    return {name: (group, fn) for group, d in PERTURBATIONS.items() for name, fn in d.items()}


def flip_rate(preds, clean, ids):
    """Share of features whose answer changes relative to the clean input (label-independent)."""
    changed = total = 0
    for i in ids:
        for f, v in clean[i].items():
            total += 1
            changed += preds[i].get(f) != v
    return changed / total if total else None


class SensorAugment:
    """Training augmentation (sensor_v1): one seeded random perturbation per image, in order.

    Seen types: noise (σ 3–15) or blur (r 0.5–2.5), plus a ±15 px shift (camera mounting).
    JPEG, zoom and rotation from the test set are deliberately left out: generalization to "unseen" perturbations is measured.
    Deterministic: the same seed and the same image order produce the same perturbations.
    """
    SEEN = ("shift_x10", "shift_x20", "shift_y20", "shift_xy40", "blur_r2", "noise_s10")

    def __init__(self, seed=2026):
        self.rng = np.random.default_rng(seed)

    def __call__(self, im):
        r = self.rng
        dx, dy = r.uniform(-15, 15, 2)
        im = _translate(dx, dy)(im)
        if r.random() < 0.5:
            return _noise(r.uniform(3, 15), seed=int(r.integers(1 << 31)))(im)
        return _blur(r.uniform(0.5, 2.5))(im)
