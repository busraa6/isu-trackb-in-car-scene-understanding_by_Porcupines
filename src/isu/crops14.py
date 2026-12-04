"""The 14 fixed crops of submission v5 and their preprocessing, without any dependency on the v5 build code.

The crop boxes and the crop order are read from the v5 heads.json (single source of truth), and the pixel
preprocessing is identical to `features()` of the v5 system.py:
  * the image is brought to 960x540 (real 1920x1080 photos are halved, bicubic);
  * `full` is resized to 384x224, the 7 seat crops and the 3 passenger-face crops are cut from the 960x540 image;
  * the driver detail crops (face, torso, lap) are cut from the original resolution;
  * every crop is resized to 224x224 (bicubic) and normalised with the ImageNet mean/std.

Augmentation (`sensor_v1`) is drawn per image from a seed derived from (seed, scene id), so the result does not
depend on the order in which images are processed (workers, resumed runs, two GPUs).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from .official import ROOT

V5_HEADS = ROOT / "submission" / "track_b_v5" / "weights" / "heads.json"
W, H = 960, 540
CROP = (224, 224)
FULL = (384, 224)                        # (width, height), multiples of the 16 px patch
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DINO_REPO = "facebook/dinov3-vitb16-pretrain-lvd1689m"


def load_layout(path: Path = V5_HEADS) -> dict:
    """Crop order, boxes and the per-feature crop mapping / classes / C of v5."""
    meta = json.loads(Path(path).read_text())
    seat = [n for n in meta["crops"] if n in meta["boxes"] and n != "full"]
    order = ["full"] + seat + list(meta["driver_boxes"])
    assert order == meta["crops"], f"unexpected crop order in {path}"
    return {
        "crops": meta["crops"],
        "boxes": {k: tuple(v) for k, v in meta["boxes"].items()},
        "driver_boxes": {k: tuple(v) for k, v in meta["driver_boxes"].items()},
        "features": meta["features"],
    }


LAYOUT = load_layout()
ALL14 = LAYOUT["crops"]


def to_tensor(im: Image.Image, size) -> torch.Tensor:
    a = np.asarray(im.resize(size, Image.BICUBIC), dtype=np.float32) / 255.0
    return (torch.from_numpy(a).permute(2, 0, 1) - MEAN) / STD


# ------------------------------------------------------------------ augmentation
def image_rng(seed: int, scene_id: str) -> np.random.Generator:
    h = hashlib.md5(f"{seed}:{scene_id}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def _translate(im, dx, dy):
    return im.transform(im.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR)


def _noise(im, sigma, rng):
    a = np.asarray(im, dtype=np.float32) + rng.normal(0, sigma, (im.size[1], im.size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def sensor_v1(im: Image.Image, rng: np.random.Generator, scale: float = 1.0, strength: float = 1.0) -> Image.Image:
    """sensor_v1 of isu.robustness.SensorAugment: +-15 px shift and either noise (sigma 3-15) or blur (r 0.5-2.5).

    `scale` converts the 960x540 pixel units to the image resolution (2 for a 1920x1080 real photo);
    `strength` < 1 gives the lighter version used on real photos.
    """
    dx, dy = rng.uniform(-15, 15, 2) * scale * strength
    im = _translate(im, dx, dy)
    if rng.random() < 0.5:
        return _noise(im, rng.uniform(3, 15) * strength, rng)
    return im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.5) * scale * strength))


def jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


# ------------------------------------------------------------------ crops
def crops14(image: Image.Image, transform=None, transform_full_res=False):
    """(full [3,224,384], rest [13,3,224,224]) in ALL14 order.

    transform: callable on a PIL image or None. By default it acts on the 960x540 image and the driver crops are
    then also cut from it (exactly as the v5 build did for synthetic images). With transform_full_res=True it acts on
    the original-resolution image (used for augmenting real photos, so the driver crops keep their resolution).
    """
    image = image.convert("RGB")
    if transform is not None and transform_full_res:
        image = transform(image)
    small = image if image.size == (W, H) else image.resize((W, H), Image.BICUBIC)
    if transform is not None and not transform_full_res:
        small = transform(small)
        image = small
    s = image.size[0] / W
    rest = [to_tensor(small.crop(LAYOUT["boxes"][n]), CROP) for n in ALL14[1:] if n in LAYOUT["boxes"]]
    rest += [to_tensor(image.crop(tuple(round(v * s) for v in b)), CROP) for b in LAYOUT["driver_boxes"].values()]
    return to_tensor(small, FULL), torch.stack(rest)


def embed(model, x: torch.Tensor) -> torch.Tensor:
    """[CLS token, mean of patch tokens] per image (1536 numbers), as in system.py `_embed`."""
    h = model(pixel_values=x).last_hidden_state
    skip = 1 + model.config.num_register_tokens
    return torch.cat([h[:, 0], h[:, skip:].mean(1)], 1)


def embed14(model, full: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
    """Batched features [B, 14, 1536] from crops14 outputs stacked over a batch (full [B,3,224,384], rest [B,13,...])."""
    b = full.shape[0]
    f = embed(model, full)
    r = embed(model, rest.flatten(0, 1)).view(b, rest.shape[1], -1)
    return torch.cat([f[:, None], r], 1)
