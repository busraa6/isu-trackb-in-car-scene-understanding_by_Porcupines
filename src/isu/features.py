"""E1: frozen encoder features from seat crops (CPU only).

Each image is brought to 960x540 (real photos 1920x1080 → halved), and every region in CROPS is cut out:
regions are scaled to 224x224; the full-image size and the feature summary depend on the encoder type (see Encoder). Cache: cache/features/<encoder>/<set>.npz (ids, feats[N, crop, d]).
"""
import time

import numpy as np
import torch
from PIL import Image

from .official import ROOT
from .rois import CROPS, H, W, crop_boxes

CACHE = ROOT / "cache" / "features"
# name -> (repo, pinned revision, type). Licenses: all Apache-2.0.
ENCODERS = {
    "dinov2_small": ("facebook/dinov2-small", "ed25f3a", "dinov2"),
    "dinov2_base": ("facebook/dinov2-base", "f9e44c8", "dinov2"),
    "siglip_base": ("google/siglip-base-patch16-224", "7fd15f0", "siglip"),
}
CROP_SIZE = (224, 224)


class Encoder:
    """Frozen image encoder: normalization, input size and feature summary depend on the type.

    dinov2: ImageNet normalization, full image 224x392 (multiple of 14), feature [CLS, patch mean].
    siglip: [-1, 1] normalization, fixed 224x224 position embedding (full image also 224x224), feature
            [MAP pooling output, patch mean].
    """

    def __init__(self, name):
        from transformers import AutoModel, SiglipModel
        repo, rev, self.kind = ENCODERS[name]
        self.name = name
        if self.kind == "dinov2":
            self.model = AutoModel.from_pretrained(repo, revision=rev).eval()
            mean, std, self.full_size = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), (392, 224)
        else:
            self.model = SiglipModel.from_pretrained(repo, revision=rev).vision_model.eval()  # text tower is dropped
            mean, std, self.full_size = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (224, 224)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        assert not next(self.model.parameters()).is_cuda

    def tensor(self, im, size):
        a = np.asarray(im.resize(size, Image.BICUBIC), dtype=np.float32) / 255.0
        return (torch.from_numpy(a).permute(2, 0, 1) - self.mean) / self.std

    @torch.inference_mode()
    def embed(self, x):
        out = self.model(pixel_values=x)
        h = out.last_hidden_state
        if self.kind == "dinov2":
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        return torch.cat([out.pooler_output, h.mean(1)], dim=1)


def load_encoder(name):
    return Encoder(name)


def image_crops(enc, path, boxes, transform=None):
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BICUBIC)
    if transform is not None:              # robustness test: perturbation of the 960x540 image
        im = transform(im)
    full = enc.tensor(im, enc.full_size)
    crops = [enc.tensor(im.crop(boxes[n]), CROP_SIZE) for n in CROPS if n != "full"]
    return full, torch.stack(crops)


def extract(enc, paths, rois, batch=16, log_every=20, transform=None):
    boxes = crop_boxes(rois)
    names = list(CROPS)
    out = []
    t0 = time.time()
    for b in range(0, len(paths), batch):
        fulls, crops = zip(*(image_crops(enc, p, boxes, transform) for p in paths[b:b + batch]))
        f = enc.embed(torch.stack(fulls))                          # [B, d]
        c = enc.embed(torch.cat(crops))                            # [B*(k-1), d]
        c = c.view(len(fulls), len(names) - 1, -1)
        out.append(torch.cat([f[:, None], c], 1).to(torch.float16).numpy())
        done = min(b + batch, len(paths))
        if (b // batch) % log_every == 0 or done == len(paths):
            el = time.time() - t0
            print(f"  {done}/{len(paths)}  {el:.0f}s  ~{el / done * (len(paths) - done) / 60:.1f} min left", flush=True)
    return np.concatenate(out), names


def cache_path(encoder, set_name):
    return CACHE / encoder / f"{set_name}.npz"


def load_features(encoder, set_name):
    z = np.load(cache_path(encoder, set_name), allow_pickle=False)
    return list(z["ids"]), z["feats"].astype(np.float32), list(z["crops"])
