"""ISU-Challenge 2027 Track B system: fixed crops + DINOv3 features, with SigLIP2 features for the person heads.

Pipeline:
  1. image -> 960x540 (real 1920x1080 photos are halved)
  2. 14 fixed crops: full image, 7 seat/object regions, 3 passenger faces, driver face/torso/lap (driver detail crops
     are cut from the original resolution)
  3. frozen DINOv3 ViT-B/16 -> [CLS token, mean of patch tokens] per crop (1,536 numbers)
  4. for the person heads: SigLIP2 (so400m, patch 14, 384) image embedding of the matching person crop and/or its
     zero-shot prompt score (emotion / phone / seat belt), appended to the DINOv3 features
  5. one logistic-regression head per feature, then consistency rules that hold on every training label
No network access is needed at run time: DINOv3 and the heads are in weights/, SigLIP2 is downloaded at a pinned
revision while the Docker image is built (see Dockerfile) and read from the local Hugging Face cache.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from evaluator_cli import ISUSystem
from track_b_evaluator import TRACK_B_FEATURES

HERE = Path(__file__).resolve().parent
W, H = 960, 540
CROP = (224, 224)
FULL = (384, 224)  # (width, height), multiples of the 16 px patch
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
FRONT_OBJECTS = ("phone_codriver_seat", "colabottle_codriver_seat", "colacan_codriver_seat")


def _tensor(im: Image.Image, size) -> torch.Tensor:
    a = np.asarray(im.resize(size, Image.BICUBIC), dtype=np.float32) / 255.0
    return (torch.from_numpy(a).permute(2, 0, 1) - MEAN) / STD


class CropSigLIPSystem(ISUSystem):
    def __init__(self, device: str):
        from transformers import AutoConfig, AutoImageProcessor, AutoModel, SiglipVisionModel

        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.prompt: str | None = None
        self.model = AutoModel.from_pretrained(HERE / "weights" / "dinov3-vitb16").eval().to(self.device)
        self.skip = 1 + self.model.config.num_register_tokens  # CLS + 4 registers before the patches
        meta = json.loads((HERE / "weights" / "heads.json").read_text())
        arrays = np.load(HERE / "weights" / "heads.npz")
        self.crops = meta["crops"]
        self.boxes = {k: tuple(v) for k, v in meta["boxes"].items()}
        self.driver_boxes = {k: tuple(v) for k, v in meta["driver_boxes"].items()}

        sg = meta["siglip"]
        self.sg_crops, self.sg_kinds, self.variant = sg["crops"], sg["kinds"], sg["variant"]
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        vision_cfg = AutoConfig.from_pretrained(sg["repo"], revision=sg["revision"]).vision_config  # vision tower only
        self.sg_model = SiglipVisionModel.from_pretrained(sg["repo"], revision=sg["revision"], config=vision_cfg,
                                                          dtype=dtype).eval().to(self.device)
        self.sg_proc = AutoImageProcessor.from_pretrained(sg["repo"], revision=sg["revision"])
        self.sg_text = torch.as_tensor(arrays["siglip/text"]).to(self.device, dtype)
        self.sg_slices = [tuple(int(v) for v in s) for s in arrays["siglip/slices"]]
        self.sg_scale = float(arrays["siglip/logit_scale"])
        self.sg_bias = float(arrays["siglip/logit_bias"])

        self.heads = {}
        for f, h in meta["features"].items():
            if "constant" in h:
                self.heads[f] = h["constant"]
                continue
            idx = [self.crops.index(c) for c in h["crops"]]
            extra = [(self.sg_crops.index(c), None if k is None else self.sg_kinds.index(k)) for c, k in h.get("siglip", [])]
            self.heads[f] = (idx, extra, arrays[f"{f}/mean"], arrays[f"{f}/scale"], arrays[f"{f}/coef"],
                             arrays[f"{f}/intercept"], h["classes"])
        self.predict(Image.new("RGB", (W, H)))  # warm-up (CUDA kernels, allocator)

    def set_prompt(self, prompt: str) -> None:
        """The questions never change, so the prompt is not needed; kept for the interface."""
        self.prompt = prompt

    def name(self) -> str:
        return "itu-dinov3-siglip2-crops"

    @torch.inference_mode()
    def _embed(self, x: torch.Tensor) -> np.ndarray:
        h = self.model(pixel_values=x.to(self.device)).last_hidden_state.float()
        return torch.cat([h[:, 0], h[:, self.skip:].mean(1)], 1).cpu().numpy()

    def _person_crops(self, image: Image.Image, small: Image.Image, s: float):
        out = []
        for n in self.sg_crops:
            if n in self.driver_boxes:
                out.append(image.crop(tuple(round(v * s) for v in self.driver_boxes[n])))
            else:
                out.append(small.crop(self.boxes[n]))
        return out

    @torch.inference_mode()
    def _siglip(self, crops) -> tuple[np.ndarray, np.ndarray]:
        px = self.sg_proc(images=crops, return_tensors="pt")["pixel_values"].to(self.device, self.sg_model.dtype)
        v = self.sg_model(pixel_values=px).pooler_output
        v = v / v.norm(dim=-1, keepdim=True)
        logits = (v @ self.sg_text.T).float() * self.sg_scale + self.sg_bias
        scores = torch.stack([logits[:, a:a + p].mean(1) - logits[:, a + p:a + p + n].mean(1)
                              for a, p, n in self.sg_slices], 1)
        return v.float().cpu().numpy(), scores.cpu().numpy()

    def features(self, image: Image.Image):
        """(DINOv3 [14, 1536] in the order of self.crops, SigLIP2 embeddings [7, 1152], prompt scores [7, 3])."""
        image = image.convert("RGB")
        small = image if image.size == (W, H) else image.resize((W, H), Image.BICUBIC)
        s = image.size[0] / W
        crops = [_tensor(small.crop(self.boxes[n]), CROP) for n in self.crops if n in self.boxes and n != "full"]
        crops += [_tensor(image.crop(tuple(round(v * s) for v in b)), CROP) for b in self.driver_boxes.values()]
        full = self._embed(_tensor(small, FULL)[None])
        rest = self._embed(torch.stack(crops))
        emb, score = self._siglip(self._person_crops(image, small, s))
        return np.concatenate([full, rest]), emb, score

    def _extra(self, extra, emb, score):
        cols = []
        for c, k in extra:
            if self.variant in ("score", "both") and k is not None:
                cols.append(score[c, k:k + 1])
            if self.variant in ("embed", "both"):
                cols.append(emb[c])
        return np.concatenate(cols) if cols else np.zeros(0, np.float32)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        x, emb, score = self.features(image)
        out = {}
        for f, h in self.heads.items():
            if isinstance(h, str):
                out[f] = h
                continue
            idx, extra, mean, scale, coef, intercept, classes = h
            z = np.concatenate([x[idx].reshape(-1), self._extra(extra, emb, score)])
            z = (z[None] - mean) / scale
            score_f = z @ coef.T + intercept
            out[f] = classes[int(score_f[0, 0] > 0) if score_f.shape[1] == 1 else int(score_f[0].argmax())]
        return self._rules(out)

    @staticmethod
    def _rules(p: dict[str, Any]) -> dict[str, Any]:
        """Consistency rules that hold on all 5,000+ training labels."""
        baby = p.get("baby_seat") == "YES"
        if baby:
            p["passenger_codriver"] = "NO"
        if baby or p.get("passenger_codriver") == "YES":
            for k in FRONT_OBJECTS:
                p[k] = "NO"
            if p.get("suitcase_location") == "CO_DRIVER_SEAT":
                p["suitcase_location"] = "REAR_SEAT"
        for f in TRACK_B_FEATURES:  # never leave a scored key empty
            p.setdefault(f, "NO")
        return p


def create_system(device: str) -> CropSigLIPSystem:
    return CropSigLIPSystem(device)
