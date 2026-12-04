"""Porcupines — ISU-Challenge Track B system.

Seat/object regions of the fixed camera are cropped, features are extracted with a frozen DINOv2 encoder, and a
logistic regression head trained for each feature gives the answer. The heads were trained on synthetic data (+ sensor
augmentation) and the 30 published real photos; the weights are in weights/ (numpy, no pickle). Physical consistency
rules that hold without exception in the data are applied afterwards. Confidence values are not part of the challenge
output; they are kept in `last_confidence`.

Official interface: create_system(device) → ISUSystem (set_prompt, name, predict). No network access is needed: the
encoder is downloaded during the Docker build (Dockerfile); at run time HF_HUB_OFFLINE=1.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from evaluator_cli import ISUSystem

HERE = Path(__file__).resolve().parent
W, H = 960, 540                      # crop boxes on the synthetic scale; real photos (1920x1080) are halved
CROP_SIZE = (224, 224)
NORMALIZATION = {
    "dinov2": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "full_size": (392, 224)},
    "siglip": {"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5), "full_size": (224, 224)},
}
FRONT_OBJECTS = ("phone_codriver_seat", "colabottle_codriver_seat", "colacan_codriver_seat")


class PorcupinesSystem(ISUSystem):
    def __init__(self, device: str):
        self.device = device if (not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
        self.prompt: str | None = None
        self.last_confidence: dict[str, float] = {}
        cfg = json.loads((HERE / "weights" / "config.json").read_text())
        enc = cfg["encoder"]
        self.kind = enc["kind"]
        from transformers import AutoModel, SiglipModel
        if self.kind == "dinov2":
            model = AutoModel.from_pretrained(enc["repo"], revision=enc["revision"])
        else:
            model = SiglipModel.from_pretrained(enc["repo"], revision=enc["revision"]).vision_model
        self.model = model.to(self.device).eval()      # fp32: same precision as the CPU features used in training
        norm = NORMALIZATION[self.kind]
        self.mean = torch.tensor(norm["mean"]).view(3, 1, 1)
        self.std = torch.tensor(norm["std"]).view(3, 1, 1)
        self.full_size = tuple(norm["full_size"])
        self.crop_order = cfg["crop_order"]
        self.boxes = {k: tuple(v) for k, v in cfg["crop_boxes_960x540"].items()}
        self.features = cfg["features"]
        z = np.load(HERE / "weights" / "probe.npz")
        self.heads = {}
        for f, spec in self.features.items():
            if "constant" in spec:
                continue
            idx = [self.crop_order.index(c) for c in spec["crops"]]
            self.heads[f] = (idx, z[f"{f}__mean"], z[f"{f}__scale"], z[f"{f}__coef"], float(z[f"{f}__intercept"][0]))

    def set_prompt(self, prompt: str) -> None:
        self.prompt = prompt         # questions and options are fixed; the heads learned them in training

    def name(self) -> str:
        return "porcupines-dinov2-crop-probe"

    def _tensor(self, im: Image.Image, size) -> torch.Tensor:
        a = np.asarray(im.resize(size, Image.BICUBIC), dtype=np.float32) / 255.0
        return (torch.from_numpy(a).permute(2, 0, 1) - self.mean) / self.std

    @torch.inference_mode()
    def _embed(self, x: torch.Tensor) -> np.ndarray:
        out = self.model(pixel_values=x.to(self.device))
        h = out.last_hidden_state
        first = h[:, 0] if self.kind == "dinov2" else out.pooler_output
        start = 1 if self.kind == "dinov2" else 0
        return torch.cat([first, h[:, start:].mean(1)], dim=1).float().cpu().numpy()

    def _crop_features(self, image: Image.Image) -> np.ndarray:
        im = image.convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.BICUBIC)
        full = self._embed(self._tensor(im, self.full_size)[None])
        crops = [n for n in self.crop_order if n != "full"]
        rest = self._embed(torch.stack([self._tensor(im.crop(self.boxes[n]), CROP_SIZE) for n in crops]))
        feats = {"full": full[0], **{n: rest[k] for k, n in enumerate(crops)}}
        return np.stack([feats[n] for n in self.crop_order])

    @staticmethod
    def _consistency(p: dict[str, Any]) -> dict[str, Any]:
        # Physical constraints (without exception in 5,000 training labels): the baby seat sits on the front passenger seat;
        # if the front seat is occupied, there is no object or suitcase on it.
        if p.get("baby_seat") == "YES":
            p["passenger_codriver"] = "NO"
        if p.get("baby_seat") == "YES" or p.get("passenger_codriver") == "YES":
            for k in FRONT_OBJECTS:
                p[k] = "NO"
            if p.get("suitcase_location") == "CO_DRIVER_SEAT":
                p["suitcase_location"] = "REAR_SEAT"
        return p

    def predict(self, image: Image.Image) -> dict[str, Any]:
        X = self._crop_features(image)
        pred, conf = {}, {}
        for f, spec in self.features.items():
            if "constant" in spec:
                pred[f], conf[f] = spec["constant"], 1.0
                continue
            idx, mean, scale, coef, b = self.heads[f]
            z = float(((X[idx].reshape(-1) - mean) / scale) @ coef + b)
            p1 = 1.0 / (1.0 + np.exp(-z))
            pred[f] = spec["classes"][int(z > 0)]
            conf[f] = max(p1, 1.0 - p1)
        self.last_confidence = conf
        return self._consistency(pred)


def create_system(device: str) -> PorcupinesSystem:
    return PorcupinesSystem(device)
