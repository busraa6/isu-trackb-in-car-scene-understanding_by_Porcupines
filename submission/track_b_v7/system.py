"""ISU-Challenge 2026 Track B - submission v7 (team-21 Porcupines: Busra Sahin & Sude Dilay Tunc, ITU).

v7 = DINOv3 fine-tuned with LoRA (merged into the weights) and its heads + the zero-shot driver-emotion module of v6.
  1. image -> 960x540 (real 1920x1080 photos are halved)
  2. 14 fixed crops: full image, 7 seat crops, 3 passenger face crops (at 960x540) and the driver
     face/torso/lap crops (from the original-resolution image)
  3. frozen DINOv3 ViT-B/16 -> [CLS token, mean of patch tokens] per crop (1536 numbers)
  4. one logistic regression per feature on the crops relevant to it (v5 heads)
  5. driver_emotion: SigLIP2-so400m vision tower on a driver-face crop (weights/emotion.json "box_960",
     cut from the original resolution), compared with fixed text embeddings of "smiling" and
     "neutral serious" prompts (weights/emotion_text.npz, computed once with the text tower);
     HAPPY when the smiling prompts get >= 0.5 of the softmax. Replaces the DINOv3 emotion head.
  6. consistency rules that hold on every training label (baby seat => no co-driver, ...)
No network access is needed at run time: DINOv3 weights are in weights/dinov3-vitb16 (DINOv3 License,
copy included there); the SigLIP2 vision tower (Apache-2.0, google/siglip2-so400m-patch14-384 at
revision e8e48729) is in weights/siglip2-so400m-vision in fp16.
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


class DinoCropSystem(ISUSystem):
    def __init__(self, device: str):
        from transformers import AutoModel

        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.prompt: str | None = None
        self.model = AutoModel.from_pretrained(HERE / "weights" / "dinov3-vitb16").eval().to(self.device)
        self.skip = 1 + self.model.config.num_register_tokens  # CLS + 4 registers before the patches
        meta = json.loads((HERE / "weights" / "heads.json").read_text())
        arrays = np.load(HERE / "weights" / "heads.npz")
        self.crops = meta["crops"]
        self.boxes = {k: tuple(v) for k, v in meta["boxes"].items()}
        self.driver_boxes = {k: tuple(v) for k, v in meta["driver_boxes"].items()}
        self.heads = {}
        for f, h in meta["features"].items():
            if "constant" in h:
                self.heads[f] = h["constant"]
                continue
            idx = [self.crops.index(c) for c in h["crops"]]
            self.heads[f] = (idx, arrays[f"{f}/mean"], arrays[f"{f}/scale"], arrays[f"{f}/coef"],
                             arrays[f"{f}/intercept"], h["classes"])
        self._load_emotion()
        self.predict(Image.new("RGB", (W, H)))  # warm-up (CUDA kernels, allocator)

    def _load_emotion(self) -> None:
        from transformers import AutoImageProcessor, SiglipVisionModel

        cfg = json.loads((HERE / "weights" / "emotion.json").read_text())
        path = HERE / "weights" / cfg["path"]  # fp16 copy of the vision tower (Apache-2.0)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.emo_proc = AutoImageProcessor.from_pretrained(path)
        self.emo_model = SiglipVisionModel.from_pretrained(path, dtype=dtype).eval().to(self.device)
        z = np.load(HERE / "weights" / "emotion_text.npz")
        self.emo_text = torch.from_numpy(z["text"]).to(self.device)
        self.emo_npos = int(z["n_pos"])
        self.emo_box = tuple(cfg["box_960"])
        self.emo_scale, self.emo_thr = float(cfg["scale"]), float(cfg["threshold"])

    @torch.inference_mode()
    def emotion_score(self, image: Image.Image) -> float:
        """Share of the smiling prompts in the softmax over all prompts (driver-face crop, original resolution)."""
        image = image.convert("RGB")
        s = image.size[0] / W
        face = image.crop(tuple(round(v * s) for v in self.emo_box))
        px = self.emo_proc(images=[face], return_tensors="pt")["pixel_values"].to(self.device, self.emo_model.dtype)
        e = self.emo_model(pixel_values=px).pooler_output.float()
        sim = torch.nn.functional.normalize(e, dim=-1) @ self.emo_text.T * self.emo_scale
        return float(sim.softmax(-1)[0, :self.emo_npos].sum())

    def set_prompt(self, prompt: str) -> None:
        """The questions never change, so the prompt is not needed; kept for the interface."""
        self.prompt = prompt

    def name(self) -> str:
        return "itu-dinov3-crops-v7"

    @torch.inference_mode()
    def _embed(self, x: torch.Tensor) -> np.ndarray:
        h = self.model(pixel_values=x.to(self.device)).last_hidden_state.float()
        return torch.cat([h[:, 0], h[:, self.skip:].mean(1)], 1).cpu().numpy()

    def features(self, image: Image.Image) -> np.ndarray:
        """[11, 1536] in the order of self.crops."""
        image = image.convert("RGB")
        small = image if image.size == (W, H) else image.resize((W, H), Image.BICUBIC)
        s = image.size[0] / W
        crops = [_tensor(small.crop(self.boxes[n]), CROP) for n in self.crops if n in self.boxes and n != "full"]
        crops += [_tensor(image.crop(tuple(round(v * s) for v in b)), CROP) for b in self.driver_boxes.values()]
        full = self._embed(_tensor(small, FULL)[None])
        rest = self._embed(torch.stack(crops))
        return np.concatenate([full, rest])

    def predict(self, image: Image.Image) -> dict[str, Any]:
        x = self.features(image)
        out = {}
        for f, h in self.heads.items():
            if isinstance(h, str):
                out[f] = h
                continue
            idx, mean, scale, coef, intercept, classes = h
            z = (x[idx].reshape(1, -1) - mean) / scale
            score = z @ coef.T + intercept
            out[f] = classes[int(score[0, 0] > 0) if score.shape[1] == 1 else int(score[0].argmax())]
        out["driver_emotion"] = "HAPPY" if self.emotion_score(image) >= self.emo_thr else "SERIOUS"
        return self._rules(out)

    @staticmethod
    def _rules(p: dict[str, Any]) -> dict[str, Any]:
        """Consistency rules that hold on all 5,000+ training labels (Sude's rule layer)."""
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


def create_system(device: str) -> DinoCropSystem:
    return DinoCropSystem(device)
