"""ISU-Challenge 2026 Track B - v11: cascaded driver-emotion module (team-21 Porcupines: Busra Sahin & Sude Dilay Tunc, ITU).

v11 = v10 with a two-stage, confidence-based driver-emotion module. A smaller-input SigLIP2 checkpoint of the same
family (weights/emotion_fast.json: 256 instead of 729 image tokens, same prompts, crop and threshold) scores every
image; only when its score is within `band` of the threshold (an uncertain case) is the submitted SigLIP2-so400m-384
module (weights/emotion.json) run and its answer used. The routing depends only on the fast model's own confidence,
not on the kind of image. Without weights/emotion_fast.json the system is v10. CUDA graphs are off by default here
(ISU_CUDA_GRAPH=1 switches them on): on the hardware we measured they added more start-up time than they saved.

v10 notes:

v10 = v8 (v7f replayed as CUDA graphs) with a shorter model loading, because the official time per scene includes it:
  - the DINOv3 weights are stored in float16 (the precision they run in; the same values as casting the float32
    file at load time, checked tensor by tensor), which halves the file that is read;
  - both encoders are loaded straight onto the GPU (no CPU copy followed by a transfer);
  - the driver-emotion module is described by weights/emotion.json (model folder, prompts, crop, threshold).
ISU_PROFILE_LOAD=1 prints the time of every loading step to stderr.

v8 notes:

v8 = v7f with one change in how the GPU is driven: for the two image sizes of the data (960x540 renders,
1920x1080 photos) the whole per-image GPU work (resizes and crops, DINOv3, SigLIP2) is recorded once as a CUDA
graph after the warm-up and then replayed for every image, which removes the per-kernel launch and Python overhead.
The kernels, their order and their inputs are those of v7f, so the features and answers are the same. Any other
image size, a CPU device, or a failed capture falls back to the v7f code path. ISU_CUDA_GRAPH=0 / ISU_OVERLAP=1
switch the graph off / run SigLIP2 on a second CUDA stream (used only for benchmarking).

v7f notes:

Same models, crops, heads and rules as v7 (LoRA-merged DINOv3 + v6 emotion module); only the inference path changes:
  - the image is uploaded to the GPU once and every resize/crop runs there with torch, using a bit-exact port
    of Pillow's 8-bit resize (same fixed-point filter weights, rounding and pass order), so the encoders get
    exactly the pixels they got in training. (Plain torch interpolation differs by +-1 grey level, which
    already flipped answers of heads close to their decision boundary.)
  - on the GPU SigLIP2 runs in float16 (as in v7) and DINOv3 in float16 if DINO_FP16 (v7: float32);
  - one GPU->CPU transfer per image.
Pipeline: image -> 960x540 (real 1920x1080 photos are halved) -> 14 fixed crops -> frozen DINOv3 ViT-B/16
[CLS, mean patch] per crop -> one logistic regression per feature; driver_emotion from SigLIP2-so400m zero-shot
(smiling vs. serious prompts) on a driver-face crop; consistency rules.
No network access is needed at run time: DINOv3 weights are in weights/dinov3-vitb16 (DINOv3 License, copy
included there); the SigLIP2 vision tower (Apache-2.0, google/siglip2-so400m-patch14-384 at revision e8e48729)
is in weights/siglip2-so400m-vision in fp16.
"""

from __future__ import annotations

DINO_FP16 = True

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evaluator_cli import ISUSystem
from track_b_evaluator import TRACK_B_FEATURES

HERE = Path(__file__).resolve().parent
W, H = 960, 540
CROP = (224, 224)
FULL = (384, 224)  # (width, height), multiples of the 16 px patch
FRONT_OBJECTS = ("phone_codriver_seat", "colabottle_codriver_seat", "colacan_codriver_seat")
USE_CUDA_GRAPH = os.environ.get("ISU_CUDA_GRAPH", "0") == "1"
OVERLAP_SIGLIP = os.environ.get("ISU_OVERLAP", "0") == "1"
GRAPH_SIZES = ((W, H), (2 * W, 2 * H))  # (width, height) of the renders and of the real photos
PROFILE_LOAD = os.environ.get("ISU_PROFILE_LOAD", "0") == "1"


# ---- bit-exact torch port of Pillow's 8-bit resize (src/libImaging/Resample.c) ----
PRECISION_BITS = 32 - 8 - 2


def _bicubic(x, a=-0.5):
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def _bilinear(x):
    x = abs(x)
    return 1.0 - x if x < 1.0 else 0.0


FILTERS = {"bicubic": (_bicubic, 2.0), "bilinear": (_bilinear, 1.0)}


def coeffs(in_size: int, out_size: int, mode: str):
    """(index [out, K] int64, weight [out, K] int64) exactly as precompute_coeffs + normalize_coeffs_8bpc."""
    filt, support = FILTERS[mode]
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = support * filterscale
    ksize = int(math.ceil(support)) * 2 + 1
    idx = np.zeros((out_size, ksize), np.int64)
    w = np.zeros((out_size, ksize), np.int64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = int(center - support + 0.5)  # C cast truncates toward zero
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        k = [filt((x + xmin - center + 0.5) * ss) for x in range(xmax)]
        ww = sum(k)
        for x in range(xmax):
            kk = k[x] / ww if ww != 0.0 else k[x]
            v = kk * (1 << PRECISION_BITS)
            w[xx, x] = int(0.5 + v) if v >= 0 else int(-0.5 + v)  # C (int) truncation
            idx[xx, x] = xmin + x
    return torch.from_numpy(idx), torch.from_numpy(w)


class PilResize:
    """resize(x [1, 3, h, w] int32 0..255, (width, height), mode) -> int32, identical to PIL Image.resize.

    Pillow chooses the order of its two passes (horizontal/vertical) by the shape of the resize. Instead of
    copying that rule, the order of every new shape is calibrated once against PIL itself on a random image.
    """

    def __init__(self, device):
        self.device, self.coef, self.order = device, {}, {}

    def _c(self, n_in, n_out, mode, device=None):
        key = (n_in, n_out, mode, str(device or self.device))
        if key not in self.coef:
            i, w = coeffs(n_in, n_out, mode)
            assert 255 * int(w.abs().sum(1).max()) + (1 << PRECISION_BITS) < 2 ** 31  # int32 cannot overflow
            self.coef[key] = (i.to(device or self.device), w.to(torch.int32).to(device or self.device))
        return self.coef[key]

    @staticmethod
    def _pass(x, idx, w):  # along the last axis
        y = (x[..., idx] * w).sum(-1, dtype=torch.int32) + (1 << (PRECISION_BITS - 1))
        return torch.div(y, 1 << PRECISION_BITS, rounding_mode="floor").clamp_(0, 255)

    def _run(self, x, size, mode, order, device=None):
        w_out, h_out = size
        for ax in order:
            if ax == "h" and x.shape[-1] != w_out:
                x = self._pass(x, *self._c(x.shape[-1], w_out, mode, device))
            if ax == "v" and x.shape[-2] != h_out:
                x = self._pass(x.transpose(-1, -2), *self._c(x.shape[-2], h_out, mode, device)).transpose(-1, -2)
        return x

    def _calibrate(self, w_in, h_in, size, mode):
        from PIL import Image
        a = np.random.default_rng(w_in * 7919 + h_in).integers(0, 256, (h_in, w_in, 3), dtype=np.uint8)
        ref = np.asarray(Image.fromarray(a).resize(size, Image.BICUBIC if mode == "bicubic" else Image.BILINEAR))
        t = torch.from_numpy(a).permute(2, 0, 1)[None].to(torch.int32)
        for order in ("hv", "vh"):
            if np.array_equal(self._run(t, size, mode, order, "cpu")[0].permute(1, 2, 0).numpy(), ref):
                return order
        raise RuntimeError(f"no pass order reproduces PIL for {w_in}x{h_in} -> {size} {mode}")

    def __call__(self, x, size, mode="bicubic"):
        h_in, w_in = x.shape[-2:]
        if (w_in, h_in) == tuple(size):
            return x
        key = (w_in, h_in, tuple(size), mode)
        if key not in self.order:
            self.order[key] = self._calibrate(w_in, h_in, tuple(size), mode)
        return self._run(x, size, mode, self.order[key])



def _load_model(cls, path, dtype, device):
    """from_pretrained straight onto the device (needs accelerate); otherwise load on the CPU and move."""
    try:
        return cls.from_pretrained(path, dtype=dtype, device_map=device).eval()
    except (ImportError, ValueError):
        return cls.from_pretrained(path, dtype=dtype).eval().to(device)


def _crop(x: torch.Tensor, box) -> torch.Tensor:
    x0, y0, x1, y1 = box
    return x[..., y0:y1, x0:x1]


class DinoCropSystem(ISUSystem):
    def __init__(self, device: str):
        t0 = time.perf_counter()
        self.load_times = {}

        def mark(step):
            if self.device == "cuda":
                torch.cuda.synchronize()
            self.load_times[step] = round(time.perf_counter() - t0, 3)

        from transformers import AutoModel

        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        mark("import_transformers")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.prompt: str | None = None
        dino_dtype = self.dtype if DINO_FP16 else torch.float32
        self.model = _load_model(AutoModel, HERE / "weights" / "dinov3-vitb16", dino_dtype, self.device)
        mark("dinov3")
        self.skip = 1 + self.model.config.num_register_tokens  # CLS + 4 registers before the patches
        meta = json.loads((HERE / "weights" / "heads.json").read_text())
        arrays = np.load(HERE / "weights" / "heads.npz")
        self.crops = meta["crops"]
        self.boxes = {k: tuple(v) for k, v in meta["boxes"].items()}
        self.driver_boxes = {k: tuple(v) for k, v in meta["driver_boxes"].items()}
        # Crop order of the feature matrix: full, the 960x540 crops, then the original-resolution driver crops.
        self.small_crops = [n for n in self.crops if n in self.boxes and n != "full"]
        self.heads = {}
        for f, h in meta["features"].items():
            if "constant" in h:
                self.heads[f] = h["constant"]
                continue
            idx = [self.crops.index(c) for c in h["crops"]]
            self.heads[f] = (idx, arrays[f"{f}/mean"], arrays[f"{f}/scale"], arrays[f"{f}/coef"],
                             arrays[f"{f}/intercept"], h["classes"])
        mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
        # (x / 255 - mean) / std  ==  x * a + b
        self.dino_a = (1 / (255 * std)).view(1, 3, 1, 1).to(self.device)
        self.dino_b = (-mean / std).view(1, 3, 1, 1).to(self.device)
        self.rs = PilResize(self.device)
        mark("heads")
        self._load_emotion()
        mark("siglip2")
        self.side = torch.cuda.Stream() if (self.device == "cuda" and OVERLAP_SIGLIP) else None
        self.graphs = {}
        for size in GRAPH_SIZES:  # warm-up for both input sizes (CUDA kernels, allocator, resize calibration)
            self.predict(Image.new("RGB", size))
            if self.fast is not None:  # the second stage too, so that its first use is not slower
                with torch.inference_mode():
                    blank = torch.zeros((1, 3, size[1], size[0]), dtype=torch.int32, device=self.device)
                    self._emotion(blank, size[0] / W, self.emo)
        mark("warm_up")
        if self.device == "cuda" and USE_CUDA_GRAPH:
            for size in GRAPH_SIZES:
                try:
                    self._capture(size)
                except Exception as e:  # never fail the run: keep the v7f path for this size
                    self.graphs.pop(size, None)
                    print(f"[v8] CUDA graph capture for {size} failed, using the eager path: {e!r}", file=sys.stderr)
            for size in GRAPH_SIZES:  # one replay per size before timing starts
                if size in self.graphs:
                    self.predict(Image.new("RGB", size))
        mark("graphs")
        if PROFILE_LOAD:
            print(f"[v11] load times (s, cumulative): {self.load_times}", file=sys.stderr)

    def _emotion_module(self, config: str, text: str) -> dict:
        """One zero-shot SigLIP2 emotion scorer: vision tower (fp16), prompt embeddings, crop, scale, threshold."""
        from transformers import SiglipVisionModel

        cfg = json.loads((HERE / "weights" / config).read_text())
        path = HERE / "weights" / cfg["path"]  # fp16 copy of the vision tower (Apache-2.0)
        pre = json.loads((path / "preprocessor_config.json").read_text())
        assert pre["resample"] == 2 and pre["do_rescale"] and pre["do_normalize"]  # bilinear, /255, (x-m)/s
        m, s = torch.tensor(pre["image_mean"]), torch.tensor(pre["image_std"])
        z = np.load(HERE / "weights" / text)
        return {"size": (pre["size"]["width"], pre["size"]["height"]),
                "a": (1 / (255 * s)).view(1, 3, 1, 1).to(self.device), "b": (-m / s).view(1, 3, 1, 1).to(self.device),
                "model": _load_model(SiglipVisionModel, path, self.dtype, self.device),
                "text": torch.from_numpy(z["text"]).float().to(self.device), "npos": int(z["n_pos"]),
                "box": tuple(cfg["box_960"]), "scale": float(cfg["scale"]), "thr": float(cfg["threshold"]),
                "band": float(cfg.get("band", 0.0))}

    def _load_emotion(self) -> None:
        self.emo = self._emotion_module("emotion.json", "emotion_text.npz")  # the submitted module (v6/v7)
        self.emo_thr = self.emo["thr"]
        fast = HERE / "weights" / "emotion_fast.json"
        self.fast = self._emotion_module("emotion_fast.json", "emotion_fast_text.npz") if fast.exists() else None

    def set_prompt(self, prompt: str) -> None:
        """The questions never change, so the prompt is not needed; kept for the interface."""
        self.prompt = prompt

    def name(self) -> str:
        return "itu-dinov3-crops-v11"

    def _upload(self, image: Image.Image) -> torch.Tensor:
        a = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
        return torch.from_numpy(a).to(self.device, non_blocking=True)  # [h, w, 3] uint8

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.model(pixel_values=(x.float() * self.dino_a + self.dino_b).to(self.model.dtype)).last_hidden_state.float()
        return torch.cat([h[:, 0], h[:, self.skip:].mean(1)], 1)

    def _emotion(self, img: torch.Tensor, s: float, mod: dict | None = None) -> torch.Tensor:
        """p(happy prompts) of one emotion module (default: the first stage) on the driver-face crop."""
        mod = mod or self.fast or self.emo
        face = self.rs(_crop(img, tuple(round(v * s) for v in mod["box"])), mod["size"], mode="bilinear")
        e = mod["model"](pixel_values=(face.float() * mod["a"] + mod["b"]).to(mod["model"].dtype)).pooler_output.float()
        sim = F.normalize(e, dim=-1) @ mod["text"].T * mod["scale"]
        return sim.softmax(-1)[0, :mod["npos"]].sum()

    @torch.inference_mode()
    def emotion_decision(self, image: Image.Image, first: float) -> tuple[float, float, bool]:
        """(score, threshold, second stage used) for the driver_emotion answer, given the first-stage score."""
        if self.fast is None:
            return first, self.emo["thr"], False
        if abs(first - self.fast["thr"]) >= self.fast["band"]:
            return first, self.fast["thr"], False
        img = self._upload(image).permute(2, 0, 1)[None].to(torch.int32)
        return float(self._emotion(img, img.shape[-1] / W, self.emo)), self.emo["thr"], True

    def _compute(self, hwc: torch.Tensor):
        """The per-image GPU work of v7f: (DINOv3 features [14, 1536], emotion score) from a [h, w, 3] uint8 tensor."""
        img = hwc.permute(2, 0, 1)[None].to(torch.int32)  # [1, 3, h, w], 0..255
        s = img.shape[-1] / W
        if self.side is not None:  # SigLIP2 on a second stream, overlapping the DINOv3 work
            self.side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.side):
                emo = self._emotion(img, s)
        small = self.rs(img, (W, H))
        crops = [self.rs(_crop(small, self.boxes[n]), CROP) for n in self.small_crops]
        crops += [self.rs(_crop(img, tuple(round(v * s) for v in b)), CROP) for b in self.driver_boxes.values()]
        feats = torch.cat([self._embed(self.rs(small, FULL)), self._embed(torch.cat(crops))])
        if self.side is not None:
            torch.cuda.current_stream().wait_stream(self.side)
        else:
            emo = self._emotion(img, s)
        return feats, emo

    @torch.inference_mode()
    def _capture(self, size) -> None:
        """Record _compute for one input size as a CUDA graph (static input buffer, static outputs)."""
        w, h = size
        buf = torch.zeros((h, w, 3), dtype=torch.uint8, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):  # warm-up on the capture stream (allocator, cuBLAS handles)
            for _ in range(2):
                self._compute(buf)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._compute(buf)
        torch.cuda.synchronize()
        self.graphs[size] = (buf, graph, out)

    @torch.inference_mode()
    def _run(self, image: Image.Image):
        """(DINOv3 features [14, 1536] in the order of self.crops, emotion score) as tensors on the device."""
        g = self.graphs.get(image.size)
        if g is not None:
            buf, graph, out = g
            a = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
            buf.copy_(torch.from_numpy(a))
            graph.replay()
            return out
        return self._compute(self._upload(image))

    def features(self, image: Image.Image) -> np.ndarray:
        return self._run(image)[0].cpu().numpy()

    def emotion_score(self, image: Image.Image) -> float:
        return float(self._run(image)[1])

    def predict(self, image: Image.Image) -> dict[str, Any]:
        feats, emo = self._run(image)
        packed = torch.cat([feats.flatten(), emo.view(1)]).cpu().numpy()  # one device->host copy
        x, emo = packed[:-1].reshape(feats.shape), float(packed[-1])
        out = {}
        for f, h in self.heads.items():
            if isinstance(h, str):
                out[f] = h
                continue
            idx, mean, scale, coef, intercept, classes = h
            z = (x[idx].reshape(1, -1) - mean) / scale
            score = z @ coef.T + intercept
            out[f] = classes[int(score[0, 0] > 0) if score.shape[1] == 1 else int(score[0].argmax())]
        emo, thr, _ = self.emotion_decision(image, emo)
        out["driver_emotion"] = "HAPPY" if emo >= thr else "SERIOUS"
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
