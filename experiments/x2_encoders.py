"""X2: which frozen image encoder works best on REAL photos? (same crops, same probe as E1)

Only the encoder changes; crops (isu.rois), the per-feature logistic regression ("mapped") and
the E1-R retraining (real x20, 5-fold grouped CV) are identical to Sude's E1 / our X1.
Per crop the feature is [global token, patch-token mean] like isu.features.

To keep CPU time manageable every encoder is trained on the same fixed random subset of
train_syn (--n-train, default 1200). dinov2_small is also run on the full train_syn as a control,
which shows how much the subset costs.

Usage: .venv\\Scripts\\python.exe experiments\\x2_encoders.py [--encoders a b ...] [--n-train 1200]
Runs on CUDA automatically if available (e.g. Kaggle), with --n-train 0 meaning all of train_syn.
Outputs: experiments/results/x2_encoders.json (one entry per encoder, rewritten after each one)
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Sude's isu package: <repo>/src in the team repo, sudev1/bitirme/src in the old local workspace
sys.path.insert(0, str(next(p for p in (HERE.parent / "src", HERE.parent / "sudev1" / "bitirme" / "src")
                            if (p / "isu").is_dir())))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import load_features  # noqa: E402
from isu.probe import LinearProbe  # noqa: E402
from isu.rois import CROPS, H, W, crop_boxes, load_rois  # noqa: E402
from x1_real2sim import fold_masks, mean_shift, part_c, score  # noqa: E402

OUT = HERE / "results"
CACHE = HERE / "cache" / "x2"
# our submission folder: submission/track_b_dinov3 in the team repo, submission/track_b_dinov3 locally
DEFAULT_SUBMISSION = next(p for p in (HERE.parent / "submission" / "track_b_dinov3",
                                      HERE / "submission" / "isu_dinov3") if p.is_dir())
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
# name: (HF repo, family, (mean, std), full-image size (w, h); crops are always 224x224)
ENCODERS = {
    "dinov2_small": ("facebook/dinov2-small", "dinov2", IMAGENET, (392, 224)),
    "clip_b16": ("openai/clip-vit-base-patch16", "clip", CLIP, (384, 224)),
    "siglip2_b16": ("google/siglip2-base-patch16-224", "siglip", HALF, (384, 224)),
    "dinov2_base": ("facebook/dinov2-base", "dinov2", IMAGENET, (392, 224)),
    "dinov3_s16": ("facebook/dinov3-vits16-pretrain-lvd1689m", "dinov3", IMAGENET, (384, 224)),
    "dinov3_b16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", "dinov3", IMAGENET, (384, 224)),
    "dinov2_large": ("facebook/dinov2-large", "dinov2", IMAGENET, (392, 224)),
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Encoder:
    def __init__(self, name):
        repo, self.family, (mean, std), self.full_size = ENCODERS[name]
        import transformers as T
        if self.family == "clip":
            self.model = T.CLIPVisionModel.from_pretrained(repo)
        elif self.family == "siglip":
            self.model = T.SiglipVisionModel.from_pretrained(repo)
        else:
            self.model = T.AutoModel.from_pretrained(repo)
        self.model = self.model.eval().to(DEVICE)
        if DEVICE == "cuda" and not os.environ.get("ISU_FP32"):  # ISU_FP32=1: match system.py (fp32)
            self.model = self.model.half()
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def tensor(self, im, size):
        a = np.asarray(im.resize(size, Image.BICUBIC), dtype=np.float32) / 255.0
        return (torch.from_numpy(a).permute(2, 0, 1) - self.mean) / self.std

    @torch.inference_mode()
    def embed(self, x):
        x = x.to(DEVICE, dtype=next(self.model.parameters()).dtype)
        if self.family in ("clip", "siglip"):
            o = self.model(pixel_values=x, interpolate_pos_encoding=True)
            pooled, patches = o.pooler_output, o.last_hidden_state
            if self.family == "clip":
                patches = patches[:, 1:]
        else:
            h = self.model(pixel_values=x).last_hidden_state
            # dinov3 has 4 register tokens after CLS
            skip = 1 + getattr(self.model.config, "num_register_tokens", 0)
            pooled, patches = h[:, 0], h[:, skip:]
        return torch.cat([pooled, patches.mean(1)], 1).float().cpu()

    def features(self, paths, boxes, batch=8):
        names = list(CROPS)
        out, t0 = [], time.time()
        for b in range(0, len(paths), batch):
            ims = []
            for p in paths[b:b + batch]:
                im = Image.open(p).convert("RGB")
                ims.append(im if im.size == (W, H) else im.resize((W, H), Image.BICUBIC))
            full = self.embed(torch.stack([self.tensor(im, self.full_size) for im in ims]))
            crops = self.embed(torch.cat([torch.stack([self.tensor(im.crop(boxes[n]), (224, 224))
                                                       for n in names if n != "full"]) for im in ims]))
            crops = crops.view(len(ims), len(names) - 1, -1)
            out.append(torch.cat([full[:, None], crops], 1).to(torch.float16).float().numpy())
            done = min(b + batch, len(paths))
            if (b // batch) % 25 == 0 or done == len(paths):
                el = time.time() - t0
                print(f"    {done}/{len(paths)} {el:.0f}s (~{el / done * (len(paths) - done) / 60:.0f} min left)",
                      flush=True)
        return np.concatenate(out), (time.time() - t0) / len(paths)


def cached_features(enc_name, set_name, ids, scenes, boxes, state):
    path = CACHE / enc_name / f"{set_name}.npz"
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids)
        return z["feats"]
    if state.get("enc") is None:
        state["enc"] = Encoder(enc_name)
    X, sec = state["enc"].features([scenes[i].image_path for i in ids], boxes)
    state.setdefault("sec_per_img", []).append(sec)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), feats=X.astype(np.float16))
    return X


def sude_cache(set_name, ids):
    """dinov2_small features already extracted by Sude's scripts/extract_features.py."""
    cids, X, crops = load_features("dinov2_small", set_name)
    assert crops == list(CROPS)
    pos = {c: k for k, c in enumerate(cids)}
    return X[[pos[i] for i in ids]]


def evaluate(name, sets, scenes, splits, X, crops=None):
    """X: {set: features}. E1 probe on train, then real / +meanshift / val_syn / paired_syn / E1-R CV."""
    t = time.time()
    crops = crops or list(CROPS)
    labels = [scenes[i].label for i in sets["train"]]
    probe = LinearProbe("mapped").fit(X["train"], crops, labels)
    real_ids = sets["real"]
    r = {}
    r["real_acc"], r["real_exact"], r["real_per_feature"], _ = score(probe, X["real"], real_ids, scenes)
    r["val_syn_acc"] = score(probe, X["val_syn"], sets["val_syn"], scenes)[0]
    r["paired_syn_acc"] = score(probe, X["paired_syn"], sets["paired_syn"], scenes)[0]
    syn_mean = X["train"].mean(0, keepdims=True)
    shifted = {}
    for k, test in fold_masks(splits, real_ids):
        ids_t = [i for i, tt in zip(real_ids, test) if tt]
        shifted.update(probe.predict(mean_shift(X["real"][test], X["real"][~test], syn_mean), ids_t)[0])
    from isu.scoring import evaluate_predictions
    r["real_acc_meanshift"] = evaluate_predictions(shifted, scenes, real_ids)[1]["overall"]["accuracy"]
    c = part_c(scenes, splits, X["train"], crops, labels, probe, {name: X["real"]})[name]
    r.update(c)
    r["probe_seconds"] = time.time() - t
    print(f"[{name}] real {r['real_acc']:.2%}  +shift {r['real_acc_meanshift']:.2%}  E1-R {r['real_acc_cv']:.2%}  "
          f"val_syn {r['val_syn_acc']:.2%}  paired_syn {r['paired_syn_acc']:.2%}", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+",
                    default=["dinov2_small_full", "dinov2_small", "clip_b16", "siglip2_b16", "dinov2_base",
                             "dinov3_s16", "dinov3_b16", "dinov2_large"])
    ap.add_argument("--n-train", type=int, default=1200, help="train_syn subset size, 0 = all")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "x2_encoders.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    scenes = load_all()
    splits = S.load()
    boxes = crop_boxes(load_rois())
    train = splits["sets"]["train_syn"]
    if args.n_train:
        rng = np.random.default_rng(2026)
        train = [train[k] for k in sorted(rng.choice(len(train), args.n_train, replace=False))]
    sets = {"train": train, **{s: splits["sets"][s] for s in ("real", "val_syn", "paired_syn")}}
    print(f"device {DEVICE}, train subset {len(train)}", flush=True)

    for name in args.encoders:
        key = name if name == "dinov2_small_full" else f"{name}_n{len(train)}"
        if key in results:
            print(f"[{key}] already done", flush=True)
            continue
        print(f"=== {key}", flush=True)
        try:
            if name.startswith("dinov2_small"):
                use = dict(sets, train=splits["sets"]["train_syn"]) if name == "dinov2_small_full" else sets
                X = {s: sude_cache(s if s != "train" else "train_syn", ids) for s, ids in use.items()}
                r = evaluate(key, use, scenes, splits, X)
            else:
                state = {}
                set_file = {"train": f"train_n{len(train)}"}
                X = {s: cached_features(name, set_file.get(s, s), ids, scenes, boxes, state) for s, ids in sets.items()}
                r = evaluate(key, sets, scenes, splits, X)
                if state.get("sec_per_img"):
                    r["extract_sec_per_img"] = float(np.mean(state["sec_per_img"]))
                    r["device"] = DEVICE
                    r["revision"] = state["enc"].revision
                r["dim"] = int(X["real"].shape[-1])
                del state
        except Exception as e:  # e.g. gated repo (DINOv3 needs licence acceptance on HF)
            print(f"[{key}] FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        results[key] = r
        out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
