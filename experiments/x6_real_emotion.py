"""X6: driver emotion on REAL photos with models trained on real human faces (no training on our data).

X5 showed that driver_emotion is the main real-photo error (8 of 13 errors in the 5-fold real CV; 7 of the 9 HAPPY
drivers are called SERIOUS) and that the frozen DINOv3 features do not rank real smiles at all. Candidates scored
here, all Apache-2.0, ungated:
  fer_vit    trpakov/vit-face-expression (ViT-B, FER2013 classes)       score = p(happy)
  siglip2_b  google/siglip2-base-patch16-224, zero-shot prompts           score = p(smiling prompt)
  siglip2_l  google/siglip2-so400m-patch14-384, zero-shot prompts         score = p(smiling prompt)
Each on two driver-face crops cut from the full-resolution image: "face" (the v3 crop) and "low" (lower, where real drivers look down).
Sets: the 30 public real photos, their 30 garage twins and val_syn (road renders) for reference.

Report per model/crop: AUC on real, errors at the best threshold (optimistic) and errors with the threshold chosen
on the other 4 folds (honest, splits_v2 paired_folds). Scores cached in cache/x6/<model>_<crop>__<set>.npz.

Usage: .venv\\Scripts\\python.exe experiments\\x6_real_emotion.py [--models fer_vit siglip2_b siglip2_l]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "submission_build"))
import build_heads as B  # noqa: E402  (sets sys.path for isu)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

CACHE = HERE / "cache" / "x6"
# at 960x540, scaled to the image. "face" = v3 driver face crop (too high for real drivers looking down at a phone);
# "low" = centred on where the real drivers' faces are (checked on real photos 0, 3, 4, 14, 20, 28)
CROPS = {"face": (570, 90, 810, 330), "low": (560, 150, 760, 350)}
PROMPTS = (["a photo of a smiling person", "a photo of a happy person laughing"],
           ["a photo of a person with a neutral serious face", "a photo of a serious person"])


def face(path, box):
    im = Image.open(path).convert("RGB")
    s = im.size[0] / 960
    return im.crop(tuple(round(v * s) for v in box))


class FerVit:
    repo = "trpakov/vit-face-expression"

    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.proc = AutoImageProcessor.from_pretrained(self.repo)
        self.model = AutoModelForImageClassification.from_pretrained(self.repo).eval()
        self.happy = [i for i, n in self.model.config.id2label.items() if n.lower().startswith("happ")][0]

    @torch.inference_mode()
    def __call__(self, ims):
        p = self.model(**self.proc(images=ims, return_tensors="pt")).logits.softmax(-1)
        return p[:, self.happy].numpy()


class Siglip:
    def __init__(self, repo):
        from transformers import AutoModel, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = AutoModel.from_pretrained(repo).eval()
        texts = PROMPTS[0] + PROMPTS[1]
        with torch.inference_mode():
            t = self.proc(text=texts, padding="max_length", max_length=64, return_tensors="pt")
            e = self.model.get_text_features(**t)
        self.text = torch.nn.functional.normalize(e, dim=-1)
        self.n_pos = len(PROMPTS[0])

    @torch.inference_mode()
    def __call__(self, ims):
        e = self.model.get_image_features(**self.proc(images=ims, return_tensors="pt"))
        sim = torch.nn.functional.normalize(e, dim=-1) @ self.text.T * 100
        p = sim.softmax(-1)
        return p[:, :self.n_pos].sum(-1).numpy()


MODELS = {"fer_vit": FerVit, "siglip2_b": lambda: Siglip("google/siglip2-base-patch16-224"),
          "siglip2_l": lambda: Siglip("google/siglip2-so400m-patch14-384")}


def auc(s, y):
    pos, neg = s[y], s[~y]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def errors_best(s, y):
    ts = np.unique(np.concatenate([s, [s.max() + 1]]))
    errs = [int(((s >= t) != y).sum()) for t in ts]
    return min(errs), float(ts[int(np.argmin(errs))])


def errors_cv(s, y, folds):
    wrong = 0
    for te in folds:
        tr = ~te
        _, t = errors_best(s[tr], y[tr])
        wrong += int(((s[te] >= t) != y[te]).sum())
    return wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    args = ap.parse_args()
    scenes, splits = B.load_all(), B.S.load()
    sets = {k: splits["sets"][k] for k in ("real", "paired_syn", "val_syn")}
    y = {k: np.array([scenes[i].label["driver_emotion"] == "HAPPY" for i in ids]) for k, ids in sets.items()}
    stems = [scenes[i].stem for i in sets["real"]]
    folds = [np.array([s in set(v) for s in stems]) for v in splits["paired_folds"].values()]
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    print(f"real: {int(y['real'].sum())} HAPPY / {len(y['real'])}; current DINOv3 heads: 8 errors (X5, 5-fold CV)")
    print(f"{'model':10s} {'crop':5s} {'AUC real':>8s} {'err best':>8s} {'err CV':>7s} {'AUC twins':>9s} {'AUC val_syn':>11s}")
    for name in args.models:
        model = None
        for crop, box in CROPS.items():
            sc = {}
            for k, ids in sets.items():
                path = CACHE / f"{name}_{crop}__{k}.npz"
                if path.exists():
                    sc[k] = np.load(path)["s"]
                    continue
                model = model or MODELS[name]()
                s = np.concatenate([model([face(scenes[i].image_path, box) for i in ids[b:b + 8]])
                                    for b in range(0, len(ids), 8)])
                np.savez(path, ids=np.array(ids), s=s)
                sc[k] = s
            eb, t = errors_best(sc["real"], y["real"])
            r = {"auc_real": auc(sc["real"], y["real"]), "err_best": eb, "thr_best": t,
                 "err_cv": errors_cv(sc["real"], y["real"], folds),
                 "auc_twins": auc(sc["paired_syn"], y["paired_syn"]), "auc_val_syn": auc(sc["val_syn"], y["val_syn"])}
            out[f"{name}/{crop}"] = r
            print(f"{name:10s} {crop:5s} {r['auc_real']:8.3f} {eb:8d} {r['err_cv']:7d} {r['auc_twins']:9.3f} "
                  f"{r['auc_val_syn']:11.3f}", flush=True)
    path = HERE / "results" / "x6_real_emotion.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(out)
    path.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
