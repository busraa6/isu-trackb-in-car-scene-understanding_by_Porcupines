"""A: zero-shot signal diagnosis. Which signal separates a real smile from a serious face, and a real phone in
the hand from a driver who only looks down?

Each signal gives one real-valued score per (scene, target); higher means the positive class
(HAPPY for emotion, YES for phone and seat belt). No signal is trained or tuned on the 30 real photos:
  siglip2      google/siglip2-so400m-patch14-384, prompt ensemble: mean logit(positive) - mean logit(negative)
  fer_vit      trpakov/vit-face-expression (face-expression classifier trained on real faces): logit p(happy)
  fer_dima     dima806/facial_emotions_image_detection (same task, another model): logit p(happy)
  qwen3vl_2b   Qwen/Qwen3-VL-2B-Instruct, yes/no question on the crop: logit(yes) - logit(no) of the first token
  qwen3vl_4b   Qwen/Qwen3-VL-4B-Instruct, same
All five are Apache-2.0 on their Hugging Face cards; the expression models' training data (FER-style face
datasets) has its own terms, so they are used here for diagnosis only.

Targets (crop boxes of submission v5, isu.crops14): driver_emotion (driver face), driver_phone (driver lap and
the whole driver crop), driver_safety_belt (driver torso), passenger emotions (passenger face crops, synthetic
only, since real photos have no passengers).
Sets: real (30), paired_syn (their twins), val_syn (146), and optionally --extra-ids (e.g. scenes with CV errors).

Outputs (<out>): signals/<signal>.csv (cached per signal; resumable), a_scores.csv (all scores) and
a_summary.json: per signal, target and set the AUC, the accuracy at the signal's natural threshold (0) and at the
threshold that is best on the synthetic sets (val_syn + paired_syn), applied unchanged to the real photos.
No image or crop is written to disk (real photos contain people).

Usage: python scripts/a_signals.py --out cache/a [--signals siglip2 fer_vit ...] [--extra-ids ids.txt] [--quick]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import splits as S  # noqa: E402
from isu.crops14 import LAYOUT, W, H  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.official import EXT_DIR, load_dataset, normalize  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIGNALS = ["siglip2", "fer_vit", "fer_dima", "qwen3vl_2b", "qwen3vl_4b"]
POSITIVE = {"emotion": "HAPPY", "phone": "YES", "safety_belt": "YES"}
# target -> (label key, crop name)
TARGETS = {
    "driver_emotion@face": ("driver_emotion", "face"),
    "driver_phone@lap": ("driver_phone", "lap"),
    "driver_phone@driver": ("driver_phone", "driver"),
    "driver_safety_belt@torso": ("driver_safety_belt", "torso"),
    "passenger_rear_right_emotion@rr_face": ("passenger_rear_right_emotion", "rr_face"),
    "passenger_rear_left_emotion@rl_face": ("passenger_rear_left_emotion", "rl_face"),
    "passenger_codriver_emotion@cd_face": ("passenger_codriver_emotion", "cd_face"),
}
PROMPTS = {  # SigLIP2: (positive prompts, negative prompts)
    "emotion": (["a photo of a smiling person", "a happy face with a smile", "a person smiling with teeth showing"],
                ["a photo of a person with a neutral, serious face", "a serious face without a smile",
                 "a person with a straight, expressionless face"]),
    "phone": (["a person holding a smartphone in their hand", "a driver using a mobile phone",
               "a hand holding a mobile phone"],
              ["a person with empty hands", "a driver with no phone in the hands",
               "hands resting on the lap without a phone"]),
    "safety_belt": (["a person wearing a seat belt across the chest", "a fastened seat belt over the shoulder"],
                    ["a person not wearing a seat belt", "a person sitting without a seat belt"]),
}
QUESTIONS = {  # Qwen3-VL
    "emotion": "Look at the person's face. Is the person smiling? Answer with yes or no.",
    "phone": "Is the person holding a mobile phone in their hand? Answer with yes or no.",
    "safety_belt": "Is the person wearing a seat belt across the chest? Answer with yes or no.",
}


def kind_of(feature):
    return next(k for k in POSITIVE if feature.endswith(k))


def crop_image(image, crop):
    """The crop as a PIL image, cut exactly like isu.crops14 (driver detail crops from the original resolution)."""
    image = image.convert("RGB")
    if crop in LAYOUT["driver_boxes"]:
        s = image.size[0] / W
        return image.crop(tuple(round(v * s) for v in LAYOUT["driver_boxes"][crop]))
    small = image if image.size == (W, H) else image.resize((W, H), Image.BICUBIC)
    return small.crop(LAYOUT["boxes"][crop])


def items(scenes, sets):
    """[(scene id, set, target, label)] for all targets whose label is present."""
    out = []
    for set_name, ids in sets.items():
        for i in ids:
            if i not in scenes:
                continue
            for t, (f, _) in TARGETS.items():
                v = scenes[i].label.get(f)
                if v is not None:
                    out.append((i, set_name, t, normalize(v)))
    return out


# ------------------------------------------------------------------ signals
class SigLIP2:
    repo = "google/siglip2-so400m-patch14-384"

    def __init__(self):
        from transformers import AutoModel, AutoProcessor
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(self.repo, dtype=dtype).eval().to(DEVICE)
        self.proc = AutoProcessor.from_pretrained(self.repo)
        self.text = {}
        with torch.inference_mode():
            for kind, (pos, neg) in PROMPTS.items():
                t = self.proc(text=pos + neg, padding="max_length", max_length=64, return_tensors="pt").to(DEVICE)
                e = self.model.get_text_features(**t)
                self.text[kind] = (e / e.norm(dim=-1, keepdim=True), len(pos))

    @torch.inference_mode()
    def score(self, crops, kinds):
        x = self.proc(images=crops, return_tensors="pt").to(DEVICE)
        v = self.model.get_image_features(pixel_values=x["pixel_values"].to(self.model.dtype))
        v = v / v.norm(dim=-1, keepdim=True)
        scale, bias = self.model.logit_scale.exp(), self.model.logit_bias
        out = []
        for row, kind in zip(v, kinds):
            t, n_pos = self.text[kind]
            logits = (row @ t.T) * scale + bias
            out.append(float(logits[:n_pos].mean() - logits[n_pos:].mean()))
        return out


class FaceExpression:
    def __init__(self, repo):
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.model = AutoModelForImageClassification.from_pretrained(repo).eval().to(DEVICE)
        self.proc = AutoImageProcessor.from_pretrained(repo)
        labels = {k: v.lower() for k, v in self.model.config.id2label.items()}
        self.happy = next(k for k, v in labels.items() if "happ" in v)
        print(f"  {repo}: classes {sorted(labels.values())}", flush=True)

    @torch.inference_mode()
    def score(self, crops, kinds):
        assert set(kinds) == {"emotion"}
        x = self.proc(images=crops, return_tensors="pt").to(DEVICE)
        p = self.model(**x).logits.float().softmax(-1)[:, self.happy].clamp(1e-6, 1 - 1e-6)
        return torch.log(p / (1 - p)).cpu().tolist()


class QwenVL:
    def __init__(self, repo):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(repo, dtype=dtype, attn_implementation="sdpa").eval().to(DEVICE)
        self.proc = AutoProcessor.from_pretrained(repo)
        tok = self.proc.tokenizer
        ids = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})  # noqa: E731
        self.yes, self.no = ids(["yes", "Yes", " yes", " Yes", "YES"]), ids(["no", "No", " no", " No", "NO"])

    @torch.inference_mode()
    def score(self, crops, kinds):
        out = []
        for im, kind in zip(crops, kinds):
            msg = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": QUESTIONS[kind]}]}]
            x = self.proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True,
                                              return_tensors="pt").to(DEVICE)
            logits = self.model(**x).logits[0, -1].float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite logits (fp16 overflow?)")
            lp = logits.log_softmax(-1)
            out.append(float(torch.logsumexp(lp[self.yes], 0) - torch.logsumexp(lp[self.no], 0)))
        return out


def make_signal(name):
    if name == "siglip2":
        return SigLIP2()
    if name == "fer_vit":
        return FaceExpression("trpakov/vit-face-expression")
    if name == "fer_dima":
        return FaceExpression("dima806/facial_emotions_image_detection")
    if name == "qwen3vl_2b":
        return QwenVL("Qwen/Qwen3-VL-2B-Instruct")
    if name == "qwen3vl_4b":
        return QwenVL("Qwen/Qwen3-VL-4B-Instruct")
    raise ValueError(name)


def run_signal(name, scenes, todo, out_dir, batch=16):
    path = out_dir / "signals" / f"{name}.csv"
    if path.exists():
        print(f"{name}: cached", flush=True)
        return pd.read_csv(path)
    if name.startswith("fer_"):
        todo = [t for t in todo if kind_of(TARGETS[t[2]][0]) == "emotion"]
    t0 = time.time()
    sig = make_signal(name)
    rows = []
    for b in range(0, len(todo), batch):
        chunk = todo[b:b + batch]
        crops = [crop_image(Image.open(scenes[i].image_path), TARGETS[t][1]) for i, _, t, _ in chunk]
        scores = sig.score(crops, [kind_of(TARGETS[t][0]) for _, _, t, _ in chunk])
        rows += [(i, s, t, lab, name, sc) for (i, s, t, lab), sc in zip(chunk, scores)]
    df = pd.DataFrame(rows, columns=["scene_id", "set", "target", "label", "signal", "score"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"{name}: {len(df)} scores in {time.time() - t0:.0f}s", flush=True)
    del sig
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return df


# ------------------------------------------------------------------ evaluation
def auc(y, s):
    """Rank AUC (ties count 1/2); None if one class is missing."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    if y.all() or not y.any():
        return None
    pos, neg = s[y], s[~y]
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def best_threshold(y, s):
    cand = np.unique(s)
    if len(cand) == 0:
        return 0.0
    mids = np.concatenate([[cand[0] - 1], (cand[1:] + cand[:-1]) / 2, [cand[-1] + 1]])
    acc = [((s > t) == y).mean() for t in mids]
    return float(mids[int(np.argmax(acc))])


def summarize(df):
    out = {}
    for (sig, target), g in df.groupby(["signal", "target"]):
        kind = kind_of(TARGETS[target][0])
        g = g.assign(y=g["label"] == POSITIVE[kind])
        syn = g[g["set"].isin(["val_syn", "paired_syn"])]
        thr = best_threshold(syn["y"].to_numpy(), syn["score"].to_numpy()) if len(syn) else 0.0
        res = {"synthetic_threshold": thr}
        for set_name, h in g.groupby("set"):
            y, s = h["y"].to_numpy(), h["score"].to_numpy()
            res[set_name] = {"n": int(len(h)), "positives": int(y.sum()), "auc": auc(y, s),
                             "acc_at_0": float(((s > 0) == y).mean()), "acc_at_syn_threshold": float(((s > thr) == y).mean())}
        out.setdefault(sig, {})[target] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "a")
    ap.add_argument("--signals", nargs="+", default=SIGNALS)
    ap.add_argument("--extra-ids", type=Path, help="file with more scene ids (e.g. scenes with CV errors)")
    ap.add_argument("--quick", action="store_true", help="CPU dry run: 4 scenes per set, small models only")
    args = ap.parse_args()
    scenes = load_all()
    sp = S.load()
    sets = {k: list(sp["sets"][k]) for k in ("real", "paired_syn", "val_syn")}
    if args.extra_ids:
        ext = {sid: (p, lab) for sid, p, lab in load_dataset(EXT_DIR, "synthetic")} if Path(EXT_DIR).is_dir() else {}
        from isu.data import Scene, stem_of
        for sid in args.extra_ids.read_text().split():
            if sid not in scenes and sid in ext:
                scenes[sid] = Scene(sid, stem_of(sid), "extended", "synthetic", Path(ext[sid][0]), ext[sid][1])
        known = set(sets["real"] + sets["paired_syn"] + sets["val_syn"])
        sets["cv_errors"] = [i for i in args.extra_ids.read_text().split() if i in scenes and i not in known]
    if args.quick:
        sets = {k: v[:4] for k, v in sets.items()}
    todo = items(scenes, sets)
    print(f"device {DEVICE}; {len(todo)} (scene, target) items: "
          f"{ {k: len(v) for k, v in sets.items()} }", flush=True)
    frames = [run_signal(s, scenes, todo, args.out) for s in args.signals]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out / "a_scores.csv", index=False)
    summary = summarize(df)
    (args.out / "a_summary.json").write_text(json.dumps(summary, indent=1))
    for sig, d in summary.items():
        for target, r in d.items():
            line = "  ".join(f"{k} auc={v['auc'] if v['auc'] is None else round(v['auc'], 3)} acc0={v['acc_at_0']:.2f} "
                             f"accT={v['acc_at_syn_threshold']:.2f}" for k, v in r.items() if isinstance(v, dict))
            print(f"{sig:11s} {target:40s} {line}", flush=True)


if __name__ == "__main__":
    main()
