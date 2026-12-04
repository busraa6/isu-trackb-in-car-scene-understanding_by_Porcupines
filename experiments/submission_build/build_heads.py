"""Build the classifier heads of submission v2/v3 (DINOv3-base + driver crops, see experiments/SUBMISSION_V2.txt).

1. --extract: DINOv3-base features of ALL train_syn images (8 E1 crops + 3 X3 driver crops at 224),
   reusing the 1,200 already cached by X2/X3 if present; cached next to the X2/X3 caches.
2. --fit: per feature: C chosen on a synthetic holdout (same as Sude's LinearProbe), then the
   final logistic regression is trained on train_syn + the 30 real photos (weight 20, E1-R).
   Exported as plain numpy arrays (no sklearn pickle) to <out>/heads.npz + heads.json.
   --augment: also train on ONE augmented copy of train_syn (Sude's sensor_v1: +-15 px shift, then
   noise or blur, seeded) = v3. The augmentation is applied to the 960x540 image before all 11 crops.
3. --check: accuracy of the exported heads (numpy, same maths as system.py) on val_syn / paired_syn.
4. --robust DIR [DIR ...]: accuracy of the heads in each DIR on val_syn under Sude's 14 deterministic
   perturbations (camera shift/zoom/rotate, light/colour, blur/noise/JPEG) -> which version to submit.

Usage: python experiments/submission_build/build_heads.py --extract --fit --check [--augment] [--out DIR]
On a GPU set ISU_FP32=1 so the features match the fp32 inference of system.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BW = HERE.parent
sys.path.insert(0, str(BW))

import numpy as np  # noqa: E402

from x2_encoders import CACHE, CROPS, DEFAULT_SUBMISSION, S, Encoder, load_all  # noqa: E402  (sets sys.path)
from x3_driver_crops import BOXES, MAPS, extra_features  # noqa: E402
from x1_real2sim import _fit_w  # noqa: E402
import isu.probe as P  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, SCORED_FEATURES, comparable_features, normalize  # noqa: E402
from isu.rois import crop_boxes, load_rois  # noqa: E402

ENC = "dinov3_b16"
REAL_WEIGHT = 20
OUT_DIR = DEFAULT_SUBMISSION / "weights"
ALL_CROPS = list(CROPS) + list(BOXES)


def merged_cache(path, ids, compute):
    """Features for ids, cached at path. Reuses a cached subset (train_n1200, from X2/X3) when it
    exists and computes only the missing ones; on a fresh machine (Colab) it computes everything."""
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids)
        return z["feats"].astype(np.float32)
    sub_path = path.with_name("train_n1200.npz")
    sub = np.load(sub_path) if sub_path.exists() else {"ids": np.array([]), "feats": None}
    wanted = set(ids)
    have = {i: k for k, i in enumerate(sub["ids"]) if i in wanted}
    missing = [i for i in ids if i not in have]
    print(f"  {path.parent.name}/{path.stem}: {len(have)} cached, extracting {len(missing)}", flush=True)
    new = compute(missing) if missing else None
    pos = {i: k for k, i in enumerate(missing)}
    X = np.stack([sub["feats"][have[i]].astype(np.float32) if i in have else new[pos[i]] for i in ids])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), feats=X.astype(np.float16))
    return X


def features(scenes, ids, set_name, state):
    """[N, 11, 1536] = 8 E1 crops + face/torso/lap, all DINOv3-base."""
    def enc():
        if "enc" not in state:
            state["enc"] = Encoder(ENC)
        return state["enc"]

    boxes = crop_boxes(load_rois())
    base = merged_cache(CACHE / ENC / f"{set_name}.npz", ids,
                        lambda m: enc().features([scenes[i].image_path for i in m], boxes)[0])
    extra = merged_cache(CACHE / "x3" / f"{ENC}_224" / f"{set_name}.npz", ids,
                         lambda m: extra_features(enc(), scenes, m, 224))
    return np.concatenate([base, extra], 1)


def crops11(enc, im):
    """[11, 3, 224/..] tensors in ALL_CROPS order from a 960x540 image (synthetic training path)."""
    boxes = crop_boxes(load_rois())
    full = enc.tensor(im, enc.full_size)
    rest = [enc.tensor(im.crop(boxes[n]), (224, 224)) for n in CROPS if n != "full"]
    rest += [enc.tensor(im.crop(b), (224, 224)) for b in BOXES.values()]
    return full, rest


def images_features(enc, images):
    """[N, 11, 1536] for a list of 960x540 PIL images (full image and crops embedded separately)."""
    import torch
    full, rest = zip(*[crops11(enc, im) for im in images])
    f = enc.embed(torch.stack(full))
    r = enc.embed(torch.cat([torch.stack(x) for x in rest])).view(len(images), len(ALL_CROPS) - 1, -1)
    return torch.cat([f[:, None], r], 1).numpy()


def transformed_features(scenes, ids, path, transform, state, batch=16):
    """Features of ids after transform(960x540 image), cached at path. transform is called once per
    image in ids order, so a seeded augmentation is reproducible."""
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids)
        return z["feats"].astype(np.float32)
    from PIL import Image
    if "enc" not in state:
        state["enc"] = Encoder(ENC)
    out, t0 = [], time.time()
    for b in range(0, len(ids), batch):
        ims = []
        for i in ids[b:b + batch]:
            im = Image.open(scenes[i].image_path).convert("RGB")
            ims.append(transform(im if im.size == (960, 540) else im.resize((960, 540), Image.BICUBIC)))
        out.append(images_features(state["enc"], ims))
        if (b // batch) % 50 == 0:
            print(f"    {path.stem}: {b + len(ims)}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), feats=X.astype(np.float16))
    return X


def fit(scenes, splits, X_tr, X_real, X_aug=None):
    for f, cs in MAPS.items():
        P.FEATURE_CROPS[f] = cs
    tr, real = splits["sets"]["train_syn"], splits["sets"]["real"]
    labels = [scenes[i].label for i in tr]
    probe = P.LinearProbe("mapped").fit(X_tr, ALL_CROPS, labels)  # chooses C on a synthetic holdout (clean)
    if X_aug is not None:  # v3: clean + one augmented copy, same labels (Sude's E1-R+aug recipe)
        X_tr, labels = np.concatenate([X_tr, X_aug]), labels + labels
    exp_tr = [comparable_features(l, DEFAULT_IGNORED_FEATURES) for l in labels]
    exp_r = [comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES) for i in real]
    heads, models = {}, {}
    for f in SCORED_FEATURES:
        if f in probe.constant:
            heads[f] = {"constant": probe.constant[f]}
            continue
        ms = np.array([f in e for e in exp_tr])
        mr = np.array([f in e for e in exp_r])
        X = np.concatenate([P.design(X_tr, ALL_CROPS, f, "mapped")[ms], P.design(X_real, ALL_CROPS, f, "mapped")[mr]])
        y = np.array([normalize(e[f]) for e, m in zip(exp_tr, ms) if m] + [normalize(e[f]) for e, m in zip(exp_r, mr) if m])
        w = np.concatenate([np.ones(ms.sum()), np.full(mr.sum(), REAL_WEIGHT)])
        clf = _fit_w(X, y, w, probe.chosen_c[f])
        sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
        heads[f] = {"crops": P.FEATURE_CROPS[f], "C": probe.chosen_c[f], "classes": [str(c) for c in lr.classes_],
                    "n_syn": int(ms.sum()), "n_real": int(mr.sum())}
        heads[f]["arrays"] = {"mean": sc.mean_, "scale": sc.scale_, "coef": lr.coef_, "intercept": lr.intercept_}
        models[f] = clf
    return heads, models


def export(heads, out_dir, info):
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {"crops": ALL_CROPS, "boxes": {k: list(v) for k, v in crop_boxes(load_rois()).items()},
                        "driver_boxes": {k: list(v) for k, v in BOXES.items()}, "features": {}}
    for f, h in heads.items():
        for k, v in h.pop("arrays", {}).items():
            arrays[f"{f}/{k}"] = v.astype(np.float32)
        meta["features"][f] = h
    meta["train"] = info
    np.savez(out_dir / "heads.npz", **arrays)
    (out_dir / "heads.json").write_text(json.dumps(meta, indent=1))
    print(f"exported {len(heads)} heads to {out_dir}", flush=True)


def load_heads(out_dir):
    return json.loads((out_dir / "heads.json").read_text()), np.load(out_dir / "heads.npz")


def accuracy(scenes, ids, meta, arrays, X):
    from isu.scoring import evaluate_predictions
    p = numpy_predict(meta, arrays, X)
    preds = {i: {f: str(v[k]) for f, v in p.items()} for k, i in enumerate(ids)}
    return evaluate_predictions(preds, scenes, ids)[1]["overall"]["accuracy"]


def numpy_predict(meta, arrays, X):
    """Same maths as submission/isu_dinov3/system.py."""
    out = {}
    crops = meta["crops"]
    for f, h in meta["features"].items():
        if "constant" in h:
            out[f] = np.array([h["constant"]] * len(X))
            continue
        z = X[:, [crops.index(c) for c in h["crops"]]].reshape(len(X), -1)
        z = (z - arrays[f"{f}/mean"]) / arrays[f"{f}/scale"]
        s = z @ arrays[f"{f}/coef"].T + arrays[f"{f}/intercept"]
        idx = (s[:, 0] > 0).astype(int) if s.shape[1] == 1 else s.argmax(1)
        out[f] = np.array(h["classes"])[idx]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--augment", action="store_true", help="v3: + one sensor_v1 augmented copy of train_syn")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="weights folder for heads.npz/heads.json")
    ap.add_argument("--robust", type=Path, nargs="+", help="weights folders to compare under perturbations")
    args = ap.parse_args()
    scenes, splits, state = load_all(), S.load(), {}
    tr = splits["sets"]["train_syn"]
    if args.extract or args.fit:
        t = time.time()
        X_tr = features(scenes, tr, "train_syn", state)
        print(f"train_syn features {X_tr.shape} {time.time() - t:.0f}s", flush=True)
        X_aug = None
        if args.augment:
            from isu.robustness import SensorAugment  # Sude's augmentation (team repo src/isu)
            X_aug = transformed_features(scenes, tr, CACHE / ENC / "train_syn__sensor_v1_11crops.npz",
                                         SensorAugment(seed=2026), state)
            print(f"augmented train_syn features {X_aug.shape}", flush=True)
    if args.fit:
        X_real = features(scenes, splits["sets"]["real"], "real", state)
        heads, _ = fit(scenes, splits, X_tr, X_real, X_aug)
        export(heads, args.out, {"encoder": ENC, "syn": len(tr), "augment": "sensor_v1" if args.augment else None,
                                 "real": len(splits["sets"]["real"]), "real_weight": REAL_WEIGHT,
                                 "splits": "reports/splits_v2.json"})
    if args.check:
        meta, arrays = load_heads(args.out)
        for s in ("val_syn", "paired_syn"):
            ids = splits["sets"][s]
            print(f"heads in {args.out.parent.name} on {s}: "
                  f"{accuracy(scenes, ids, meta, arrays, features(scenes, ids, s, state)):.2%}", flush=True)
    if args.robust:
        from isu.robustness import all_perturbations
        ids = splits["sets"]["val_syn"]
        heads = {d.parent.name: load_heads(d) for d in args.robust}
        print(f"\nval_syn accuracy under perturbations ({len(ids)} scenes)\n{'perturbation':14s}"
              + "".join(f"{n:>24s}" for n in heads), flush=True)
        rows = {"clean": features(scenes, ids, "val_syn", state)}
        for p, (_, fn) in all_perturbations().items():
            rows[p] = transformed_features(scenes, ids, CACHE / ENC / "robust" / f"{p}__val_syn.npz", fn, state)
        means = {n: [] for n in heads}
        for p, X in rows.items():
            accs = {n: accuracy(scenes, ids, m, a, X) for n, (m, a) in heads.items()}
            for n, v in accs.items():
                if p != "clean":
                    means[n].append(v)
            print(f"{p:14s}" + "".join(f"{v:24.2%}" for v in accs.values()), flush=True)
        print(f"{'mean perturbed':14s}" + "".join(f"{np.mean(v):24.2%}" for v in means.values()), flush=True)


if __name__ == "__main__":
    main()
