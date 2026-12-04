"""X1: can we make real photos "look synthetic" so a synthetic-trained model works on them?

Pipeline is Sude's E1 (8 fixed crops -> frozen DINOv2-small -> per-feature logistic regression,
"mapped" mode). Only the preprocessing of the input image changes. Every filter is applied after
resizing to 960x540 (the synthetic resolution), before cropping.

Part A (no real labels used): E1 trained on train_syn only; each filter is applied to the 30 real
photos (and, as a side-effect check, to val_syn) and the frozen probe is scored.
Part B (feature level): mean shift of real features towards the synthetic mean, alone and on top
of the best pixel filters; the real mean is computed from the training folds only.
Part C: does the filter still help once real photos are in training (E1-R style, weight 20,
5-fold grouped CV over paired_folds)?

Usage: .venv\\Scripts\\python.exe experiments\\x1_real2sim.py [--part A B C] [--top 3]
Outputs: experiments/results/x1_*.json and x1_summary.txt
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Sude's isu package: <repo>/src in the team repo, sudev1/bitirme/src in the old local workspace
sys.path.insert(0, str(next(p for p in (HERE.parent / "src", HERE.parent / "sudev1" / "bitirme" / "src")
                            if (p / "isu").is_dir())))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import CROP_SIZE, load_encoder, load_features  # noqa: E402
try:  # old isu.features API, only needed to re-extract filtered images in X1 parts A/B
    from isu.features import FULL_SIZE, _embed, _tensor  # noqa: E402
except ImportError:  # team repo version (Encoder class); X2/X3/submission build only use the helpers below
    FULL_SIZE = _embed = _tensor = None
from isu.probe import LinearProbe, design, _fit  # noqa: E402
from isu.official import SCORED_FEATURES, DEFAULT_IGNORED_FEATURES, comparable_features, normalize  # noqa: E402
from isu.rois import CROPS, H, W, crop_boxes, load_rois  # noqa: E402
from isu.scoring import evaluate_predictions  # noqa: E402

OUT = HERE / "results"
CACHE = HERE / "cache"
ENCODER = "dinov2_small"
REAL_WEIGHT = 20


# ---------------------------------------------------------------- synthetic reference statistics
def synthetic_reference(scenes, ids, n=300, seed=0):
    """Mean per-channel histogram (RGB) and LAB mean/std over n synthetic training images."""
    path = CACHE / "syn_reference.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    rng = np.random.default_rng(seed)
    pick = rng.choice(ids, size=min(n, len(ids)), replace=False)
    hist = np.zeros((3, 256))
    lab_mean, lab_std = [], []
    for i in pick:
        a = np.asarray(Image.open(scenes[i].image_path).convert("RGB"))
        for c in range(3):
            hist[c] += np.bincount(a[..., c].ravel(), minlength=256)
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
        lab_mean.append(lab.mean(0))
        lab_std.append(lab.std(0))
    ref = {"cdf": np.cumsum(hist, 1) / hist.sum(1, keepdims=True),
           "lab_mean": np.mean(lab_mean, 0), "lab_std": np.mean(lab_std, 0)}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **ref)
    return ref


# ---------------------------------------------------------------- pixel filters (uint8 RGB 960x540 in/out)
def hist_match(a, ref):
    out = np.empty_like(a)
    for c in range(3):
        src_cdf = np.cumsum(np.bincount(a[..., c].ravel(), minlength=256)) / a[..., c].size
        lut = np.searchsorted(ref["cdf"][c], src_cdf).clip(0, 255).astype(np.uint8)
        out[..., c] = lut[a[..., c]]
    return out


def lab_match(a, ref):
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float64)
    m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = (lab - m) / s * ref["lab_std"] + ref["lab_mean"]
    return cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def make_filters(ref):
    bil = lambda a: cv2.bilateralFilter(a, 9, 50, 7)  # noqa: E731
    return {
        "none": lambda a: a,
        "gauss_s1": lambda a: cv2.GaussianBlur(a, (0, 0), 1.0),
        "gauss_s2": lambda a: cv2.GaussianBlur(a, (0, 0), 2.0),
        "median5": lambda a: cv2.medianBlur(a, 5),
        "bilateral": bil,
        "bilateral_x3": lambda a: bil(bil(bil(a))),
        "nlm_denoise": lambda a: cv2.fastNlMeansDenoisingColored(a, None, 5, 5, 7, 21),
        "edge_preserving": lambda a: cv2.edgePreservingFilter(a, flags=cv2.RECURS_FILTER, sigma_s=40, sigma_r=0.3),
        "stylization": lambda a: cv2.stylization(a, sigma_s=40, sigma_r=0.3),
        "down2_up": lambda a: cv2.resize(cv2.resize(a, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (W, H),
                                         interpolation=cv2.INTER_LINEAR),
        "hist_match": lambda a: hist_match(a, ref),
        "lab_match": lambda a: lab_match(a, ref),
        "hist_match+bilateral": lambda a: bil(hist_match(a, ref)),
        "lab_match+bilateral": lambda a: bil(lab_match(a, ref)),
        "lab_match+nlm": lambda a: cv2.fastNlMeansDenoisingColored(lab_match(a, ref), None, 5, 5, 7, 21),
    }


# ---------------------------------------------------------------- feature extraction (same as isu.features)
def load_960(path):
    im = Image.open(path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.BICUBIC)
    return np.asarray(im)


@torch.inference_mode()
def features_for(model, arrays, boxes, batch=8):
    names = list(CROPS)
    out = []
    for b in range(0, len(arrays), batch):
        ims = [Image.fromarray(a) for a in arrays[b:b + batch]]
        full = torch.stack([_tensor(im, FULL_SIZE) for im in ims])
        crops = torch.cat([torch.stack([_tensor(im.crop(boxes[n]), CROP_SIZE) for n in names if n != "full"])
                           for im in ims])
        f = _embed(model, full)
        c = _embed(model, crops).view(len(ims), len(names) - 1, -1)
        # fp16 round-trip: identical precision to Sude's cached training features
        out.append(torch.cat([f[:, None], c], 1).to(torch.float16).float().numpy())
    return np.concatenate(out)


def filtered_features(model, scenes, ids, set_name, fname, fn, boxes):
    path = CACHE / f"{set_name}__{fname}.npz"
    if path.exists():
        return np.load(path)["feats"]
    t = time.time()
    arrays = [fn(load_960(scenes[i].image_path)) for i in ids]
    feats = features_for(model, arrays, boxes)
    np.savez(path, feats=feats)
    print(f"    features {set_name}/{fname}: {feats.shape} {time.time() - t:.0f}s", flush=True)
    return feats


def save_examples(scenes, real_ids, filters):
    """Side-by-side crops of one real photo under every filter, plus its synthetic twin."""
    ex = OUT / "x1_examples"
    ex.mkdir(parents=True, exist_ok=True)
    i = real_ids[1]
    a = load_960(scenes[i].image_path)
    for name, fn in filters.items():
        Image.fromarray(fn(a)).save(ex / f"{i}_{name}.jpg", quality=92)
    Image.fromarray(load_960(scenes[f"{i}_sim"].image_path)).save(ex / f"{i}_synthetic_twin.jpg", quality=92)


# ---------------------------------------------------------------- scoring helpers
def score(probe, feats, ids, scenes):
    preds, _ = probe.predict(feats, ids)
    rows, summ = evaluate_predictions(preds, scenes, ids)
    pf = {k: v["accuracy"] for k, v in summ["per_feature"].items()}
    return summ["overall"]["accuracy"], summ["overall"]["scene_exact_match"], pf, preds


def mean_shift(real_feats, real_ref, syn_mean):
    """Per crop & dim: shift real features so the real reference mean equals the synthetic mean."""
    return real_feats - real_ref.mean(0, keepdims=True) + syn_mean


def fold_masks(splits, real_ids):
    for k, stems in splits["paired_folds"].items():
        test = np.array([i in stems for i in real_ids])
        yield k, test


def part_a_b(model, scenes, splits, boxes, filters, probe, syn_mean):
    real_ids, val_ids = splits["sets"]["real"], splits["sets"]["val_syn"]
    res = {}
    for fname, fn in filters.items():
        print(f"[A] {fname}", flush=True)
        Xr = filtered_features(model, scenes, real_ids, "real", fname, fn, boxes)
        acc, ex, pf, _ = score(probe, Xr, real_ids, scenes)
        r = {"real_acc": acc, "real_exact": ex, "real_per_feature": pf}
        # side-effect check: the same filter on synthetic validation images
        if fname in ("none", "bilateral", "hist_match", "lab_match", "lab_match+bilateral", "gauss_s1", "nlm_denoise"):
            Xv = filtered_features(model, scenes, val_ids, "val_syn", fname, fn, boxes)
            r["val_syn_acc"] = score(probe, Xv, val_ids, scenes)[0]
        # B: feature-level mean shift, real reference mean from the training folds only
        shifted_preds = {}
        for k, test in fold_masks(splits, real_ids):
            Xs = mean_shift(Xr[test], Xr[~test], syn_mean)
            ids_t = [i for i, t in zip(real_ids, test) if t]
            shifted_preds.update(probe.predict(Xs, ids_t)[0])
        rows, summ = evaluate_predictions(shifted_preds, scenes, real_ids)
        r["real_acc_meanshift"] = summ["overall"]["accuracy"]
        r["real_per_feature_meanshift"] = {k: v["accuracy"] for k, v in summ["per_feature"].items()}
        res[fname] = r
        print(f"    real {acc:.2%}  +meanshift {r['real_acc_meanshift']:.2%}  "
              f"val_syn {r.get('val_syn_acc', float('nan')):.2%}", flush=True)
    return res


def part_c(scenes, splits, X_tr, crops, y_labels, probe, real_feats_by_filter):
    """E1-R style retraining with real photos (weight 20), 5-fold grouped CV, C from the E1 probe."""
    real_ids = splits["sets"]["real"]
    exp_tr = [comparable_features(l, DEFAULT_IGNORED_FEATURES) for l in y_labels]
    exp_real = [comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES) for i in real_ids]
    res = {}
    for fname, Xr in real_feats_by_filter.items():
        t = time.time()
        preds = {i: {} for i in real_ids}
        for k, test in fold_masks(splits, real_ids):
            tr_real = ~test
            for f in SCORED_FEATURES:
                if f in probe.constant:
                    for i, tt in zip(real_ids, test):
                        if tt:
                            preds[i][f] = probe.constant[f]
                    continue
                m_s = np.array([f in e for e in exp_tr])
                m_r = np.array([f in e for e in exp_real]) & tr_real
                Xs = design(X_tr, crops, f, "mapped")[m_s]
                Xrr = design(Xr, crops, f, "mapped")
                ys = [normalize(e[f]) for e, mm in zip(exp_tr, m_s) if mm]
                yr = [normalize(e[f]) for e, mm in zip(exp_real, m_r) if mm]
                X = np.concatenate([Xs, Xrr[m_r]])
                y = np.array(ys + yr)
                w = np.concatenate([np.ones(len(ys)), np.full(len(yr), REAL_WEIGHT)])
                clf = _fit_w(X, y, w, probe.chosen_c[f])
                for i, p in zip([i for i, tt in zip(real_ids, test) if tt], clf.predict(Xrr[test])):
                    preds[i][f] = str(p)
        rows, summ = evaluate_predictions(preds, scenes, real_ids)
        res[fname] = {"real_acc_cv": summ["overall"]["accuracy"], "real_exact_cv": summ["overall"]["scene_exact_match"],
                      "real_per_feature_cv": {k: v["accuracy"] for k, v in summ["per_feature"].items()}}
        print(f"[C] {fname}: real (5-fold, weight {REAL_WEIGHT}) {res[fname]['real_acc_cv']:.2%}  "
              f"{time.time() - t:.0f}s", flush=True)
    return res


def _fit_w(X, y, w, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=2026))
    return clf.fit(X, y, logisticregression__sample_weight=w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", default=["A", "C"])
    ap.add_argument("--top", type=int, default=3, help="how many best Part-A filters to test in Part C")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    scenes = load_all()
    splits = S.load()
    boxes = crop_boxes(load_rois())
    ref = synthetic_reference(scenes, [i for i in splits["sets"]["train_syn"] if scenes[i].source == "base"])
    filters = make_filters(ref)
    save_examples(scenes, splits["sets"]["real"], filters)

    ids_tr, X_tr, crops = load_features(ENCODER, "train_syn")
    assert ids_tr == splits["sets"]["train_syn"] and crops == list(CROPS)
    labels_tr = [scenes[i].label for i in ids_tr]
    probe_path = CACHE / "e1_probe.pkl"
    if probe_path.exists():
        import pickle
        probe = pickle.loads(probe_path.read_bytes())
    else:
        import pickle
        probe = LinearProbe("mapped").fit(X_tr, crops, labels_tr)
        probe_path.write_bytes(pickle.dumps(probe))
    syn_mean = X_tr.mean(0, keepdims=True)

    model = load_encoder(ENCODER)
    summary = {}
    if "A" in args.part:
        summary["A_B"] = part_a_b(model, scenes, splits, boxes, filters, probe, syn_mean)
        (OUT / "x1_part_a_b.json").write_text(json.dumps(summary["A_B"], indent=1))
    if "C" in args.part:
        ab = summary.get("A_B") or json.loads((OUT / "x1_part_a_b.json").read_text())
        ranked = sorted((k for k in ab if k != "none"), key=lambda k: -ab[k]["real_acc"])
        chosen = ["none"] + ranked[: args.top]
        real_ids = splits["sets"]["real"]
        feats = {f: filtered_features(model, scenes, real_ids, "real", f, filters[f], boxes) for f in chosen}
        summary["C"] = part_c(scenes, splits, X_tr, crops, labels_tr, probe, feats)
        (OUT / "x1_part_c.json").write_text(json.dumps(summary["C"], indent=1))


if __name__ == "__main__":
    main()
