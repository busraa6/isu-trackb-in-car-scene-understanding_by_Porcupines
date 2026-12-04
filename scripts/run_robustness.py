"""Robustness test (CPU): measures E1 and E1-R under label-preserving perturbations.

For each perturbation the val_syn (146) and real (30) crop features are re-extracted (cache:
cache/features/<encoder>/robust/<perturbation>__<set>.npz). E1 = probe on train_syn only; E1-R = train_syn +
real (weight 20): on synthetic, the model trained with all 30 real photos; on real, the 5-fold CV fold models (OOF).
Output: reports/robustness_<encoder>.csv and .json.

Usage: OMP_NUM_THREADS=4 .venv/bin/python scripts/run_robustness.py [--only shift_x10 blur_r2] [--limit N]
"""
import argparse
import contextlib
import csv
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isu import adapt as A  # noqa: E402
from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import CACHE, extract, load_encoder, load_features  # noqa: E402
from isu.official import REPORTS  # noqa: E402
from isu.probe import LinearProbe  # noqa: E402
from isu.robustness import all_perturbations, flip_rate  # noqa: E402
from isu.rois import load_rois  # noqa: E402
from isu.scoring import evaluate_predictions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dinov2_small")
ap.add_argument("--only", nargs="*")
ap.add_argument("--limit", type=int, help="speed test: first N images per set (does not write to the cache)")
ap.add_argument("--weight", type=float, default=20.0)
args = ap.parse_args()
torch.set_num_threads(4)

scenes = load_all()
splits = S.load()
ids_tr, X_tr, crops = load_features(args.encoder, "train_syn")
lab_tr = [scenes[i].label for i in ids_tr]
with contextlib.redirect_stdout(io.StringIO()):
    probe = LinearProbe("mapped").fit(X_tr, crops, lab_tr)
ids_r, X_r_clean, _ = load_features(args.encoder, "real")
lab_r = [scenes[i].label for i in ids_r]
rw_all = A.refit_weighted(probe, X_tr, lab_tr, X_r_clean, lab_r, args.weight)
row = {i: k for k, i in enumerate(ids_r)}
fold_models = {}
for k, stems in splits["paired_folds"].items():
    tr = [row[s] for kk, v in splits["paired_folds"].items() if kk != k for s in v]
    fold_models[k] = A.refit_weighted(probe, X_tr, lab_tr, X_r_clean[tr], [lab_r[j] for j in tr], args.weight)

sets = {n: splits["sets"][n][: args.limit] for n in ("val_syn", "real")}


def predict_all(feats):
    """{system: {domain: predictions}}"""
    v, r = feats["val_syn"], feats["real"]
    ids_v, ids_rr = sets["val_syn"], sets["real"]
    e1r_real = {}
    pos = {i: k for k, i in enumerate(ids_rr)}
    for k, stems in splits["paired_folds"].items():
        te = [s for s in stems if s in pos]
        if te:
            e1r_real.update(fold_models[k].predict(r[[pos[s] for s in te]], te)[0])
    return {"E1": {"syn": probe.predict(v, ids_v)[0], "real": probe.predict(r, ids_rr)[0]},
            "E1-R": {"syn": rw_all.predict(v, ids_v)[0], "real": e1r_real}}


def get_feats(name, fn, model):
    out = {}
    for s, ids in sets.items():
        path = CACHE / args.encoder / "robust" / f"{name}__{s}.npz"
        if name == "clean":
            i2, X, _ = load_features(args.encoder, s)
            out[s] = X[: len(ids)]
        elif path.exists() and not args.limit:
            z = np.load(path)
            assert list(z["ids"]) == ids
            out[s] = z["feats"].astype(np.float32)
        else:
            X, _ = extract(model, [scenes[i].image_path for i in ids], load_rois(), transform=fn, log_every=1000)
            out[s] = X.astype(np.float32)
            if not args.limit:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, ids=np.array(ids), feats=X)
    return out


pert = all_perturbations()
names = ["clean"] + [n for n in pert if not args.only or n in args.only]
model = load_encoder(args.encoder)
clean_preds = predict_all(get_feats("clean", None, model))
results = []
t0 = time.time()
for name in names:
    group, fn = ("—", None) if name == "clean" else pert[name]
    preds = predict_all(get_feats(name, fn, model))
    for system, dom in preds.items():
        for d, P in dom.items():
            ids = sets["val_syn" if d == "syn" else "real"]
            acc = evaluate_predictions(P, scenes, ids)[1]["overall"]["accuracy"]
            results.append({"perturbation": name, "group": group, "system": system, "domain": d,
                            "accuracy": round(acc, 4), "flip_rate": round(flip_rate(P, clean_preds[system][d], ids), 4)})
    r = {(x["system"], x["domain"]): x for x in results if x["perturbation"] == name}
    print(f"{name:13s} E1 syn {r['E1', 'syn']['accuracy']:.3f} real {r['E1', 'real']['accuracy']:.3f} | "
          f"E1-R syn {r['E1-R', 'syn']['accuracy']:.3f} real {r['E1-R', 'real']['accuracy']:.3f} | "
          f"flipped (E1-R real) {r['E1-R', 'real']['flip_rate']:.3f}  [{time.time() - t0:.0f}s]", flush=True)

if not args.limit:
    out = REPORTS / f"robustness_{args.encoder}"
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    Path(f"{out}.json").write_text(json.dumps({"encoder": args.encoder, "weight": args.weight,
                                               "n": {k: len(v) for k, v in sets.items()}, "results": results},
                                              indent=1, ensure_ascii=False))
    print("written:", f"{out}.csv")
