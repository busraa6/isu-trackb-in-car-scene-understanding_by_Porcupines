"""E1-R with sensor augmentation (sensor_v1): clean accuracy + robustness, seen and unseen perturbations reported separately.

The probe is trained on clean train_syn + one perturbed copy of train_syn (scripts/extract_features.py --augment sensor_v1)
and the weighted real photos; the C values come from the clean E1 probe. Real accuracy is 5-fold CV (out-of-fold).
The perturbed test features are read from the run_robustness.py cache (the same deterministic perturbations).
Output: reports/robustness_aug_<encoder>.csv; the clean results go to results.csv as E1R_aug_<encoder>.

Usage: OMP_NUM_THREADS=4 .venv/bin/python scripts/run_e1aug.py
"""
import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from isu import adapt as A  # noqa: E402
from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import CACHE, load_features  # noqa: E402
from isu.official import REPORTS  # noqa: E402
from isu.probe import LinearProbe  # noqa: E402
from isu.robustness import SensorAugment, all_perturbations  # noqa: E402
from isu.rules import RuleLayer  # noqa: E402
from isu.runner import evaluate_and_record  # noqa: E402
from isu.scoring import evaluate_predictions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dinov2_small")
ap.add_argument("--augment", default="sensor_v1")
ap.add_argument("--weight", type=float, default=20.0)
args = ap.parse_args()

scenes = load_all()
splits = S.load()
ids_tr, X_tr, crops = load_features(args.encoder, "train_syn")
ids_a, X_a, _ = load_features(args.encoder, f"train_syn__{args.augment}")
assert ids_a == ids_tr
ids_v, X_v, _ = load_features(args.encoder, "val_syn")
ids_r, X_r, _ = load_features(args.encoder, "real")
lab_tr = [scenes[i].label for i in ids_tr]
lab_r = [scenes[i].label for i in ids_r]
with contextlib.redirect_stdout(io.StringIO()):
    probe = LinearProbe("mapped").fit(X_tr, crops, lab_tr)
X_syn = {"E1-R": (X_tr, lab_tr), "E1-R+aug": (np.concatenate([X_tr, X_a]), lab_tr + lab_tr)}
row = {i: k for k, i in enumerate(ids_r)}

systems = {}
for name, (Xs, ls) in X_syn.items():
    folds = {}
    for k, stems in splits["paired_folds"].items():
        tr = [row[s] for kk, v in splits["paired_folds"].items() if kk != k for s in v]
        folds[k] = A.refit_weighted(probe, Xs, ls, X_r[tr], [lab_r[j] for j in tr], args.weight)
    systems[name] = {"all": A.refit_weighted(probe, Xs, ls, X_r, lab_r, args.weight), "folds": folds}
    print(name, "trained", flush=True)


def predict(sys_, Xv, Xr):
    real = {}
    for k, stems in splits["paired_folds"].items():
        real.update(sys_["folds"][k].predict(Xr[[row[s] for s in stems]], stems)[0])
    return {**sys_["all"].predict(Xv, ids_v)[0], **real}


def acc(P, ids):
    return evaluate_predictions(P, scenes, ids)[1]["overall"]["accuracy"]


rules = RuleLayer.from_labels(lab_tr)
clean = {n: predict(s, X_v, X_r) for n, s in systems.items()}
evaluate_and_record(f"E1R_aug_{args.encoder}", f"E1-R + sensor augmentation ({args.augment})", clean["E1-R+aug"],
                    scenes, ids_v + ids_r, "val_syn+real_cv5", None, rules,
                    {"encoder": args.encoder, "augment": args.augment, "weight": args.weight,
                     "seen": list(SensorAugment.SEEN)},
                    notes="clean train_syn + 1 perturbed copy; real OOF")

results = []
pert = {"clean": ("—", None), **all_perturbations()}
print(f"\n{'perturbation':13s} {'kind':10s} {'E1-R syn':>10s} {'+aug syn':>10s} {'E1-R real':>10s} {'+aug real':>10s}")
for p, (group, _) in pert.items():
    if p == "clean":
        Xv, Xr = X_v, X_r
    else:
        Xv = np.load(CACHE / args.encoder / "robust" / f"{p}__val_syn.npz")["feats"].astype(np.float32)
        Xr = np.load(CACHE / args.encoder / "robust" / f"{p}__real.npz")["feats"].astype(np.float32)
    kind = "temiz" if p == "clean" else ("görülen" if p in SensorAugment.SEEN else "görülmeyen")
    r = {"perturbation": p, "group": group, "kind": kind}
    for n, s in systems.items():
        P = clean[n] if p == "clean" else predict(s, Xv, Xr)
        r[f"{n} syn"] = round(acc(P, ids_v), 4)
        r[f"{n} real"] = round(acc(P, ids_r), 4)
    results.append(r)
    print(f"{p:13s} {kind:10s} {r['E1-R syn']:10.3f} {r['E1-R+aug syn']:10.3f} {r['E1-R real']:10.3f} "
          f"{r['E1-R+aug real']:10.3f}", flush=True)

out = REPORTS / f"robustness_aug_{args.encoder}.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
for kind in ("görülen", "görülmeyen"):
    rs = [r for r in results if r["kind"] == kind]
    for col in ("syn", "real"):
        a = np.mean([r[f"E1-R {col}"] for r in rs])
        b = np.mean([r[f"E1-R+aug {col}"] for r in rs])
        print(f"mean {kind:10s} {col}: E1-R {a:.4f} → +aug {b:.4f} ({(b - a) * 100:+.2f} points)")
print("written:", out)
