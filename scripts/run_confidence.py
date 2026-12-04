"""Calibration of the confidence scores: E1 and E1-R, on synthetic validation and on real (5-fold CV, out-of-fold).

For the real domain the temperature is chosen in each fold on the training folds (the held-out fold is not used);
since E1-R sees real photos during training, nested CV is used for it.
For synthetic data the temperature is 1 (already calibrated). Output: reports/confidence_<encoder>.json; also the
distribution of low-confidence answers over features (which features would go to a cascade).

Usage: OMP_NUM_THREADS=4 .venv/bin/python scripts/run_confidence.py
"""
import argparse
import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from isu import adapt as A  # noqa: E402
from isu import confidence as C  # noqa: E402
from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import load_features  # noqa: E402
from isu.official import REPORTS  # noqa: E402
from isu.probe import LinearProbe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dinov2_small")
ap.add_argument("--weight", type=float, default=20.0)
ap.add_argument("--threshold", type=float, default=0.99, help="cascade threshold (for the low-confidence analysis)")
args = ap.parse_args()

scenes = load_all()
splits = S.load()
ids_tr, X_tr, crops = load_features(args.encoder, "train_syn")
ids_v, X_v, _ = load_features(args.encoder, "val_syn")
ids_r, X_r, _ = load_features(args.encoder, "real")
lab_tr = [scenes[i].label for i in ids_tr]
lab_r = [scenes[i].label for i in ids_r]
with contextlib.redirect_stdout(io.StringIO()):
    probe = LinearProbe("mapped").fit(X_tr, crops, lab_tr)
rw_all = A.refit_weighted(probe, X_tr, lab_tr, X_r, lab_r, args.weight)
row = {i: k for k, i in enumerate(ids_r)}

out = {}
# synthetic validation (T = 1)
for name, model in (("E1", probe), ("E1-R", rw_all)):
    P, Y, F = C.collect(model.predict_proba(X_v), ids_v, scenes)
    conf, ok = C.conf_and_correct(P, Y)
    out[f"{name} sentetik"] = C.summary(conf, ok)

# real, out-of-fold; raw and with CV temperature
for name in ("E1", "E1-R"):
    raw_c, raw_o, cal_c, cal_o, feats, temps = [], [], [], [], [], []
    for k, stems in splits["paired_folds"].items():
        tr = [row[s] for kk, v in splits["paired_folds"].items() if kk != k for s in v]
        te = [row[s] for s in stems]
        if name == "E1":
            model = probe            # real photos were not used in training: the temperature is chosen directly on the training folds
            Ptr, Ytr, _ = C.collect(model.predict_proba(X_r[tr]), [ids_r[j] for j in tr], scenes)
        else:
            # The model has seen the real photos of the training folds, so the temperature cannot be chosen on them
            # (memorisation -> T far too small). Nested CV: the training folds are split into 4 inner folds and the
            # temperature is chosen on the inner out-of-fold probabilities.
            model = A.refit_weighted(probe, X_tr, lab_tr, X_r[tr], [lab_r[j] for j in tr], args.weight)
            Ptr, Ytr = [], []
            inner = [kk for kk in splits["paired_folds"] if kk != k]
            for ik in inner:
                itr = [row[s] for kk in inner if kk != ik for s in splits["paired_folds"][kk]]
                ite = [row[s] for s in splits["paired_folds"][ik]]
                im = A.refit_weighted(probe, X_tr, lab_tr, X_r[itr], [lab_r[j] for j in itr], args.weight)
                p_, y_, _ = C.collect(im.predict_proba(X_r[ite]), [ids_r[j] for j in ite], scenes)
                Ptr += p_
                Ytr = np.r_[Ytr, y_].astype(int)
        T = C.fit_temperature(Ptr, Ytr)
        temps.append(T)
        P, Y, F = C.collect(model.predict_proba(X_r[te]), [ids_r[j] for j in te], scenes)
        c, o = C.conf_and_correct(P, Y)
        raw_c.append(c), raw_o.append(o)
        c2, o2 = C.conf_and_correct(P, Y, T)
        cal_c.append(c2), cal_o.append(o2), feats.append(F)
    rc, ro, cc, co, ff = map(np.concatenate, (raw_c, raw_o, cal_c, cal_o, feats))
    out[f"{name} gerçek"] = C.summary(rc, ro)
    out[f"{name} gerçek + sıcaklık"] = {**C.summary(cc, co), "temperatures": temps}
    low = ff[cc < args.threshold]
    out[f"{name} gerçek + sıcaklık"]["low_confidence_features"] = dict(Counter(low.tolist()).most_common())

print(f"{'':28s} {'accuracy':>9s} {'mean conf':>10s} {'ECE':>6s} {'coverage@0.99':>13s} {'acc@0.99':>11s}")
for k, v in out.items():
    rc = next(x for x in v["risk_coverage"] if x["threshold"] == 0.99)
    print(f"{k:28s} {v['accuracy']:9.3f} {v['mean_confidence']:10.3f} {v['ece']:6.3f} {rc['coverage']:13.2f} "
          f"{(rc['accuracy_above'] or 0):11.3f}" + (f"  T={v['temperatures']}" if "temperatures" in v else ""))
print("\nE1-R low-confidence answers on real (with temperature, <%.2f):" % args.threshold,
      out["E1-R gerçek + sıcaklık"]["low_confidence_features"])
path = REPORTS / f"confidence_{args.encoder}.json"
path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("written:", path)
