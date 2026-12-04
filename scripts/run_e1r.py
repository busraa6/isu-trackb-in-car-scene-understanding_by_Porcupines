"""E1-R: domain adaptation with the 30 real photos, 5-fold grouped CV (CPU).

In each fold the adaptation is built only from the real photos of the other 4 folds (and their synthetic twins)
and measured on the 6 held-out scenes; the out-of-fold (OOF) predictions are pooled and reported as real accuracy.
The synthetic val_syn predictions are the same as E1 (adaptation is applied only to real-domain inputs), except for
reweight: there the synthetic predictions come from a model retrained with all 30 real photos.

Usage: OMP_NUM_THREADS=4 .venv/bin/python scripts/run_e1r.py [--encoder dinov2_small]
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from isu import adapt as A  # noqa: E402
from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import load_features  # noqa: E402
from isu.probe import LinearProbe  # noqa: E402
from isu.rules import RuleLayer  # noqa: E402
from isu.runner import EXPERIMENTS_DIR, evaluate_and_record  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dinov2_small")
ap.add_argument("--weight", type=float, default=20.0, help="reweight: sample weight of the real photos")
args = ap.parse_args()

scenes = load_all()
splits = S.load()
ids_tr, X_tr, crops = load_features(args.encoder, "train_syn")
ids_v, X_v, _ = load_features(args.encoder, "val_syn")
ids_r, X_r, _ = load_features(args.encoder, "real")
ids_p, X_p, _ = load_features(args.encoder, "paired_syn")
assert [i.removesuffix("_sim") for i in ids_p] == ids_r
lab_tr = [scenes[i].label for i in ids_tr]
with contextlib.redirect_stdout(io.StringIO()):
    probe = LinearProbe("mapped").fit(X_tr, crops, lab_tr)
rules = RuleLayer.from_labels(lab_tr)
syn_preds, _ = probe.predict(X_v, ids_v)
row = {i: k for k, i in enumerate(ids_r)}

methods = ["none", "real_prior", "shift_unpaired", "shift_paired", "coral_paired", "calibrate",
           "shift_paired+calibrate", f"reweight_w{args.weight:g}"]
oof = {m: {} for m in methods}
biases = {"calibrate": [], "shift_paired+calibrate": []}
for k, stems in splits["paired_folds"].items():
    tr = [row[s] for kk, v in splits["paired_folds"].items() if kk != k for s in v]
    te = [row[s] for s in stems]
    te_ids = [ids_r[j] for j in te]
    lab_rtr = [scenes[ids_r[j]].label for j in tr]
    Xr_tr, Xr_te, Xs_tr = X_r[tr], X_r[te], X_p[tr]

    oof["none"].update(probe.predict(Xr_te, te_ids)[0])
    prior = A.real_prior(lab_rtr)
    oof["real_prior"].update({i: dict(prior) for i in te_ids})
    oof["shift_unpaired"].update(probe.predict(Xr_te + A.shift_unpaired(Xr_tr, X_tr), te_ids)[0])
    d = A.shift_paired(Xr_tr, Xs_tr)
    oof["shift_paired"].update(probe.predict(Xr_te + d, te_ids)[0])
    oof["coral_paired"].update(probe.predict(A.coral_paired(Xr_tr, Xs_tr)(Xr_te), te_ids)[0])
    b = A.fit_bias(probe, Xr_tr, lab_rtr)
    biases["calibrate"].append(b)
    oof["calibrate"].update(A.predict_with_bias(probe, Xr_te, te_ids, b)[0])
    b2 = A.fit_bias(probe, Xr_tr + d, lab_rtr)
    biases["shift_paired+calibrate"].append(b2)
    oof["shift_paired+calibrate"].update(A.predict_with_bias(probe, Xr_te + d, te_ids, b2)[0])
    rw = A.refit_weighted(probe, X_tr, lab_tr, Xr_tr, lab_rtr, args.weight)
    oof[methods[-1]].update(rw.predict(Xr_te, te_ids)[0])
    print(f"fold {k} done", flush=True)

# synthetic effect of reweight: model trained with all 30 real photos
rw_all = A.refit_weighted(probe, X_tr, lab_tr, X_r, [scenes[i].label for i in ids_r], args.weight)
rw_syn = rw_all.predict(X_v, ids_v)[0]

print(f"\n{'method':28s} {'real OOF':>11s} {'+rules':>10s} {'synthetic':>9s} {'est. test':>13s}")
summary = {}
for m in methods:
    preds = {**(rw_syn if m.startswith("reweight") else syn_preds), **oof[m]}
    ids = ids_v + ids_r
    out = evaluate_and_record(f"E1R_{args.encoder}", f"E1 + {m} (5-fold CV)", preds, scenes, ids,
                              f"val_syn+real_cv5__{m}", None, rules,
                              {"encoder": args.encoder, "method": m, "cv": "paired_folds 5 kat",
                               "weight": args.weight if m.startswith("reweight") else None},
                              notes="real accuracy out-of-fold (OOF); synthetic same as E1 (except reweight)")
    s_raw, s_rul = out["raw"][1], out["rules"][1]
    summary[m] = {"real": s_raw["real"]["accuracy"], "real_rules": s_rul["real"]["accuracy"],
                  "syn": s_raw["synthetic"]["accuracy"], "est": s_raw["estimated_test_accuracy"],
                  "per_feature_real": {f: v["accuracy_real"] for f, v in s_raw["per_feature"].items()
                                       if v["accuracy_real"] is not None}}
    print(f"{m:28s} {summary[m]['real']:>11.4f} {summary[m]['real_rules']:>10.4f} {summary[m]['syn']:>9.4f} "
          f"{summary[m]['est']:>13.4f}")
out_dir = EXPERIMENTS_DIR / f"E1R_{args.encoder}"
(out_dir / "summary.json").write_text(json.dumps({"summary": summary, "biases": biases}, indent=1))
print("\nwritten:", out_dir / "summary.json")
