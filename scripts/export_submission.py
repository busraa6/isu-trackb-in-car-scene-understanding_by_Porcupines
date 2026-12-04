"""Trains the final probe for the submission and exports it to submission/track_b/weights/ (no pickle, numpy only).

Final model: train_syn + (if given) an augmented copy + the 30 real photos (weight 20); C values from the clean probe selection.
Exported: per-feature classes, the crops used, StandardScaler (mean, scale), logistic regression
(coef, intercept); config.json: encoder (repo + full commit), crop boxes, input sizes, normalisation.
Also verifies that numpy inference with the exported weights gives the same answers as the sklearn model.

Usage: OMP_NUM_THREADS=4 .venv/bin/python scripts/export_submission.py [--encoder dinov2_small] [--augment sensor_v1]
"""
import argparse
import contextlib
import io
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

from isu import adapt as A  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import ENCODERS, load_features  # noqa: E402
from isu.official import ROOT, SCORED_FEATURES  # noqa: E402
from isu.probe import FEATURE_CROPS, LinearProbe  # noqa: E402
from isu.rois import CROPS, crop_boxes, load_rois  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dinov2_small")
ap.add_argument("--augment", default="sensor_v1", help="'' for no augmentation")
ap.add_argument("--weight", type=float, default=20.0)
ap.add_argument("--out", default=str(ROOT / "submission" / "track_b"))
args = ap.parse_args()

scenes = load_all()
ids_tr, X_tr, crops = load_features(args.encoder, "train_syn")
ids_r, X_r, _ = load_features(args.encoder, "real")
lab_tr = [scenes[i].label for i in ids_tr]
lab_r = [scenes[i].label for i in ids_r]
with contextlib.redirect_stdout(io.StringIO()):
    probe = LinearProbe("mapped").fit(X_tr, crops, lab_tr)
X_syn, l_syn = X_tr, lab_tr
if args.augment:
    ids_a, X_a, _ = load_features(args.encoder, f"train_syn__{args.augment}")
    assert ids_a == ids_tr
    X_syn, l_syn = np.concatenate([X_tr, X_a]), lab_tr + lab_tr
final = A.refit_weighted(probe, X_syn, l_syn, X_r, lab_r, args.weight)

out = Path(args.out)
(out / "weights").mkdir(parents=True, exist_ok=True)
arrays, features = {}, {}
for f in SCORED_FEATURES:
    if f in final.constant:
        features[f] = {"constant": final.constant[f]}
        continue
    scaler, lr = final.models[f].named_steps["standardscaler"], final.models[f].named_steps["logisticregression"]
    assert len(lr.classes_) == 2, f
    features[f] = {"classes": [str(c) for c in lr.classes_], "crops": FEATURE_CROPS[f]}
    arrays[f"{f}__mean"] = scaler.mean_.astype(np.float32)
    arrays[f"{f}__scale"] = scaler.scale_.astype(np.float32)
    arrays[f"{f}__coef"] = lr.coef_[0].astype(np.float32)
    arrays[f"{f}__intercept"] = np.array(lr.intercept_, dtype=np.float32)
np.savez_compressed(out / "weights" / "probe.npz", **arrays)

repo, rev, kind = ENCODERS[args.encoder]
full_rev = HfApi().model_info(repo, revision=rev).sha
config = {
    "created": date.today().isoformat(), "encoder": {"name": args.encoder, "repo": repo, "revision": full_rev,
                                                     "kind": kind},
    "crop_order": list(CROPS), "crop_boxes_960x540": crop_boxes(load_rois()),
    "train": {"syn": len(ids_tr), "augment": args.augment or None, "real": len(ids_r), "real_weight": args.weight,
              "splits": "reports/splits_v2.json"},
    "features": features,
}
(out / "weights" / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False))

# Check: numpy inference == sklearn prediction (real photos and the first 200 training images)
for X, ids in ((X_r, ids_r), (X_tr[:200], ids_tr[:200])):
    ref, _ = final.predict(X, ids)
    for f, spec in features.items():
        if "constant" in spec:
            continue
        idx = [list(CROPS).index(c) for c in spec["crops"]]
        x = X[:, idx].reshape(len(X), -1)
        z = ((x - arrays[f"{f}__mean"]) / arrays[f"{f}__scale"]) @ arrays[f"{f}__coef"] + arrays[f"{f}__intercept"][0]
        mine = [spec["classes"][int(v > 0)] for v in z]
        assert mine == [ref[i][f] for i in ids], f
size = sum((out / "weights" / n).stat().st_size for n in ("probe.npz", "config.json"))
print(f"exported: {out / 'weights'} ({size / 1e6:.1f} MB), encoder {repo}@{full_rev[:7]}, "
      f"{len(features)} features; numpy == sklearn verified")
