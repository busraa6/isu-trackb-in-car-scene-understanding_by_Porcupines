"""G: 5-fold cross-validation of the exact v5 recipe on the shared folds (isu.cvfolds) + error analysis.

The v5 recipe per feature: StandardScaler + LogisticRegression on the concatenated features of that feature's
crops (mapping, classes and C read from the v5 heads.json), trained on clean + sensor_v1 synthetic scenes
(weight 1) and clean real photos (weight 20). In fold k it is trained on all scenes outside fold k and predicts
  syn_pool (train_syn + val_syn + extra), paired_syn and real of fold k (clean), and val_syn of fold k under
  the 14 perturbations of isu.robustness.
These out-of-fold (OOF) predictions are the v5 reference for the acceptance gate of the B experiment, which
uses the same folds. The fold heads are exported in the v5 format, so B can start from them.

Inputs: the feature files of scripts/extract_crops14.py (clean, sensor_v1, pert__*).
Outputs (<out>):
  folds/fold<k>.npz, folds/heads_fold<k>.npz + .json   per-fold predictions and heads (resumable per fold)
  g_oof.csv.gz      one row per (scene, condition, feature): label, p(class 1), prediction
  g_errors.csv      the wrong rows with scene metadata (environment, passengers, head angle, lights, ...)
  g_summary.json    accuracy / errors per set and feature, perturbation table, error breakdowns
C is taken from the v5 heads (it was selected on train_syn before; the grid has 3 values), not re-selected per fold.

Usage: python scripts/run_g_cv.py --features cache/g/features --out cache/g [--jobs 4]
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.crops14 import ALL14, LAYOUT  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, SCORED_FEATURES, comparable_features, normalize  # noqa: E402

REAL_WEIGHT = 20.0
SEAT_OF = {"driver": "driver", "passenger_codriver": "codriver", "codriver": "codriver",
           "passenger_rear_left": "rear_left", "passenger_rear_seat_left": "rear_left",
           "passenger_rear_right": "rear_right", "passenger_rear_seat_right": "rear_right"}
HEAD_ANGLE = {"codriver": "passenger_codriver_head_angle", "rear_left": "passenger_rear_left_head_angle",
              "rear_right": "passenger_rear_right_head_angle"}


def seat_of(feature):
    for prefix, seat in sorted(SEAT_OF.items(), key=lambda kv: -len(kv[0])):
        if feature.startswith(prefix):
            return seat
    return "objects"


def load_feats(fdir):
    F = {}
    for p in sorted(fdir.glob("*.npz")):
        if p.name.endswith(".partial.npz"):
            continue
        z = np.load(p)
        F[p.stem] = (list(z["ids"]), z["feats"])
    assert "clean" in F and "sensor_v1" in F, f"clean/sensor_v1 features missing in {fdir}"
    return F


def fit_predict(feature, X_tr, y_tr, w_tr, C, tests):
    """One v5 head (same pipeline as experiments/x1_real2sim._fit_w) -> (p(class 1) per test, exported arrays)."""
    classes = LAYOUT["features"][feature]["classes"]
    if len(set(y_tr)) < 2:                         # only in tiny dry runs: constant head
        p = float(len(y_tr) > 0 and y_tr[0] == classes[1])
        d = X_tr.shape[1]
        arrays = {"mean": np.zeros(d, np.float32), "scale": np.ones(d, np.float32), "coef": np.zeros((1, d), np.float32),
                  "intercept": np.array([10.0 if p else -10.0], np.float32)}
        return feature, classes, {k: np.full(len(X), p, np.float32) for k, X in tests.items()}, arrays
    clf =make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, random_state=2026))
    clf.fit(X_tr, y_tr, logisticregression__sample_weight=w_tr)
    sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    probs = {k: clf.predict_proba(X)[:, 1].astype(np.float32) if len(X) else np.zeros(0, np.float32)
             for k, X in tests.items()}
    arrays = {"mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32),
              "coef": lr.coef_.astype(np.float32), "intercept": lr.intercept_.astype(np.float32)}
    return feature, [str(c) for c in lr.classes_], probs, arrays


def rows_of(ids, feats, idx):
    return feats[[idx[i] for i in ids]]


def run_fold(k, F, scenes, fold_of, sets, out, n_jobs):
    path = out / "folds" / f"fold{k}.npz"
    if path.exists():
        print(f"fold {k}: cached", flush=True)
        return
    t = time.time()
    clean_ids, clean = F["clean"]
    aug_ids, aug = F["sensor_v1"]
    ci, ai = {i: n for n, i in enumerate(clean_ids)}, {i: n for n, i in enumerate(aug_ids)}
    syn_tr = [i for i in sets["syn_pool"] + sets["paired_syn"] if i in ci and fold_of[i] != k]
    real_tr = [i for i in sets["real"] if i in ci and fold_of[i] != k]
    tests = {s: [i for i in sets[s] if i in ci and fold_of[i] == k] for s in ("syn_pool", "paired_syn", "real")}
    test_X = {s: rows_of(ids, clean, ci) for s, ids in tests.items()}
    pert_names = [n for n in F if n.startswith("pert__")]
    for n in pert_names:
        pids, pf = F[n]
        pidx = {i: j for j, i in enumerate(pids)}
        tests[n] = [i for i in pids if fold_of[i] == k]
        test_X[n] = rows_of(tests[n], pf, pidx)
    tr_ids = syn_tr + syn_tr + real_tr
    X_all = np.concatenate([rows_of(syn_tr, clean, ci), rows_of(syn_tr, aug, ai), rows_of(real_tr, clean, ci)])
    w_all = np.concatenate([np.ones(2 * len(syn_tr)), np.full(len(real_tr), REAL_WEIGHT)])
    exp_tr = [comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES) for i in tr_ids]

    def job(f):
        h = LAYOUT["features"][f]
        idx = [ALL14.index(c) for c in h["crops"]]
        m = np.array([f in e for e in exp_tr])
        y = np.array([normalize(e[f]) for e, mm in zip(exp_tr, m) if mm])
        X = X_all[m][:, idx].reshape(int(m.sum()), len(idx) * X_all.shape[-1]).astype(np.float32)
        te = {s: Xs[:, idx].reshape(len(Xs), len(idx) * Xs.shape[-1]).astype(np.float32) for s, Xs in test_X.items()}
        return delayed(fit_predict)(f, X, y, w_all[m], h["C"], te)

    res = Parallel(n_jobs=n_jobs, verbose=0)(job(f) for f in SCORED_FEATURES if "constant" not in LAYOUT["features"][f])
    save, heads_meta, heads_arr = {}, {}, {}
    for f, classes, probs, arrays in res:
        assert classes == LAYOUT["features"][f]["classes"], (f, classes)
        for s, p in probs.items():
            save[f"{s}|{f}"] = p
        heads_meta[f] = {"crops": LAYOUT["features"][f]["crops"], "C": LAYOUT["features"][f]["C"], "classes": classes}
        heads_arr.update({f"{f}/{a}": v for a, v in arrays.items()})
    for s, ids in tests.items():
        save[f"ids|{s}"] = np.array(ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"crops": ALL14, "boxes": {k_: list(v) for k_, v in LAYOUT["boxes"].items()},
            "driver_boxes": {k_: list(v) for k_, v in LAYOUT["driver_boxes"].items()}, "features": heads_meta,
            "train": {"fold": k, "recipe": "v5", "syn_scenes": len(syn_tr), "real": len(real_tr), "real_weight": REAL_WEIGHT}}
    np.savez(path.parent / f"heads_fold{k}.npz", **heads_arr)
    (path.parent / f"heads_fold{k}.json").write_text(json.dumps(meta, indent=1))
    np.savez(path, **save)
    print(f"fold {k}: {len(syn_tr)} syn x2 + {len(real_tr)} real x{REAL_WEIGHT:g}, "
          f"test syn {len(tests['syn_pool'])} / real {len(tests['real'])}; {time.time() - t:.0f}s", flush=True)


def oof_table(out, scenes, fold_of, sets):
    rows = []
    set_of = {i: s for s in ("train_syn", "val_syn", "extra", "paired_syn", "real") for i in sets[s]}
    for k in range(CV.N_FOLDS):
        z = np.load(out / "folds" / f"fold{k}.npz")
        conds = [key[4:] for key in z.files if key.startswith("ids|")]
        for c in conds:
            ids = list(z[f"ids|{c}"])
            for f in SCORED_FEATURES:
                h = LAYOUT["features"][f]
                if "constant" in h:
                    continue
                p = z[f"{c}|{f}"]
                for i, pi in zip(ids, p):
                    lab = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES).get(f)
                    if lab is None:
                        continue
                    rows.append((i, set_of[i], "clean" if not c.startswith("pert__") else c[6:], k, f,
                                 normalize(lab), float(pi), h["classes"][int(pi > 0.5)]))
    df = pd.DataFrame(rows, columns=["scene_id", "set", "condition", "fold", "feature", "label", "p1", "pred"])
    df["correct"] = df["label"] == df["pred"]
    return df


def scene_meta(scenes, i, feature):
    lab = scenes[i].label
    seat = seat_of(feature)
    n_pass = sum(lab.get(k) == "YES" for k in ("passenger_codriver", "passenger_rear_seat_left", "passenger_rear_seat_right"))
    ang = lab.get(HEAD_ANGLE.get(seat, ""), None)
    return {"env": lab.get("env"), "n_passengers": n_pass, "seat": seat,
            "head_angle": ang, "driver_height_m": lab.get("driver_height_m"),
            "lights_on": sum(float(lab.get(k) or 0) > 0 for k in ("light_front", "light_back_left", "light_back_right")),
            "env_strength": lab.get("env_strength"), "exposure": lab.get("exposure_compensation"),
            "baby_seat": lab.get("baby_seat"), "suitcase": lab.get("suitcase")}


def summarize(df, scenes, out):
    clean = df[df["condition"] == "clean"]
    s = {"sets": {}, "per_feature_errors": {}, "perturbations_val_syn": {}, "breakdown_syn_pool": {}}
    groups = {"syn_pool": clean[clean["set"].isin(["train_syn", "val_syn", "extra"])],
              "val_syn": clean[clean["set"] == "val_syn"], "paired_syn": clean[clean["set"] == "paired_syn"],
              "real": clean[clean["set"] == "real"]}
    for name, g in groups.items():
        exact = g.groupby("scene_id")["correct"].all()
        s["sets"][name] = {"answers": int(len(g)), "errors": int((~g["correct"]).sum()),
                           "accuracy": float(g["correct"].mean()) if len(g) else None,
                           "scenes": int(exact.size), "exact_match": float(exact.mean()) if exact.size else None}
        e = g[~g["correct"]].groupby("feature").size().sort_values(ascending=False)
        s["per_feature_errors"][name] = {k: int(v) for k, v in e.items()}
    pert = df[(df["condition"] != "clean") & (df["set"] == "val_syn")]
    for c, g in pert.groupby("condition"):
        s["perturbations_val_syn"][c] = float(g["correct"].mean())
    if s["perturbations_val_syn"]:
        s["perturbations_val_syn"]["mean"] = float(np.mean(list(s["perturbations_val_syn"].values())))
    # error breakdown on the synthetic pool (rates per answer)
    g = groups["syn_pool"].copy()
    meta = pd.DataFrame([scene_meta(scenes, i, f) for i, f in zip(g["scene_id"], g["feature"])], index=g.index)
    g = pd.concat([g, meta], axis=1)
    g["head_angle_bin"] = pd.cut(pd.to_numeric(g["head_angle"], errors="coerce"), [-90, -30, -10, 10, 30, 90])
    for col in ("env", "n_passengers", "seat", "lights_on", "head_angle_bin", "exposure"):
        t = g.groupby(col, observed=True)["correct"].agg(["size", "sum"])
        s["breakdown_syn_pool"][col] = {str(k): {"answers": int(r["size"]), "errors": int(r["size"] - r["sum"])}
                                        for k, r in t.iterrows()}
    margin = (g["p1"] - 0.5).abs()
    s["syn_pool_margin"] = {"errors_with_margin_lt_0.25": int(((~g["correct"]) & (margin < 0.25)).sum()),
                            "errors_with_margin_ge_0.45": int(((~g["correct"]) & (margin >= 0.45)).sum()),
                            "correct_with_margin_lt_0.25": int((g["correct"] & (margin < 0.25)).sum())}
    err = df[~df["correct"]].copy()
    if len(err):
        m = pd.DataFrame([scene_meta(scenes, i, f) for i, f in zip(err["scene_id"], err["feature"])], index=err.index)
        err = pd.concat([err, m], axis=1)
    err.to_csv(out / "g_errors.csv", index=False)
    (out / "g_summary.json").write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", type=Path, default=ROOT / "cache" / "g" / "features")
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "g")
    ap.add_argument("--jobs", type=int, default=4, help="parallel feature fits")
    args = ap.parse_args()
    scenes = CV.load_scenes()
    sets, fold_of = CV.sets_and_folds(scenes)
    F = load_feats(args.features)
    print(f"features: {', '.join(f'{k} {len(v[0])}' for k, v in F.items())}", flush=True)
    for k in range(CV.N_FOLDS):
        run_fold(k, F, scenes, fold_of, sets, args.out, args.jobs)
    df = oof_table(args.out, scenes, fold_of, sets)
    df.to_csv(args.out / "g_oof.csv.gz", index=False)
    s = summarize(df, scenes, args.out)
    print(json.dumps({"sets": s["sets"], "perturbation_mean": s["perturbations_val_syn"].get("mean"),
                      "top_errors": {k: dict(list(v.items())[:6]) for k, v in s["per_feature_errors"].items()}},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
