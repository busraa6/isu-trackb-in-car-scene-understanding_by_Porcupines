"""X4 evaluation (called from x4_yolo.py --eval). driver_phone only; every other feature is the X3 result.

Variants for driver_phone on the 30 real photos (E1-R = real x20 in training, 5-fold grouped CV):
  probe        X3 model (DINOv3-base + driver crops 224), driver_phone crops only
  yolo@t       zero-shot: YES if a "cell phone" box (conf >= t) has its centre in the driver area
  probe OR yolo@0.25  probe says YES, or YOLO sees a phone with the default-like threshold 0.25
  probe+yolo   YOLO scores (max phone conf: driver area / ear / lap) appended to the probe input
"""
import json

import numpy as np

import isu.probe as P
from isu.official import DEFAULT_IGNORED_FEATURES, comparable_features, normalize
from x1_real2sim import _fit_w, fold_masks
from x2_encoders import CACHE as X2CACHE, CROPS, OUT
from x3_driver_crops import BOXES, MAPS, SETS
from x4_yolo import DRIVER_AREA, KEEP, load_dets, max_conf

PHONE = 67
F = "driver_phone"
EAR = (580, 120, 820, 330)
LAP = BOXES["lap"]


def yolo_feats(dets, ids):
    return np.array([[max_conf(dets[i], PHONE, a) for a in (DRIVER_AREA, EAR, LAP)] for i in ids])


def run(args, scenes, splits, sets):
    real = sets["real"]
    dets = {s: load_dets(args.model, args.imgsz, s) for s in sets}
    res = {"model": args.model, "imgsz": args.imgsz}

    # ---- a) zero-shot detection quality per set
    for s in ("real", "paired_syn", "val_syn", "train"):
        ids = [i for i in sets[s] if comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES).get(F) is not None]
        y = np.array([normalize(scenes[i].label[F]) == "YES" for i in ids])
        conf = yolo_feats(dets[s], ids)[:, 0]
        res[f"zeroshot_{s}"] = {f"t{t}": {"acc": float(((conf >= t) == y).mean()),
                                          "recall": float((conf[y] >= t).mean()) if y.any() else None,
                                          "false_pos": float((conf[~y] >= t).mean()) if (~y).any() else None}
                                for t in (0.1, 0.25, 0.5)}
        res[f"zeroshot_{s}"]["n"], res[f"zeroshot_{s}"]["n_yes"] = len(ids), int(y.sum())
    # other classes on real: how often does YOLO see a person in the (always empty) rear seats?
    res["real_rear_person_rate"] = float(np.mean([any(d[0] == 0 and d[1] >= 0.25 and d[3] < 300 and 300 < (d[2] + d[4]) / 2 < 620
                                                     for d in dets["real"][i]) for i in real]))

    # ---- b) combined with the X3 probe, E1-R CV on real
    for f, cs in MAPS.items():
        P.FEATURE_CROPS[f] = cs
    crops = list(CROPS) + list(BOXES)

    def feats(s):
        base = np.load(X2CACHE / "dinov3_b16" / f"{SETS[s]}.npz")["feats"].astype(np.float32)
        extra = np.load(X2CACHE / "x3" / "dinov3_b16_224" / f"{SETS[s]}.npz")["feats"].astype(np.float32)
        return P.design(np.concatenate([base, extra], 1), crops, F, "mapped")

    Xtr, Xr = feats("train"), feats("real")
    Ytr, Yr = yolo_feats(dets["train"], sets["train"]), yolo_feats(dets["real"], real)
    ytr = np.array([normalize(scenes[i].label[F]) for i in sets["train"]])
    yr = np.array([normalize(scenes[i].label[F]) for i in real])
    C = 0.01  # what the X3 probe chose for driver_phone (both crop sizes, see x3.log)
    preds = {k: np.empty(len(real), dtype=object) for k in ("probe", "probe+yolo")}
    probe_yes = np.zeros(len(real), bool)
    for k, test in fold_masks(splits, real):
        w = np.concatenate([np.ones(len(ytr)), np.full((~test).sum(), 20)])
        for name, A, B in (("probe", Xtr, Xr), ("probe+yolo", np.hstack([Xtr, Ytr]), np.hstack([Xr, Yr]))):
            clf = _fit_w(np.concatenate([A, B[~test]]), np.concatenate([ytr, yr[~test]]), w, C)
            preds[name][test] = clf.predict(B[test])
    probe_yes = preds["probe"] == "YES"
    preds["yolo@0.25"] = np.where(Yr[:, 0] >= 0.25, "YES", "NO")
    preds["probe OR yolo@0.25"] = np.where(probe_yes | (Yr[:, 0] >= 0.25), "YES", "NO")
    res["e1r_driver_phone"] = {k: float((v == yr).mean()) for k, v in preds.items()}
    res["per_image"] = {i: {"label": str(l), "yolo_conf_driver": float(c), **{k: str(v[j]) for k, v in preds.items()}}
                        for j, (i, l, c) in enumerate(zip(real, yr, Yr[:, 0]))}
    (OUT / "x4_yolo.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if k != "per_image":
            print(k, json.dumps(v))
    print("wrong somewhere:")
    for i, r in res["per_image"].items():
        if len({r[k] for k in preds} | {r["label"]}) > 1:
            print(" ", i, r)
