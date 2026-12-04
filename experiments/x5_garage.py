"""X5: driver features on GARAGE scenes (real-photo twins) and real photos.

In the public data, env GARAGE occurs only in base sample_00000-00029: the synthetic twins of the 30 public real
photos (paired_syn). The hidden test very likely contains garage renders as well (the 30 withheld real scenes are
garage scenes). On the garage twins driver_phone is right only ~53% for v2/v3 (texting with the phone in the lap;
road-scene phone=YES is mostly phone at the ear).

This compares training recipes for the 5 driver heads with a 5-fold CV grouped by scene (a twin and its real photo
are always in the same fold, splits_v2 paired_folds):
  A0  train_syn + real x20                                   (v3 recipe, clean only)
  A   A0 + garage twins x1                                   (v5 recipe: paired_syn in training)
  B   A0 + garage twins x20
  C   routed: garage/real head trained on twins + real only (no road scenes)
Tests (all out of fold): garage twins, real photos, and val_syn (road scenes, never in training) to make sure the
road accuracy does not drop. Features: cached DINOv3-base 11-crop features (build_heads.features), C from v3.

Usage: .venv\\Scripts\\python.exe experiments\\x5_garage.py
Output: experiments/results/x5_garage.json + a printed table
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "submission_build"))
import build_heads as B  # noqa: E402  (sets sys.path for isu, x1, x2)
import numpy as np  # noqa: E402
from x1_real2sim import _fit_w  # noqa: E402

DRIVER = ["driver_gender", "driver_tshirt_color", "driver_emotion", "driver_phone", "driver_safety_belt"]
V3 = json.loads((HERE.parent / "submission" / "track_b_dinov3_aug" / "weights" / "heads.json").read_text())
CROPS = V3["crops"]
W_REAL = 20.0


def design(X, f):
    idx = [CROPS.index(c) for c in V3["features"][f]["crops"]]
    return X[:, idx].reshape(len(X), -1)


def main():
    scenes, splits, state = B.load_all(), B.S.load(), {}
    sets = {k: splits["sets"][k] for k in ("train_syn", "val_syn", "paired_syn", "real")}
    X = {k: B.features(scenes, ids, k, state) for k, ids in sets.items()}
    y = {k: {f: np.array([str(scenes[i].label[f]) for i in ids]) for f in DRIVER} for k, ids in sets.items()}
    stem = {k: [scenes[i].stem for i in ids] for k, ids in sets.items()}
    folds = [set(v) for v in splits["paired_folds"].values()]
    variants = ["A0", "A", "B", "C"]
    res = {v: {f: {"garage": 0, "real": 0, "val_syn": 0} for f in DRIVER} for v in variants}
    wrong = {v: [] for v in variants}
    t0 = time.time()
    for f in DRIVER:
        C = V3["features"][f]["C"]
        D = {k: design(X[k], f) for k in X}
        for v in variants:
            road_done = False
            for fold in folds:
                te_g = np.array([s in fold for s in stem["paired_syn"]])
                te_r = np.array([s in fold for s in stem["real"]])
                parts = [] if v == "C" else [(D["train_syn"], y["train_syn"][f], 1.0)]
                parts.append((D["real"][~te_r], y["real"][f][~te_r], W_REAL))
                if v in ("A", "B", "C"):
                    parts.append((D["paired_syn"][~te_g], y["paired_syn"][f][~te_g], {"A": 1.0, "B": W_REAL, "C": W_REAL}[v]))
                Xt = np.concatenate([p[0] for p in parts])
                yt = np.concatenate([p[1] for p in parts])
                wt = np.concatenate([np.full(len(p[1]), p[2]) for p in parts])
                if len(set(yt)) < 2:
                    pg, pr = np.full(te_g.sum(), yt[0]), np.full(te_r.sum(), yt[0])
                    clf = None
                else:
                    clf = _fit_w(Xt, yt, wt, C)
                    pg, pr = clf.predict(D["paired_syn"][te_g]), clf.predict(D["real"][te_r])
                res[v][f]["garage"] += int((pg == y["paired_syn"][f][te_g]).sum())
                res[v][f]["real"] += int((pr == y["real"][f][te_r]).sum())
                for i, p, t in zip(np.array(sets["paired_syn"])[te_g], pg, y["paired_syn"][f][te_g]):
                    if p != t:
                        wrong[v].append(f"{i} {f} pred {p} true {t}")
                for i, p, t in zip(np.array(sets["real"])[te_r], pr, y["real"][f][te_r]):
                    if p != t:
                        wrong[v].append(f"{i} {f} pred {p} true {t}")
                if not road_done and v != "C" and clf is not None:   # road check: one fold's model on val_syn
                    res[v][f]["val_syn"] = int((clf.predict(D["val_syn"]) == y["val_syn"][f]).sum())
                    road_done = True
            print(f"  {f:20s} {v:3s} garage {res[v][f]['garage']:2d}/30  real {res[v][f]['real']:2d}/30  "
                  f"val_syn {res[v][f]['val_syn']:3d}/146   ({time.time() - t0:.0f}s)", flush=True)
    print("\nerrors out of 30 per test set (garage twins | real photos | val_syn road scenes)")
    print(f"{'feature':22s}" + "".join(f"{v:>16s}" for v in variants))
    for f in DRIVER:
        print(f"{f:22s}" + "".join(f"{30 - res[v][f]['garage']:>5d} |{30 - res[v][f]['real']:>3d} |"
                                   f"{(146 - res[v][f]['val_syn']) if v != 'C' else '-':>3}" for v in variants))
    print(f"{'total':22s}" + "".join(f"{sum(30 - res[v][f]['garage'] for f in DRIVER):>5d} |"
                                     f"{sum(30 - res[v][f]['real'] for f in DRIVER):>3d} |"
                                     f"{sum(146 - res[v][f]['val_syn'] for f in DRIVER) if v != 'C' else '-':>3}"
                                     for v in variants))
    out = HERE / "results" / "x5_garage.json"
    out.write_text(json.dumps({"counts": res, "wrong": wrong}, indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
