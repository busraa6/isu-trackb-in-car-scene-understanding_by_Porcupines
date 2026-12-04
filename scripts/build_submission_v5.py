"""Build submission v5 for ISU-Challenge Track B.

v5 = v3 + passenger face crops (from v4) + extra synthetic data (from v4), where
  v3 = frozen DINOv3-base (ViT-B/16) features of 8 seat crops + 3 driver detail crops (face, torso, lap),
       one logistic-regression head per feature, sensor augmentation (sensor_v1), real photos weighted x20.

Crop order must match `features()` of the v3/v5 system.py (DINOv3 pipeline, experiments/submission_build) exactly:
  full, 7 seat crops (heads.json "boxes"), rr_face, rl_face, cd_face ("boxes"), face, torso, lap ("driver_boxes";
  taken from the original resolution of a real photo). Passenger faces are cut from the 960x540 image.
All 14 crops are extracted in a single pass, so an augmentation (SensorAugment) is applied identically to all of them.

Steps (flags):
  --download-extras  download extended 4030-4059 (= current HF sample_00030-00059, ordinary synthetic records)
                     and extended 0030-0039 (re-renders of the same scenes)
  --gate             acceptance gate before submitting:
                       A) passenger features, 5-fold synthetic CV (train_syn + val_syn): v3 crops vs + passenger faces
                       B) H5 (v5 recipe without val_syn/paired_syn) vs the submitted v3 heads on clean val_syn,
                          paired_syn and val_syn under 14 perturbations
                     Written to reports/v5_gate.json; the result is FAIL if any criterion is not met.
  --final            final v5 heads (train_syn + val_syn + paired_syn + extra data; clean + augmented; real x20)
                     -> <out>/weights/heads.npz + heads.json (format read by system.py)
  --live N           run <out>/system.py on N val_syn + 30 real images and compare with the cached features
                     (feature difference, answer agreement, seconds per image)
  --quick            dry run on a CPU: small subsets, separate cache

Every step is cached and resumable: rerunning the same command continues where an interrupted run stopped.

Usage (GPU, e.g. Colab): python -u scripts/build_submission_v5.py --download-extras --gate --final --live 20
"""
import argparse
import contextlib
import io
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("ISU_FP32", "1")          # x2_encoders.Encoder in fp32, the precision of system.py
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "experiments" / "submission_build")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from x2_encoders import Encoder  # noqa: E402  (also puts src/ on sys.path)
from x3_driver_crops import BOXES as DRIVER_BOXES, MAPS as DRIVER_MAPS  # noqa: E402
from x1_real2sim import _fit_w  # noqa: E402
import build_heads as BH  # noqa: E402
import isu.probe as P  # noqa: E402
from isu import splits as S  # noqa: E402
from isu.data import Scene, load_all, stem_of  # noqa: E402
from isu.official import (DEFAULT_IGNORED_FEATURES, EXT_DIR, SCORED_FEATURES, comparable_features,  # noqa: E402
                          load_dataset, normalize)
from isu.robustness import SensorAugment, all_perturbations  # noqa: E402
from isu.rois import CROPS, H, W, crop_boxes, load_rois  # noqa: E402

ENC = "dinov3_b16"
PFACES = {"rr_face": (310, 65, 440, 195), "rl_face": (515, 65, 625, 175), "cd_face": (170, 110, 350, 290)}
PFACE_FEATURES = {
    "rr_face": [f"passenger_rear_right_{f}" for f in ("emotion", "gender", "safety_belt", "tshirt_color")],
    "rl_face": [f"passenger_rear_left_{f}" for f in ("emotion", "gender", "safety_belt", "tshirt_color")],
    "cd_face": ["passenger_codriver_emotion", "passenger_codriver_gender"],
}
PASSENGER = [f for fs in PFACE_FEATURES.values() for f in fs]
SEAT = [n for n in CROPS if n != "full"]
ALL14 = ["full"] + SEAT + list(PFACES) + list(DRIVER_BOXES)
EXTRA_IDS = [f"sample_{i:04d}_sim" for i in range(4030, 4060)] + [f"sample_{i:04d}_sim" for i in range(30, 40)]
REAL_WEIGHT = 20.0
SEED = 2026
CHECKPOINT_EVERY = 400                           # images between partial saves of a feature set
V3_DIR = ROOT / "submission" / "track_b_dinov3_aug" / "weights"
ORIG_MAPS = {k: list(v) for k, v in P.FEATURE_CROPS.items()}
SEAT_BOXES = {k: tuple(v) for k, v in crop_boxes(load_rois()).items()}   # identical to "boxes" in the v3 heads.json


def set_maps(faces):
    """Feature -> crops mapping of v3 (driver detail crops), optionally + passenger faces. Edits P.FEATURE_CROPS."""
    P.FEATURE_CROPS.clear()
    P.FEATURE_CROPS.update({k: list(v) for k, v in ORIG_MAPS.items()})
    P.FEATURE_CROPS.update({k: list(v) for k, v in DRIVER_MAPS.items()})
    if faces:
        for crop, feats in PFACE_FEATURES.items():
            for f in feats:
                P.FEATURE_CROPS[f] = P.FEATURE_CROPS[f] + [crop]


# ---------------------------------------------------------------- features
STATE = {}


def encoder():
    if "enc" not in STATE:
        STATE["enc"] = Encoder(ENC)
    return STATE["enc"]


def crops14(enc, image, transform=None):
    """Same preprocessing as system.py features(); `transform` acts on the 960x540 image (synthetic only)."""
    image = image.convert("RGB")
    small = image if image.size == (W, H) else image.resize((W, H), Image.BICUBIC)
    if transform is not None:
        small = transform(small)
        image = small
    s = image.size[0] / W
    rest = [enc.tensor(small.crop(SEAT_BOXES[n]), (224, 224)) for n in SEAT]
    rest += [enc.tensor(small.crop(b), (224, 224)) for b in PFACES.values()]
    rest += [enc.tensor(image.crop(tuple(round(v * s) for v in b)), (224, 224)) for b in DRIVER_BOXES.values()]
    return enc.tensor(small, enc.full_size), rest


def cache_dir(quick):
    return ROOT / "cache" / ("v5_quick" if quick else "v5") / ENC


def _rng_of(transform):
    """The numpy Generator of a stateful transform (SensorAugment), or None for stateless ones."""
    return getattr(transform, "rng", None)


def extract(scenes, ids, name, quick, transform=None, batch=16):
    """Features [N, 14, d] in ALL14 order, cached; resumable after an interruption.

    `transform` is called once per image, in `ids` order. A partial file is written every CHECKPOINT_EVERY
    images together with the random-generator state of a stateful transform, so a resumed run produces exactly
    the same augmented images as an uninterrupted one.
    """
    path = cache_dir(quick) / f"{name}.npz"
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids), f"{path}: cached ids differ"
        return z["feats"].astype(np.float32)
    part = path.with_suffix(".partial.npz")
    out, start = [], 0
    if part.exists():
        z = np.load(part, allow_pickle=False)
        assert list(z["ids"]) == list(ids), f"{part}: cached ids differ"
        out, start = [z["feats"]], int(z["done"])
        rng = _rng_of(transform)
        if rng is not None:
            rng.bit_generator.state = json.loads(str(z["rng_state"]))
        print(f"    {name}: resuming at {start}/{len(ids)}", flush=True)
    enc, t0, since_save = encoder(), time.time(), 0
    for b in range(start, len(ids), batch):
        fulls, rests = zip(*(crops14(enc, Image.open(scenes[i].image_path), transform) for i in ids[b:b + batch]))
        f = enc.embed(torch.stack(fulls))
        r = enc.embed(torch.stack([t for rs in rests for t in rs])).view(len(fulls), len(ALL14) - 1, -1)
        out.append(torch.cat([f[:, None], r], 1).numpy().astype(np.float16))
        done, since_save = min(b + batch, len(ids)), since_save + len(fulls)
        if since_save >= CHECKPOINT_EVERY and done < len(ids):
            rng = _rng_of(transform)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = part.with_name(part.name + ".tmp.npz")
            np.savez(tmp, ids=np.array(ids), feats=np.concatenate(out), done=done,
                     rng_state=json.dumps(rng.bit_generator.state) if rng is not None else "")
            tmp.replace(part)                      # atomic: an interruption never leaves a broken checkpoint
            since_save = 0
        if ((b - start) // batch) % 50 == 0 or done == len(ids):
            print(f"    {name}: {done}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), feats=X)
    part.unlink(missing_ok=True)
    return X.astype(np.float32)                    # same float16-rounded values as a later cache read


# ---------------------------------------------------------------- data
def download_extras():
    from huggingface_hub import hf_hub_download
    for sid in EXTRA_IDS:
        stem = stem_of(sid)
        for rel in (f"images/{stem}_sim.png", f"labels/{stem}.json"):
            if not (EXT_DIR / rel).exists():
                hf_hub_download("ISU-Test/isu-challenge-dataset", rel, repo_type="dataset", revision="extended",
                                local_dir=EXT_DIR)
    print(f"extra data: {len(EXTRA_IDS)} scenes in {EXT_DIR}", flush=True)


def load_scenes():
    """All usable scenes (isu.data.load_all) + the extra synthetic scenes that load_all excludes by default."""
    scenes = load_all()
    ext = {sid: (p, lab) for sid, p, lab in load_dataset(EXT_DIR, "synthetic")}
    for sid in EXTRA_IDS:
        p, lab = ext[sid]
        scenes[sid] = Scene(sid, stem_of(sid), "extended", "synthetic", Path(p), lab)
    return scenes


def id_sets(quick):
    sp = S.load()
    sets = {k: list(sp["sets"][k]) for k in ("train_syn", "val_syn", "real", "paired_syn")}
    sets["extra"] = list(EXTRA_IDS)
    if quick:
        rng = random.Random(SEED)
        scenes = load_all()      # keep the rare class (suitcase on the co-driver seat, ~1%) in the small subset
        rare = [i for i in sets["train_syn"] if scenes[i].label.get("suitcase_location") == "CO_DRIVER_SEAT"][:20]
        sets["train_syn"] = sorted(set(rng.sample(sets["train_syn"], 160)) | set(rare))
        sets["val_syn"] = sets["val_syn"][:24]
        sets["extra"] = sets["extra"][:6]
    return sets


def features(scenes, sets, quick):
    """All features needed. Augmentation seeds: train_syn 2026 (as in v3), the other synthetic sets 2027."""
    F = {k: extract(scenes, v, k, quick) for k, v in sets.items()}
    F["train_syn__aug"] = extract(scenes, sets["train_syn"], "train_syn__sensor_v1", quick, SensorAugment(2026))
    more = sets["val_syn"] + sets["paired_syn"] + sets["extra"]
    Xm = extract(scenes, more, "more_syn__sensor_v1", quick, SensorAugment(2027))
    a, b = len(sets["val_syn"]), len(sets["val_syn"]) + len(sets["paired_syn"])
    F["val_syn__aug"], F["paired_syn__aug"], F["extra__aug"] = Xm[:a], Xm[a:b], Xm[b:]
    return F


# ---------------------------------------------------------------- training
def labels(scenes, ids):
    return [scenes[i].label for i in ids]


class ChosenC:
    """The parts of a fitted LinearProbe that the heads need (penalty C per feature, constant features)."""

    def __init__(self, chosen_c, constant):
        self.chosen_c, self.constant = chosen_c, constant


def v5_probe(scenes, X_tr, ids_tr, quick):
    """C selection on clean train_syn (as in v1/v3) with the v5 crop mapping; computed once and cached."""
    set_maps(True)
    if "probe" not in STATE:
        path = cache_dir(quick) / "chosen_c.json"
        if path.exists():
            d = json.loads(path.read_text())
            assert d["n_train"] == len(ids_tr) and d["crops"] == {f: P.FEATURE_CROPS[f] for f in SCORED_FEATURES}
            STATE["probe"] = ChosenC(d["chosen_c"], d["constant"])
            print(f"  C selection: loaded from {path.name}", flush=True)
        else:
            t = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                p = P.LinearProbe("mapped").fit(X_tr, ALL14, labels(scenes, ids_tr))
            STATE["probe"] = ChosenC(p.chosen_c, p.constant)
            path.write_text(json.dumps({"n_train": len(ids_tr), "chosen_c": p.chosen_c, "constant": p.constant,
                                        "crops": {f: P.FEATURE_CROPS[f] for f in SCORED_FEATURES}}, indent=1))
            print(f"  C selection (clean train_syn): {time.time() - t:.0f}s", flush=True)
    return STATE["probe"]


def fit_heads(probe, syn_parts, l_syn, X_real, l_real):
    """Same recipe as build_heads.fit: synthetic weight 1, real weight REAL_WEIGHT, C from the probe.

    `syn_parts` is a list of [n_i, 14, d] arrays whose rows follow `l_syn`. Each head's design matrix is built
    from the parts directly (only that feature's crops, float32), so the full 14-crop training set is never
    concatenated in memory (the free Colab runtime ran out of RAM doing that).
    """
    exp_s = [comparable_features(lab, DEFAULT_IGNORED_FEATURES) for lab in l_syn]
    exp_r = [comparable_features(lab, DEFAULT_IGNORED_FEATURES) for lab in l_real]
    assert sum(len(p) for p in syn_parts) == len(exp_s)
    bounds = np.cumsum([0] + [len(p) for p in syn_parts])
    heads = {}
    for f in SCORED_FEATURES:
        if f in probe.constant:
            heads[f] = {"constant": probe.constant[f]}
            continue
        ms, mr = np.array([f in e for e in exp_s]), np.array([f in e for e in exp_r])
        blocks = [P.design(p, ALL14, f, "mapped")[ms[a:b]] for p, a, b in zip(syn_parts, bounds[:-1], bounds[1:])]
        blocks.append(P.design(X_real, ALL14, f, "mapped")[mr])
        X = np.concatenate(blocks).astype(np.float32, copy=False)
        del blocks
        y = np.array([normalize(e[f]) for e, m in zip(exp_s, ms) if m] + [normalize(e[f]) for e, m in zip(exp_r, mr) if m])
        w = np.concatenate([np.ones(ms.sum()), np.full(mr.sum(), REAL_WEIGHT)])
        clf = _fit_w(X, y, w, probe.chosen_c[f])
        sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
        heads[f] = {"crops": list(P.FEATURE_CROPS[f]), "C": probe.chosen_c[f], "classes": [str(c) for c in lr.classes_],
                    "n_syn": int(ms.sum()), "n_real": int(mr.sum()),
                    "arrays": {"mean": sc.mean_, "scale": sc.scale_, "coef": lr.coef_, "intercept": lr.intercept_}}
    return heads


def to_meta(heads, info):
    """(meta, arrays) in the build_heads.export format, with 14 crops."""
    boxes = {k: list(v) for k, v in crop_boxes(load_rois()).items()}
    boxes.update({k: list(v) for k, v in PFACES.items()})
    meta = {"crops": ALL14, "boxes": boxes, "driver_boxes": {k: list(v) for k, v in DRIVER_BOXES.items()},
            "features": {}, "train": info}
    arrays = {}
    for f, h in heads.items():
        h = dict(h)
        for k, v in h.pop("arrays", {}).items():
            arrays[f"{f}/{k}"] = np.asarray(v, dtype=np.float32)
        meta["features"][f] = h
    return meta, arrays


def export(meta, arrays, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "heads.npz", **arrays)
    (out_dir / "heads.json").write_text(json.dumps(meta, indent=1))
    print(f"exported: {out_dir} ({len(meta['features'])} heads)", flush=True)


def accuracy(scenes, ids, meta, arrays, X14):
    """Raw feature accuracy (no consistency rules, the same for every system) of heads on ALL14-ordered features."""
    X = X14[:, [ALL14.index(c) for c in meta["crops"]]]
    return BH.accuracy(scenes, ids, meta, arrays, X)


def check_order(meta):
    """The feature order produced by system.py features() must equal meta['crops']."""
    order = ["full"] + [n for n in meta["crops"] if n in meta["boxes"] and n != "full"] + list(meta["driver_boxes"])
    assert order == meta["crops"], f"crop order does not match system.py: {order} != {meta['crops']}"


# ---------------------------------------------------------------- acceptance gate
def gate(scenes, sets, F, quick):
    report = {}
    v3_meta, v3_arrays = BH.load_heads(V3_DIR)

    # A) passenger features, 5-fold synthetic CV (clean): v3 crop mapping vs + passenger faces
    ids = sets["train_syn"] + sets["val_syn"]
    X = np.concatenate([F["train_syn"], F["val_syn"]])
    exp = [comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES) for i in ids]
    rng = random.Random(SEED)
    fold = np.array([rng.randrange(5) for _ in ids])
    cv = {}
    probe = v5_probe(scenes, F["train_syn"], sets["train_syn"], quick)
    c_of = {"v3_crops": {f: v3_meta["features"][f]["C"] for f in PASSENGER},     # C values chosen for v3
            "v5_crops": {f: probe.chosen_c[f] for f in PASSENGER}}
    for name, faces in (("v3_crops", False), ("v5_crops", True)):
        set_maps(faces)
        err = {}
        for f in PASSENGER:
            m = np.array([f in e for e in exp])
            y = np.array([normalize(e[f]) if f in e else "" for e in exp])
            Xf = P.design(X, ALL14, f, "mapped")
            wrong = 0
            for k in range(5):
                tr, te = m & (fold != k), m & (fold == k)
                if te.sum() == 0 or len(set(y[tr])) < 2:
                    continue
                clf = _fit_w(Xf[tr], y[tr], np.ones(tr.sum()), c_of[name][f])
                wrong += int((clf.predict(Xf[te]) != y[te]).sum())
            err[f] = {"errors": wrong, "n": int(m.sum())}
        cv[name] = err
        print(f"  A) {name}: passenger-feature errors {sum(e['errors'] for e in err.values())}", flush=True)
    report["A_passenger_cv"] = cv
    del X, Xf                                      # free memory before the H5 fit

    # B) H5 = v5 recipe without val_syn and paired_syn, against the submitted v3 heads
    probe = v5_probe(scenes, F["train_syn"], sets["train_syn"], quick)
    tr_ids = sets["train_syn"] + sets["extra"]
    parts = [F["train_syn"], F["extra"], F["train_syn__aug"], F["extra__aug"]]
    l_syn = labels(scenes, tr_ids) * 2
    h5_meta, h5_arrays = to_meta(fit_heads(probe, parts, l_syn, F["real"], labels(scenes, sets["real"])), {"gate": "H5"})
    rows = {"val_syn clean": (sets["val_syn"], F["val_syn"]), "paired_syn": (sets["paired_syn"], F["paired_syn"])}
    perts = all_perturbations()
    if quick:
        perts = dict(list(perts.items())[:2])
    for p, (_, fn) in perts.items():
        rows[f"val_syn {p}"] = (sets["val_syn"], extract(scenes, sets["val_syn"], f"robust__{p}__val_syn", quick, fn))
    table = {}
    print(f"\n  B) {'set':24s}{'v3 (submitted)':>18s}{'H5 (v5 recipe)':>18s}", flush=True)
    for name, (ids_, X_) in rows.items():
        a3 = accuracy(scenes, ids_, v3_meta, v3_arrays, X_)
        a5 = accuracy(scenes, ids_, h5_meta, h5_arrays, X_)
        table[name] = {"v3": a3, "H5": a5}
        print(f"     {name:24s}{a3:18.2%}{a5:18.2%}", flush=True)
    pert_names = [n for n in table if n.startswith("val_syn ") and n != "val_syn clean"]
    mean3 = float(np.mean([table[n]["v3"] for n in pert_names]))
    mean5 = float(np.mean([table[n]["H5"] for n in pert_names]))
    table["mean perturbed"] = {"v3": mean3, "H5": mean5}
    print(f"     {'mean perturbed':24s}{mean3:18.2%}{mean5:18.2%}", flush=True)
    report["B_comparison"] = table

    eA3 = sum(e["errors"] for e in cv["v3_crops"].values())
    eA5 = sum(e["errors"] for e in cv["v5_crops"].values())
    checks = {
        "A: passenger faces reduce the synthetic CV errors": eA5 < eA3,
        "B: clean val_syn >= v3 - 0.1 points": table["val_syn clean"]["H5"] >= table["val_syn clean"]["v3"] - 0.001,
        "B: mean perturbed >= v3 - 0.1 points": mean5 >= mean3 - 0.001,
        "B: paired_syn >= v3 - 0.5 points (30 scenes)": table["paired_syn"]["H5"] >= table["paired_syn"]["v3"] - 0.005,
    }
    report["criteria"] = checks
    report["result"] = "PASS" if all(checks.values()) else "FAIL"
    print("\n  Criteria:", flush=True)
    for k, v in checks.items():
        print(f"    [{'x' if v else ' '}] {k}", flush=True)
    print(f"\n  ACCEPTANCE GATE: {report['result']}", flush=True)
    out = ROOT / "reports" / ("v5_gate_quick.json" if quick else "v5_gate.json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"  report: {out}", flush=True)
    return report


# ---------------------------------------------------------------- final model and live check
def final(scenes, sets, F, out_dir, quick):
    probe = v5_probe(scenes, F["train_syn"], sets["train_syn"], quick)
    syn_sets = ["train_syn", "val_syn", "paired_syn", "extra"]
    ids = [i for k in syn_sets for i in sets[k]]
    assert len(set(ids)) == len(ids), "synthetic sets overlap"
    parts = [F[k] for k in syn_sets] + [F[f"{k}__aug"] for k in syn_sets]
    l_syn = labels(scenes, ids) * 2
    info = {"encoder": ENC, "syn_scenes": len(ids), "syn_sets": syn_sets, "augment": "sensor_v1 (2026 / 2027)",
            "real": len(sets["real"]), "real_weight": REAL_WEIGHT, "passenger_faces": PFACES,
            "splits": "reports/splits_v2.json"}
    meta, arrays = to_meta(fit_heads(probe, parts, l_syn, F["real"], labels(scenes, sets["real"])), info)
    check_order(meta)
    print(f"final training: {len(ids)} synthetic scenes x 2 + {len(sets['real'])} real x {REAL_WEIGHT:g}", flush=True)
    for k in ("real", "val_syn"):
        print(f"  training fit {k}: {accuracy(scenes, sets[k], meta, arrays, F[k]):.2%}", flush=True)
    export(meta, arrays, out_dir)


def live(scenes, sets, F, sub_dir, n):
    """Run system.py from sub_dir: live features/answers must match the cached ones; report seconds per image."""
    kit_b = ROOT / "Starterkit-ICSE-2027" / "track_b"
    sys.path.insert(0, str(kit_b))
    sys.path.insert(0, str(sub_dir))
    weights = sub_dir / "weights" / "dinov3-vitb16" / "model.safetensors"
    if not weights.exists():
        from huggingface_hub import hf_hub_download
        src = hf_hub_download("facebook/dinov3-vitb16-pretrain-lvd1689m", "model.safetensors")
        os.symlink(src, weights)
    import importlib
    sys.modules.pop("system", None)
    system = importlib.import_module("system")
    s = system.create_system("cuda")
    meta = json.loads((sub_dir / "weights" / "heads.json").read_text())
    arrays = np.load(sub_dir / "weights" / "heads.npz")
    agree = total = 0
    diffs, secs = [], []
    for k in ("val_syn", "real"):
        ids = sets[k][:n] if k == "val_syn" else sets[k]
        for j, i in enumerate(ids):
            im = Image.open(scenes[i].image_path)
            x_live = s.features(im)
            diffs.append(float(np.abs(x_live - F[k][j]).max() / (np.abs(F[k][j]).max() + 1e-9)))
            p_live = BH.numpy_predict(meta, arrays, x_live[None])
            p_cache = BH.numpy_predict(meta, arrays, F[k][j][None])
            agree += sum(p_live[f][0] == p_cache[f][0] for f in p_live)
            total += len(p_live)
            t = time.time()
            out = s.predict(im)
            secs.append(time.time() - t)
            assert all(out.get(f) is not None for f in SCORED_FEATURES), f"{i}: unanswered feature"
    print(f"live check ({sub_dir.name}): answer agreement {agree}/{total} ({agree / total:.3%}), max relative "
          f"feature difference {max(diffs):.4f}, {np.mean(secs[1:]):.3f} s/image ({s.device})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--download-extras", action="store_true", help="download the extra synthetic scenes")
    ap.add_argument("--gate", action="store_true", help="run the acceptance gate (reports/v5_gate.json)")
    ap.add_argument("--final", action="store_true", help="train and export the final v5 heads")
    ap.add_argument("--live", type=int, default=0, metavar="N", help="live check of system.py on N val_syn images")
    ap.add_argument("--quick", action="store_true", help="CPU dry run on small subsets")
    ap.add_argument("--out", type=Path, default=ROOT / "submission" / "track_b_v5", help="submission folder")
    args = ap.parse_args()
    if args.download_extras:
        download_extras()
    if not (args.gate or args.final or args.live):
        return
    scenes, sets = load_scenes(), id_sets(args.quick)
    t = time.time()
    F = features(scenes, sets, args.quick)
    print(f"features ready ({time.time() - t:.0f}s)", flush=True)
    if args.gate:
        gate(scenes, sets, F, args.quick)
    if args.final:
        if not args.out.exists():          # system.py, Dockerfile, DINOv3 config and licence come from v3
            shutil.copytree(V3_DIR.parent, args.out, ignore=shutil.ignore_patterns("heads.*", "model.safetensors"))
        final(scenes, sets, F, args.out / "weights", args.quick)
    if args.live:
        live(scenes, sets, F, args.out, args.live)


if __name__ == "__main__":
    main()
