"""Build submission v4 for ISU-Challenge Track B.

v4 = v1 (frozen DINOv2-small features of 8 seat crops, sensor augmentation, real photos weighted x20)
     + passenger face crops + extra synthetic data.

Passenger face crops (960x540 coordinates, resized to 224x224) are added to the heads of their seat:
  rr_face (310,65,440,195)  -> rear-right emotion / gender / safety belt / t-shirt colour
  rl_face (515,65,625,175)  -> rear-left emotion / gender / safety belt / t-shirt colour
  cd_face (170,110,350,290) -> co-driver emotion / gender
Synthetic 5-fold CV (4,930 images): 99.66% -> 99.97% feature accuracy; real-photo CV (E1-R) unchanged.

Final training data (clean + one augmented copy each):
  train_syn 4,784 + val_syn 146 + paired_syn 30 + extended 4030-4059 (= current HF sample_00030-00059, ordinary
  synthetic records) + extended 0030-0039 (re-renders of the same scenes) + the 30 real photos (weight 20, clean only).
The penalty C of every head is chosen on clean train_syn, as in v1.

Caches: cache/features/dinov2_small/faces__<set>.npz and extra11__<set>.npz.
Usage: HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 .venv/bin/python scripts/build_submission_v4.py [--out DIR]
(the config records the encoder's full commit hash, which needs one online lookup the first time)
"""
import argparse
import contextlib
import io
import json
import shutil
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from PIL import Image  # noqa: E402

import isu.probe as P  # noqa: E402
from isu import adapt as A  # noqa: E402
from isu.data import Scene, load_all, stem_of  # noqa: E402
from isu.features import CROP_SIZE, ENCODERS, cache_path, load_encoder, load_features  # noqa: E402
from isu.official import EXT_DIR, ROOT, SCORED_FEATURES, load_dataset  # noqa: E402
from isu.robustness import SensorAugment  # noqa: E402
from isu.rois import CROPS, H, W, crop_boxes, load_rois  # noqa: E402

ENC = "dinov2_small"
FACES = {"rr_face": (310, 65, 440, 195), "rl_face": (515, 65, 625, 175), "cd_face": (170, 110, 350, 290)}
FACE_HEADS = {
    "rr_face": [f"passenger_rear_right_{f}" for f in ("emotion", "gender", "safety_belt", "tshirt_color")],
    "rl_face": [f"passenger_rear_left_{f}" for f in ("emotion", "gender", "safety_belt", "tshirt_color")],
    "cd_face": ["passenger_codriver_emotion", "passenger_codriver_gender"],
}
EXTRA_IDS = [f"sample_{i:04d}_sim" for i in range(4030, 4060)] + [f"sample_{i:04d}_sim" for i in range(30, 40)]
WEIGHT = 20.0

ap = argparse.ArgumentParser(description="Build submission v4 (DINOv2-small + passenger face crops + extra data).")
ap.add_argument("--out", type=Path, default=ROOT / "submission" / "track_b_v4", help="submission folder")
OUT = ap.parse_args().out

for crop, feats in FACE_HEADS.items():
    for f in feats:
        P.FEATURE_CROPS[f] = P.FEATURE_CROPS[f] + [crop]
ALL_CROPS = list(CROPS) + list(FACES)
torch.set_num_threads(8)
state = {}


def enc():
    if "enc" not in state:
        state["enc"] = load_encoder(ENC)
    return state["enc"]


def load_image(path):
    im = Image.open(path).convert("RGB")
    return im if im.size == (W, H) else im.resize((W, H), Image.BICUBIC)


def embed_crops(images, boxes):
    """[N, len(boxes), d]; every box is resized to 224x224."""
    e = enc()
    x = torch.stack([e.tensor(im.crop(b), CROP_SIZE) for im in images for b in boxes])
    return e.embed(x).view(len(images), len(boxes), -1).numpy()


def embed_all11(images):
    """[N, 11, d] in ALL_CROPS order (the full image at its own input size)."""
    e = enc()
    full = e.embed(torch.stack([e.tensor(im, e.full_size) for im in images])).numpy()
    boxes = crop_boxes(load_rois())
    rest = embed_crops(images, [boxes[n] for n in CROPS if n != "full"] + list(FACES.values()))
    return np.concatenate([full[:, None], rest], 1)


def cached(name, ids, compute, batch=32):
    path = cache_path(ENC, name)
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids), name
        return z["feats"].astype(np.float32)
    out, t0 = [], time.time()
    for b in range(0, len(ids), batch):
        out.append(compute(ids[b:b + batch]))
        if (b // batch) % 25 == 0:
            print(f"  {name}: {b + len(out[-1])}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate(out)
    np.savez(path, ids=np.array(ids), feats=X.astype(np.float16), crops=np.array(list(FACES)))
    return X.astype(np.float32)


def with_faces(set_name, aug_seed=None):
    """Cached 8-crop features + face crops -> [N, 11, d]. `aug_seed` reproduces the cached augmentation."""
    ids, X, crops = load_features(ENC, set_name)
    assert crops == list(CROPS)
    tf = SensorAugment(aug_seed) if aug_seed is not None else None   # same image order as the cache -> same draws
    F = cached(f"faces__{set_name}", ids,
               lambda part: embed_crops([tf(load_image(scenes[i].image_path)) if tf else
                                         load_image(scenes[i].image_path) for i in part], list(FACES.values())))
    return ids, np.concatenate([X, F], 1)


def all11(name, ids, aug_seed=None):
    tf = SensorAugment(aug_seed) if aug_seed is not None else None
    return cached(f"extra11__{name}", ids,
                  lambda part: embed_all11([tf(load_image(scenes[i].image_path)) if tf else
                                            load_image(scenes[i].image_path) for i in part]))


scenes = load_all()
ext = {sid: (p, lab) for sid, p, lab in load_dataset(EXT_DIR, "synthetic")}
for sid in EXTRA_IDS:
    p, lab = ext[sid]
    scenes[sid] = Scene(sid, stem_of(sid), "extended", "synthetic", Path(p), lab)

ids_tr, X_tr = with_faces("train_syn")
ids_ta, X_ta = with_faces("train_syn__sensor_v1", aug_seed=2026)
assert ids_ta == ids_tr
ids_r, X_r = with_faces("real")
more = []
for set_name in ("val_syn", "paired_syn"):
    ids, X = with_faces(set_name)
    more.append((ids, X))
more.append((EXTRA_IDS, all11("extra_syn", EXTRA_IDS)))
more_ids = [i for ids, _ in more for i in ids]
X_more = np.concatenate([X for _, X in more])
X_more_aug = all11("more_syn__sensor_v1", more_ids, aug_seed=2027)
assert not set(more_ids) & set(ids_tr) and len(set(more_ids)) == len(more_ids)

lab = lambda ids: [scenes[i].label for i in ids]  # noqa: E731
with contextlib.redirect_stdout(io.StringIO()):
    probe = P.LinearProbe("mapped").fit(X_tr, ALL_CROPS, lab(ids_tr))
X_syn = np.concatenate([X_tr, X_ta, X_more, X_more_aug])
l_syn = lab(ids_tr) * 2 + lab(more_ids) * 2
print(f"final training: {len(X_syn)} synthetic ({len(ids_tr) + len(more_ids)} scenes x 2) + {len(ids_r)} real x {WEIGHT:g}")
final = A.refit_weighted(probe, X_syn, l_syn, X_r, lab(ids_r), WEIGHT)

# Export (same format as export_submission.py; system.py reads the crops from the config)
(OUT / "weights").mkdir(parents=True, exist_ok=True)
for name in ("system.py", "Dockerfile"):
    shutil.copy(ROOT / "submission" / "track_b" / name, OUT / name)
arrays, features = {}, {}
for f in SCORED_FEATURES:
    if f in final.constant:
        features[f] = {"constant": final.constant[f]}
        continue
    scaler, lr = final.models[f].named_steps["standardscaler"], final.models[f].named_steps["logisticregression"]
    assert len(lr.classes_) == 2, f
    features[f] = {"classes": [str(c) for c in lr.classes_], "crops": P.FEATURE_CROPS[f]}
    arrays[f"{f}__mean"] = scaler.mean_.astype(np.float32)
    arrays[f"{f}__scale"] = scaler.scale_.astype(np.float32)
    arrays[f"{f}__coef"] = lr.coef_[0].astype(np.float32)
    arrays[f"{f}__intercept"] = np.array(lr.intercept_, dtype=np.float32)
np.savez_compressed(OUT / "weights" / "probe.npz", **arrays)
repo, rev, kind = ENCODERS[ENC]
boxes = crop_boxes(load_rois())
boxes.update({k: list(v) for k, v in FACES.items()})
config = {
    "created": date.today().isoformat(),
    "encoder": {"name": ENC, "repo": repo, "revision": HfApi().model_info(repo, revision=rev).sha, "kind": kind},
    "crop_order": ALL_CROPS, "crop_boxes_960x540": boxes,
    "train": {"syn_scenes": len(ids_tr) + len(more_ids), "syn_sets": ["train_syn", "val_syn", "paired_syn",
              "extended 4030-4059", "extended 0030-0039"], "augment": "sensor_v1 (seed 2026 / 2027)",
              "real": len(ids_r), "real_weight": WEIGHT, "face_crops": FACE_HEADS},
    "features": features,
}
(OUT / "weights" / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False))

# numpy inference == sklearn
for X, ids in ((X_r, ids_r), (X_tr[:200], ids_tr[:200])):
    ref, _ = final.predict(X, ids)
    for f, spec in features.items():
        if "constant" in spec:
            continue
        idx = [ALL_CROPS.index(c) for c in spec["crops"]]
        z = (((X[:, idx].reshape(len(X), -1) - arrays[f"{f}__mean"]) / arrays[f"{f}__scale"])
             @ arrays[f"{f}__coef"] + arrays[f"{f}__intercept"][0])
        assert [spec["classes"][int(v > 0)] for v in z] == [ref[i][f] for i in ids], f
print(f"exported: {OUT} ({sum(p.stat().st_size for p in (OUT / 'weights').iterdir()) / 1e6:.1f} MB); "
      "numpy inference == sklearn verified")
