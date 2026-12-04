"""X3: extra, tighter driver crops so small details get more pixels (DINOv3-base, frozen).

Today the whole driver (338x436 px at 960x540) is squeezed into one 224x224 crop, so the face
and the belt are tiny. X3 adds fixed crops inside the driver region (960x540 coordinates, chosen
from a contact sheet of real and synthetic images):
  face   : head of a driver leaning forward or sitting upright     -> emotion, gender
  torso  : shoulder-to-hip diagonal where the belt runs            -> belt, t-shirt colour
  lap    : hands and thighs; real drivers hold the phone here, the -> phone
           synthetic phone crop only covers the ear
Real photos are cropped from the original 1920x1080 image (box coordinates x2), synthetic
from 960x540, then every crop is resized to SIZE x SIZE.

The new crops are appended to the 8 cached X2 crops and only the driver features get them
("mapped" crops); everything else is unchanged. Evaluation = x2_encoders.evaluate (E1, E1-R CV).

Usage: .venv\\Scripts\\python.exe experiments\\x3_driver_crops.py [--show] [--variants ...]
Outputs: experiments/results/x3_driver_crops.json, results/x3_crops.jpg (with --show)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from x2_encoders import CACHE, CROPS, OUT, S, Encoder, evaluate, load_all  # noqa: E402  (also sets sys.path)
import isu.probe as P  # noqa: E402

ENC = "dinov3_b16"
N_TRAIN = 1200
BOXES = {  # (x0, y0, x1, y1) at 960x540
    "face": (570, 90, 810, 330),
    "torso": (500, 200, 800, 470),
    "lap": (560, 330, 880, 540),
}
SETS = {"train": f"train_n{N_TRAIN}", "real": "real", "val_syn": "val_syn", "paired_syn": "paired_syn"}
# variant -> (extra crop names with their input size, feature -> crops)
_D = ["driver", "full"]
MAPS = {
    "driver_emotion": _D + ["face"], "driver_gender": _D + ["face"],
    "driver_tshirt_color": _D + ["torso"], "driver_safety_belt": _D + ["torso"],
    "driver_phone": _D + ["driver_phone", "face", "lap"],
}


def crops_of(path, size):
    im = Image.open(path).convert("RGB")
    s = im.size[0] / 960
    return [im.crop(tuple(round(v * s) for v in b)).resize((size, size), Image.BICUBIC) for b in BOXES.values()]


def extra_features(enc, scenes, ids, size):
    out = []
    for b in range(0, len(ids), 8):
        ims = [c for i in ids[b:b + 8] for c in crops_of(scenes[i].image_path, size)]
        x = torch.stack([enc.tensor(c, (size, size)) for c in ims])
        out.append(enc.embed(x).view(len(ims) // len(BOXES), len(BOXES), -1).numpy())
        if (b // 8) % 25 == 0:
            print(f"    {b + len(ims) // len(BOXES)}/{len(ids)}", flush=True)
    return np.concatenate(out)


def cached_extra(scenes, ids, set_file, size, state):
    path = CACHE / "x3" / f"{ENC}_{size}" / f"{set_file}.npz"
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids)
        return z["feats"].astype(np.float32)
    if "enc" not in state:
        state["enc"] = Encoder(ENC)
    X = extra_features(state["enc"], scenes, ids, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), feats=X.astype(np.float16))
    return X


def show(scenes, splits):
    ids = splits["sets"]["real"][:4] + splits["sets"]["real"][10:12] + splits["sets"]["val_syn"][:6]
    tiles = []
    for i in ids:
        im = Image.open(scenes[i].image_path).convert("RGB").resize((960, 540))
        d = ImageDraw.Draw(im)
        for (n, b), c in zip(BOXES.items(), ("red", "yellow", "cyan")):
            d.rectangle(b, outline=c, width=3)
            d.text((b[0] + 4, b[1] + 4), n, fill=c)
        tiles.append(im.crop((420, 0, 960, 540)))
    sheet = Image.new("RGB", (540 * 6, 540 * 2))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 6) * 540, (k // 6) * 540))
    sheet.save(OUT / "x3_crops.jpg", quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--sizes", nargs="+", type=int, default=[224, 448])
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    scenes = load_all()
    splits = S.load()
    if args.show:
        show(scenes, splits)
        return
    out_path = OUT / "x3_driver_crops.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    train = splits["sets"]["train_syn"]
    rng = np.random.default_rng(2026)  # same subset as x2_encoders.py
    train = [train[k] for k in sorted(rng.choice(len(train), N_TRAIN, replace=False))]
    sets = {"train": train, **{s: splits["sets"][s] for s in ("real", "val_syn", "paired_syn")}}
    base = {}
    for s, f in SETS.items():
        z = np.load(CACHE / ENC / f"{f}.npz")
        assert list(z["ids"]) == sets[s]
        base[s] = z["feats"].astype(np.float32)
    crops = list(CROPS) + list(BOXES)
    for f, cs in MAPS.items():
        P.FEATURE_CROPS[f] = cs

    for size in args.sizes:
        key = f"{ENC}+driver_crops_{size}"
        if key in results:
            print(f"[{key}] already done", flush=True)
            continue
        print(f"=== {key}", flush=True)
        state = {}
        X = {s: np.concatenate([base[s], cached_extra(scenes, sets[s], SETS[s], size, state)], axis=1) for s in sets}
        results[key] = evaluate(key, sets, scenes, splits, X, crops)
        out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
