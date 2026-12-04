"""X4: does a COCO-pretrained detector (YOLO11, zero-shot) add a useful signal on real photos?

Main target: driver_phone. Synthetic drivers always hold the phone at the ear, real drivers
often in the lap, so the crop+probe model misses real lap phones. A detector trained on real
COCO photos knows "cell phone" anywhere. Side targets: person (rear-seat occupancy),
suitcase, bottle.

Step 1 (--detect): run YOLO on train subset / real / val_syn / paired_syn, store the boxes
              (960x540 coordinates) in experiments/cache/x4/<model>_<set>.json
Step 2 (--eval):  a) zero-shot: "phone box in the driver area" vs the driver_phone label
                 b) combined: DINOv3 + driver-crop probe, plus YOLO scores as extra inputs for
                    the driver feature, same E1 / E1-R 5-fold CV as X2/X3
Output: experiments/results/x4_yolo.json

Note: ultralytics is AGPL-3.0 (fine for an open academic submission; check challenge rules).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from x2_encoders import OUT, S, load_all  # noqa: E402  (also sets sys.path for isu)

CACHE = HERE / "cache" / "x4"
KEEP = {0: "person", 24: "backpack", 26: "handbag", 28: "suitcase", 39: "bottle", 41: "cup", 67: "cell phone"}
N_TRAIN = 1200
# regions at 960x540 where a box centre counts
DRIVER_AREA = (500, 60, 900, 540)


def train_subset(splits):
    train = splits["sets"]["train_syn"]
    rng = np.random.default_rng(2026)  # same subset as x2_encoders.py / x3
    return [train[k] for k in sorted(rng.choice(len(train), N_TRAIN, replace=False))]


def detect(model_name, scenes, sets, imgsz):
    from ultralytics import YOLO
    model = YOLO(model_name)
    CACHE.mkdir(parents=True, exist_ok=True)
    for s, ids in sets.items():
        path = CACHE / f"{Path(model_name).stem}_{imgsz}_{s}.json"
        if path.exists():
            continue
        out, t = {}, time.time()
        for k, i in enumerate(ids):
            r = model.predict(scenes[i].image_path, imgsz=imgsz, conf=0.05, classes=list(KEEP), verbose=False)[0]
            sx = 960 / r.orig_shape[1]
            out[i] = [[int(c), round(float(p), 4), *[round(float(v) * sx, 1) for v in b]]
                      for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
            if k % 100 == 0:
                print(f"  {s} {k}/{len(ids)} {time.time() - t:.0f}s", flush=True)
        path.write_text(json.dumps(out))
        print(f"  {s}: {len(ids)} images {time.time() - t:.0f}s", flush=True)


def load_dets(model_name, imgsz, s):
    return json.loads((CACHE / f"{Path(model_name).stem}_{imgsz}_{s}.json").read_text())


def inside(b, area):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return area[0] <= cx <= area[2] and area[1] <= cy <= area[3]


def max_conf(dets, cls, area):
    return max([d[1] for d in dets if d[0] == cls and inside(d[2:], area)], default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()
    scenes = load_all()
    splits = S.load()
    sets = {"real": splits["sets"]["real"], "paired_syn": splits["sets"]["paired_syn"],
            "val_syn": splits["sets"]["val_syn"], "train": train_subset(splits)}
    if args.detect:
        detect(args.model, scenes, sets, args.imgsz)
    if args.eval:
        from x4_eval import run
        run(args, scenes, splits, sets)


if __name__ == "__main__":
    main()
