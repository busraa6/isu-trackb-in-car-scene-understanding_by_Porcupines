"""E1 feature extraction (CPU): writes the crop features of every set in the splits to the cache.

Usage: .venv/bin/python scripts/extract_features.py [--encoder dinov2_small] [--sets val_syn real paired_syn train_syn] [--limit N]
          [--augment sensor_v1]  (e.g. --sets train_syn --augment sensor_v1)
An existing set file is skipped (--force recomputes it). --limit is only for speed tests and does not write to the cache.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isu import splits as S  # noqa: E402
from isu.data import check_allowed, load_all  # noqa: E402
from isu.features import ENCODERS, cache_path, extract, load_encoder  # noqa: E402
from isu.robustness import SensorAugment  # noqa: E402
from isu.rois import load_rois  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dinov2_small", choices=list(ENCODERS))
ap.add_argument("--sets", nargs="+", default=["val_syn", "real", "paired_syn", "train_syn"])
ap.add_argument("--limit", type=int)
ap.add_argument("--force", action="store_true")
ap.add_argument("--threads", type=int, default=4, help="number of CPU threads (4 keeps the laptop from overheating)")
ap.add_argument("--augment", choices=["sensor_v1"], help="training augmentation: written as <set>__<name>.npz")
args = ap.parse_args()

torch.set_num_threads(args.threads)
scenes = load_all()
splits = S.load()
rois = load_rois()
model = load_encoder(args.encoder)
print("encoder", args.encoder, ENCODERS[args.encoder], "device: cpu, threads", torch.get_num_threads(), flush=True)
for name in args.sets:
    out = cache_path(args.encoder, f"{name}__{args.augment}" if args.augment else name)
    if out.exists() and not args.force and not args.limit:
        print(name, "already cached, skipped")
        continue
    ids = splits["sets"][name][: args.limit]
    for i in ids:
        check_allowed(i)
    print(f"{name}: {len(ids)} images", flush=True)
    t = time.time()
    transform = SensorAugment() if args.augment == "sensor_v1" else None
    feats, crops = extract(model, [scenes[i].image_path for i in ids], rois, transform=transform)
    print(f"{name}: {feats.shape} {time.time() - t:.0f}s, {(time.time() - t) / len(ids):.2f} s/image", flush=True)
    if args.limit:
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array(ids), feats=feats, crops=np.array(crops))
    (out.parent / "meta.json").write_text(json.dumps({"encoder": ENCODERS[args.encoder], "rois": "reports/seat_rois_train.json",
                                                      "splits": "reports/splits_v2.json"}, indent=1))
