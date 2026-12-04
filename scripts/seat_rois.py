"""Derives region-of-interest (ROI) boxes for the fixed camera from the instance segmentation masks.

Usage: .venv/bin/python -I scripts/seat_rois.py <starterkit_dir> <out.json>
Boxes are in 960x540 synthetic coordinates; union of the 2nd–98th percentiles plus a margin.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1]) / "data"
cmap = json.loads((root / "instance_seg" / "instance_seg_class_map.json").read_text())
want = ["driver", "passenger_codriver", "passenger_rear_left", "passenger_rear_right", "phone_codriver",
        "cola_bottle", "cola_can", "suitcase", "baby_seat", "baby", "driver_phone",
        "driver_seatbelt", "codriver_seatbelt", "rear_left_seatbelt", "rear_right_seatbelt"]
colors = {c["name"]: np.array(c["color_rgb"]) for c in cmap if c["name"] in want}
boxes = {n: [] for n in want}
excluded = {f"sample_{i:05d}" for i in range(30, 60)}
for p in sorted((root / "instance_seg").glob("sample_*_instance_seg.png")):
    if p.name[:12] in excluded or int(p.name[7:12]) < 30:
        continue  # paired scenes may differ in pose; ROIs come from the synthetic core only
    im = np.asarray(Image.open(p).convert("RGB"))
    for n, c in colors.items():
        ys, xs = np.nonzero(np.all(im == c, axis=-1))
        if len(xs) > 50:
            boxes[n].append((xs.min(), ys.min(), xs.max(), ys.max()))
out = {}
for n, b in boxes.items():
    if not b:
        continue
    a = np.array(b)
    x0, y0 = np.percentile(a[:, 0], 2), np.percentile(a[:, 1], 2)
    x1, y1 = np.percentile(a[:, 2], 98), np.percentile(a[:, 3], 98)
    pad = 12
    out[n] = {"box": [int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(959, x1 + pad)), int(min(539, y1 + pad))], "n": len(b)}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for n, v in out.items():
    print(f"{n:22s} {v['box']}  n={v['n']}")
