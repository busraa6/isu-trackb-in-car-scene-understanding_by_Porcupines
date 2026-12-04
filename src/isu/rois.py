"""Region (ROI) boxes for the fixed camera and the E1 crop definitions.

The boxes are derived with the same method as scripts/seat_rois.py (2nd–98th percentile union of the instance seg masks + 12 px margin)
but only from the base images in train_syn; validation images do not contribute.
Coordinates are on the 960x540 synthetic scale; real photos (1920x1080) are first downscaled to 960x540.
"""
import json

import numpy as np
from PIL import Image

from .official import BASE_DIR, REPORTS

ROIS_PATH = REPORTS / "seat_rois_train.json"
W, H = 960, 540
ROI_NAMES = ["driver", "passenger_codriver", "passenger_rear_left", "passenger_rear_right", "phone_codriver",
             "cola_bottle", "cola_can", "suitcase", "baby_seat", "baby", "driver_phone",
             "driver_seatbelt", "codriver_seatbelt", "rear_left_seatbelt", "rear_right_seatbelt"]

# Crop name -> ROIs to merge (None = full image)
CROPS = {
    "full": None,
    "driver": ["driver", "driver_seatbelt"],
    "driver_phone": ["driver_phone"],
    "codriver": ["passenger_codriver", "codriver_seatbelt", "baby_seat", "baby"],
    "front_objects": ["phone_codriver", "cola_bottle", "cola_can"],
    "rear_left": ["passenger_rear_left", "rear_left_seatbelt"],
    "rear_right": ["passenger_rear_right", "rear_right_seatbelt"],
    "suitcase": ["suitcase"],
}


def compute_rois(stems, base_dir=BASE_DIR, pad=12):
    cmap = json.loads((base_dir / "instance_seg" / "instance_seg_class_map.json").read_text())
    colors = {c["name"]: np.array(c["color_rgb"]) for c in cmap if c["name"] in ROI_NAMES}
    boxes = {n: [] for n in ROI_NAMES}
    for stem in stems:
        im = np.asarray(Image.open(base_dir / "instance_seg" / f"{stem}_instance_seg.png").convert("RGB"))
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
        out[n] = {"box": [int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(W - 1, x1 + pad)),
                          int(min(H - 1, y1 + pad))], "n": len(b)}
    return out


def crop_boxes(rois):
    """Crop name -> (x0, y0, x1, y1) on the 960x540 scale (union of ROIs)."""
    out = {}
    for name, parts in CROPS.items():
        if parts is None:
            out[name] = (0, 0, W, H)
            continue
        bs = np.array([rois[p]["box"] for p in parts])
        out[name] = (int(bs[:, 0].min()), int(bs[:, 1].min()), int(bs[:, 2].max()) + 1, int(bs[:, 3].max()) + 1)
    return out


def load_rois(path=ROIS_PATH):
    return json.loads(path.read_text())
