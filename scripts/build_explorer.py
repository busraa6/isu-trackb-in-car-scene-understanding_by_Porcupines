"""Builds the example images and the data.js file for the dataset explorer.

Usage: .venv/bin/python -I scripts/build_explorer.py <starterkit_dir> <reports_dir>
Input: reports/dataset_stats.json, reports/seat_rois.json
Output: reports/explorer/data.js and reports/explorer/img/*.jpg
The range sample_00030-00059 is never used (team rule).
"""
import json, random, sys
from pathlib import Path
from PIL import Image

kit, rep = Path(sys.argv[1]), Path(sys.argv[2])
data = kit / "data"
out = rep / "explorer"
img_dir = out / "img"
img_dir.mkdir(parents=True, exist_ok=True)
stats = json.loads((rep / "dataset_stats.json").read_text())
rois = {k: v["box"] for k, v in json.loads((rep / "seat_rois.json").read_text()).items()}
FEATURES = stats["features"]
EXCLUDED = {f"sample_{i:05d}" for i in range(30, 60)}
REAL_IDS = [f"sample_{i:05d}" for i in range(30)]

def union(*names):
    bs = [rois[n] for n in names]
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]

REGIONS = {
    "driver": rois["driver"],
    "codriver": rois["passenger_codriver"],
    "rear_left": union("passenger_rear_left", "rear_left_seatbelt"),
    "rear_right": union("passenger_rear_right", "rear_right_seatbelt"),
    "codriver_objects": union("phone_codriver", "cola_bottle", "cola_can"),
    "suitcase": union("suitcase", "cola_bottle"),
    "baby_seat": rois["baby_seat"],
}

def region_of(f):
    if f.startswith("driver_"):
        return "driver"
    if f.startswith("passenger_codriver") or f == "codriver_safety_belt":
        return "codriver"
    if "rear_left" in f:
        return "rear_left"
    if "rear_right" in f:
        return "rear_right"
    if f.endswith("_codriver_seat") or f == "phone_codriver_seat_color":
        return "codriver_objects"
    if f.startswith("suitcase"):
        return "suitcase"
    return "baby_seat"

labels = {}
for p in sorted((data / "labels").glob("*.json")):
    if p.stem not in EXCLUDED:
        labels[p.stem] = json.loads(p.read_text())
norm = lambda v: None if v is None else str(v).strip().upper()
synth_ids = [k for k in labels if k not in REAL_IDS]

def save_full(src, name):
    path = img_dir / name
    if not path.exists():
        Image.open(src).convert("RGB").resize((640, 360), Image.LANCZOS).save(path, quality=80, optimize=True)
    return "img/" + name

def save_crop(src, region, name, scale):
    path = img_dir / name
    if not path.exists():
        im = Image.open(src).convert("RGB")
        x0, y0, x1, y1 = [v * scale for v in REGIONS[region]]
        c = im.crop((x0, y0, x1, y1))
        h = 260
        c.resize((max(1, round(c.width * h / c.height)), h), Image.LANCZOS).save(path, quality=82, optimize=True)
    return "img/" + name

# Example pool: at most 3 synthetic scenes per (feature, value); the same scenes are reused where possible
rng = random.Random(7)
pool = rng.sample(synth_ids, 60)
examples, used = {}, set()
for f in FEATURES:
    examples[f] = {}
    values = sorted({norm(labels[k].get(f)) for k in synth_ids} - {None})
    for v in values:
        have = [k for k in pool if norm(labels[k].get(f)) == v]
        if len(have) < 3:
            extra = [k for k in synth_ids if norm(labels[k].get(f)) == v and k not in have]
            have += rng.sample(extra, min(3 - len(have), len(extra)))
        syn = []
        for k in have[:3]:
            used.add(k)
            reg = region_of(f)
            syn.append({"id": k, "crop": save_crop(data / "images" / f"{k}_sim.png", reg, f"c_{k}_{reg}.jpg", 1),
                        "full": save_full(data / "images" / f"{k}_sim.png", f"s_{k}.jpg")})
        real = []
        for k in [k for k in REAL_IDS if norm(labels[k].get(f)) == v][:2]:
            reg = region_of(f)
            real.append({"id": k, "crop": save_crop(data / "real" / f"{k}_real.jpg", reg, f"rc_{k}_{reg}.jpg", 2),
                         "full": save_full(data / "real" / f"{k}_real.jpg", f"r_{k}.jpg")})
        examples[f][v] = {"syn": syn, "real": real}

pairs = []
for k in REAL_IDS:
    pairs.append({"id": k, "sim": save_full(data / "images" / f"{k}_sim.png", f"s_{k}.jpg"),
                  "real": save_full(data / "real" / f"{k}_real.jpg", f"r_{k}.jpg")})
    used.add(k)

keep = ("env",) + tuple(FEATURES)
shown_labels = {k: {f: labels[k].get(f) for f in keep} for k in used}
payload = {"stats": stats, "regions": REGIONS, "region_of": {f: region_of(f) for f in FEATURES},
           "examples": examples, "pairs": pairs, "labels": shown_labels}
(out / "data.js").write_text("window.ISU = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n")
files = sorted(img_dir.glob("*.jpg"))
print("images:", len(files), "MB:", round(sum(p.stat().st_size for p in files) / 1e6, 1),
      "data.js KB:", round((out / "data.js").stat().st_size / 1e3))
