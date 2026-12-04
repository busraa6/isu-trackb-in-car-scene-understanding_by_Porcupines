"""Local test of the submission folder (no Docker, CPU, network off).

1. Does the encoder commit in the Dockerfile match weights/config.json?
2. Pre-check emulation: the official EvaluatorTrackB on the real and synthetic images of sample_00000; no errors and
   at least one scored feature answered? (with a temporary data folder)
3. Equivalence: system.predict(image) == cached research features + the same heads (val_syn + real).
   The disagreement rate and accuracy are reported; time per image is measured (CPU; not comparable with L4).

Usage: HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python scripts/test_submission.py [--limit N]
"""
import argparse
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "track_b"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import load_features  # noqa: E402
from isu.official import BASE_DIR, EvaluatorTrackB  # noqa: E402
from isu.scoring import evaluate_predictions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int)
args = ap.parse_args()
torch.set_num_threads(4)
assert os.environ.get("HF_HUB_OFFLINE") == "1", "run with HF_HUB_OFFLINE=1 for the offline test"
ok = True

cfg = json.loads((SUB / "weights" / "config.json").read_text())
rev = cfg["encoder"]["revision"]
docker = (SUB / "Dockerfile").read_text()
m = re.search(r"hf download (\S+) --revision (\w+)", docker)
same = bool(m) and m.group(1) == cfg["encoder"]["repo"] and m.group(2) == rev
ok &= same
print(f"[{'PASS' if same else 'FAIL'}] Dockerfile encoder matches config: {m.groups() if m else None}")

spec = importlib.util.spec_from_file_location("submission_system", SUB / "system.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
t = time.time()
system = mod.create_system("cuda")          # must fall back to CPU when there is no GPU
print(f"[PASS] create_system('cuda') → device {system.device}, load {time.time() - t:.1f} s (network off)")

# 2) pre-check emulation
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    for sub in ("images", "real", "labels"):
        (d / sub).mkdir()
    (d / "images" / "sample_00000_sim.png").symlink_to(BASE_DIR / "images" / "sample_00000_sim.png")
    (d / "real" / "sample_00000_real.jpg").symlink_to(BASE_DIR / "real" / "sample_00000_real.jpg")
    (d / "labels" / "sample_00000.json").symlink_to(BASE_DIR / "labels" / "sample_00000.json")
    with contextlib.redirect_stdout(io.StringIO()):
        rep = EvaluatorTrackB(d, system, "both", output_path=d / "r.json").evaluate()
    answered = all(any(v is not None for v in r["prediction"].values()) for r in rep["predictions"])
    ok &= answered
    print(f"[{'PASS' if answered else 'FAIL'}] pre-check emulation (sample_00000 real + synthetic): "
          f"acc {rep['metrics']['accuracy']:.3f}, {rep['metrics']['scenes']} images")

# 3) equivalence
scenes = load_all()
splits = S.load()
enc = cfg["encoder"]["name"]
agree = total = 0
preds_live, secs = {}, []
for set_name in ("val_syn", "real"):
    ids, X, crops = load_features(enc, set_name)
    assert crops == cfg["crop_order"]
    ids, X = ids[: args.limit], X[: args.limit]
    for i, x in zip(ids, X):
        im = Image.open(scenes[i].image_path).convert("RGB")
        t = time.perf_counter()
        live = system.predict(im)
        secs.append(time.perf_counter() - t)
        cached = {}
        for f, sp in system.features.items():
            if "constant" in sp:
                cached[f] = sp["constant"]
                continue
            idx, mean, scale, coef, b = system.heads[f]
            cached[f] = sp["classes"][int(float(((x[idx].reshape(-1) - mean) / scale) @ coef + b) > 0)]
        cached = system._consistency(cached)
        agree += sum(live[f] == cached[f] for f in cached)
        total += len(cached)
        preds_live[i] = live
rate = agree / total
ok &= rate >= 0.999
print(f"[{'PASS' if rate >= 0.999 else 'FAIL'}] live prediction == cached features: {agree}/{total} ({rate:.4%})")
ids_eval = [i for i in preds_live]
s = evaluate_predictions(preds_live, scenes, ids_eval)[1]
print(f"        accuracy: synthetic {s['synthetic']['accuracy']:.4f}, real {s['real']['accuracy']:.4f} "
      "(real photos are in the training set, optimistic)")
print(f"        time: mean {np.mean(secs):.2f} s/image (Mac CPU, 4 threads; not comparable with L4)")
print("LOCAL TEST PASSED" if ok else "LOCAL TEST: PROBLEMS FOUND")
sys.exit(0 if ok else 1)
