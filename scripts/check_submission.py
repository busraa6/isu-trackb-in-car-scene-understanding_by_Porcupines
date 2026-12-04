"""Local check of a Track B submission folder (no Docker, network off), for any version (v5, v6, ...).

1. Layout: system.py, Dockerfile, weights/heads.json + heads.npz, weights/dinov3-vitb16 (config, licence, weights);
   size below the 2 GB limit of tools/encrypt_submission.py.
2. Loads system.py the way the evaluator does (create_system("cuda"), falls back to CPU), with HF_HUB_OFFLINE=1.
3. Official pre-check imitation: EvaluatorTrackB on the real photo and the synthetic render of sample_00000.
4. Predictions on 30 real + N val_syn + N extended scenes: every scored key answered with an allowed value, accuracy
   (optimistic: these images are in the final training data), seconds per image (CPU; not comparable with L4).
5. Optionally (--compare <other folder>) the share of answers that differ from another submission, e.g. v5.

Usage: HF_HUB_OFFLINE=1 .venv/bin/python scripts/check_submission.py submission/track_b_v6 [--n 20] [--compare submission/track_b_v5]
"""
import argparse
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.official import (BASE_DIR, DEFAULT_IGNORED_FEATURES, EvaluatorTrackB, SCORED_FEATURES,  # noqa: E402
                          build_vocabulary, normalize)
from isu.scoring import evaluate_predictions  # noqa: E402


def load_system(folder):
    sys.path.insert(0, str(ROOT / "Starterkit-ICSE-2027" / "track_b"))
    spec = importlib.util.spec_from_file_location(f"system_{folder.name}", folder / "system.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t = time.time()
    s = mod.create_system("cuda")
    return s, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--n", type=int, default=20, help="val_syn and extended scenes each")
    ap.add_argument("--compare", type=Path, help="another submission folder to compare answers with")
    args = ap.parse_args()
    assert os.environ.get("HF_HUB_OFFLINE") == "1", "run with HF_HUB_OFFLINE=1 (network-off check)"
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    ok = True

    # 1) layout and size
    need = ["system.py", "Dockerfile", "weights/heads.json", "weights/heads.npz", "weights/dinov3-vitb16/config.json",
            "weights/dinov3-vitb16/LICENSE.md", "weights/dinov3-vitb16/model.safetensors"]
    missing = [p for p in need if not (args.folder / p).exists()]
    size = sum(p.stat().st_size for p in args.folder.rglob("*") if p.is_file()) / 2**20
    ok &= not missing and size < 2000
    print(f"[{'PASS' if not missing and size < 2000 else 'FAIL'}] layout: missing {missing or 'none'}; {size:.0f} MiB (limit 2,000)")

    # 2) load
    system, load_s = load_system(args.folder)
    print(f"[PASS] create_system('cuda') -> device {system.device}, loaded in {load_s:.1f}s with the network off")

    # 3) official pre-check imitation
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for sub in ("images", "real", "labels"):
            (d / sub).mkdir()
        (d / "images" / "sample_00000_sim.png").symlink_to(BASE_DIR / "images" / "sample_00000_sim.png")
        (d / "real" / "sample_00000_real.jpg").symlink_to(BASE_DIR / "real" / "sample_00000_real.jpg")
        (d / "labels" / "sample_00000.json").symlink_to(BASE_DIR / "labels" / "sample_00000.json")
        with contextlib.redirect_stdout(io.StringIO()):
            rep = EvaluatorTrackB(d, system, "both", output_path=d / "r.json").evaluate()
    pre = rep["metrics"]["scenes"] == 2 and all(r["prediction"] for r in rep["predictions"])
    ok &= pre
    print(f"[{'PASS' if pre else 'FAIL'}] official evaluator on sample_00000 (real + synthetic): accuracy {rep['metrics']['accuracy']:.3f}")

    # 4) predictions
    scenes = CV.load_scenes(require_extra=False)
    sets, _ = CV.sets_and_folds(scenes)
    vocab = build_vocabulary([(i, s.image_path, s.label) for i, s in scenes.items()], DEFAULT_IGNORED_FEATURES)
    ids = sets["real"] + sets["val_syn"][: args.n] + [i for i in sets["train_syn"] if len(i) == len("sample_0000_sim")][: args.n]
    preds, secs, bad = {}, [], 0
    for i in ids:
        im = Image.open(scenes[i].image_path).convert("RGB")
        t = time.perf_counter()
        p = system.predict(im)
        secs.append(time.perf_counter() - t)
        preds[i] = p
        bad += sum(1 for f in SCORED_FEATURES if normalize(p.get(f)) not in vocab[f])
    ok &= bad == 0
    s = evaluate_predictions(preds, scenes, ids)[1]
    print(f"[{'PASS' if bad == 0 else 'FAIL'}] {len(ids)} images: every scored key answered with an allowed value "
          f"({bad} invalid); accuracy real {s['real']['accuracy']:.4f}, synthetic {s['synthetic']['accuracy']:.4f} "
          f"(optimistic: training images); {np.mean(secs[1:]):.2f} s/image on {system.device}")

    # 5) compare with another version
    if args.compare:
        other, _ = load_system(args.compare)
        diff = tot = 0
        for i in ids:
            q = other.predict(Image.open(scenes[i].image_path).convert("RGB"))
            for f in SCORED_FEATURES:
                tot += 1
                diff += preds[i].get(f) != q.get(f)
        print(f"[INFO] answers differing from {args.compare.name}: {diff}/{tot} ({diff / tot:.2%})")
    print("LOCAL CHECK PASSED" if ok else "LOCAL CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
