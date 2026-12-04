"""X2b: combine two frozen encoders by concatenating their per-crop features.

Uses only the features cached by x2_encoders.py (same 1,200 train subset), and the same
evaluation (E1 synthetic-only, E1-R real x20 5-fold grouped CV). The classifier sees both
encoders and decides per feature which dimensions matter, so no per-feature choice is made on
the 30 real photos.

Usage: .venv\\Scripts\\python.exe experiments\\x2b_combine.py [--combos dinov3_b16+siglip2_b16 ...]
Output: experiments/results/x2b_combine.json (separate file: x2_encoders.py rewrites its own json)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from x2_encoders import CACHE, OUT, S, evaluate, load_all  # noqa: E402

N_TRAIN = 1200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", nargs="+",
                    default=["dinov3_b16+siglip2_b16", "dinov3_b16+clip_b16", "dinov3_b16+dinov3_s16"])
    args = ap.parse_args()
    out_path = OUT / "x2b_combine.json"
    if not out_path.exists():
        out_path.write_text("{}")
    scenes = load_all()
    splits = S.load()
    files = {"train": f"train_n{N_TRAIN}", "real": "real", "val_syn": "val_syn", "paired_syn": "paired_syn"}

    for combo in args.combos:
        key = f"{combo}_n{N_TRAIN}"
        results = json.loads(out_path.read_text())
        if key in results:
            print(f"[{key}] already done", flush=True)
            continue
        print(f"=== {key}", flush=True)
        X, sets = {}, {}
        for s, f in files.items():
            parts = [np.load(CACHE / enc / f"{f}.npz") for enc in combo.split("+")]
            assert all(list(p["ids"]) == list(parts[0]["ids"]) for p in parts)
            sets[s] = list(parts[0]["ids"])
            X[s] = np.concatenate([p["feats"].astype(np.float32) for p in parts], axis=-1)
        r = evaluate(key, sets, scenes, splits, X)
        r["dim"] = int(X["real"].shape[-1])
        results[key] = r
        out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
