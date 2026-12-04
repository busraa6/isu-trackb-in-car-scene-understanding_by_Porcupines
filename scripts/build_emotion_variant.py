"""Build a copy of a submission folder whose driver-emotion module uses another SigLIP2 checkpoint (zero-shot).

The module is defined by weights/emotion.json (prompts, face crop, logit scale 100, threshold) and two artefacts:
  weights/<path>/              the vision tower in float16 + its preprocessor config
  weights/emotion_text.npz     L2-normalised text embeddings of the prompts (happy prompts first) and n_pos
Prompts, crop, scale and threshold are kept; only the checkpoint changes. Text embeddings are computed as for the
submitted module (padding="max_length", max_length=64, get_text_features, L2 normalisation). With --check, the text
embeddings of the base folder are recomputed with the same code and compared with the stored ones.
With --as-fast the base module is kept and the new checkpoint is added as the first stage of a cascade
(weights/emotion_fast.json with "band", weights/emotion_fast_text.npz), as read by submission v11.

Usage: python scripts/build_emotion_variant.py --base <folder> --out <folder> --repo google/siglip2-so400m-patch14-224
                                               --revision <sha> [--check]
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch


def text_embeddings(model, proc, prompts):
    with torch.inference_mode():
        t = proc(text=prompts, padding="max_length", max_length=64, return_tensors="pt")
        e = model.get_text_features(**t)
    return torch.nn.functional.normalize(e.float(), dim=-1).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--check", action="store_true", help="also recompute the base module's text embeddings")
    ap.add_argument("--as-fast", action="store_true", help="add as the first stage of a cascade (v11)")
    ap.add_argument("--band", type=float, default=0.25, help="--as-fast: second stage when |score - threshold| < band")
    args = ap.parse_args()
    from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoProcessor, SiglipVisionModel

    cfg = json.loads((args.base / "weights" / "emotion.json").read_text())
    prompts = cfg["prompts_happy"] + cfg["prompts_serious"]
    if args.check:
        m = AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"], dtype=torch.float32).eval()
        p = AutoProcessor.from_pretrained(cfg["model"], revision=cfg["revision"])
        stored = np.load(args.base / "weights" / "emotion_text.npz")["text"]
        print(f"check {cfg['model']}: max |recomputed - stored| text embedding = "
              f"{float(np.abs(text_embeddings(m, p, prompts) - stored).max()):.2e}", flush=True)
        del m

    if args.out.exists():
        shutil.rmtree(args.out)
    shutil.copytree(args.base, args.out, symlinks=True,
                    ignore=None if args.as_fast else shutil.ignore_patterns(cfg["path"]))
    name = args.repo.split("/")[-1] + "-vision"
    model = AutoModel.from_pretrained(args.repo, revision=args.revision, dtype=torch.float32).eval()
    proc = AutoProcessor.from_pretrained(args.repo, revision=args.revision)
    text = text_embeddings(model, proc, prompts)
    text_file = "emotion_fast_text.npz" if args.as_fast else "emotion_text.npz"
    np.savez(args.out / "weights" / text_file, text=text, n_pos=np.int64(len(cfg["prompts_happy"])))
    del model
    vcfg = AutoConfig.from_pretrained(args.repo, revision=args.revision).vision_config
    SiglipVisionModel.from_pretrained(args.repo, revision=args.revision, config=vcfg,
                                      dtype=torch.float16).save_pretrained(args.out / "weights" / name)
    AutoImageProcessor.from_pretrained(args.repo, revision=args.revision).save_pretrained(args.out / "weights" / name)
    (args.out / "weights" / name / "NOTICE.txt").write_text(
        f"Vision tower of {args.repo} (revision {args.revision}),\n"
        "saved in float16 without changes. License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).\n")
    pre = json.loads((args.out / "weights" / name / "preprocessor_config.json").read_text())
    cfg.update(model=args.repo, revision=args.revision, path=name)
    if args.as_fast:
        cfg["band"] = args.band
    (args.out / "weights" / ("emotion_fast.json" if args.as_fast else "emotion.json")).write_text(json.dumps(cfg, indent=1))
    print(f"{args.out}: {args.repo}@{args.revision[:8]}, input {pre['size']}, resample {pre['resample']}, "
          f"text {text.shape}", flush=True)


if __name__ == "__main__":
    main()
