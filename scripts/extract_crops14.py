"""Extract frozen DINOv3-base features of the 14 v5 crops ([N, 14, 1536], float16) for the G experiment.

Jobs (each one file <out>/<job>.npz with `ids` and `feats`):
  clean        syn_pool + paired_syn + real, no augmentation
  sensor_v1    syn_pool + paired_syn with one sensor_v1 augmentation per image (seed 2026; real photos stay
               clean, as in the v5 recipe)
  pert         val_syn under each of the 14 perturbations of isu.robustness -> pert__<name>.npz
The preprocessing is that of the v5 system.py (isu.crops14), the encoder runs in fp32 like system.py.

Resumable: a partial file is written every --checkpoint images; rerunning the same command continues from it.
Augmentations are drawn per image from (seed, scene id), so a resumed run gives exactly the same features.

Usage:
  python scripts/extract_crops14.py --jobs clean pert --out cache/g/features            # e.g. GPU 0
  python scripts/extract_crops14.py --jobs sensor_v1 --out cache/g/features             # e.g. GPU 1
  python scripts/extract_crops14.py --quick 24 --out cache/g_quick/features             # CPU dry run
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.crops14 import DINO_REPO, crops14, embed14, image_rng, sensor_v1  # noqa: E402
from isu.robustness import all_perturbations  # noqa: E402

AUG_SEED = 2026
LOCAL_DINO = ROOT / "submission" / "track_b_v5" / "weights" / "dinov3-vitb16"


class CropSet(torch.utils.data.Dataset):
    def __init__(self, scenes, ids, mode):
        self.paths = [str(scenes[i].image_path) for i in ids]
        self.ids, self.mode = ids, mode            # perturbation functions are looked up lazily (picklable dataset)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        im = Image.open(self.paths[k])
        if self.mode == "sensor_v1":
            rng = image_rng(AUG_SEED, self.ids[k])
            return crops14(im, lambda x: sensor_v1(x, rng))
        if self.mode.startswith("pert__"):
            return crops14(im, all_perturbations()[self.mode[6:]][1])
        return crops14(im)


def load_model(device, model_path=None):
    from transformers import AutoModel
    src = model_path or (LOCAL_DINO if (LOCAL_DINO / "model.safetensors").exists() else DINO_REPO)
    model = AutoModel.from_pretrained(src, dtype=torch.float32).eval().to(device)
    print(f"encoder: {src} on {device}", flush=True)
    return model


def run_job(model, scenes, ids, mode, path, device, batch, workers, checkpoint):
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids), f"{path}: cached ids differ"
        print(f"{mode}: cached ({len(ids)})", flush=True)
        return
    part = path.with_suffix(".partial.npz")
    out, start = [], 0
    if part.exists():
        z = np.load(part)
        assert list(z["ids"]) == list(ids), f"{part}: cached ids differ"
        out, start = [z["feats"]], int(z["done"])
        print(f"{mode}: resuming at {start}/{len(ids)}", flush=True)
    ds = torch.utils.data.Subset(CropSet(scenes, ids, mode), range(start, len(ids)))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False,
                                     pin_memory=device.startswith("cuda"))
    t0, done, since = time.time(), start, 0
    with torch.inference_mode():
        for full, rest in dl:
            f = embed14(model, full.to(device, non_blocking=True), rest.to(device, non_blocking=True))
            out.append(f.float().cpu().numpy().astype(np.float16))
            done += len(full)
            since += len(full)
            if since >= checkpoint and done < len(ids):
                tmp = part.with_name(part.name + ".tmp.npz")
                np.savez(tmp, ids=np.array(ids), feats=np.concatenate(out), done=done)
                tmp.replace(part)
                since = 0
            if done == len(ids) or (done - start) % (batch * 25) < batch:
                rate = (done - start) / max(time.time() - t0, 1e-9)
                print(f"  {mode}: {done}/{len(ids)}  {rate:.1f} img/s  ~{(len(ids) - done) / max(rate, 1e-9) / 60:.0f} min left",
                      flush=True)
    X = np.concatenate(out)
    assert len(X) == len(ids)
    np.savez(path, ids=np.array(ids), feats=X)
    part.unlink(missing_ok=True)


def job_list(names, sets):
    jobs = []
    for name in names:
        if name == "clean":
            jobs.append(("clean", sets["syn_pool"] + sets["paired_syn"] + sets["real"]))
        elif name == "sensor_v1":
            jobs.append(("sensor_v1", sets["syn_pool"] + sets["paired_syn"]))
        elif name == "pert":
            jobs += [(f"pert__{p}", sets["val_syn"]) for p in all_perturbations()]
        else:
            raise ValueError(name)
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", nargs="+", default=["clean", "sensor_v1", "pert"])
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "g" / "features")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checkpoint", type=int, default=400, help="images between partial saves")
    ap.add_argument("--model", type=Path, help="local DINOv3 folder (default: submission v5 copy or the HF repo)")
    ap.add_argument("--quick", type=int, default=0, metavar="N", help="CPU dry run with N synthetic scenes")
    args = ap.parse_args()
    scenes = CV.load_scenes()
    sets, _ = CV.sets_and_folds(scenes)
    if args.quick:
        sets = CV.subsample(sets, args.quick)
        sets["real"], sets["paired_syn"] = sets["real"][:4], sets["paired_syn"][:4]
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.device, args.model)
    jobs = job_list(args.jobs, sets)
    if args.quick:
        jobs = jobs[:3] if "pert" in args.jobs else jobs
    t = time.time()
    for mode, ids in jobs:
        run_job(model, scenes, ids, mode, args.out / f"{mode}.npz", args.device, args.batch, args.workers,
                args.checkpoint)
    print(f"done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
