"""C: SigLIP2 features of the person crops, as an extra, language-grounded input for the v5 heads.

For 7 crops of the v5 layout (driver seat, driver face/torso/lap, rear-right/rear-left/co-driver faces) this
stores, per image:
  emb    [N, 7, 1152]  L2-normalised SigLIP2-so400m image embedding (float16)
  score  [N, 7, 3]     zero-shot prompt scores per kind (emotion, phone, safety_belt): mean logit of the positive
                       prompts - mean logit of the negative prompts (the prompts of scripts/a_signals.py)
The crops are cut exactly as in isu.crops14, and the jobs/augmentations are those of scripts/extract_crops14.py
(same ids, same per-image sensor_v1 draws from (2026, scene id), same 14 perturbations), so these features line
up row by row with the DINOv3 features of the G experiment.

Usage:
  python scripts/extract_siglip2.py --jobs clean pert --out cache/c/siglip2      # e.g. GPU 0
  python scripts/extract_siglip2.py --jobs sensor_v1 --out cache/c/siglip2       # e.g. GPU 1
  python scripts/extract_siglip2.py --quick 8 --out cache/c_quick/siglip2        # CPU dry run
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.crops14 import LAYOUT, W, H, image_rng, sensor_v1  # noqa: E402
from isu.robustness import all_perturbations  # noqa: E402
from a_signals import PROMPTS  # noqa: E402
from extract_crops14 import AUG_SEED, job_list  # noqa: E402

REPO = "google/siglip2-so400m-patch14-384"
CROPS = ["driver", "face", "torso", "lap", "rr_face", "rl_face", "cd_face"]
KINDS = ["emotion", "phone", "safety_belt"]


def person_crops(image, transform=None):
    """The 7 crops as PIL images, cut like isu.crops14.crops14 (same transform semantics)."""
    image = image.convert("RGB")
    small = image if image.size == (W, H) else image.resize((W, H), Image.BICUBIC)
    if transform is not None:
        small = transform(small)
        image = small
    s = image.size[0] / W
    out = []
    for n in CROPS:
        if n in LAYOUT["driver_boxes"]:
            out.append(image.crop(tuple(round(v * s) for v in LAYOUT["driver_boxes"][n])))
        else:
            out.append(small.crop(LAYOUT["boxes"][n]))
    return out


class CropSet(torch.utils.data.Dataset):
    def __init__(self, scenes, ids, mode, image_processor):
        self.paths = [str(scenes[i].image_path) for i in ids]
        self.ids, self.mode, self.ip = ids, mode, image_processor

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        im = Image.open(self.paths[k])
        if self.mode == "sensor_v1":
            rng = image_rng(AUG_SEED, self.ids[k])
            crops = person_crops(im, lambda x: sensor_v1(x, rng))
        elif self.mode.startswith("pert__"):
            crops = person_crops(im, all_perturbations()[self.mode[6:]][1])
        else:
            crops = person_crops(im)
        return self.ip(images=crops, return_tensors="pt")["pixel_values"]


class SigLIP2:
    def __init__(self, device):
        from transformers import AutoModel, AutoProcessor
        self.device = device
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(REPO, dtype=dtype).eval().to(device)
        self.proc = AutoProcessor.from_pretrained(REPO)
        with torch.inference_mode():
            texts, self.slices = [], []
            for kind in KINDS:
                pos, neg = PROMPTS[kind]
                self.slices.append((len(texts), len(pos), len(neg)))
                texts += pos + neg
            t = self.proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(device)
            e = self.model.get_text_features(**t)
            self.text = e / e.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def __call__(self, pixels):                    # [B, 7, 3, 384, 384] -> emb [B, 7, D], score [B, 7, 3]
        b, c = pixels.shape[:2]
        v = self.model.get_image_features(pixel_values=pixels.flatten(0, 1).to(self.device, self.model.dtype))
        v = v / v.norm(dim=-1, keepdim=True)
        logits = (v @ self.text.T) * self.model.logit_scale.exp() + self.model.logit_bias
        scores = torch.stack([logits[:, a:a + p].mean(1) - logits[:, a + p:a + p + n].mean(1)
                              for a, p, n in self.slices], 1)
        return v.view(b, c, -1).float().cpu().numpy(), scores.view(b, c, -1).float().cpu().numpy()


def run_job(enc, scenes, ids, mode, path, args):
    if path.exists():
        z = np.load(path)
        assert list(z["ids"]) == list(ids), f"{path}: cached ids differ"
        print(f"{mode}: cached ({len(ids)})", flush=True)
        return
    part = path.with_suffix(".partial.npz")
    embs, scs, start = [], [], 0
    if part.exists():
        z = np.load(part)
        assert list(z["ids"]) == list(ids)
        embs, scs, start = [z["emb"]], [z["score"]], int(z["done"])
        print(f"{mode}: resuming at {start}/{len(ids)}", flush=True)
    ds = torch.utils.data.Subset(CropSet(scenes, ids, mode, enc.proc.image_processor), range(start, len(ids)))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=args.workers, shuffle=False)
    t0, done, since = time.time(), start, 0
    for px in dl:
        e, s = enc(px)
        embs.append(e.astype(np.float16))
        scs.append(s.astype(np.float32))
        done += len(px)
        since += len(px)
        if since >= args.checkpoint and done < len(ids):
            tmp = part.with_name(part.name + ".tmp.npz")
            np.savez(tmp, ids=np.array(ids), emb=np.concatenate(embs), score=np.concatenate(scs), done=done)
            tmp.replace(part)
            since = 0
        if done == len(ids) or (done - start) % (args.batch * 25) < args.batch:
            rate = (done - start) / max(time.time() - t0, 1e-9)
            print(f"  {mode}: {done}/{len(ids)}  {rate:.1f} img/s", flush=True)
    np.savez(path, ids=np.array(ids), emb=np.concatenate(embs), score=np.concatenate(scs),
             crops=np.array(CROPS), kinds=np.array(KINDS))
    part.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", nargs="+", default=["clean", "sensor_v1", "pert"])
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "c" / "siglip2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--checkpoint", type=int, default=400)
    ap.add_argument("--quick", type=int, default=0, metavar="N")
    args = ap.parse_args()
    scenes = CV.load_scenes()
    sets, _ = CV.sets_and_folds(scenes)
    if args.quick:                                  # same subset as extract_crops14 --quick
        sets = CV.subsample(sets, args.quick)
        sets["real"], sets["paired_syn"] = sets["real"][:4], sets["paired_syn"][:4]
    args.out.mkdir(parents=True, exist_ok=True)
    enc = SigLIP2(args.device)
    jobs = job_list(args.jobs, sets)
    if args.quick and "pert" in args.jobs:
        jobs = jobs[:3]
    for mode, ids in jobs:
        run_job(enc, scenes, ids, mode, args.out / f"{mode}.npz", args)


if __name__ == "__main__":
    main()
