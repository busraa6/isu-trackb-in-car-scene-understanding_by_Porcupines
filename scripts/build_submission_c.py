"""Build the C submission: v5 heads with SigLIP2 features added to the person heads (final model, all data).

All heads are refitted with the exact v5 recipe (StandardScaler + LogisticRegression, C of v5, clean + sensor_v1
synthetic weight 1, real weight 20) on every usable scene (syn_pool + paired_syn + real). The person heads listed
in scripts/run_c_cv.ADD get the SigLIP2 columns of the chosen variant (score / embed / both) appended.

Output folder (--out, e.g. submission/track_b_v7):
  system.py              scripts/templates/system_c.py
  Dockerfile             downloads SigLIP2 at a pinned revision while the image is built (network is available then)
  weights/dinov3-vitb16  DINOv3-base weights, config and licence (as in v5)
  weights/heads.npz/json heads + SigLIP2 prompt text embeddings, logit scale/bias
Then --live N runs that system.py on N val_syn + 30 real images and compares its features and answers with the
cached ones (the features were extracted by scripts/extract_crops14.py and scripts/extract_siglip2.py).

Usage: python scripts/build_submission_c.py --dino <G>/features --siglip <C>/siglip2 --variant both --out submission/track_b_v7 --live 20
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from PIL import Image  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.crops14 import ALL14, DINO_REPO, LAYOUT  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, SCORED_FEATURES, comparable_features, normalize  # noqa: E402
from a_signals import PROMPTS  # noqa: E402
from extract_siglip2 import CROPS as SG_CROPS, KINDS, REPO as SG_REPO  # noqa: E402
from run_c_cv import ADD, extra_of, load_siglip  # noqa: E402
from run_g_cv import REAL_WEIGHT, fit_predict, load_feats  # noqa: E402

SG_REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
V5 = ROOT / "submission" / "track_b_v5"
DOCKERFILE = f"""FROM isu-challenge-base

# DINOv3 weights and the heads are files of this folder (weights/), read from /submission at run time.
# SigLIP2 (Apache-2.0) is downloaded while the image is built, at a pinned revision, into the base image's
# Hugging Face cache; the evaluation itself runs without network access and reads only that cache.
RUN hf download {SG_REPO} --revision {SG_REVISION} \\
 && chmod -R a+rX ${{HF_HOME:-/root/.cache/huggingface}}

ENV HF_HUB_OFFLINE=1 \\
    TRANSFORMERS_OFFLINE=1
"""


def text_embeddings():
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(SG_REPO, revision=SG_REVISION).eval()
    proc = AutoProcessor.from_pretrained(SG_REPO, revision=SG_REVISION)
    texts, slices = [], []
    for kind in KINDS:
        pos, neg = PROMPTS[kind]
        slices.append((len(texts), len(pos), len(neg)))
        texts += pos + neg
    with torch.inference_mode():
        t = proc(text=texts, padding="max_length", max_length=64, return_tensors="pt")
        e = model.get_text_features(**t)
        e = e / e.norm(dim=-1, keepdim=True)
    return (e.numpy().astype(np.float32), np.array(slices), np.float32(model.logit_scale.exp().item()),
            np.float32(model.logit_bias.item()))


def fit_all(variant, D, S, scenes, sets, n_jobs):
    cids, cX = D["clean"]
    aids, aX = D["sensor_v1"]
    sc_ids, s_emb, s_sc = S["clean"]
    sa_ids, sa_emb, sa_sc = S["sensor_v1"]
    assert cids == sc_ids and aids == sa_ids, "DINOv3 and SigLIP2 feature files are not aligned"
    ci, ai = {i: n for n, i in enumerate(cids)}, {i: n for n, i in enumerate(aids)}
    syn = [i for i in sets["syn_pool"] + sets["paired_syn"] if i in ci]
    real = [i for i in sets["real"] if i in ci]
    rc, ra, rr = [ci[i] for i in syn], [ai[i] for i in syn], [ci[i] for i in real]
    Dtr = np.concatenate([cX[rc], aX[ra], cX[rr]])
    Etr = np.concatenate([s_emb[rc], sa_emb[ra], s_emb[rr]])
    Str = np.concatenate([s_sc[rc], sa_sc[ra], s_sc[rr]])
    w = np.concatenate([np.ones(2 * len(syn)), np.full(len(real), REAL_WEIGHT)])
    exp = [comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES) for i in syn + syn + real]

    def job(f):
        h = LAYOUT["features"][f]
        idx = [ALL14.index(c) for c in h["crops"]]
        m = np.array([f in e for e in exp])
        y = np.array([normalize(e[f]) for e, mm in zip(exp, m) if mm])
        X = Dtr[m][:, idx].reshape(int(m.sum()), len(idx) * Dtr.shape[-1]).astype(np.float32)
        ex = extra_of(variant, f, Etr[m], Str[m]) if f in ADD else None
        if ex is not None:
            X = np.concatenate([X, ex], 1)
        return delayed(fit_predict)(f, X, y, w[m], h["C"], {})

    feats = [f for f in SCORED_FEATURES if "constant" not in LAYOUT["features"][f]]
    res = Parallel(n_jobs=n_jobs)(job(f) for f in feats)
    info = {"syn_scenes": len(syn), "real": len(real), "real_weight": REAL_WEIGHT}
    return {f: (classes, arrays) for f, classes, _, arrays in res}, info


def used_siglip(variant, f):
    out = []
    for crop, kind in ADD.get(f, []):
        if variant in ("embed", "both") or kind is not None:
            out.append([crop, kind if variant in ("score", "both") else None])
    return out


def export(heads, info, variant, out):
    w = out / "weights"
    (w / "dinov3-vitb16").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "scripts" / "templates" / "system_c.py", out / "system.py")
    (out / "Dockerfile").write_text(DOCKERFILE)
    for f in ("config.json", "LICENSE.md"):
        shutil.copy(V5 / "weights" / "dinov3-vitb16" / f, w / "dinov3-vitb16" / f)
    local = V5 / "weights" / "dinov3-vitb16" / "model.safetensors"
    if local.exists():
        shutil.copy(local, w / "dinov3-vitb16" / "model.safetensors")
    else:
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(DINO_REPO, "model.safetensors"), w / "dinov3-vitb16" / "model.safetensors")
    text, slices, scale, bias = text_embeddings()
    arrays = {"siglip/text": text, "siglip/slices": slices, "siglip/logit_scale": scale, "siglip/logit_bias": bias}
    meta = {"crops": ALL14, "boxes": {k: list(v) for k, v in LAYOUT["boxes"].items()},
            "driver_boxes": {k: list(v) for k, v in LAYOUT["driver_boxes"].items()}, "features": {},
            "siglip": {"repo": SG_REPO, "revision": SG_REVISION, "crops": SG_CROPS, "kinds": KINDS, "variant": variant},
            "train": {"recipe": "v5 + SigLIP2 person features (C)", "variant": variant, **info}}
    for f, (classes, a) in heads.items():
        meta["features"][f] = {"crops": LAYOUT["features"][f]["crops"], "C": LAYOUT["features"][f]["C"],
                               "classes": classes, "siglip": used_siglip(variant, f)}
        for k, v in a.items():
            arrays[f"{f}/{k}"] = np.asarray(v, np.float32)
    np.savez(w / "heads.npz", **arrays)
    (w / "heads.json").write_text(json.dumps(meta, indent=1))
    print(f"exported {out} ({len(heads)} heads, variant {variant})", flush=True)


def live(out, D, S, scenes, sets, n, device):
    """system.py of the export must reproduce the cached features and the training-side answers."""
    sys.path.insert(0, str(ROOT / "Starterkit-ICSE-2027" / "track_b"))
    sys.path.insert(0, str(out))
    import importlib
    sys.modules.pop("system", None)
    system = importlib.import_module("system")
    s = system.create_system(device)
    cids, cX = D["clean"]
    _, s_emb, s_sc = S["clean"]
    ci = {i: k for k, i in enumerate(cids)}
    ids = [i for i in sets["val_syn"][:n] + sets["real"] if i in ci]
    dd, de, ds, secs, agree, total = [], [], [], [], 0, 0
    for i in ids:
        im = Image.open(scenes[i].image_path)
        x, emb, sc = s.features(im)
        k = ci[i]
        dd.append(float(np.abs(x - cX[k]).max() / (np.abs(cX[k]).max() + 1e-9)))
        de.append(float(np.abs(emb - s_emb[k]).max()))
        ds.append(float(np.abs(sc - s_sc[k]).max()))
        t = time.time()
        out_live = s.predict(im)
        secs.append(time.time() - t)
        # same heads on the cached features
        x0, e0, s0 = cX[k].astype(np.float32), s_emb[k].astype(np.float32), s_sc[k]
        for f, h in s.heads.items():
            if isinstance(h, str):
                continue
            idx, extra, mean, scale, coef, intercept, classes = h
            z = (np.concatenate([x0[idx].reshape(-1), s._extra(extra, e0, s0)])[None] - mean) / scale
            pred = classes[int((z @ coef.T + intercept)[0, 0] > 0)]
            total += 1
            agree += pred == out_live[f]
    print(f"live check: answers {agree}/{total} agree (rules may change a few); max relative DINOv3 difference "
          f"{max(dd):.4f}, max SigLIP2 embedding difference {max(de):.4f}, max prompt-score difference {max(ds):.3f}; "
          f"{np.mean(secs[1:] or secs):.3f} s/image on {s.device}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dino", type=Path, required=True)
    ap.add_argument("--siglip", type=Path, required=True)
    ap.add_argument("--variant", choices=("score", "embed", "both"), required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "submission" / "track_b_v7")
    ap.add_argument("--live", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    scenes = CV.load_scenes(require_extra=False)
    sets, _ = CV.sets_and_folds(scenes)
    D, S = load_feats(args.dino), load_siglip(args.siglip)
    t = time.time()
    heads, info = fit_all(args.variant, D, S, scenes, sets, args.jobs)
    print(f"final heads fitted in {time.time() - t:.0f}s: {info}", flush=True)
    export(heads, info, args.variant, args.out)
    if args.live:
        live(args.out, D, S, scenes, sets, args.live, args.device)


if __name__ == "__main__":
    main()
