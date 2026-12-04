"""v7 (PIL preprocessing) vs v7f (torch preprocessing), both fp32 on CPU: answers must be identical."""
import sys, time, importlib, json
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]  # repository root
sys.path[:0] = [str(R / "experiments" / "submission_build"), str(R / "Starterkit-ICSE-2027" / "track_b")]
import build_heads as B
from PIL import Image
torch.set_num_threads(6)
scenes, splits = B.load_all(), B.S.load()


def load(v):
    sys.path.insert(0, str(R / "submission" / v)); sys.modules.pop("system", None)
    m = importlib.import_module("system"); sys.path.pop(0); return m.create_system("cpu")


a, b = load("track_b_v7"), load("track_b_v7f")


def decide(s, x):
    out, marg = {}, {}
    for f, h in s.heads.items():
        if isinstance(h, str):
            continue
        idx, mean, scale, coef, intercept, classes = h
        sc = (((x[idx].reshape(1, -1) - mean) / scale) @ coef.T + intercept)[0]
        if sc.shape[0] == 1:
            out[f], marg[f] = int(sc[0] > 0), abs(float(sc[0]))
        else:
            o = np.sort(sc); out[f], marg[f] = int(sc.argmax()), float(o[-1] - o[-2])
    return out, marg


sets = {"real": splits["sets"]["real"], "paired_syn": splits["sets"]["paired_syn"], "val_syn": splits["sets"]["val_syn"]}
res = {}
for name, ids in sets.items():
    nd = 0; dmax = 0.0; rel = []; emo_d = []; minmarg = 1e9; t0 = time.time()
    for k, i in enumerate(ids):
        im = Image.open(scenes[i].image_path).convert("RGB")
        xa, xb = a.features(im), b.features(im)
        rel.append(float(np.abs(xa - xb).max() / np.abs(xa).max()))
        da, ma = decide(a, xa); db, _ = decide(b, xb)
        nd += sum(da[f] != db[f] for f in da)
        minmarg = min(minmarg, min(ma.values()))
        if name != "val_syn" or k < 30:
            ea, eb = a.emotion_score(im), b.emotion_score(im)
            emo_d.append(abs(ea - eb)); nd += (ea >= a.emo_thr) != (eb >= b.emo_thr)
    res[name] = {"images": len(ids), "answers_differing": int(nd), "max_rel_feature_diff": max(rel),
                 "emotion_images": len(emo_d), "max_emotion_score_diff": max(emo_d), "min_head_margin_v6": minmarg}
    print(name, json.dumps(res[name]), f"{time.time() - t0:.0f}s", flush=True)
Path(R / "experiments" / "results" / "v7f_agreement_cpu.json").write_text(json.dumps(res, indent=1))
