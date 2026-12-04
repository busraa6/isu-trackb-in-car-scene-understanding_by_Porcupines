"""Robustness of the cascaded driver-emotion module (v11) against the submitted v7f, under the 14 label-preserving
perturbations of isu.robustness, on a GPU.

v11 and v7f share the DINOv3 crops and classifier heads; only the driver-emotion path differs (v7f: SigLIP2-384 on every
image; v11: SigLIP2-256 first, the 384 module only when the first score is within the band of the threshold). The test
therefore asks whether the cascade stays as reliable as v7f when the input shifts away from the training distribution.

Conditions: "clean" (original image), "clean_960" (resized to 960x540 only) and the 14 perturbations: on synthetic
renders (960x540) exactly as in the earlier robustness tests; on real photos at full resolution, with shifts and blur
radius scaled to the image width (see apply()). Sets: the 30 real photos and an evenly spaced
sample of the synthetic renders (--n-syn). These are training images; the test compares the two systems on the same
inputs, it does not estimate hidden-test accuracy.
Per condition, set and system: accuracy on all scored features, driver-emotion accuracy, errors per feature, answers
that differ between the systems, and for v11 how often the second stage ran and how often the first stage decided
alone and was wrong while v7f was right (the failure mode the cascade adds).
Output: one JSON (--out).

Usage (GPU): python scripts/bench_robust_v11.py --v7f <dir> --v11 <dir> --out robust_v11.json [--n-syn 500] [--dry-cpu]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bench_speed import CV, Image, comparable_features, DEFAULT_IGNORED_FEATURES, normalize, load_system  # noqa: E402
from isu.robustness import all_perturbations  # noqa: E402

W, H = 960, 540


def _scaled(name, s):
    """The perturbation `name` of isu.robustness for an image s times wider than 960 px (geometry and blur scaled)."""
    from isu import robustness as R
    table = {"shift_x10": lambda: R._translate(10 * s, 0), "shift_x20": lambda: R._translate(20 * s, 0),
             "shift_y20": lambda: R._translate(0, 20 * s), "shift_xy40": lambda: R._translate(40 * s, 40 * s),
             "blur_r2": lambda: R._blur(2 * s)}
    return table[name]() if name in table else all_perturbations()[name][1]


def conditions():
    out = {"clean": None, "clean_960": "resize"}
    out.update({name: name for name in all_perturbations()})
    return out


def apply(im, cond):
    """Synthetic renders (960x540) get the perturbation as in the earlier tests. Real photos (1920x1080) get it at full
    resolution with shifts and blur radius scaled, because the driver-face crop is cut at full resolution and
    downscaling alone already changes it ("clean_960" shows that effect separately)."""
    if cond is None:
        return im
    if cond == "resize":
        return im if im.size == (W, H) else im.resize((W, H), Image.BICUBIC)
    return _scaled(cond, im.size[0] / W)(im)


@torch.inference_mode()
def emotion_scores(s, im):
    """(score used for the answer, first-stage score, second stage ran) for v11; (score, score, False) for v7f."""
    first = float(s._run(im)[1])
    if getattr(s, "fast", None) is None:
        return first, first, False
    used, _, second = s.emotion_decision(im, first)
    return float(used), first, bool(second)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--v7f", type=Path, required=True)
    ap.add_argument("--v11", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-syn", type=int, default=500)
    ap.add_argument("--dry-cpu", action="store_true", help="code-path test on a CPU (tiny sets, 3 conditions)")
    args = ap.parse_args()
    assert torch.cuda.is_available() or args.dry_cpu, "needs a GPU"
    scenes = CV.load_scenes(require_extra=False)
    sets, _ = CV.sets_and_folds(scenes)
    syn_all = sorted(sets["syn_pool"] + sets["paired_syn"])
    syn = syn_all[:: max(1, len(syn_all) // args.n_syn)][: args.n_syn]
    real = sorted(sets["real"])
    conds = conditions()
    if args.dry_cpu:
        real, syn = real[:2], syn[:2]
        conds = {k: conds[k] for k in ("clean", "shift_x20", "blur_r2")}
    systems = {"v7f": load_system(args.v7f, "sys_v7f", {}), "v11": load_system(args.v11, "sys_v11", {})}
    assert getattr(systems["v11"], "fast", None) is not None, "v11 folder without the first stage"

    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "n_real": len(real),
           "n_syn": len(syn), "conditions": {}}
    t0 = time.time()
    for ci, (cname, fn) in enumerate(conds.items()):
        c = {}
        for set_name, ids in (("real", real), ("synthetic", syn)):
            st = {k: {"scored": 0, "correct": 0, "emotion_n": 0, "emotion_correct": 0, "errors_by_feature": {},
                      "emotion_errors": []} for k in systems}
            st["v11"].update(second_stage=0, first_stage_alone_wrong_v7f_right=0, first_stage_alone_wrong=[])
            diff = {"answers_differing": 0, "emotion_differing": 0}
            for i in ids:
                im = apply(Image.open(scenes[i].image_path).convert("RGB"), fn)
                exp = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES)
                y = scenes[i].label.get("driver_emotion")
                pred, emo = {}, {}
                for k, s in systems.items():
                    p = s.predict(im)
                    pred[k], emo[k] = p, emotion_scores(s, im)
                    o = st[k]
                    o["scored"] += len(exp)
                    for f, v in exp.items():
                        ok = normalize(p.get(f)) == normalize(v)
                        o["correct"] += ok
                        if not ok:
                            o["errors_by_feature"][f] = o["errors_by_feature"].get(f, 0) + 1
                    if "driver_emotion" in exp:
                        ok = normalize(p.get("driver_emotion")) == normalize(y)
                        o["emotion_n"] += 1
                        o["emotion_correct"] += ok
                        if not ok:
                            o["emotion_errors"].append({"id": i, "score": round(emo[k][0], 4)})
                used, first, second = emo["v11"]
                o = st["v11"]
                o["second_stage"] += second
                if "driver_emotion" in exp and not second:
                    v11_ok = normalize(pred["v11"].get("driver_emotion")) == normalize(y)
                    v7f_ok = normalize(pred["v7f"].get("driver_emotion")) == normalize(y)
                    if not v11_ok:
                        o["first_stage_alone_wrong"].append({"id": i, "first": round(first, 4),
                                                             "v7f": round(emo["v7f"][0], 4)})
                        o["first_stage_alone_wrong_v7f_right"] += v7f_ok
                keys = set(pred["v7f"]) | set(pred["v11"])
                diff["answers_differing"] += sum(pred["v7f"].get(f) != pred["v11"].get(f) for f in keys)
                diff["emotion_differing"] += pred["v7f"].get("driver_emotion") != pred["v11"].get("driver_emotion")
            for o in st.values():
                o["accuracy"] = o["correct"] / max(1, o["scored"])
                o["emotion_accuracy"] = o["emotion_correct"] / max(1, o["emotion_n"])
            c[set_name] = {**st, "v11_vs_v7f": diff}
        res["conditions"][cname] = c
        r, y_ = c["real"], c["synthetic"]
        print(f"[{ci + 1}/{len(conds)}] {cname:12s} real emo v7f {r['v7f']['emotion_accuracy']:.3f} "
              f"v11 {r['v11']['emotion_accuracy']:.3f} | syn emo v7f {y_['v7f']['emotion_accuracy']:.4f} "
              f"v11 {y_['v11']['emotion_accuracy']:.4f} | acc real {r['v7f']['accuracy']:.4f}/{r['v11']['accuracy']:.4f} "
              f"| 2nd stage real {r['v11']['second_stage']} syn {y_['v11']['second_stage']} "
              f"| v11-only emotion errors {r['v11']['first_stage_alone_wrong_v7f_right'] + y_['v11']['first_stage_alone_wrong_v7f_right']} "
              f"| {(time.time() - t0) / 60:.1f} min", flush=True)
        args.out.write_text(json.dumps(res, indent=1))  # partial results survive a timeout
    res["minutes"] = (time.time() - t0) / 60
    args.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
