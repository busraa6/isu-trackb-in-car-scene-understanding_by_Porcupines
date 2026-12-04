"""v10 benchmark on a GPU: start-up time, predict() time, answers and driver-emotion quality against v7f.

Systems: v7f (reference, as submitted) and any number of NAME=FOLDER variants (e.g. v10 with the submitted emotion
module, v10 with a smaller-input SigLIP2 checkpoint). Measurements:
  1. Start-up, each system in a fresh Python process (as the evaluator starts one container per run): seconds to
     import torch, to import system.py, to run create_system("cuda"), and the steps inside create_system
     (ISU_PROFILE_LOAD=1). Repeated --load-reps times; the first run also pays the disk reads.
  2. predict() time per image, timed like the evaluator, interleaved over the systems (30 real photos and
     --time-n renders); estimated official time per scene = (start-up + 530 x mean predict) / 530.
  3. On every image: answers differing from v7f (all keys, and the labelled ones), accuracy against the labels,
     max |head score change| next to the v7f decision margins, and for driver_emotion: errors at the fixed threshold
     on real photos and renders, AUC on the real photos, and the smallest distance of a score to the threshold.
Output: one JSON (--out).

Cascaded emotion modules (submission v11, system.fast set): the answer comes from emotion_decision(); the raw scores of
both stages are saved for every image ("cascade_scores") with whether the second stage ran, so that other bands can be
replayed offline.

Usage (GPU): python scripts/bench_v10.py --v7f <dir> --variant v10=<dir> --variant v10_e224=<dir> --out bench_v10.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bench_compile import decide, head_scores, margin, outputs, MARGIN_BINS  # noqa: E402
from bench_speed import CV, Image, comparable_features, DEFAULT_IGNORED_FEATURES, normalize, SCORED_FEATURES  # noqa: E402
from bench_speed import load_system, time_predict  # noqa: E402

STARTUP = r'''
import json, os, sys, time
t0 = time.perf_counter()
import torch
t_torch = time.perf_counter() - t0
sys.path[:0] = [sys.argv[2]]
import importlib.util
spec = importlib.util.spec_from_file_location("system", os.path.join(sys.argv[1], "system.py"))
mod = importlib.util.module_from_spec(spec); sys.modules["system"] = mod; spec.loader.exec_module(mod)
t_import = time.perf_counter() - t0
s = mod.create_system("cuda")
torch.cuda.synchronize()
t_create = time.perf_counter() - t0
print("STARTUP " + json.dumps({"import_torch": t_torch, "import_system": t_import, "after_create_system": t_create,
                               "create_system_steps": getattr(s, "load_times", None)}))
'''


def startup(folder, reps):
    env = {**os.environ, "ISU_PROFILE_LOAD": "1", "HF_HUB_OFFLINE": "1"}
    runs = []
    for _ in range(reps):
        r = subprocess.run([sys.executable, "-c", STARTUP, str(folder), str(ROOT / "Starterkit-ICSE-2027" / "track_b")],
                           env=env, capture_output=True, text=True)
        line = [x for x in r.stdout.splitlines() if x.startswith("STARTUP ")]
        if r.returncode or not line:
            runs.append({"error": r.stderr[-2000:]})
            continue
        runs.append(json.loads(line[0][8:]))
    return runs


def auc(s, y):
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def evaluate(systems, scenes, ids, real_ids):
    """Answers vs v7f + emotion quality, one pass over the images."""
    ref = systems["v7f"]
    names = list(systems)
    real = set(real_ids)
    st = {k: {"images": 0, "answers_differing": 0, "scored_answers_differing": 0, "max_abs_feature_diff": 0.0,
              "max_abs_score_change": 0.0, "correct": 0, "scored": 0, "flips": []} for k in names if k != "v7f"}
    emo = {k: {"score": [], "y": [], "real": [], "ids": []} for k in names}
    cascade = {k: [] for k, s in systems.items() if getattr(s, "fast", None) is not None}
    margins = []
    for n, i in enumerate(ids):
        im = Image.open(scenes[i].image_path).convert("RGB")
        exp = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES)
        y = scenes[i].label.get("driver_emotion")
        out = {k: outputs(s, im) for k, s in systems.items()}
        for k in cascade:  # final emotion score of the cascade + both raw scores
            s = systems[k]
            first = out[k][1]
            used, thr, second = s.emotion_decision(im, first)
            assert thr == s.emo_thr
            with torch.inference_mode():
                img = s._upload(im).permute(2, 0, 1)[None].to(torch.int32)
                slow = float(s._emotion(img, img.shape[-1] / 960, s.emo))
            cascade[k].append({"id": i, "real": i in real, "label": y, "fast": first, "slow": slow, "second_stage": second})
            out[k] = (out[k][0], used)
        rx, re_ = out["v7f"]
        rs = head_scores(ref, rx)
        rp = decide(ref, rs, re_)
        margins.extend(margin(v) for v in rs.values())
        for k, (x, e) in out.items():
            if y is not None:
                emo[k]["score"].append(e)
                emo[k]["y"].append(normalize(y) == "HAPPY")
                emo[k]["real"].append(i in real)
                emo[k]["ids"].append(i)
            if k == "v7f":
                continue
            s = systems[k]
            sc = head_scores(s, x)
            p = decide(s, sc, e)
            o = st[k]
            o["images"] += 1
            o["max_abs_feature_diff"] = max(o["max_abs_feature_diff"], float(np.abs(x - rx).max()))
            o["max_abs_score_change"] = max(o["max_abs_score_change"], max(float(np.abs(sc[f] - rs[f]).max()) for f in rs))
            diff = [f for f in SCORED_FEATURES if p.get(f) != rp.get(f)]
            o["answers_differing"] += len(diff)
            o["scored_answers_differing"] += sum(f in exp for f in diff)
            for f in diff[: max(0, 60 - len(o["flips"]))]:
                o["flips"].append({"image": i, "feature": f, "ref": rp.get(f), "new": p.get(f), "label": exp.get(f)})
            o["scored"] += len(exp)
            o["correct"] += sum(normalize(p.get(f)) == normalize(v) for f, v in exp.items())
        if n % 500 == 0:
            print(f"  evaluate {n}/{len(ids)}", flush=True)
    for o in st.values():
        o["accuracy"] = o["correct"] / max(1, o["scored"])
    m = np.array(margins)
    res = {"answers_vs_v7f": st, "cascade_scores": cascade,
           "cascade_second_stage": {k: {"real": sum(r["second_stage"] for r in v if r["real"]),
                                        "synthetic": sum(r["second_stage"] for r in v if not r["real"])}
                                    for k, v in cascade.items()},
           "v7f_head_margins": {"min": float(m.min()), "below": {str(b): int((m < b).sum()) for b in MARGIN_BINS}},
           "emotion": {}}
    for k, d in emo.items():
        s, y, r, idl = np.array(d["score"]), np.array(d["y"]), np.array(d["real"]), np.array(d["ids"])
        thr = systems[k].emo_thr
        dist = np.abs(s - thr)
        row = {"threshold": thr}
        for part, mask in (("real", r), ("synthetic", ~r)):
            wrong = (s[mask] >= thr) != y[mask]
            row[part] = {"n": int(mask.sum()), "happy": int(y[mask].sum()), "errors": int(wrong.sum()),
                         "auc": auc(s[mask], y[mask]), "min_dist_to_threshold": float(dist[mask].min()),
                         "below_0.05": int((dist[mask] < 0.05).sum()), "below_0.1": int((dist[mask] < 0.1).sum()),
                         "error_ids": [str(v) for v in idl[mask][wrong][:20]]}
            # scores of the real photos, for a close look at the separation
            if part == "real":
                row[part]["happy_scores"] = sorted(map(float, s[mask][y[mask]]))
                row[part]["serious_scores_top"] = sorted(map(float, s[mask][~y[mask]]))[-5:]
        res["emotion"][k] = row
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--v7f", type=Path, required=True)
    ap.add_argument("--variant", action="append", default=[], help="NAME=FOLDER")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--load-reps", type=int, default=3)
    ap.add_argument("--time-n", type=int, default=200)
    ap.add_argument("--agree", default="all")
    ap.add_argument("--dry-cpu", action="store_true")
    args = ap.parse_args()
    assert torch.cuda.is_available() or args.dry_cpu, "needs a GPU"
    import transformers
    folders = {"v7f": args.v7f, **{v.split("=", 1)[0]: Path(v.split("=", 1)[1]) for v in args.variant}}
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__,
           "transformers": transformers.__version__, "folders": {k: str(v) for k, v in folders.items()}}
    print(json.dumps(res), flush=True)

    # 1) start-up in fresh processes
    if not args.dry_cpu:
        res["startup"] = {k: startup(f, args.load_reps) for k, f in folders.items()}
        for k, runs in res["startup"].items():
            print(k, json.dumps(runs), flush=True)

    scenes = CV.load_scenes(require_extra=False)
    sets, _ = CV.sets_and_folds(scenes)
    real_ids, syn_ids = sets["real"], sets["syn_pool"] + sets["paired_syn"]
    if args.dry_cpu:
        real_ids, syn_ids = real_ids[:3], syn_ids[:3]
    load = lambda ids: [Image.open(scenes[i].image_path).convert("RGB") for i in ids]  # noqa: E731
    real_im, syn_im = load(real_ids), load(syn_ids[: args.time_n])
    systems = {k: load_system(f, f"sys_{k}", {}) for k, f in folders.items()}

    # 2) predict() timing, interleaved
    timing = {k: {} for k in systems}
    for rep in range(2):
        for k, s in systems.items():
            timing[k][f"real_r{rep}"] = time_predict(s, real_im)
            timing[k][f"synthetic_r{rep}"] = time_predict(s, syn_im)
    for k in systems:
        r = np.mean([timing[k][f"real_r{i}"]["mean_ms"] for i in range(2)])
        y = np.mean([timing[k][f"synthetic_r{i}"]["mean_ms"] for i in range(2)])
        mix = float((30 * r + 500 * y) / 530)
        timing[k].update(real_mean_ms=float(r), synthetic_mean_ms=float(y), test_mix_mean_ms=mix)
        runs = [x for x in res.get("startup", {}).get(k, []) if "after_create_system" in x]
        if runs:
            warm = float(np.median([x["after_create_system"] for x in runs[1:]] or [runs[0]["after_create_system"]]))
            timing[k]["startup_s_median"] = warm
            timing[k]["est_seconds_per_scene"] = (warm + 530 * mix / 1000) / 530
        print(f"{k:12s} real {r:6.1f} ms  synthetic {y:6.1f} ms  mix {mix:6.1f} ms  "
              f"est/scene {timing[k].get('est_seconds_per_scene', float('nan')):.4f} s", flush=True)
    res["predict_ms"] = timing

    # 3) answers and emotion on every image
    ids = real_ids + (syn_ids if args.agree == "all" else syn_ids[: int(args.agree)])
    t = time.time()
    res.update(evaluate(systems, scenes, ids, real_ids))
    res["evaluated_images"], res["evaluate_minutes"] = len(ids), (time.time() - t) / 60
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"emotion": res["emotion"], "second_stage": res["cascade_second_stage"],
                      "answers": {k: {kk: v[kk] for kk in ("scored_answers_differing", "answers_differing",
                                                           "max_abs_score_change", "accuracy")}
                                  for k, v in res["answers_vs_v7f"].items()}}, indent=1), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
