"""Speed and safety benchmark of torch.compile (v9) against the submitted inference path, on a GPU.

Systems (all with the same v7 weights):
  v7f           submission/track_b_v7f/system.py as submitted (reference)
  v8_graph      submission/track_b_v8 (CUDA graphs, no compilation)
  v9_default    submission/track_b_v9 with ISU_COMPILE=default
  v9_autotune   submission/track_b_v9 with ISU_COMPILE=max-autotune-no-cudagraphs (optional, --autotune)
Measurements:
  1. Load time (create_system, including compilation and graph capture) and whether compilation succeeded.
  2. predict() time per image, timed like the evaluator, interleaved over the systems, real photos and renders.
  3. Safety on every image, against v7f:
     - answers that differ (all 31 keys, and the scored ones against the labels), accuracy;
     - max |feature difference|, max |emotion score difference|;
     - max |head score change| (logit units) next to the decision margins of v7f (binary: |score|,
       multi-class: top1 - top2; emotion: |score - threshold|): a numeric change can only flip an answer whose
       margin is smaller than the change, so these two numbers tell how much room is left on unseen images.
Output: one JSON (--out).

Usage (GPU): python scripts/bench_compile.py --v7f <dir> --v8 <dir> --v9 <dir> --out bench_v9.json [--autotune]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bench_speed import CV, Image, comparable_features, DEFAULT_IGNORED_FEATURES, normalize, SCORED_FEATURES  # noqa: E402
from bench_speed import load_system, time_predict  # noqa: E402

MARGIN_BINS = (1e-3, 1e-2, 0.1, 0.5)


def head_scores(s, x):
    """{feature: score vector} of every trained head for the features x [14, 1536]."""
    out = {}
    for f, h in s.heads.items():
        if isinstance(h, str):
            continue
        idx, mean, scale, coef, intercept, _ = h
        z = (x[idx].reshape(1, -1) - mean) / scale
        out[f] = (z @ coef.T + intercept)[0]
    return out


def decide(s, scores, emo):
    """The answers predict() gives for these head scores and emotion score (heads, emotion, rules)."""
    out = {}
    for f, h in s.heads.items():
        if isinstance(h, str):
            out[f] = h
            continue
        sc, classes = scores[f], h[-1]
        out[f] = classes[int(sc[0] > 0) if sc.shape[0] == 1 else int(sc.argmax())]
    out["driver_emotion"] = "HAPPY" if emo >= s.emo_thr else "SERIOUS"
    return s._rules(out)


def margin(sc):
    if sc.shape[0] == 1:
        return abs(float(sc[0]))
    top = np.sort(sc)[::-1]
    return float(top[0] - top[1])


@torch.inference_mode()
def outputs(s, im):
    f, e = s._run(im)
    return f.float().cpu().numpy().astype(np.float64), float(e)


def safety(ref, others, scenes, ids):
    st = {k: {"images": 0, "answers_differing": 0, "scored_answers_differing": 0, "max_abs_feature_diff": 0.0,
              "max_abs_emotion_diff": 0.0, "max_abs_score_change": 0.0, "max_score_change_by_feature": {},
              "correct": 0, "scored": 0, "flips": []} for k in others}
    margins, emo_margins, ref_acc = [], [], {"correct": 0, "scored": 0}
    min_margin_by_feature = {}
    for n, i in enumerate(ids):
        im = Image.open(scenes[i].image_path).convert("RGB")
        exp = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES)
        rx, re_ = outputs(ref, im)
        rs = head_scores(ref, rx)
        rp = decide(ref, rs, re_)
        ref_acc["scored"] += len(exp)
        ref_acc["correct"] += sum(normalize(rp.get(f)) == normalize(v) for f, v in exp.items())
        for f, sc in rs.items():
            m = margin(sc)
            margins.append(m)
            min_margin_by_feature[f] = min(min_margin_by_feature.get(f, np.inf), m)
        emo_margins.append(abs(re_ - ref.emo_thr))
        for k, s in others.items():
            x, e = outputs(s, im)
            sc = head_scores(s, x)
            p = decide(s, sc, e)
            o = st[k]
            o["images"] += 1
            o["max_abs_feature_diff"] = max(o["max_abs_feature_diff"], float(np.abs(x - rx).max()))
            o["max_abs_emotion_diff"] = max(o["max_abs_emotion_diff"], abs(e - re_))
            for f in rs:
                c = float(np.abs(sc[f] - rs[f]).max())
                o["max_abs_score_change"] = max(o["max_abs_score_change"], c)
                o["max_score_change_by_feature"][f] = max(o["max_score_change_by_feature"].get(f, 0.0), c)
            diff = [f for f in SCORED_FEATURES if p.get(f) != rp.get(f)]
            o["answers_differing"] += len(diff)
            o["scored_answers_differing"] += sum(f in exp for f in diff)
            for f in diff[: max(0, 50 - len(o["flips"]))]:
                o["flips"].append({"image": i, "feature": f, "ref_margin": margin(rs[f]) if f in rs else abs(re_ - ref.emo_thr)})
            o["scored"] += len(exp)
            o["correct"] += sum(normalize(p.get(f)) == normalize(v) for f, v in exp.items())
        if n % 500 == 0:
            print(f"  safety {n}/{len(ids)}", flush=True)
    for o in st.values():
        o["accuracy"] = o["correct"] / max(1, o["scored"])
    ref_acc["accuracy"] = ref_acc["correct"] / max(1, ref_acc["scored"])
    m, em = np.array(margins), np.array(emo_margins)
    ref_margins = {
        "head_decisions": int(m.size), "head_min_margin": float(m.min()),
        "head_margin_below": {str(b): int((m < b).sum()) for b in MARGIN_BINS},
        "head_min_margin_by_feature": {f: float(v) for f, v in sorted(min_margin_by_feature.items(), key=lambda t: t[1])},
        "emotion_min_margin": float(em.min()), "emotion_margin_below": {str(b): int((em < b).sum()) for b in MARGIN_BINS},
    }
    return st, ref_acc, ref_margins


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--v7f", type=Path, required=True)
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--v9", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--autotune", action="store_true", help="also test ISU_COMPILE=max-autotune-no-cudagraphs")
    ap.add_argument("--agree", default="all", help="'all' or the number of synthetic images to check")
    ap.add_argument("--time-n", type=int, default=200, help="synthetic images for timing")
    ap.add_argument("--dry-cpu", action="store_true", help="code-path test on a CPU (tiny sets)")
    args = ap.parse_args()
    assert torch.cuda.is_available() or args.dry_cpu, "needs a GPU"
    import transformers
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__,
           "transformers": transformers.__version__}
    try:
        import triton
        res["triton"] = triton.__version__
    except ImportError:
        res["triton"] = None
    print(json.dumps(res), flush=True)
    scenes = CV.load_scenes(require_extra=False)
    sets, _ = CV.sets_and_folds(scenes)
    real_ids, syn_ids = sets["real"], sets["syn_pool"] + sets["paired_syn"]
    if args.dry_cpu:
        real_ids, syn_ids = real_ids[:2], syn_ids[:3]
    load = lambda ids: [Image.open(scenes[i].image_path).convert("RGB") for i in ids]  # noqa: E731
    real_im, syn_im = load(real_ids), load(syn_ids[: args.time_n])

    plan = [("v7f", args.v7f, {}), ("v8_graph", args.v8, {"ISU_CUDA_GRAPH": "1", "ISU_OVERLAP": "0"}),
            ("v9_default", args.v9, {"ISU_CUDA_GRAPH": "1", "ISU_OVERLAP": "0", "ISU_COMPILE": "default"})]
    if args.autotune:
        plan.append(("v9_autotune", args.v9, {"ISU_CUDA_GRAPH": "1", "ISU_OVERLAP": "0",
                                              "ISU_COMPILE": "max-autotune-no-cudagraphs"}))
    systems, res["load"] = {}, {}
    for name, folder, env in plan:
        t = time.time()
        s = load_system(folder, f"sys_{name}", env)
        systems[name] = s
        res["load"][name] = {"seconds": round(time.time() - t, 1),
                             "compiled": getattr(s, "_fn", None) is not None and s._fn != s._compute,
                             "graphs": sorted(map(list, getattr(s, "graphs", {}) or []))}
    print(json.dumps(res["load"], indent=1), flush=True)

    timing = {k: {} for k in systems}
    for rep in range(2):
        for k, s in systems.items():
            timing[k][f"real_r{rep}"] = time_predict(s, real_im)
            timing[k][f"synthetic_r{rep}"] = time_predict(s, syn_im)
    for k in systems:
        r = np.mean([timing[k][f"real_r{i}"]["mean_ms"] for i in range(2)])
        y = np.mean([timing[k][f"synthetic_r{i}"]["mean_ms"] for i in range(2)])
        timing[k]["real_mean_ms"], timing[k]["synthetic_mean_ms"] = float(r), float(y)
        timing[k]["test_mix_mean_ms"] = float((30 * r + 500 * y) / 530)
        print(f"{k:12s} real {r:6.1f} ms  synthetic {y:6.1f} ms  mix {timing[k]['test_mix_mean_ms']:6.1f} ms", flush=True)
    res["predict_ms"] = timing

    ids = real_ids + (syn_ids if args.agree == "all" else syn_ids[: int(args.agree)])
    t = time.time()
    others = {k: s for k, s in systems.items() if k != "v7f"}
    res["safety_vs_v7f"], res["v7f_accuracy"], res["v7f_margins"] = safety(systems["v7f"], others, scenes, ids)
    res["safety_images"], res["safety_minutes"] = len(ids), (time.time() - t) / 60
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({"v7f_margins": {k: v for k, v in res["v7f_margins"].items() if k != "head_min_margin_by_feature"},
                      **{k: {kk: v[kk] for kk in ("scored_answers_differing", "answers_differing", "max_abs_feature_diff",
                                                  "max_abs_emotion_diff", "max_abs_score_change", "accuracy")}
                         for k, v in res["safety_vs_v7f"].items()}}, indent=1), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
