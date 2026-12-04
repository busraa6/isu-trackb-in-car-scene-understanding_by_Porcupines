"""Speed and agreement benchmark of the v7f and v8 inference paths on a GPU.

Systems (all with the same v7 weights):
  v7f            submission/track_b_v7f/system.py as submitted
  v8_eager       submission/track_b_v8 with ISU_CUDA_GRAPH=0 (must equal v7f; checks the refactor)
  v8_graph       submission/track_b_v8 as it would be submitted (CUDA graphs)
  v8_overlap     v8_graph with SigLIP2 on a second CUDA stream (ISU_OVERLAP=1)
Measurements:
  1. Stage profile of the eager path: upload, resizes/crops, DINOv3 (full image, crops), SigLIP2, device->host copy,
     heads + rules, each with torch.cuda.synchronize(); plus the share of wall time the GPU is actually busy
     (sum of kernel times from torch.profiler / wall time of predict()).
  2. predict() time per image, timed exactly like the evaluator (image already open, only predict timed),
     separately for real photos and renders.
  3. Agreement with v7f on every image: answers (all 31 keys), max |feature difference|, max |emotion score
     difference|; and accuracy against the labels.
Output: one JSON (--out).

Usage (GPU): python scripts/bench_speed.py --v7f <dir> --v8 <dir> --out bench_v8.json [--agree all|N] [--time-n 200]
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "Starterkit-ICSE-2027" / "track_b")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, SCORED_FEATURES, comparable_features, normalize  # noqa: E402


def load_system(folder, name, env):
    """Import <folder>/system.py under a unique module name with the given environment flags, then create it."""
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location(name, Path(folder) / "system.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        t = time.time()
        sysobj = mod.create_system("cuda")
        print(f"{name}: loaded in {time.time() - t:.1f}s; graphs: {sorted(getattr(sysobj, 'graphs', {}) or [])}", flush=True)
        return sysobj
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def sync_time(fn):
    _sync()
    t = time.perf_counter()
    r = fn()
    _sync()
    return r, (time.perf_counter() - t) * 1000


@torch.inference_mode()
def stages_of(s, image):
    """Per-stage times (ms) of the eager path (= v7f) for one image, each stage synchronised."""
    W, H = 960, 540
    mod = sys.modules[type(s).__module__]
    t = {}
    hwc, t["upload"] = sync_time(lambda: s._upload(image))

    def prep():
        img = hwc.permute(2, 0, 1)[None].to(torch.int32)
        sc = img.shape[-1] / W
        small = s.rs(img, (W, H))
        crops = [s.rs(mod._crop(small, s.boxes[n]), mod.CROP) for n in s.small_crops]
        crops += [s.rs(mod._crop(img, tuple(round(v * sc) for v in b)), mod.CROP) for b in s.driver_boxes.values()]
        return img, sc, s.rs(small, mod.FULL), torch.cat(crops)
    (img, sc, full, crops), t["resize_crops"] = sync_time(prep)
    f1, t["dinov3_full"] = sync_time(lambda: s._embed(full))
    f2, t["dinov3_crops"] = sync_time(lambda: s._embed(crops))
    emo, t["siglip2_emotion"] = sync_time(lambda: s._emotion(img, sc))
    feats = torch.cat([f1, f2])
    packed, t["device_to_host"] = sync_time(lambda: torch.cat([feats.flatten(), emo.view(1)]).cpu().numpy())
    t0 = time.perf_counter()
    x, e = packed[:-1].reshape(feats.shape), float(packed[-1])
    out = {}
    for f, h in s.heads.items():
        if isinstance(h, str):
            out[f] = h
            continue
        idx, mean, scale, coef, intercept, classes = h
        z = (x[idx].reshape(1, -1) - mean) / scale
        sc_ = z @ coef.T + intercept
        out[f] = classes[int(sc_[0, 0] > 0) if sc_.shape[1] == 1 else int(sc_[0].argmax())]
    out["driver_emotion"] = "HAPPY" if e >= s.emo_thr else "SERIOUS"
    s._rules(out)
    t["heads_rules_cpu"] = (time.perf_counter() - t0) * 1000
    return t


def gpu_busy_share(s, images):
    """Sum of CUDA kernel time / wall time of predict(), over the images (torch.profiler)."""
    from torch.profiler import ProfilerActivity, profile
    _sync()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t = time.perf_counter()
        for im in images:
            s.predict(im)
        _sync()
        wall = time.perf_counter() - t
    from torch.autograd import DeviceType
    events = prof.key_averages()
    dev_time = lambda e: getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)  # noqa: E731
    kernel_us = sum(dev_time(e) for e in events)
    n_kernels = sum(e.count for e in events if e.device_type == DeviceType.CUDA)
    return {"wall_ms_per_image": 1000 * wall / len(images), "gpu_kernel_ms_per_image": kernel_us / 1000 / len(images),
            "gpu_busy_share": kernel_us / 1e6 / wall, "kernels_per_image": n_kernels / len(images)}


def time_predict(s, images, repeat=1):
    ts = []
    for _ in range(repeat):
        for im in images:
            t = time.perf_counter()
            s.predict(im)
            ts.append(time.perf_counter() - t)
    return {"mean_ms": 1000 * float(np.mean(ts)), "median_ms": 1000 * float(np.median(ts)), "p95_ms": 1000 * float(np.percentile(ts, 95))}


@torch.inference_mode()
def agreement(ref, others, scenes, ids):
    stats = {k: {"images": 0, "answers_differing": 0, "scored_answers_differing": 0, "max_abs_feature_diff": 0.0,
                 "max_abs_emotion_diff": 0.0, "correct": 0, "scored": 0, "examples": []} for k in others}
    ref_acc = {"correct": 0, "scored": 0}
    for n, i in enumerate(ids):
        im = Image.open(scenes[i].image_path).convert("RGB")
        exp = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES)
        rf, re_ = (x.float().cpu() for x in ref._run(im))
        rp = ref.predict(im)
        ref_acc["scored"] += len(exp)
        ref_acc["correct"] += sum(normalize(rp.get(f)) == normalize(v) for f, v in exp.items())
        for k, s in others.items():
            f_, e_ = (x.float().cpu() for x in s._run(im))
            p = s.predict(im)
            st = stats[k]
            st["images"] += 1
            st["max_abs_feature_diff"] = max(st["max_abs_feature_diff"], float((f_ - rf).abs().max()))
            st["max_abs_emotion_diff"] = max(st["max_abs_emotion_diff"], float((e_ - re_).abs()))
            diff = [f for f in SCORED_FEATURES if p.get(f) != rp.get(f)]
            st["answers_differing"] += len(diff)
            sd = [f for f in diff if f in exp]
            st["scored_answers_differing"] += len(sd)
            if sd and len(st["examples"]) < 20:
                st["examples"].append({"image": i, "features": sd})
            st["scored"] += len(exp)
            st["correct"] += sum(normalize(p.get(f)) == normalize(v) for f, v in exp.items())
        if n % 500 == 0:
            print(f"  agreement {n}/{len(ids)}", flush=True)
    for st in stats.values():
        st["accuracy"] = st["correct"] / max(1, st["scored"])
    ref_acc["accuracy"] = ref_acc["correct"] / max(1, ref_acc["scored"])
    return stats, ref_acc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--v7f", type=Path, required=True)
    ap.add_argument("--v8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--agree", default="all", help="'all' or the number of synthetic images to compare")
    ap.add_argument("--time-n", type=int, default=200, help="synthetic images for timing")
    ap.add_argument("--dry-cpu", action="store_true", help="code-path test on a CPU (no profiler, tiny sets)")
    args = ap.parse_args()
    assert torch.cuda.is_available() or args.dry_cpu, "needs a GPU"
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__}
    import transformers
    res["transformers"] = transformers.__version__
    scenes = CV.load_scenes(require_extra=False)
    sets, _ = CV.sets_and_folds(scenes)
    real_ids = sets["real"]
    syn_ids = sets["syn_pool"] + sets["paired_syn"]
    load = lambda ids: [Image.open(scenes[i].image_path).convert("RGB") for i in ids]  # noqa: E731
    if args.dry_cpu:
        real_ids = real_ids[:2]
    real_im, syn_im = load(real_ids), load(syn_ids[: args.time_n])

    systems = {
        "v7f": load_system(args.v7f, "sys_v7f", {}),
        "v8_eager": load_system(args.v8, "sys_v8_eager", {"ISU_CUDA_GRAPH": "0", "ISU_OVERLAP": "0"}),
        "v8_graph": load_system(args.v8, "sys_v8_graph", {"ISU_CUDA_GRAPH": "1", "ISU_OVERLAP": "0"}),
        "v8_overlap": load_system(args.v8, "sys_v8_overlap", {"ISU_CUDA_GRAPH": "1", "ISU_OVERLAP": "1"}),
    }
    res["graphs_captured"] = {k: sorted(map(list, getattr(s, "graphs", {}) or [])) for k, s in systems.items()}

    # 1) stage profile (eager path) and GPU busy share
    prof = {}
    for name, ims in (("real", real_im), ("synthetic", syn_im[:50])):
        rows = [stages_of(systems["v8_eager"], im) for im in ims[:2]]  # warm the stage code
        rows = [stages_of(systems["v8_eager"], im) for im in ims]
        prof[name] = {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}
        prof[name]["sum_of_stages"] = round(sum(prof[name].values()), 2)
    res["stage_ms_eager"] = prof
    res["gpu_busy"] = {} if args.dry_cpu else {
        k: {n: gpu_busy_share(systems[k], ims[:30]) for n, ims in (("real", real_im), ("synthetic", syn_im))}
        for k in ("v8_eager", "v8_graph")}
    print(json.dumps({"stage_ms_eager": prof, "gpu_busy": res["gpu_busy"]}, indent=1), flush=True)

    # 2) predict() timing, interleaved order to share thermal/clock conditions
    timing = {k: {} for k in systems}
    for rep in range(2):
        for k, s in systems.items():
            timing[k][f"real_r{rep}"] = time_predict(s, real_im)
            timing[k][f"synthetic_r{rep}"] = time_predict(s, syn_im)
    res["predict_ms"] = timing
    for k in systems:
        print(f"{k:11s} real {timing[k]['real_r1']['mean_ms']:6.1f} ms   synthetic {timing[k]['synthetic_r1']['mean_ms']:6.1f} ms",
              flush=True)
    # hidden-test mix: 30 real + 500 synthetic
    for k in systems:
        r, s_ = timing[k]["real_r1"]["mean_ms"], timing[k]["synthetic_r1"]["mean_ms"]
        timing[k]["test_mix_mean_ms"] = (30 * r + 500 * s_) / 530

    # 3) agreement with v7f on every image
    ids = real_ids + (syn_ids if args.agree == "all" else syn_ids[: int(args.agree)])
    t = time.time()
    others = {k: systems[k] for k in ("v8_eager", "v8_graph", "v8_overlap")}
    res["agreement_vs_v7f"], res["v7f_accuracy"] = agreement(systems["v7f"], others, scenes, ids)
    res["agreement_images"] = len(ids)
    res["agreement_minutes"] = (time.time() - t) / 60
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("images", "scored_answers_differing", "answers_differing",
                                                 "max_abs_feature_diff", "max_abs_emotion_diff", "accuracy")}
                      for k, v in res["agreement_vs_v7f"].items()}, indent=1), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
