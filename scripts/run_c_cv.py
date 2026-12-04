"""C: does a language-grounded signal (SigLIP2) added to the v5 heads remove the remaining errors?

For the person features, the v5 design matrix (DINOv3 features of the mapped crops) is extended with SigLIP2
features of the matching person crop (scripts/extract_siglip2.py), and the head is refitted with the exact v5
recipe (StandardScaler + LogisticRegression, C of v5, clean + sensor_v1 synthetic weight 1, real weight 20) in the
5-fold CV shared with G and B (isu.cvfolds). Variants:
  score   + the zero-shot prompt score of the matching kind (emotion / phone / seat belt); 1-2 numbers per head
  embed   + the SigLIP2 image embedding of the person crop (1,152 numbers per crop)
  both    + both
Features without a SigLIP2 addition keep G's out-of-fold predictions unchanged, so every variant yields a complete
OOF table in G's format: compare it with scripts/gate_v6.py --ref <G>/g_oof.csv.gz --cand <out>/c_oof_<variant>.csv.gz.
C is not re-selected (the v5 value is kept), so nothing is tuned on the held-out folds.

Usage: python scripts/run_c_cv.py --dino cache/g/features --siglip cache/c/siglip2 --g-oof cache/g/g_oof.csv.gz --out cache/c
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from isu import cvfolds as CV  # noqa: E402
from isu.crops14 import ALL14, LAYOUT  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, comparable_features, normalize  # noqa: E402
from extract_siglip2 import CROPS as SG_CROPS, KINDS  # noqa: E402
from run_g_cv import REAL_WEIGHT, fit_predict, load_feats  # noqa: E402

# feature -> [(SigLIP2 crop, prompt kind or None)]
ADD = {
    "driver_emotion": [("face", "emotion")],
    "driver_gender": [("face", None)],
    "driver_phone": [("driver", "phone"), ("lap", "phone")],
    "driver_safety_belt": [("torso", "safety_belt")],
    "driver_tshirt_color": [("torso", None)],
    "passenger_codriver_emotion": [("cd_face", "emotion")],
    "passenger_codriver_gender": [("cd_face", None)],
}
for side, crop in (("left", "rl_face"), ("right", "rr_face")):
    ADD[f"passenger_rear_{side}_emotion"] = [(crop, "emotion")]
    ADD[f"passenger_rear_{side}_gender"] = [(crop, None)]
    ADD[f"passenger_rear_{side}_safety_belt"] = [(crop, "safety_belt")]
    ADD[f"passenger_rear_{side}_tshirt_color"] = [(crop, None)]
VARIANTS = ("score", "embed", "both")


def extra_of(variant, feature, emb, score):
    """SigLIP2 columns of one head: emb [N, 7, D], score [N, 7, 3] -> [N, k]."""
    cols = []
    for crop, kind in ADD[feature]:
        c = SG_CROPS.index(crop)
        if variant in ("score", "both") and kind is not None:
            cols.append(score[:, c, KINDS.index(kind)][:, None])
        if variant in ("embed", "both"):
            cols.append(emb[:, c].astype(np.float32))
    return np.concatenate(cols, 1) if cols else None


def load_siglip(sdir):
    S = {}
    for p in sorted(sdir.glob("*.npz")):
        if p.name.endswith(".partial.npz"):
            continue
        z = np.load(p)
        S[p.stem] = (list(z["ids"]), z["emb"], z["score"])
    return S


def rows(ids, idx):
    return [idx[i] for i in ids]


def run_variant(variant, D, S, scenes, sets, fold_of, out, n_jobs):
    feats = [f for f in ADD if any(variant in ("embed", "both") or k is not None for _, k in ADD[f])]
    vdir = out / variant / "folds"
    vdir.mkdir(parents=True, exist_ok=True)
    for k in range(CV.N_FOLDS):
        path = vdir / f"fold{k}.npz"
        if path.exists():
            continue
        t = time.time()
        cids, cX = D["clean"]
        aids, aX = D["sensor_v1"]
        sc_ids, s_emb, s_sc = S["clean"]
        sa_ids, sa_emb, sa_sc = S["sensor_v1"]
        assert cids == sc_ids and aids == sa_ids, "DINOv3 and SigLIP2 feature files are not aligned"
        ci, ai = {i: n for n, i in enumerate(cids)}, {i: n for n, i in enumerate(aids)}
        syn_tr = [i for i in sets["syn_pool"] + sets["paired_syn"] if i in ci and fold_of[i] != k]
        real_tr = [i for i in sets["real"] if i in ci and fold_of[i] != k]
        tr_ids = syn_tr + syn_tr + real_tr
        r_clean, r_aug, r_real = rows(syn_tr, ci), rows(syn_tr, ai), rows(real_tr, ci)
        Dtr = np.concatenate([cX[r_clean], aX[r_aug], cX[r_real]])
        Etr = np.concatenate([s_emb[r_clean], sa_emb[r_aug], s_emb[r_real]])
        Str = np.concatenate([s_sc[r_clean], sa_sc[r_aug], s_sc[r_real]])
        w_all = np.concatenate([np.ones(2 * len(syn_tr)), np.full(len(real_tr), REAL_WEIGHT)])
        exp_tr = [comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES) for i in tr_ids]
        tests = {s: [i for i in sets[s] if i in ci and fold_of[i] == k] for s in ("syn_pool", "paired_syn", "real")}
        test_D = {s: cX[rows(v, ci)] for s, v in tests.items()}
        test_E = {s: s_emb[rows(v, ci)] for s, v in tests.items()}
        test_S = {s: s_sc[rows(v, ci)] for s, v in tests.items()}
        for name in [n for n in D if n.startswith("pert__")]:
            pids, pX = D[name]
            qids, q_emb, q_sc = S[name]
            assert pids == qids
            pi = {i: j for j, i in enumerate(pids)}
            tests[name] = [i for i in pids if fold_of[i] == k]
            test_D[name], test_E[name], test_S[name] = pX[rows(tests[name], pi)], q_emb[rows(tests[name], pi)], q_sc[rows(tests[name], pi)]

        def job(f):
            idx = [ALL14.index(c) for c in LAYOUT["features"][f]["crops"]]
            m = np.array([f in e for e in exp_tr])
            y = np.array([normalize(e[f]) for e, mm in zip(exp_tr, m) if mm])
            X = np.concatenate([Dtr[m][:, idx].reshape(int(m.sum()), len(idx) * Dtr.shape[-1]).astype(np.float32),
                                extra_of(variant, f, Etr[m], Str[m])], 1)
            te = {s: np.concatenate([test_D[s][:, idx].reshape(len(test_D[s]), len(idx) * test_D[s].shape[-1]).astype(np.float32),
                                     extra_of(variant, f, test_E[s], test_S[s])], 1) for s in tests}
            return delayed(fit_predict)(f, X, y, w_all[m], LAYOUT["features"][f]["C"], te)

        res = Parallel(n_jobs=n_jobs)(job(f) for f in feats)
        save = {f"ids|{s}": np.array(v) for s, v in tests.items()}
        for f, classes, probs, _ in res:
            for s, p in probs.items():
                save[f"{s}|{f}"] = p
        np.savez(path, **save)
        print(f"  {variant} fold {k}: {len(feats)} heads refitted in {time.time() - t:.0f}s", flush=True)
    return feats


def oof(variant, feats, scenes, sets, g_oof, out):
    set_of = {i: s for s in ("train_syn", "val_syn", "extra", "paired_syn", "real") for i in sets[s]}
    new = []
    for k in range(CV.N_FOLDS):
        z = np.load(out / variant / "folds" / f"fold{k}.npz")
        for c in [key[4:] for key in z.files if key.startswith("ids|")]:
            ids = list(z[f"ids|{c}"])
            for f in feats:
                for i, p in zip(ids, z[f"{c}|{f}"]):
                    lab = comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES).get(f)
                    if lab is not None:
                        cls = LAYOUT["features"][f]["classes"]
                        new.append((i, set_of[i], "clean" if c in ("syn_pool", "paired_syn", "real") else c[6:], k, f,
                                    normalize(lab), float(p), cls[int(p > 0.5)]))
    df = pd.DataFrame(new, columns=["scene_id", "set", "condition", "fold", "feature", "label", "p1", "pred"])
    df["correct"] = df["label"] == df["pred"]
    keep = g_oof[~g_oof["feature"].isin(feats)]
    full = pd.concat([keep, df], ignore_index=True)
    full.to_csv(out / f"c_oof_{variant}.csv.gz", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dino", type=Path, default=ROOT / "cache" / "g" / "features")
    ap.add_argument("--siglip", type=Path, default=ROOT / "cache" / "c" / "siglip2")
    ap.add_argument("--g-oof", type=Path, default=ROOT / "cache" / "g" / "g_oof.csv.gz")
    ap.add_argument("--out", type=Path, default=ROOT / "cache" / "c")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    scenes = CV.load_scenes()
    sets, fold_of = CV.sets_and_folds(scenes)
    D, S = load_feats(args.dino), load_siglip(args.siglip)
    g = pd.read_csv(args.g_oof)
    summary = {}
    for v in args.variants:
        feats = run_variant(v, D, S, scenes, sets, fold_of, args.out, args.jobs)
        df = oof(v, feats, scenes, sets, g, args.out)
        ref = g[g["feature"].isin(feats)]
        tab = {}
        for name, grp in (("syn_pool", ["train_syn", "val_syn", "extra"]), ("paired_syn", ["paired_syn"]), ("real", ["real"])):
            a = ref[(ref["condition"] == "clean") & ref["set"].isin(grp)]
            b = df[(df["condition"] == "clean") & df["set"].isin(grp)]
            tab[name] = {"errors_v5": int((~a["correct"]).sum()), f"errors_{v}": int((~b["correct"]).sum())}
        summary[v] = {"refitted_features": feats, "errors_on_refitted_features": tab}
        print(f"{v}: " + ", ".join(f"{s} {t['errors_v5']} -> {t[f'errors_{v}']}" for s, t in tab.items()), flush=True)
    (args.out / "c_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
