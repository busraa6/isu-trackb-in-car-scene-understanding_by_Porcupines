"""Acceptance gate for a B run: its out-of-fold (OOF) predictions against the v5 recipe (G) on the same folds.

Both sides predict exactly the same (scene, feature) answers, because the folds are shared (isu.cvfolds), so
the comparison is paired: per answer it counts what the candidate fixes and what it breaks.
Only folds present on both sides are compared (a partial B run can be checked fold by fold).

Criteria (all must hold for PASS):
  * real photos (30, OOF):            candidate errors <= v5 errors
  * synthetic pool (4,970, OOF):      candidate errors <= v5 errors
  * paired_syn (garage twins):        candidate accuracy >= v5 - 0.5 points
  * val_syn, mean of 14 perturbations: candidate accuracy >= v5 - 0.1 points
Note: choosing among several B configurations on these numbers is a (mild) selection on the 30 real photos;
keep the grid small and report how many configurations were compared.

Usage: python scripts/gate_v6.py --ref cache/g/g_oof.csv.gz --cand cache/b/<run> [--out reports/v6_gate.json]
"""
import argparse
import glob
import json
from pathlib import Path

import pandas as pd

SETS = {"syn_pool": ["train_syn", "val_syn", "extra"], "paired_syn": ["paired_syn"], "real": ["real"]}
KEY = ["scene_id", "condition", "feature"]


def load_cand(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(glob.glob(str(path / "fold*" / "oof.csv.gz")))
    assert files, f"no OOF files in {path}"
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def compare(ref, cand):
    folds = sorted(set(ref["fold"]) & set(cand["fold"]))
    m = ref[ref["fold"].isin(folds)].merge(cand[cand["fold"].isin(folds)], on=KEY, suffixes=("_ref", "_cand"))
    assert (m["label_ref"] == m["label_cand"]).all(), "labels differ between the two OOF files"
    clean = m[m["condition"] == "clean"]
    rep = {"folds": folds, "sets": {}, "per_feature": {}, "perturbations": {}}
    for name, sets in SETS.items():
        g = clean[clean["set_ref"].isin(sets)]
        e_ref, e_cand = int((~g["correct_ref"]).sum()), int((~g["correct_cand"]).sum())
        rep["sets"][name] = {"answers": int(len(g)), "errors_v5": e_ref, "errors_cand": e_cand,
                             "fixed": int((~g["correct_ref"] & g["correct_cand"]).sum()),
                             "broken": int((g["correct_ref"] & ~g["correct_cand"]).sum()),
                             "acc_v5": float(g["correct_ref"].mean()) if len(g) else None,
                             "acc_cand": float(g["correct_cand"].mean()) if len(g) else None}
        pf = g.groupby("feature").agg(v5=("correct_ref", lambda s: int((~s).sum())), cand=("correct_cand", lambda s: int((~s).sum())))
        rep["per_feature"][name] = {f: {"errors_v5": int(r.v5), "errors_cand": int(r.cand)} for f, r in pf.iterrows() if r.v5 or r.cand}
    pert = m[(m["condition"] != "clean") & (m["set_ref"] == "val_syn")]
    for c, g in pert.groupby("condition"):
        rep["perturbations"][c] = {"v5": float(g["correct_ref"].mean()), "cand": float(g["correct_cand"].mean())}
    if rep["perturbations"]:
        rep["perturbations"]["mean"] = {k: float(pd.Series([v[k] for v in rep["perturbations"].values()]).mean())
                                        for k in ("v5", "cand")}
    s = rep["sets"]
    checks = {
        "real: errors <= v5": s["real"]["errors_cand"] <= s["real"]["errors_v5"],
        "synthetic pool: errors <= v5": s["syn_pool"]["errors_cand"] <= s["syn_pool"]["errors_v5"],
        "paired_syn: accuracy >= v5 - 0.5 points": (s["paired_syn"]["acc_cand"] or 0) >= (s["paired_syn"]["acc_v5"] or 0) - 0.005,
    }
    if "mean" in rep["perturbations"]:
        pm = rep["perturbations"]["mean"]
        checks["perturbed val_syn: mean accuracy >= v5 - 0.1 points"] = pm["cand"] >= pm["v5"] - 0.001
    rep["criteria"] = checks
    rep["result"] = "PASS" if all(checks.values()) and len(folds) == 5 else ("PASS (partial folds)" if all(checks.values()) else "FAIL")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", type=Path, required=True, help="G's g_oof.csv.gz (v5 recipe)")
    ap.add_argument("--cand", type=Path, required=True, help="B run folder (fold*/oof.csv.gz) or one OOF file")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rep = compare(pd.read_csv(args.ref), load_cand(args.cand))
    print(f"folds compared: {rep['folds']}")
    print(f"{'set':12s}{'answers':>9s}{'v5 err':>8s}{'B err':>7s}{'fixed':>7s}{'broken':>8s}")
    for k, v in rep["sets"].items():
        print(f"{k:12s}{v['answers']:9d}{v['errors_v5']:8d}{v['errors_cand']:7d}{v['fixed']:7d}{v['broken']:8d}")
    if "mean" in rep["perturbations"]:
        print(f"perturbed val_syn mean: v5 {rep['perturbations']['mean']['v5']:.2%}  B {rep['perturbations']['mean']['cand']:.2%}")
    for k, v in rep["criteria"].items():
        print(f"  [{'x' if v else ' '}] {k}")
    print(f"ACCEPTANCE GATE: {rep['result']}")
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
