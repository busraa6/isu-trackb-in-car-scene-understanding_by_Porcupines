"""E1: seat crops + frozen encoder + linear probe (CPU). Run scripts/extract_features.py first.

Trained on train_syn only (no real data); evaluated on val_syn+real and paired_syn.
Raw and rule-applied results are written to reports/results.csv; predictions (in the Kaggle format) and
probabilities go to reports/experiments/<experiment>/.

Usage: .venv/bin/python scripts/run_e1.py [--encoder dinov2_small] [--mode mapped|all]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.features import load_features  # noqa: E402
from isu.probe import LinearProbe  # noqa: E402
from isu.rules import RuleLayer  # noqa: E402
from isu.runner import EXPERIMENTS_DIR, evaluate_and_record  # noqa: E402
from isu.scoring import format_summary, score_row  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoder", default="dinov2_small")
ap.add_argument("--mode", default="mapped", choices=["mapped", "all"])
args = ap.parse_args()
experiment = f"E1_{args.encoder}_probe_{args.mode}"

scenes = load_all()
splits = S.load()
ids_tr, X_tr, crops = load_features(args.encoder, "train_syn")
assert ids_tr == splits["sets"]["train_syn"]
t = time.time()
probe = LinearProbe(args.mode).fit(X_tr, crops, [scenes[i].label for i in ids_tr])
print(f"training {time.time() - t:.0f}s")

preds, probas = {}, {}
for name in ("val_syn", "real", "paired_syn"):
    ids, X, c = load_features(args.encoder, name)
    assert c == crops and ids == splits["sets"][name]
    p, proba = probe.predict(X, ids)
    preds.update(p)
    probas[name] = (ids, proba)

out_dir = EXPERIMENTS_DIR / experiment
out_dir.mkdir(parents=True, exist_ok=True)
with (out_dir / "predictions.jsonl").open("w") as f:
    for i, p in preds.items():
        f.write(json.dumps(score_row(i, p, scenes[i].label, seconds=None, raw_answer=None, error=None)) + "\n")
np.savez(out_dir / "probabilities.npz", **{f"{n}__{feat}": pr for n, (_, d) in probas.items()
                                           for feat, (_, pr) in d.items()},
         **{f"{n}__ids": np.array(ids) for n, (ids, _) in probas.items()},
         **{f"classes__{feat}": np.array(cl) for feat, (cl, _) in probas["val_syn"][1].items()})
(out_dir / "probe.json").write_text(json.dumps({"chosen_c": probe.chosen_c, "holdout_acc": probe.holdout_acc,
                                                 "constant": probe.constant}, indent=1))

rules = RuleLayer.from_labels([scenes[i].label for i in ids_tr])
config = {"encoder": args.encoder, "mode": args.mode, "train": "train_syn", "c_grid": list(probe.c_grid),
          "c_selection": "train_syn içi %15 sabit parça"}
for eval_set in ("val_syn+real", "paired_syn"):
    res = evaluate_and_record(experiment, f"{args.encoder} crops + linear probe ({args.mode})", preds, scenes,
                              S.eval_ids(splits, eval_set), eval_set, None, rules, config,
                              notes="trained on synthetic only; CPU feature extraction ~0.18 s/image")
    for variant, (_, summary, _) in res.items():
        print(f"\n[{eval_set} / {variant}]\n{format_summary(summary)}")
        if "rules_fired" in summary:
            print("rules fired:", summary["rules_fired"])
