"""Scores an existing predictions.jsonl file (e.g. the official baseline run on Kaggle) and writes it to results.csv.

Usage:
  .venv/bin/python scripts/eval_predictions.py PATH/predictions.jsonl --experiment E0_qwen25vl3b_official \
      [--system "Qwen2.5-VL-3B (T4 fp32)"] [--sets val_syn+real paired_syn base_all] [--notes "..."]

base_all: all base images in the file (for zero-shot systems; the equivalent of the official local run).
The rule layer is built from the train_syn labels; the raw and rule-applied results are written as separate rows.
If the file contains train_syn scenes, an extra "rules_sel" variant is written: the consistency rules are selected on those scenes.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.loaders import load_predictions_jsonl  # noqa: E402
from isu.rules import RuleLayer, select_config  # noqa: E402
from isu.runner import evaluate_and_record  # noqa: E402
from isu.scoring import format_summary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("paths", nargs="+")
ap.add_argument("--experiment", required=True)
ap.add_argument("--system", default=None)
ap.add_argument("--sets", nargs="+", default=["val_syn+real", "paired_syn", "base_all"])
ap.add_argument("--notes", default="")
ap.add_argument("--no-rules", action="store_true")
args = ap.parse_args()

scenes = load_all()
splits = S.load()
loaded = load_predictions_jsonl(args.paths, scenes)
print("loading:", json.dumps(loaded.report()))
if loaded.skipped_forbidden:
    print(f"WARNING: {len(loaded.skipped_forbidden)} forbidden records skipped:", loaded.skipped_forbidden[:5])
if loaded.stored_match_mismatch:
    print("WARNING: feature_matches in the file do not agree with the re-scoring:", loaded.stored_match_mismatch[:5])

train_labels = [scenes[i].label for i in splits["sets"]["train_syn"]]
rules = None if args.no_rules else RuleLayer.from_labels(train_labels)
# If the file also has predictions for the training scenes (zero-shot systems), rules are selected on them
train_ids = [i for i in splits["sets"]["train_syn"] if i in loaded.predictions]
rules_sel = None
if rules is not None and train_ids:
    sel_cfg, gains = select_config(train_labels, loaded.predictions, scenes, train_ids)
    print(f"rule selection (on {len(train_ids)} training scenes):", {k: round(v, 4) for k, v in gains.items()}, "→", sel_cfg)
    rules_sel = RuleLayer.from_labels(train_labels, sel_cfg)
for eval_set in args.sets:
    if eval_set == "base_all":
        ids = sorted(i for i in loaded.predictions if scenes[i].source == "base")
    else:
        ids = S.eval_ids(splits, eval_set)
    missing = [i for i in ids if i not in loaded.predictions]
    if missing:
        print(f"WARNING [{eval_set}]: {len(missing)} images have no prediction; counted as empty answers")
    out = evaluate_and_record(args.experiment, args.system or args.experiment, loaded.predictions, scenes, ids,
                              eval_set, loaded.seconds, rules,
                              config={"source": [str(p) for p in args.paths], "load": loaded.report()},
                              notes=args.notes)
    if rules_sel is not None:
        out.update(evaluate_and_record(args.experiment, args.system or args.experiment, loaded.predictions, scenes,
                                       ids, eval_set, loaded.seconds, rules_sel,
                                       config={"source": [str(p) for p in args.paths], "rule_selection": "train_syn"},
                                       notes=args.notes, rules_variant="rules_sel", record_raw=False))
    for variant, (_, summary, _) in out.items():
        print(f"\n[{eval_set} / {variant}]\n{format_summary(summary)}")
        if "rules_fired" in summary:
            print("rules fired:", summary["rules_fired"])
