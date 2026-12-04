"""E0a: majority-class baseline (MajorityISUSystem), raw and with rules, written to reports/results.csv.

The majority classes are learned from the train_syn labels only; evaluation is on val_syn (146 synthetic)
+ real (30 real), with paired_syn (30 paired synthetic) as a separate row.

Usage: .venv/bin/python scripts/run_e0a.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.rules import RuleLayer, check_rules_on_labels  # noqa: E402
from isu.runner import RESULTS_CSV, evaluate_and_record, run_system  # noqa: E402
from isu.scoring import format_summary  # noqa: E402
from isu.systems import MajorityISUSystem  # noqa: E402

scenes = load_all()
splits = S.load()
train_labels = [scenes[i].label for i in splits["sets"]["train_syn"]]

viol = check_rules_on_labels(train_labels + [scenes[i].label for i in S.eval_ids(splits, "val_syn+real")])
print("rule violations in the labels:", viol)
assert not any(viol.values())

system = MajorityISUSystem(train_labels)
rules = RuleLayer.from_labels(train_labels)
print("majority classes:", json.dumps(system.answer))

for eval_set in ("val_syn+real", "paired_syn"):
    ids = S.eval_ids(splits, eval_set)
    preds, secs = run_system(system, scenes, ids)
    out = evaluate_and_record("E0a_majority", system.name(), preds, scenes, ids, eval_set, secs, rules,
                              config={"train": "train_syn", "seed": splits["seed"]},
                              notes="baseline that ignores the image; majority from train_syn")
    for variant, (_, summary, _) in out.items():
        print(f"\n[{eval_set} / {variant}]\n{format_summary(summary)}")
        if "rules_fired" in summary:
            print("rules fired:", summary["rules_fired"])
print("\ntable:", RESULTS_CSV)
