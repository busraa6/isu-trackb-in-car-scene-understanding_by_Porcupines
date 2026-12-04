"""Verifies that our scoring gives exactly the same result as the official EvaluatorTrackB (CPU, no model).

Runs the official evaluator on the full base data (30 real + 1,000 synthetic, image_kind=both) with two dummy
systems, feeds the predictions from the official report to our module and compares:
overall accuracy, correct/evaluated feature counts, scene exact match, and the per-row matches.
1) E0a majority class; 2) a system that deliberately produces messy output (lower case, whitespace, list, bool,
missing key, out-of-vocabulary value), to test normalisation and missing-answer handling.

Usage: .venv/bin/python scripts/check_parity.py
"""
import contextlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402
from isu.official import BASE_DIR, EvaluatorTrackB, ISUSystem  # noqa: E402
from isu.scoring import evaluate_predictions  # noqa: E402
from isu.systems import MajorityISUSystem  # noqa: E402


class MessySystem(ISUSystem):
    def __init__(self, vocab):
        self.vocab = vocab

    def set_prompt(self, prompt):
        self.prompt = prompt

    def name(self):
        return "messy"

    def predict(self, image):
        rng = random.Random(sum(image.resize((8, 8)).convert("L").tobytes()))
        out = {}
        for k, values in self.vocab.items():
            v = rng.choice(values)
            r = rng.random()
            if r < 0.1:
                continue                              # missing
            if r < 0.2:
                v = f"  {v.lower()} "                 # lower case + whitespace
            elif r < 0.25:
                v = [v]                               # list
            elif r < 0.3:
                v = v == "YES"                        # bool
            elif r < 0.35:
                v = "None"                            # out of vocabulary
            out[k] = v
        return out


scenes = load_all()
splits = S.load()
train_labels = [scenes[i].label for i in splits["sets"]["train_syn"]]
majority = MajorityISUSystem(train_labels)
vocab = {k: sorted({v for v in [majority.answer[k], "YES", "NO"]}) for k in majority.answer}

ok_all = True
for system in (majority, MessySystem(vocab)):
    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            report = EvaluatorTrackB(BASE_DIR, system, "both", output_path=Path(tmp) / "r.json").evaluate()
    off_rows = report["predictions"]
    ids = [r["image"] for r in off_rows]
    preds = {r["image"]: r["prediction"] for r in off_rows}
    rows, summary = evaluate_predictions(preds, scenes, ids)
    om, ours = report["metrics"], summary["overall"]
    checks = {
        "accuracy": om["accuracy"] == ours["accuracy"],
        "correct_features": om["correct_features"] == ours["correct_features"],
        "evaluated_features": om["evaluated_features"] == ours["evaluated_features"],
        "scene_exact_match": om["scene_exact_match"] == ours["scene_exact_match"],
        "rows": all(a["feature_matches"] == b["feature_matches"] and a["expected"] == b["expected"]
                    for a, b in zip(off_rows, rows)),
        "domain_sum": summary["real"]["correct_features"] + summary["synthetic"]["correct_features"]
                      == om["correct_features"],
    }
    ok_all &= all(checks.values())
    print(f"{system.name():15s} official acc {om['accuracy']:.6f} exact {om['scene_exact_match']:.6f} "
          f"n={om['scenes']} | ours acc {ours['accuracy']:.6f} exact {ours['scene_exact_match']:.6f} | "
          + json.dumps(checks))
print("PARITY OK" if ok_all else "PARITY BROKEN")
sys.exit(0 if ok_all else 1)
