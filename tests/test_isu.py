"""Tests for the evaluation infrastructure (CPU, no model). Usage: .venv/bin/python tests/test_isu.py"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isu import runner  # noqa: E402
from isu import splits as S  # noqa: E402
from isu.data import ForbiddenSampleError, check_allowed, load_all  # noqa: E402
from isu.loaders import load_predictions_jsonl  # noqa: E402
from isu.rules import RuleLayer, canonical_value  # noqa: E402
from isu.scoring import evaluate_predictions, score_row  # noqa: E402

scenes = load_all()
splits = S.load()
train_labels = [scenes[i].label for i in splits["sets"]["train_syn"]]
rules = RuleLayer.from_labels(train_labels)


def test_forbidden():
    for bad in ("sample_00030", "sample_00059_sim", "sample_4000_sim", "sample_4999_sim", "sample_0000_sim", "sample_0039_sim"):
        try:
            check_allowed(bad)
        except ForbiddenSampleError:
            continue
        raise AssertionError(bad)
    check_allowed("sample_00060_sim")
    check_allowed("sample_3999_sim")
    check_allowed("sample_0040_sim")
    assert not any(s.stem == "sample_00045" or s.stem == "sample_4045" for s in scenes.values())


def test_splits_disjoint_and_stable():
    sets = splits["sets"]
    assert len(set(sets["val_syn"]) & set(sets["train_syn"])) == 0
    assert S.build_splits(scenes)["sets"] == sets
    for k in range(5):
        ids = S.fold_ids(splits, k)
        assert len(ids) == 12 and all(i.removesuffix("_sim") in ids for i in ids)


def test_canonical_value():
    yn = ["NO", "YES"]
    assert canonical_value(" yes ", yn) == "YES"
    assert canonical_value(True, yn) == "YES"
    assert canonical_value(["no"], yn) == "NO" and canonical_value(["NO", "YES"], yn) is None
    assert canonical_value("None", yn) == "NO" and canonical_value("not sure", yn) is None
    assert canonical_value("None", ["BLACK", "WHITE"]) is None
    assert canonical_value("rear facing", ["FRONT_FACING", "REAR_FACING"]) == "REAR_FACING"
    assert canonical_value("rear", ["CO_DRIVER_SEAT", "REAR_SEAT"]) == "REAR_SEAT"
    assert canonical_value("purple", ["BLACK", "WHITE"]) is None


def test_rules():
    p, fired = rules.apply({"baby_seat": "yes", "passenger_codriver": "YES", "phone_codriver_seat": "YES",
                            "suitcase_location": "CO_DRIVER_SEAT", "driver_phone": "maybe"})
    assert p["baby_seat"] == "YES" and p["passenger_codriver"] == "NO"
    assert p["phone_codriver_seat"] == "NO" and p["suitcase_location"] == "REAR_SEAT"
    assert p["driver_phone"] == rules.fallback["driver_phone"]
    assert set(p) >= set(rules.fallback)                     # an answer for every feature
    assert p["passenger_codriver_gender"] is not None        # child features are not cleared by default
    q, _ = RuleLayer.from_labels(train_labels, {"clear_children_when_absent": True}).apply({"passenger_codriver": "NO"})
    assert q["passenger_codriver_gender"] is None
    off = RuleLayer.from_labels(train_labels, {k: False for k in rules.config})
    assert off.apply({"baby_seat": "yes"})[0] == {"baby_seat": "yes"}
    try:
        RuleLayer.from_labels(train_labels, {"typo": True})
    except AssertionError:
        pass
    else:
        raise AssertionError("unknown rule was accepted")


def test_rules_never_hurt_on_ground_truth():
    # Ground-truth labels passed through the rules must still score 100%
    ids = S.eval_ids(splits, "val_syn+real+paired_syn")
    gt = {i: {k: v for k, v in scenes[i].label.items() if v is not None} for i in ids}
    ruled = {i: rules.apply(p)[0] for i, p in gt.items()}
    assert evaluate_predictions(ruled, scenes, ids)[1]["overall"]["accuracy"] == 1.0


def test_loader_and_recording():
    ids = S.eval_ids(splits, "val_syn+real")
    rng = random.Random(0)
    lines = []
    for i in ids:
        lab = scenes[i].label
        pred = {k: (v.lower() if isinstance(v, str) and rng.random() < 0.3 else v)
                for k, v in lab.items() if v is not None and rng.random() < 0.8}
        row = score_row(i, pred, lab, seconds=1.0, raw_answer="{}", error=None)
        lines.append(json.dumps(row))
    lines.insert(3, json.dumps({"image": "sample_00031_sim", "prediction": {}}))      # excluded
    lines.append(json.dumps({**json.loads(lines[0]), "prediction": {}, "feature_matches": None, "error": "x"}))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "predictions.jsonl"
        path.write_text("\n".join(lines) + "\n")
        loaded = load_predictions_jsonl(path, scenes)
        rep = loaded.report()
        assert rep["skipped_forbidden"] == 1 and rep["images"] == len(ids) and rep["errors"] == 1
        assert rep["stored_vs_rescored_mismatch"] == 0 and loaded.predictions[ids[0]] == {}
        runner.RESULTS_CSV = Path(tmp) / "results.csv"
        runner.EXPERIMENTS_DIR = Path(tmp) / "experiments"
        runner.REPORTS = Path(tmp)
        out = runner.evaluate_and_record("TEST", "t", loaded.predictions, scenes, ids, "val_syn+real",
                                         loaded.seconds, rules)
        raw, ruled = out["raw"][1]["overall"]["accuracy"], out["rules"][1]["overall"]["accuracy"]
        assert ruled > raw, (raw, ruled)
        assert runner.RESULTS_CSV.read_text().count("\n") == 3


def test_confidence():
    import numpy as np
    from isu.confidence import ece, fit_temperature, scaled_confidence
    p = np.array([[0.9, 0.1], [0.3, 0.7], [0.5, 0.5]])
    assert np.allclose(scaled_confidence(p), [0.9, 0.7, 0.5])
    hot = scaled_confidence(p, 3.0)
    assert (hot <= scaled_confidence(p) + 1e-12).all() and hot[2] == 0.5     # T>1 lowers confidence
    assert ece(np.array([1.0, 1.0]), np.array([True, True])) == 0.0
    assert ece(np.array([0.9] * 10), np.array([True] * 5 + [False] * 5)) > 0.39
    P = [np.array([0.99, 0.01])] * 50 + [np.array([0.01, 0.99])] * 50        # overconfident, half wrong
    Y = np.array([0] * 25 + [1] * 25 + [1] * 25 + [0] * 25)
    assert fit_temperature(P, Y) > 2


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
