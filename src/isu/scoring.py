"""Scoring identical to the official score.

The row format and the matching rule are the same as in the official EvaluatorTrackB._run_predictions:
expected = comparable_features(label), match normalize(pred.get(k)) == normalize(v).
Overall accuracy is computed with the official feature_metrics. Added on top: real/synthetic breakdown,
per-feature accuracy, confusion matrix and estimated test score.
"""
from collections import Counter, defaultdict

from .data import is_real
from .official import DEFAULT_IGNORED_FEATURES, comparable_features, feature_metrics, normalize

# Hidden test composition (website): 500 synthetic + 30 real (+ unpublished additional images; unknown, not accounted for)
TEST_N_SYN = 500
TEST_N_REAL = 30
MISSING = "<MISSING>"


def score_row(scene_id, prediction, label, ignored=DEFAULT_IGNORED_FEATURES, seconds=None, **extra):
    prediction = prediction if isinstance(prediction, dict) else {}
    expected = comparable_features(label, ignored)
    matches = {k: normalize(prediction.get(k)) == normalize(v) for k, v in expected.items()}
    row = {
        "image": scene_id,
        "expected": expected,
        "prediction": prediction,
        "feature_matches": matches,
        "all_features_match": all(matches.values()),
        "inference_seconds": seconds,
    }
    row.update(extra)
    return row


def _block(rows):
    """The metrics block of the official report (feature_metrics + scene_exact_match + latency)."""
    if not rows:
        return None
    m = feature_metrics(rows)
    m.pop("unique_values", None)
    secs = [r["inference_seconds"] for r in rows if r.get("inference_seconds") is not None]
    m["scene_exact_match"] = sum(r["all_features_match"] for r in rows) / len(rows)
    m["scenes"] = len(rows)
    m["features_per_scene"] = m["evaluated_features"] / len(rows)
    m["latency_seconds_mean"] = sum(secs) / len(secs) if secs else None
    return m


def estimated_test_accuracy(real, syn, n_real=TEST_N_REAL, n_syn=TEST_N_SYN):
    """Feature accuracy weighted by the hidden test composition.

    Since accuracy is pooled over features, the weight is the number of images × the number of scored
    features per image (real photos have fewer features because they contain no passengers).
    """
    if not real or not syn:
        return None
    w_real = n_real * real["features_per_scene"]
    w_syn = n_syn * syn["features_per_scene"]
    return (w_real * real["accuracy"] + w_syn * syn["accuracy"]) / (w_real + w_syn)


def _plain(conf):
    return {k: {e: dict(p) for e, p in v.items()} for k, v in sorted(conf.items())}


def summarize(rows):
    real_rows = [r for r in rows if is_real(r["image"])]
    syn_rows = [r for r in rows if not is_real(r["image"])]
    overall, real, syn = _block(rows), _block(real_rows), _block(syn_rows)

    per_feature = {}
    confusion = {d: defaultdict(lambda: defaultdict(Counter)) for d in ("all", "real", "syn")}
    counts = defaultdict(lambda: {"n": 0, "correct": 0, "n_real": 0, "correct_real": 0,
                                  "n_syn": 0, "correct_syn": 0, "missing": 0})
    for r in rows:
        dom = "real" if is_real(r["image"]) else "syn"
        for k, ok in r["feature_matches"].items():
            c = counts[k]
            c["n"] += 1
            c["correct"] += ok
            c[f"n_{dom}"] += 1
            c[f"correct_{dom}"] += ok
            pred = r["prediction"].get(k)
            c["missing"] += pred is None
            cell = (normalize(r["expected"][k]), MISSING if pred is None else normalize(pred))
            for d in ("all", dom):
                confusion[d][k][cell[0]][cell[1]] += 1
    for k in sorted(counts):
        c = counts[k]
        per_feature[k] = {
            **c,
            "accuracy": c["correct"] / c["n"],
            "accuracy_real": c["correct_real"] / c["n_real"] if c["n_real"] else None,
            "accuracy_syn": c["correct_syn"] / c["n_syn"] if c["n_syn"] else None,
        }
    return {
        "overall": overall,
        "real": real,
        "synthetic": syn,
        "estimated_test_accuracy": estimated_test_accuracy(real, syn),
        "per_feature": per_feature,
        # confusion: {feature: {expected: {prediction: count}}}; real and synthetic separately
        "confusion": _plain(confusion["all"]),
        "confusion_real": _plain(confusion["real"]),
        "confusion_syn": _plain(confusion["syn"]),
    }


def evaluate_predictions(predictions, scenes, ids, seconds=None, ignored=DEFAULT_IGNORED_FEATURES):
    """predictions: {scene_id: dict}; a missing scene counts as an empty prediction (in the official run, error = empty answer)."""
    seconds = seconds or {}
    rows = [score_row(i, predictions.get(i, {}), scenes[i].label, ignored, seconds.get(i)) for i in ids]
    return rows, summarize(rows)


def format_summary(s):
    def pct(x):
        return "—" if x is None else f"{x:.2%}"
    lines = []
    for name in ("overall", "real", "synthetic"):
        b = s[name]
        if b:
            lines.append(f"{name:9s} acc {pct(b['accuracy'])} ({b['correct_features']}/{b['evaluated_features']}), "
                         f"exact {pct(b['scene_exact_match'])}, n={b['scenes']}")
    lines.append(f"estimated test acc (500 syn. + 30 real): {pct(s['estimated_test_accuracy'])}")
    return "\n".join(lines)
