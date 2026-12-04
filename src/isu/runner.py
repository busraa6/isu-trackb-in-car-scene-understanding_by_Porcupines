"""Running systems and the single results table (reports/results.csv).

Each experiment is written as two rows, raw (`raw`) and rule-applied (`rules`); the details (per-feature accuracy,
confusion matrix, per-row predictions) go to reports/experiments/<experiment>/<variant>__<set>.json.
If the same (experiment, variant, set) is run again, its row is updated.
"""
import csv
import json
import time
from datetime import datetime

from PIL import Image

from .official import DEFAULT_IGNORED_FEATURES, REPORTS, build_prompt, build_vocabulary
from .scoring import evaluate_predictions
from .splits import SPLITS_PATH

RESULTS_CSV = REPORTS / "results.csv"
EXPERIMENTS_DIR = REPORTS / "experiments"
COLUMNS = [
    "experiment", "variant", "eval_set", "system", "date",
    "n_images", "n_real", "n_syn",
    "acc", "acc_real", "acc_syn", "est_test_acc",
    "exact", "exact_real", "exact_syn",
    "latency_mean_s", "config", "notes", "details",
]


def run_system(system, scenes, ids):
    """Official flow: the vocabulary and prompt are built from the evaluated scenes; the system sees only the RGB image."""
    vocabulary = build_vocabulary([(i, scenes[i].image_path, scenes[i].label) for i in ids],
                                  DEFAULT_IGNORED_FEATURES)
    if hasattr(system, "set_prompt"):
        system.set_prompt(build_prompt(vocabulary))
    predictions, seconds = {}, {}
    for i in ids:
        image = Image.open(scenes[i].image_path).convert("RGB")
        t = time.perf_counter()
        predictions[i] = system.predict(image)
        seconds[i] = time.perf_counter() - t
    return predictions, seconds


def apply_rules(rule_layer, predictions):
    out, fired_total = {}, {}
    for i, p in predictions.items():
        out[i], fired = rule_layer.apply(p)
        for k, n in fired.items():
            fired_total[k] = fired_total.get(k, 0) + n
    return out, fired_total


def _r(x, nd=4):
    return "" if x is None else round(x, nd)


def record(experiment, variant, eval_set, system_name, rows, summary, config=None, notes=""):
    EXPERIMENTS_DIR.joinpath(experiment).mkdir(parents=True, exist_ok=True)
    details = EXPERIMENTS_DIR / experiment / f"{variant}__{eval_set.replace('+', '_')}.json"
    details.write_text(json.dumps({"experiment": experiment, "variant": variant, "eval_set": eval_set,
                                   "system": system_name, "config": config, "summary": summary,
                                   "rows": rows}, indent=1, ensure_ascii=False, default=str))
    o, r, s = summary["overall"], summary["real"] or {}, summary["synthetic"] or {}
    row = {
        "experiment": experiment, "variant": variant, "eval_set": eval_set, "system": system_name,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_images": o["scenes"], "n_real": r.get("scenes", 0), "n_syn": s.get("scenes", 0),
        "acc": _r(o["accuracy"]), "acc_real": _r(r.get("accuracy")), "acc_syn": _r(s.get("accuracy")),
        "est_test_acc": _r(summary["estimated_test_accuracy"]),
        "exact": _r(o["scene_exact_match"]), "exact_real": _r(r.get("scene_exact_match")),
        "exact_syn": _r(s.get("scene_exact_match")),
        "latency_mean_s": _r(o["latency_seconds_mean"], 6),
        "config": json.dumps({"splits": SPLITS_PATH.name, **(config or {})}, ensure_ascii=False, sort_keys=True),
        "notes": notes, "details": str(details.relative_to(REPORTS.parent)),
    }
    existing = []
    if RESULTS_CSV.exists():
        with RESULTS_CSV.open() as f:
            existing = [x for x in csv.DictReader(f)
                        if (x["experiment"], x["variant"], x["eval_set"]) != (experiment, variant, eval_set)]
    with RESULTS_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(existing + [row])
    return row


def evaluate_and_record(experiment, system_name, predictions, scenes, ids, eval_set, seconds=None,
                        rule_layer=None, config=None, notes="", rules_variant="rules", record_raw=True):
    """Scores the raw prediction and (if any) its rule-applied version separately and writes both to the table."""
    rows, summary = evaluate_predictions(predictions, scenes, ids, seconds)
    out = {}
    if record_raw:
        out["raw"] = (rows, summary, record(experiment, "raw", eval_set, system_name, rows, summary, config, notes))
    if rule_layer is not None:
        ruled, fired = apply_rules(rule_layer, {i: predictions.get(i, {}) for i in ids})
        rows_r, summary_r = evaluate_predictions(ruled, scenes, ids, seconds)
        summary_r["rules_fired"] = fired
        cfg = {**(config or {}), "rules": rule_layer.config}
        out[rules_variant] = (rows_r, summary_r, record(experiment, rules_variant, eval_set, system_name, rows_r,
                                                        summary_r, cfg, notes))
    return out
