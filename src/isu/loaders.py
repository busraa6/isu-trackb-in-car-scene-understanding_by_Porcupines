"""Loader for the Kaggle baseline output (baseline_qwen25vl3b/predictions.jsonl).

The line format follows the notebook: image, image_path, expected, prediction, feature_matches,
all_features_match, inference_seconds, raw_answer, error. If the same image appears more than once
(resumed run), the last line wins. Excluded/duplicate records are skipped and counted. The stored
feature_matches are compared with our own rescoring (parity check).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from .data import forbidden_reason
from .scoring import score_row


@dataclass
class LoadedPredictions:
    predictions: dict                      # {scene_id: dict}
    seconds: dict                          # {scene_id: float}
    raw_answers: dict                      # {scene_id: str}
    errors: dict                           # {scene_id: str} (only those with an error)
    skipped_forbidden: list = field(default_factory=list)
    unknown_ids: list = field(default_factory=list)
    stored_match_mismatch: list = field(default_factory=list)
    n_lines: int = 0

    def report(self):
        n = len(self.predictions)
        empty = sum(1 for p in self.predictions.values() if not p)
        return {
            "lines": self.n_lines, "images": n, "empty_predictions": empty, "errors": len(self.errors),
            "skipped_forbidden": len(self.skipped_forbidden), "unknown_ids": len(self.unknown_ids),
            "stored_vs_rescored_mismatch": len(self.stored_match_mismatch),
        }


def load_predictions_jsonl(paths, scenes):
    """paths: a single path or a list of paths (read in order; later ones override earlier ones)."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out = LoadedPredictions({}, {}, {}, {})
    stored = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            out.n_lines += 1
            r = json.loads(line)
            i = r["image"]
            if forbidden_reason(i):
                out.skipped_forbidden.append(i)
                continue
            if i not in scenes:
                out.unknown_ids.append(i)
                continue
            pred = r.get("prediction")
            out.predictions[i] = pred if isinstance(pred, dict) else {}
            out.seconds[i] = r.get("inference_seconds")
            out.raw_answers[i] = r.get("raw_answer")
            if r.get("error"):
                out.errors[i] = r["error"]
            else:
                out.errors.pop(i, None)
            stored[i] = r.get("feature_matches")
    for i, matches in stored.items():
        if matches is not None and score_row(i, out.predictions[i], scenes[i].label)["feature_matches"] != matches:
            out.stored_match_mismatch.append(i)
    return out
