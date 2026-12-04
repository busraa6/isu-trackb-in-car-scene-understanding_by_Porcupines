"""Imports the official starter kit code (commit 1c96d19) without modification.

Every function used for scoring comes from here; we do not maintain our own copy.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KIT_DIR = ROOT / "Starterkit-ICSE-2027"
BASE_DIR = KIT_DIR / "data"
EXT_DIR = KIT_DIR / "data_extended"
REPORTS = ROOT / "reports"

_track_b = str(KIT_DIR / "track_b")
if _track_b not in sys.path:
    sys.path.insert(0, _track_b)

from track_b_evaluator import (  # noqa: E402
    DEFAULT_IGNORED_FEATURES,
    IGNORED_FEATURE_NAME_PARTS,
    TRACK_B_FEATURES,
    build_prompt,
    build_vocabulary,
    comparable_features,
    feature_metrics,
    load_dataset,
    normalize,
    parse_json_answer,
)
from evaluator_cli import EvaluatorTrackB, ISUSystem  # noqa: E402

# Scored features (the official list with the ignored names removed)
SCORED_FEATURES = tuple(
    f for f in TRACK_B_FEATURES
    if f not in DEFAULT_IGNORED_FEATURES and not any(p in f.lower() for p in IGNORED_FEATURE_NAME_PARTS)
)

__all__ = [
    "ROOT", "KIT_DIR", "BASE_DIR", "EXT_DIR", "REPORTS", "SCORED_FEATURES",
    "DEFAULT_IGNORED_FEATURES", "TRACK_B_FEATURES", "build_prompt", "build_vocabulary",
    "comparable_features", "feature_metrics", "load_dataset", "normalize", "parse_json_answer",
    "EvaluatorTrackB", "ISUSystem",
]
