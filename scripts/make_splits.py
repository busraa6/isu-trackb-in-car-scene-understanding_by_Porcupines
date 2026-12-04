"""Builds the fixed data splits: reports/splits_v2.json.

Usage: .venv/bin/python scripts/make_splits.py [--force]
Does not overwrite an existing file (the splits must stay fixed); --force rebuilds it and reports the difference.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isu import splits as S  # noqa: E402
from isu.data import load_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

new = S.build_splits(load_all())
if S.SPLITS_PATH.exists() and not args.force:
    old = json.loads(S.SPLITS_PATH.read_text())
    same = old["sets"] == new["sets"] and old["paired_folds"] == new["paired_folds"]
    print(f"{S.SPLITS_PATH} already exists; the rebuilt splits are {'IDENTICAL' if same else 'DIFFERENT'}. Not written.")
    sys.exit(0 if same else 1)
S.save(new)
print(json.dumps(new["counts"], indent=1))
for k, f in new["paired_folds"].items():
    print("fold", k, f)
print("written:", S.SPLITS_PATH)
