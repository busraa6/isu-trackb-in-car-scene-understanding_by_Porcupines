"""Leakage check between splits (CPU). Run after every change to the splits.

1. Does the same image file (md5) appear in two records?
2. Do two records share the full label (continuous parameters included)?
3. Re-render twins: the fraction of validation scenes whose scored label matches a training scene is compared
   with the chance level (a random sample within extended). A rate clearly above chance indicates re-renders
   of the same scene (extended 0000–0039 were found this way on 2026-11-01).
4. Known twin mapping: extended 0000–0029 and base 01000–01029 must not fall into different sets (if both are used).

Usage: .venv/bin/python scripts/check_leakage.py
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from isu import splits as S  # noqa: E402
from isu.data import forbidden_reason, load_all  # noqa: E402
from isu.official import DEFAULT_IGNORED_FEATURES, comparable_features  # noqa: E402

scenes = load_all()
splits = S.load()
sets = splits["sets"]
ok = True


def report(name, passed, detail):
    global ok
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


ids = [i for v in sets.values() for i in v if i.endswith("_sim")] + sets["real"]
report("forbidden records", not any(forbidden_reason(i) for i in ids), "no forbidden/duplicate records in the splits")

by_md5 = defaultdict(list)
for i in ids:
    by_md5[hashlib.md5(scenes[i].image_path.read_bytes()).hexdigest()].append(i)
dups = [v for v in by_md5.values() if len(v) > 1]
report("identical image files", not dups, f"{len(dups)} groups {dups[:3]}")

full = Counter(json.dumps(scenes[i].label, sort_keys=True) for i in sets["train_syn"])
for name in ("val_syn", "paired_syn"):
    n = sum(full[json.dumps(scenes[i].label, sort_keys=True)] > 0 for i in sets[name])
    report(f"full label ({name}↔train)", n == 0, f"{n}/{len(sets[name])}")


def key(i):
    return json.dumps(comparable_features(scenes[i].label, DEFAULT_IGNORED_FEATURES), sort_keys=True)


train_keys = Counter(key(i) for i in sets["train_syn"])
ext = [i for i in sets["train_syn"] if scenes[i].source == "extended"]
rng = random.Random(0)
sample = set(rng.sample(ext, len(sets["val_syn"])))
rest = Counter(key(i) for i in ext if i not in sample)
chance = sum(rest[key(i)] > 0 for i in sample) / len(sample)
val_rate = sum(train_keys[key(i)] > 0 for i in sets["val_syn"]) / len(sets["val_syn"])
report("scored label match (val_syn↔train)", val_rate <= chance * 1.5 + 0.03,
       f"val {val_rate:.1%}, chance level {chance:.1%}")

twins = [(f"sample_{k:04d}_sim", f"sample_{1000 + k:05d}_sim") for k in range(30)]
where = {i: n for n, v in sets.items() for i in v}
cross = [(a, b) for a, b in twins if a in where and b in where and where[a] != where[b]]
report("known twins (ext 0000–0029 ↔ base 01000–01029)", not cross, f"{len(cross)} pairs in different sets")

print("LEAKAGE CHECK PASSED" if ok else "LEAKAGE CHECK: PROBLEMS FOUND")
sys.exit(0 if ok else 1)
