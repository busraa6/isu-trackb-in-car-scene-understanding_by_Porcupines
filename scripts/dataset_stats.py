"""ISU Track B dataset statistics (base synthetic, extended synthetic, real).

Usage: .venv/bin/python -I scripts/dataset_stats.py <starterkit_dir> <out.json>
The range sample_00030-00059 is excluded from every statistic (team rule).
"""
import json, re, sys, collections
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]) / "track_b"))
TRACK_B_FEATURES = None
src = (Path(sys.argv[1]) / "track_b" / "track_b_evaluator.py").read_text()
TRACK_B_FEATURES = eval(re.search(r"TRACK_B_FEATURES = (\(.*?\))\n", src, re.S).group(1))

root = Path(sys.argv[1])
EXCLUDED = {f"sample_{i:05d}" for i in range(30, 60)}

def load(folder):
    out = {}
    for p in sorted((root / folder / "labels").glob("*.json")):
        if p.stem in EXCLUDED:
            continue
        out[p.stem] = json.loads(p.read_text())
    return out

base = load("data")
real_ids = [f"sample_{i:05d}" for i in range(30)]
sets = {
    "real": {k: base[k] for k in real_ids},
    "paired_sim": {k: base[k] for k in real_ids},
    "base_sim": {k: v for k, v in base.items() if k not in real_ids},
    "extended": load("data_extended"),
}
norm = lambda v: None if v is None else str(v).strip().upper()

def dist(labels, feat):
    c = collections.Counter(norm(l.get(feat)) for l in labels.values())
    return {("null" if k is None else k): n for k, n in c.items()}

stats = {"n": {k: len(v) for k, v in sets.items()}, "features": list(TRACK_B_FEATURES), "dist": {}, "extra": {}}
for name in ("real", "base_sim", "extended"):
    stats["dist"][name] = {f: dist(sets[name], f) for f in TRACK_B_FEATURES}
    stats["extra"][name] = {f: dist(sets[name], f) for f in ("env", "light_front", "light_back_left", "light_back_right", "exposure_compensation", "env_strength")}

# Null structure: which feature is null when which parent is NO?
allsyn = {**sets["base_sim"], **sets["extended"]}
parents = ["passenger_codriver", "passenger_rear_seat_left", "passenger_rear_seat_right", "phone_codriver_seat", "suitcase", "baby_seat", "driver_phone"]
nullrules = {}
for f in TRACK_B_FEATURES:
    nulls = [l for l in allsyn.values() if l.get(f) is None]
    if not nulls:
        continue
    best = None
    for p in parents:
        if p == f: continue
        agree = sum(1 for l in allsyn.values() if (l.get(f) is None) == (norm(l.get(p)) == "NO"))
        if best is None or agree > best[1]:
            best = (p, agree)
    nullrules[f] = {"null_count": len(nulls), "parent": best[0], "agreement": best[1] / len(allsyn)}
stats["nullrules"] = nullrules

# Co-occurrence
def ct(L, a, b):
    c = collections.Counter((norm(l.get(a)) or "null", norm(l.get(b)) or "null") for l in L.values())
    return {f"{x}|{y}": n for (x, y), n in sorted(c.items())}
pairs = [("baby", "baby_seat"), ("baby", "baby_seat_orientation"), ("suitcase_location", "passenger_codriver"),
         ("phone_codriver_seat", "passenger_codriver"), ("colabottle_codriver_seat", "passenger_codriver"),
         ("colacan_codriver_seat", "passenger_codriver"), ("baby_seat", "passenger_rear_seat_left"),
         ("baby_seat", "passenger_rear_seat_right"), ("baby_seat", "passenger_codriver"), ("driver_phone", "driver_safety_belt"),
         ("suitcase_location", "baby_seat")]
stats["cooc"] = {f"{a} × {b}": {"synthetic": ct(allsyn, a, b), "real": ct(sets["real"], a, b)} for a, b in pairs}

# Number of scored features per scene
def scored(l): return sum(1 for f in TRACK_B_FEATURES if l.get(f) is not None)
stats["scored_per_scene"] = {k: collections.Counter(scored(l) for l in v.values()) for k, v in sets.items() if k != "paired_sim"}
stats["scored_per_scene"] = {k: {str(a): b for a, b in sorted(v.items())} for k, v in stats["scored_per_scene"].items()}

# Majority class (pooled synthetic) and the accuracy it gives
maj = {}
for f in TRACK_B_FEATURES:
    c = collections.Counter(norm(l.get(f)) for l in allsyn.values() if l.get(f) is not None)
    maj[f] = c.most_common(1)[0][0] if c else None
stats["majority"] = maj
def maj_acc(L):
    hit = tot = 0
    for l in L.values():
        for f in TRACK_B_FEATURES:
            if l.get(f) is None: continue
            tot += 1; hit += norm(l[f]) == maj[f]
    return hit / tot
stats["majority_acc"] = {k: maj_acc(sets[k]) for k in ("real", "base_sim", "extended")}

# Unique label combinations and copies of the paired scenes in the synthetic set
def key(l): return tuple(norm(l.get(f)) for f in TRACK_B_FEATURES)
syn_keys = collections.Counter(key(l) for l in allsyn.values())
stats["unique_label_vectors"] = {"synthetic": len(syn_keys), "synthetic_total": len(allsyn)}
stats["real_vector_in_synthetic"] = sum(1 for l in sets["real"].values() if key(l) in syn_keys)
json.dump(stats, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: stats[k] for k in ("n", "majority_acc", "unique_label_vectors", "real_vector_in_synthetic", "scored_per_scene")}, indent=1))
print(json.dumps(stats["nullrules"], indent=0))
