"""Fixed data splits: reports/splits_v2.json (v1 is invalid because of the extended 0000–0039 leak).

- val_syn:   15% validation from the unpaired base synthetics (00060–01029), fixed seed
- train_syn: the remaining unpaired base synthetics + extended 0040–3999
- real / paired_syn: real photo and synthetic render of the 30 paired scenes
- paired_folds: 5-fold grouped CV over the 30 paired scenes (a scene's real and synthetic image share a fold;
  folds are balanced by the baby seat and phone distribution in the real photos)

Paired synthetics are not in train_syn by default (held out to measure the sim–real gap).
"""
import json
import random
from datetime import date

from .data import PAIRED_STEMS, check_allowed, is_extended_stem
from .official import REPORTS

SPLITS_PATH = REPORTS / "splits_v2.json"
SEED = 2026
VAL_FRACTION = 0.15
N_FOLDS = 5


def build_splits(scenes, seed=SEED, val_fraction=VAL_FRACTION, n_folds=N_FOLDS):
    paired = set(PAIRED_STEMS)
    base_syn = sorted(s.scene_id for s in scenes.values()
                      if s.source == "base" and s.domain == "synthetic" and s.stem not in paired)
    ext_syn = sorted(s.scene_id for s in scenes.values() if s.source == "extended")
    rng = random.Random(seed)
    shuffled = base_syn[:]
    rng.shuffle(shuffled)
    n_val = round(len(base_syn) * val_fraction)
    val_syn = sorted(shuffled[:n_val])
    train_syn = sorted(shuffled[n_val:]) + ext_syn

    # Grouped CV: folds by scene (stem); sort by the real label's baby seat/phone and distribute
    real_label = {stem: scenes[stem].label for stem in PAIRED_STEMS}
    order = sorted(PAIRED_STEMS, key=lambda s: (str(real_label[s].get("baby_seat")),
                                                str(real_label[s].get("driver_phone")), rng.random()))
    folds = [[] for _ in range(n_folds)]
    for i, stem in enumerate(order):
        folds[i % n_folds].append(stem)
    paired_folds = {str(k): sorted(f) for k, f in enumerate(folds)}

    splits = {
        "version": "v2",
        "created": date.today().isoformat(),
        "seed": seed,
        "val_fraction": val_fraction,
        "description": __doc__.strip(),
        "excluded": {
            "base_hidden_range": "sample_00030–00059 (hidden test range; not on disk)",
            "extended_4000_4999": "copy of initial dataset 0–999: 4060–4999 = base 00060–00999, "
                                  "4000–4029 = base 01000–01029, 4030–4059 = counterpart of the hidden range",
            "extended_0000_0039": "re-render of initial 0–39 (same scored labels): 0000–0029 = twins of base "
                                  "01000–01029, 0030–0039 = twins of the hidden range",
        },
        "sets": {
            "val_syn": val_syn,
            "train_syn": train_syn,
            "real": list(PAIRED_STEMS),
            "paired_syn": [f"{s}_sim" for s in PAIRED_STEMS],
        },
        "paired_folds": paired_folds,
        "counts": {},
    }
    splits["counts"] = {k: len(v) for k, v in splits["sets"].items()}
    splits["counts"]["train_syn_base"] = sum(not is_extended_stem(s.removesuffix("_sim")) for s in train_syn)
    splits["counts"]["train_syn_extended"] = len(ext_syn)
    validate(splits)
    return splits


def validate(splits):
    sets = splits["sets"]
    all_ids = [i for ids in sets.values() for i in ids]
    for scene_id in all_ids:
        check_allowed(scene_id)
    assert len(all_ids) == len(set(all_ids)), "splits share records"
    fold_stems = [s for f in splits["paired_folds"].values() for s in f]
    assert sorted(fold_stems) == sorted(sets["real"]), "folds do not cover exactly the 30 paired scenes"


def save(splits, path=SPLITS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=1, ensure_ascii=False))


def load(path=SPLITS_PATH):
    splits = json.loads(path.read_text())
    validate(splits)
    return splits


def eval_ids(splits, name):
    """Evaluation set: a single set name or a '+'-joined union (e.g. 'val_syn+real')."""
    ids = []
    for part in name.split("+"):
        ids += splits["sets"][part]
    return ids


def fold_ids(splits, fold):
    """Real and synthetic scene IDs of a fold."""
    stems = splits["paired_folds"][str(fold)]
    return stems + [f"{s}_sim" for s in stems]
