"""Scene sets and the 5-fold cross-validation shared by the G (v5 reference) and B (LoRA) experiments.

Both experiments must use exactly the same folds so that their out-of-fold (OOF) predictions are comparable
scene by scene; this module is the only place where the folds are defined.

Sets (all from reports/splits_v2.json plus the extra synthetic scenes of v4/v5):
  syn_pool   = train_syn + val_syn + extra   (4,970 synthetic scenes)
  real       = the 30 public real photos (GARAGE)
  paired_syn = their 30 synthetic twins (identical scored labels)
Folds:
  real / paired_syn : the grouped folds of splits_v2 ("paired_folds"); a real photo and its twin share a fold
  syn_pool          : md5(scene id) mod 5 (stable, order independent)
In fold k a model is trained on everything outside fold k (a held-out real photo's twin is held out too) and
predicts the syn_pool, real and paired_syn scenes of fold k; val_syn scenes of fold k are also scored under the
14 perturbations of isu.robustness.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import splits as S
from .data import Scene, load_all, stem_of
from .official import EXT_DIR, load_dataset

N_FOLDS = 5
# extended 4030-4059 (= current HF sample_00030-00059, ordinary synthetic records) and 0030-0039 (re-renders)
EXTRA_IDS = [f"sample_{i:04d}_sim" for i in range(4030, 4060)] + [f"sample_{i:04d}_sim" for i in range(30, 40)]


def load_scenes(require_extra: bool = True) -> dict[str, Scene]:
    """All usable scenes (isu.data.load_all) + the extra synthetic scenes that load_all excludes by default."""
    scenes = load_all()
    ext = {sid: (p, lab) for sid, p, lab in load_dataset(EXT_DIR, "synthetic")} if Path(EXT_DIR).is_dir() else {}
    for sid in EXTRA_IDS:
        if sid not in ext:
            if require_extra:
                raise FileNotFoundError(f"{sid} missing in {EXT_DIR} (download the extra scenes first)")
            continue
        p, lab = ext[sid]
        scenes[sid] = Scene(sid, stem_of(sid), "extended", "synthetic", Path(p), lab)
    return scenes


def syn_fold(scene_id: str) -> int:
    return int(hashlib.md5(scene_id.encode()).hexdigest(), 16) % N_FOLDS


def sets_and_folds(scenes: dict | None = None) -> tuple[dict[str, list[str]], dict[str, int]]:
    """({set name: ids}, {scene id: fold}). Set names: train_syn, val_syn, extra, syn_pool, real, paired_syn."""
    sp = S.load()
    sets = {k: list(sp["sets"][k]) for k in ("train_syn", "val_syn", "real", "paired_syn")}
    sets["extra"] = [i for i in EXTRA_IDS if scenes is None or i in scenes]
    sets["syn_pool"] = sets["train_syn"] + sets["val_syn"] + sets["extra"]
    assert len(set(sets["syn_pool"])) == len(sets["syn_pool"]), "synthetic sets overlap"
    fold = {i: syn_fold(i) for i in sets["syn_pool"]}
    for k, stems in sp["paired_folds"].items():
        for stem in stems:
            fold[stem] = int(k)
            fold[f"{stem}_sim"] = int(k)
    return sets, fold


def subsample(sets: dict, n_syn: int, seed: int = 2026) -> dict:
    """Small subsets for CPU dry runs (keeps all 30 real photos and twins, n_syn synthetic scenes in total)."""
    import random
    rng = random.Random(seed)
    out = dict(sets)
    pool = sorted(rng.sample(sets["syn_pool"], min(n_syn, len(sets["syn_pool"]))))
    keep = set(pool)
    for k in ("train_syn", "val_syn", "extra"):
        out[k] = [i for i in sets[k] if i in keep]
    out["syn_pool"] = out["train_syn"] + out["val_syn"] + out["extra"]
    return out
