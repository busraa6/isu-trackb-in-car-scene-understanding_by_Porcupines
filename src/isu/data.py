"""Data loading and a guard against excluded/duplicate records.

Scene IDs follow the official evaluator: real photo `sample_00000`, synthetic `sample_00000_sim`.
The extended set uses 4-digit names (`sample_0000_sim`), which do not collide with base.

Excluded by this loader (evaluation splits):
- base `sample_00030–00059`: hidden test range. Not on disk; every load still checks for it.
- extended `sample_4000–4999`: not new scenes but a copy of "isu_comp_initial_dataset" 0–999
  (manifest `source_segments`). 4060–4999 = base 00060–00999, 4000–4029 = base 01000–01029 (identical
  images and labels), 4030–4059 = initial 30–59, i.e. the counterpart of the hidden range.
- extended `sample_0000–0039` (seed-42 segment): re-render of initial 0–39; same scored labels,
  only height/weight/lighting differ. 0000–0029 = twins of base 01000–01029 (7 of them in val_syn, a leak),
  0030–0039 = initial 30–39 (the same scenes as 4030–4039).
The final models additionally use extended 4030–4059 and 0030–0039 for training, because the current dataset
revision (e9a8eb3) holds sample_00030–00059 only as ordinary synthetic records.
"""
from dataclasses import dataclass
from pathlib import Path

from .official import BASE_DIR, EXT_DIR, load_dataset

HIDDEN_BASE_STEMS = frozenset(f"sample_{i:05d}" for i in range(30, 60))
EXT_EXCLUDED_RANGES = (range(0, 40), range(4000, 5000))
PAIRED_STEMS = tuple(f"sample_{i:05d}" for i in range(30))


@dataclass(frozen=True)
class Scene:
    scene_id: str      # "image" field of the official evaluator
    stem: str          # label file name
    source: str        # base | extended
    domain: str        # real | synthetic
    image_path: Path
    label: dict


class ForbiddenSampleError(RuntimeError):
    pass


def stem_of(scene_id):
    return scene_id.removesuffix("_sim")


def is_real(scene_id):
    return not scene_id.endswith("_sim")


def is_extended_stem(stem):
    return len(stem) == len("sample_0000")


def forbidden_reason(scene_id):
    """Returns the reason if the record must not be used, otherwise None."""
    stem = stem_of(scene_id)
    if stem in HIDDEN_BASE_STEMS:
        return "hidden test range (sample_00030–00059)"
    if is_extended_stem(stem) and any(int(stem[7:]) in r for r in EXT_EXCLUDED_RANGES):
        return "extended 0000–0039 / 4000–4999 (copy or re-render of the initial dataset)"
    return None


def check_allowed(scene_id):
    reason = forbidden_reason(scene_id)
    if reason:
        raise ForbiddenSampleError(f"{scene_id}: {reason}")


def _wrap(tuples, source):
    scenes = []
    for scene_id, path, label in tuples:
        if forbidden_reason(scene_id):
            continue
        scenes.append(Scene(scene_id, stem_of(scene_id), source,
                            "real" if is_real(scene_id) else "synthetic", Path(path), label))
    return scenes


def load_all(base_dir=BASE_DIR, ext_dir=EXT_DIR):
    """All usable scenes: {scene_id: Scene}. Loading uses the official load_dataset."""
    scenes = _wrap(load_dataset(base_dir, "both"), "base")
    if Path(ext_dir).is_dir():
        scenes += _wrap(load_dataset(ext_dir, "synthetic"), "extended")
    out = {s.scene_id: s for s in scenes}
    assert len(out) == len(scenes), "scene ID collision"
    return out
