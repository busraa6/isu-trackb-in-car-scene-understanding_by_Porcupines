"""Run the submission with the OFFICIAL evaluator (EvaluatorTrackB) on held-out data, without Docker.

Copies val_syn (146 synthetic, never trained on) and the public check scene sample_00000 into a
temporary data folder in the official layout, then evaluates create_system(device) on it.
The report includes accuracy, exact match and latency per scene (the evaluator's own numbers).

Usage: python experiments/submission_build/local_eval.py <tmp_dir> [cpu|cuda] [submission_dir] [out_dir]
  submission_dir defaults to submission/track_b_dinov3 (the Colab notebook passes a
  read-only copy to imitate the official /submission mount)
"""
import shutil
import sys
import time
from pathlib import Path

BW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BW))
from x2_encoders import DEFAULT_SUBMISSION  # noqa: E402  (also puts Sude's isu package on sys.path)
from isu.official import KIT_DIR as KIT  # noqa: E402

tmp = Path(sys.argv[1])
device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
SUB = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_SUBMISSION
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else BW / "submission_build"
sys.path[:0] = [str(SUB), str(KIT / "track_b")]

from isu import splits as S  # noqa: E402

for kind, ids in (("synthetic", S.load()["sets"]["val_syn"]), ("real", ["sample_00000_real"])):
    d = tmp / kind
    for sub in ("images", "real", "labels"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for i in ids:
        stem = i.rsplit("_", 1)[0]
        src = KIT / "data" / ("real" if kind == "real" else "images") / (f"{stem}_real.jpg" if kind == "real" else f"{stem}_sim.png")
        if not src.exists():  # extended scenes (4-digit ids) live in data_extended
            src = KIT / "data_extended" / "images" / f"{stem}_sim.png"
        shutil.copy(src, d / src.parent.name / src.name)
        lab = KIT / "data" / "labels" / f"{stem}.json"
        shutil.copy(lab if lab.exists() else KIT / "data_extended" / "labels" / f"{stem}.json", d / "labels" / f"{stem}.json")

from evaluator_cli import EvaluatorTrackB  # noqa: E402
from system import create_system  # noqa: E402

t = time.time()
system = create_system(device)
print(f"model load + warm-up {time.time() - t:.1f}s on {getattr(system, 'device', device)}")
OUT.mkdir(parents=True, exist_ok=True)
for kind in ("real", "synthetic"):  # real first = the organisers' sample_00000 pre-check
    EvaluatorTrackB(data_dir=tmp / kind, isu_system=system, image_kind=kind,
                    output_path=OUT / f"local_eval_{kind}.json").evaluate()
