"""Build the code zip that is uploaded to Kaggle (private dataset "porcupines-code") and Colab.

The zip holds only code and the small files needed to reproduce the experiments: no data, no images,
no model weights, no agent or correspondence files. Its comment records the git commit and the build time,
and the notebooks print it, so every run can be traced to the code that produced it.

Usage: .venv/bin/python scripts/make_code_zip.py  ->  colab_upload/isu-trackb-porcupines.zip
"""
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "colab_upload" / "isu-trackb-porcupines.zip"
INCLUDE = [
    "src/isu/*.py",
    "scripts/*.py",
    "scripts/templates/*.py",
    "experiments/*.py",
    "experiments/submission_build/*.py",
    "notebooks/*.ipynb",
    "reports/splits_v2.json",
    "reports/seat_rois_train.json",
    "submission/track_b_v5/system.py",
    "submission/track_b_v5/Dockerfile",
    "submission/track_b_v5/weights/heads.json",
    "submission/track_b_v5/weights/heads.npz",
    "submission/track_b_v5/weights/dinov3-vitb16/config.json",
    "submission/track_b_v5/weights/dinov3-vitb16/LICENSE.md",
    "submission/track_b_dinov3_aug/weights/heads.json",
    "submission/track_b_dinov3_aug/weights/heads.npz",
    "tests/*.py",
    "submission/track_b_v7f/*", "submission/track_b_v7f/weights/*", "submission/track_b_v7f/weights/*/*",
    "submission/track_b_v8/*", "submission/track_b_v8/weights/*", "submission/track_b_v8/weights/*/*",
    "submission/track_b_v9/*", "submission/track_b_v9/weights/*", "submission/track_b_v9/weights/*/*",
    "submission/track_b_v10/*", "submission/track_b_v10/weights/*", "submission/track_b_v10/weights/*/*",
    "submission/track_b_v11/*", "submission/track_b_v11/weights/*", "submission/track_b_v11/weights/*/*",
]
EXCLUDE_SUFFIXES = {".safetensors", ".pt", ".pyc"}
EXCLUDE_NAMES = {"test_docker.py", "test_sandbox.py"}       # local Docker checks, not needed remotely


def main():
    files = sorted({p for pat in INCLUDE for p in ROOT.glob(pat)
                    if p.is_file() and p.name not in EXCLUDE_NAMES and p.suffix not in EXCLUDE_SUFFIXES})
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    comment = f"isu-trackb-porcupines {commit}{'+local changes' if dirty else ''} built {stamp}"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"isu-trackb-porcupines/{p.relative_to(ROOT)}")
        z.writestr("isu-trackb-porcupines/BUILD.txt", comment + "\n")
        z.comment = comment.encode()
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(files)} files): {comment}")


if __name__ == "__main__":
    main()
