"""Prepare a remote GPU runtime (Kaggle or Colab) after the code zip has been extracted.

  * clones the official starter kit at the pinned commit (scoring code is imported from it unchanged);
  * makes the data visible at Starterkit-ICSE-2027/data and data_extended, either by linking an attached
    Kaggle dataset (--data-root) or by downloading from Hugging Face at the pinned revisions (--fetch);
  * checks that no withheld real photo (sample_00030-00059) is present and prints the file counts;
  * optionally checks access to the gated DINOv3 weights (--check-dino; needs HF_TOKEN).

Usage:
  python scripts/remote_setup.py --data-root /kaggle/input --check-dino     # Kaggle, data from the S0 dataset
  python scripts/remote_setup.py --fetch --scenes ids.txt                     # Colab, subset from Hugging Face
"""
import argparse
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "Starterkit-ICSE-2027"
KIT_URL = "https://github.com/isu-challenge/Starterkit-ICSE-2027.git"
KIT_COMMIT = "7039980"


def clone_kit():
    if not (KIT / "track_b" / "track_b_evaluator.py").exists():
        subprocess.run(["git", "clone", "-q", KIT_URL, str(KIT)], check=True)
        subprocess.run(["git", "-C", str(KIT), "checkout", "-q", KIT_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(KIT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout
    print(f"starter kit: {KIT} @ {head.strip()}", flush=True)


def link_data(data_root):
    hits = sorted(glob.glob(f"{data_root}/**/data/labels/sample_00000.json", recursive=True))
    assert hits, f"no data/labels/sample_00000.json under {data_root}: attach the S0 data as an input"
    base = Path(hits[0]).parents[1]
    ext = base.parent / "data_extended"
    assert (ext / "labels").is_dir(), f"{ext} missing next to {base}"
    for src, name in ((base, "data"), (ext, "data_extended")):
        dst = KIT / name
        if dst.is_symlink() or dst.exists():
            continue
        os.symlink(src, dst)
    print(f"data: {base} and {ext} linked into the starter kit", flush=True)


def check_data():
    real = list((KIT / "data" / "real").glob("*"))
    bad = [p.name for p in real if (m := re.search(r"sample_(\d{5})", p.name)) and 30 <= int(m.group(1)) < 60]
    if bad:
        sys.exit(f"STOP: withheld real photos found: {bad[:5]} - do not use them, tell the team.")
    counts = {name: len(list((KIT / name / "images").glob("*.png"))) for name in ("data", "data_extended")}
    print(f"files: base images {counts['data']}, real photos {len(real)}, extended images {counts['data_extended']}",
          flush=True)


def check_dino():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("facebook/dinov3-vitb16-pretrain-lvd1689m", "config.json")
    print(f"DINOv3 access OK ({p})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", help="folder that contains the S0 data (data/ and data_extended/)")
    ap.add_argument("--fetch", action="store_true", help="download from Hugging Face instead")
    ap.add_argument("--scenes", help="with --fetch: file with the scene ids to download")
    ap.add_argument("--check-dino", action="store_true")
    args = ap.parse_args()
    clone_kit()
    if args.data_root:
        link_data(args.data_root)
    if args.fetch:
        cmd = [sys.executable, str(ROOT / "scripts" / "fetch_data.py"), "--out", str(KIT)]
        if args.scenes:
            cmd += ["--scenes", args.scenes]
        subprocess.run(cmd, check=True)
    check_data()
    if args.check_dino:
        check_dino()


if __name__ == "__main__":
    main()
