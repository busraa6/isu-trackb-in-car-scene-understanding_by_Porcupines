"""Download the ISU Track B data used by the team pipeline from Hugging Face, at pinned revisions.

Only RGB images, real photos and labels are fetched (no depth / canny / instance masks):
  base     (main @ e9a8eb3, 2026-10-27): images/, real/, labels/ of sample_00000-00029 and 00060-01029
  extended (extended @ 35834ed, the same commit as every earlier submission): images/, labels/ of
           sample_0040-3999 plus the extra scenes 4030-4059 and 0030-0039 (see isu.cvfolds.EXTRA_IDS)
Never fetched: anything named sample_00030-00059 in the base repository, extended 0000-0029, 4000-4029,
4060-4999 (copies of base scenes). If the base listing contains a real photo in the withheld range
(sample_00030-00059_real.*), the script stops before downloading anything and reports it.

Usage:
  python scripts/fetch_data.py --out <dir>                     # full data -> <dir>/data, <dir>/data_extended
  python scripts/fetch_data.py --out <dir> --scenes ids.txt    # only the listed scene ids (e.g. for diagnosis)
  python scripts/fetch_data.py --list-only
A token (env HF_TOKEN) raises the Hugging Face rate limit; anonymous downloads hit HTTP 429 after ~1,000 files,
in which case the script waits and resumes (existing files are skipped).
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

REPO = "ISU-Test/isu-challenge-dataset"
BASE_REV = "e9a8eb3ca955e5ef94631139a4044569a7b64163"
EXT_REV = "35834ed5417d9fda4cc6f97a0154ccdeb145f81e"
NUM = re.compile(r"sample_(\d+)")
EXTRA = set(range(4030, 4060)) | set(range(30, 40))


def allowed(path: str, extended: bool) -> bool:
    if not path.startswith(("images/", "labels/") if extended else ("images/", "real/", "labels/")):
        return False
    m = NUM.search(path)
    if not m:
        return False
    n, digits = int(m.group(1)), len(m.group(1))
    if extended:
        return digits == 4 and (40 <= n < 4000 or n in EXTRA)
    return digits == 5 and not 30 <= n < 60


def withheld_real(files):
    out = []
    for f in files:
        m = NUM.search(f)
        if m and len(m.group(1)) == 5 and 30 <= int(m.group(1)) < 60 and "real" in f.lower():
            out.append(f)
    return out


def stem_filter(scene_ids):
    stems = {s.removesuffix("_sim") for s in scene_ids}
    return lambda path: (m := NUM.search(path)) is not None and f"sample_{m.group(1)}" in stems


def download(files, rev, out):
    for attempt in range(60):
        todo = [f for f in files if not (out / f).exists()]
        if not todo:
            return
        try:
            snapshot_download(REPO, repo_type="dataset", revision=rev, local_dir=out, allow_patterns=todo,
                              max_workers=8)
        except HfHubHTTPError as e:
            wait = 300 if "429" in str(e) else 30
            print(f"  attempt {attempt}: {len(todo)} files left ({str(e)[:70]}); waiting {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"download did not finish: {rev}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "Starterkit-ICSE-2027")
    ap.add_argument("--scenes", type=Path, help="text file with one scene id per line (subset download)")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()
    api = HfApi()
    keep_scene = stem_filter(args.scenes.read_text().split()) if args.scenes else (lambda p: True)
    manifest = {"repo": REPO, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "parts": {}}
    for name, rev, extended, sub in (("base", BASE_REV, False, "data"), ("extended", EXT_REV, True, "data_extended")):
        files = api.list_repo_files(REPO, repo_type="dataset", revision=rev)
        bad = withheld_real(files)
        if bad:
            print(f"STOP: the {name} listing at {rev[:7]} contains real photos in the withheld range "
                  f"sample_00030-00059: {bad[:5]} ... ({len(bad)}). Nothing was downloaded; tell the team.")
            sys.exit(2)
        keep = sorted(f for f in files if allowed(f, extended) and keep_scene(f))
        print(f"{name} @ {rev[:7]}: {len(files)} files listed, {len(keep)} selected", flush=True)
        if args.list_only:
            print("  e.g.", keep[:2], keep[-2:])
            continue
        out = args.out / sub
        download(keep, rev, out)
        n = sum((out / f).exists() for f in keep)
        print(f"  -> {out}: {n}/{len(keep)} files", flush=True)
        assert n == len(keep)
        manifest["parts"][name] = {"revision": rev, "files": len(keep),
                                   "by_dir": {d: sum(f.startswith(d + "/") for f in keep) for d in ("images", "real", "labels")}}
    if not args.list_only:
        (args.out / "fetch_manifest.json").write_text(json.dumps(manifest, indent=1))
        print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
