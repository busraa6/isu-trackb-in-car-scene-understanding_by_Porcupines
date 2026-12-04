"""Download the ISU Track B data that the team pipeline uses (no depth/canny/instance-seg).

Team rules (see PROJECT_MEMORY.txt): base sample_00030-00059 is never downloaded,
extended 0000-0039 and 4000-4999 are skipped (copies / re-renders of base scenes).
Usage: .venv\\Scripts\\python.exe experiments\\download_data.py [--list-only]
"""
import re
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

REPO = "ISU-Test/isu-challenge-dataset"
BASE_REV = "e9a8eb3ca955e5ef94631139a4044569a7b64163"   # same revision as Sude's Kaggle run
_ROOT = Path(__file__).resolve().parents[1]   # team repo root (or the old local workspace)
KIT = (_ROOT if (_ROOT / "src" / "isu").is_dir() else _ROOT / "sudev1" / "bitirme") / "Starterkit-ICSE-2027"
KEEP_DIRS = ("images/", "real/", "labels/")
NUM = re.compile(r"sample_(\d+)")


def allowed(path, extended):
    if not path.startswith(KEEP_DIRS):
        return False
    m = NUM.search(path)
    if not m:
        return False
    n, digits = int(m.group(1)), len(m.group(1))
    if extended:
        return digits == 4 and 40 <= n < 4000
    return digits == 5 and not 30 <= n < 60


def main():
    api = HfApi()
    for rev, extended, out in ((BASE_REV, False, KIT / "data"), ("extended", True, KIT / "data_extended")):
        files = api.list_repo_files(REPO, repo_type="dataset", revision=rev)
        keep = [f for f in files if allowed(f, extended)]
        dirs = sorted({f.split("/")[0] for f in files})
        print(f"{rev}: {len(files)} files, top dirs {dirs[:12]}, keeping {len(keep)}", flush=True)
        if "--list-only" in sys.argv:
            print("  e.g.", keep[:3], keep[-3:])
            continue
        # anonymous downloads get HTTP 429 after ~1000 requests; wait and resume (existing files are skipped)
        for attempt in range(40):
            todo = [f for f in keep if not (out / f).exists()]
            if not todo:
                break
            try:
                snapshot_download(REPO, repo_type="dataset", revision=rev, local_dir=out, allow_patterns=todo,
                                  max_workers=4)
            except HfHubHTTPError as e:
                print(f"  attempt {attempt}: {len(todo)} left, {str(e)[:60]} -> waiting 5 min", flush=True)
                time.sleep(300)
        print(f"  -> {out}: {sum((out / f).exists() for f in keep)}/{len(keep)} files", flush=True)


if __name__ == "__main__":
    main()
