#!/usr/bin/env bash
# Assemble submission v7 = B (LoRA-tuned DINOv3 + its heads, from the Kaggle "final" run)
#                         + the zero-shot SigLIP2 driver-emotion module of v6.
# Usage: scripts/assemble_v7.sh <b_results_*.zip>       (then scripts/encrypt_v7.sh after the checks pass)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ZIP="$1"
V6="submission/track_b_v6"                  # v6 as submitted (system.py, SigLIP2 vision tower, emotion prompts)
V7="submission/track_b_v7"
OUT="${OUT_DIR:-downloads/b_final_$(date +%Y%m%d)}"

mkdir -p "$OUT"
unzip -o -q "$ZIP" -d "$OUT"
SRC="$(find "$OUT" -type d -name 'track_b_v6' | head -1)"
[ -n "$SRC" ] || { echo "no track_b_v6 folder in $ZIP (was FOLDS = [\"final\"]?)"; exit 1; }
[ -f "$SRC/weights/dinov3-vitb16/model.safetensors" ] || { echo "no merged DINOv3 weights in $ZIP"; exit 1; }
for f in weights/heads.npz weights/heads.json weights/dinov3-vitb16/config.json; do
  [ -f "$SRC/$f" ] || { echo "missing $f in the B export"; exit 1; }
done
echo "B export: $SRC"
grep -o '"recipe": "[^"]*"' "$SRC/weights/heads.json" || true

rm -rf "$V7"
cp -R "$V6" "$V7"
cp "$SRC/weights/dinov3-vitb16/model.safetensors" "$V7/weights/dinov3-vitb16/"
# config.json stays the v5/v6 one: same architecture (checked), already proven in the official evaluator
cmp -s <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); [d.pop(k,None) for k in (\"dtype\",\"torch_dtype\",\"transformers_version\")]; print(json.dumps(d,sort_keys=True))" "$SRC/weights/dinov3-vitb16/config.json") <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); [d.pop(k,None) for k in (\"dtype\",\"torch_dtype\",\"transformers_version\")]; print(json.dumps(d,sort_keys=True))" "$V6/weights/dinov3-vitb16/config.json") && echo "encoder config: same architecture as v6" || { echo "encoder config differs"; exit 1; }
cp "$SRC/weights/heads.npz" "$SRC/weights/heads.json" "$V7/weights/"
# name and docstring of the system
.venv/bin/python - "$V7/system.py" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text()
s = s.replace("submission v6 (team-21", "submission v7 (team-21", 1)
s = s.replace("v6 = v5 + driver emotion from a zero-shot image-text model (details: experiments/SUBMISSION_V6.txt).",
              "v7 = DINOv3 fine-tuned with LoRA (merged into the weights) and its heads + the zero-shot driver-emotion module of v6.", 1)
s = s.replace('return "itu-dinov3-crops-v6"', 'return "itu-dinov3-crops-v7"', 1)
p.write_text(s)
PY
find "$V7" -name '.DS_Store' -delete
du -sh "$V7"
cmp -s "$V7/Dockerfile" "$V6/Dockerfile" && echo "Dockerfile: same as v6 (no download during the build)"
HF_HUB_OFFLINE=1 .venv/bin/python scripts/check_submission.py "$V7" --n 20 --compare "$V6"
