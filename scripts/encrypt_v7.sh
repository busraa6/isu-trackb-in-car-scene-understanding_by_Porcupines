#!/usr/bin/env bash
# Encrypt submission/track_b_v7 into the fork and commit it on branch team-21-v7. Does NOT push.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/fork_submission"
[ -z "$(git status --porcelain)" ] || { echo "fork has uncommitted changes"; exit 1; }
git fetch -q origin team-21-track-b
git checkout -q -B team-21-v7 origin/team-21-track-b
python3 tools/encrypt_submission.py --source "$ROOT/submission/track_b_v7" --output submissions/team-21/track_b
git add -A submissions/team-21/track_b
git commit -q -m "Track B submission (team-21)"
git log --oneline -1
git show --stat --format="%an %ad" HEAD | tail -5
echo "Ready. Push only after approval: git -C fork_submission push origin team-21-v7:team-21-track-b"
