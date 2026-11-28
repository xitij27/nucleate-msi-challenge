#!/bin/bash
# Push comparison/ to the group repo branch luis-cluster-comparison (folder cluster_comparison/).
# usage: push_repo.sh <clone_dir> "<commit message>"   (never pushes to main, never force-pushes)
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$1"; MSG="$2"
cd "$REPO"
git fetch -q origin
git checkout -q luis-cluster-comparison
git pull -q --ff-only origin luis-cluster-comparison
[ "$(git rev-parse --abbrev-ref HEAD)" = "luis-cluster-comparison" ] || { echo "wrong branch"; exit 1; }
rsync -a --exclude 'reps/' --exclude 'cache/' --exclude '*.npy' --exclude '*.npz' --exclude 'inputs/' \
  --exclude '__pycache__/' --exclude '.DS_Store' --exclude 'cnn_parts/' "$SRC/" cluster_comparison/
git add cluster_comparison
git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q origin luis-cluster-comparison
git log --oneline -1
