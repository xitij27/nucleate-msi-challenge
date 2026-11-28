#!/bin/bash
# pull results (OOF/test predictions, meta, reps, small tables) back from the cluster
set -e
cd "$(dirname "$0")/.."
rsync -a --exclude 'cnn_parts' --exclude 'inputs' --exclude '*.npy' embl:/scratch/heinzlmeier/msi_hack/res/ ./
rsync -a embl:/scratch/heinzlmeier/msi_hack/emb/status/ ./meta/embed_status/
