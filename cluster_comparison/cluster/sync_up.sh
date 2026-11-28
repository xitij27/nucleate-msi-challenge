#!/bin/bash
# push code + shared splits to the cluster (run locally from comparison/)
set -e
cd "$(dirname "$0")/.."
rsync -a common.py cluster/*.py embl:/scratch/heinzlmeier/msi_hack/code/
rsync -a cluster/slurm embl:/scratch/heinzlmeier/msi_hack/code/
ssh embl 'mkdir -p /scratch/heinzlmeier/msi_hack/res' && rsync -a splits.csv splits_institution.csv tcga_tss_codes.csv embl:/scratch/heinzlmeier/msi_hack/res/
