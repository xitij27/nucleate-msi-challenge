#!/bin/bash
#SBATCH -J emb -p htc-gpu-el10,gpu-el8,gpu-el10 --gres=gpu:1 -c 8 --mem 48G -t 06:00:00
#SBATCH -o /scratch/heinzlmeier/msi_hack/logs/embed_%x_%j.log
# usage: sbatch -J emb_<model> embed.sbatch <model> [--nct]
source /scratch/heinzlmeier/msi_hack/code/slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python embed.py "$@"
