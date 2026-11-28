#!/bin/bash
#SBATCH -J gpu -p htc-gpu-el10,gpu-el8,gpu-el10 --gres=gpu:1 -c 8 --mem 48G -t 08:00:00
#SBATCH -o /scratch/heinzlmeier/msi_hack/logs/gpu_%x_%j.log
# usage: sbatch -J <name> gpu.sbatch <script.py> <args...>
source /scratch/heinzlmeier/msi_hack/code/slurm/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
python "$@"
