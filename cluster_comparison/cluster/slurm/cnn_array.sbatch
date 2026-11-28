#!/bin/bash
#SBATCH -J cnn -p htc-gpu-el10,gpu-el8,gpu-el10 --gres=gpu:1 -c 8 --mem 40G -t 04:00:00 --array=0-25
#SBATCH -o /scratch/heinzlmeier/msi_hack/logs/cnn_%A_%a.log
source /scratch/heinzlmeier/msi_hack/code/slurm/env.sh
python cnn_ft.py run $SLURM_ARRAY_TASK_ID
