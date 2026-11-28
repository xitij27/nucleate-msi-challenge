#!/bin/bash
#SBATCH -J tex -p htc-el10 -c 1 --mem 8G -t 04:00:00 --array=0-39
#SBATCH -o /scratch/heinzlmeier/msi_hack/logs/tex_%A_%a.log
source /scratch/heinzlmeier/msi_hack/code/slurm/env.sh
python texture.py extract $SLURM_ARRAY_TASK_ID 40
