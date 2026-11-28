#!/bin/bash
#SBATCH -J rescore -p htc-el10 -c 4 --mem 24G -t 06:00:00
#SBATCH -o /scratch/heinzlmeier/msi_hack/logs/rescore_%A_%a.log
# usage: sbatch --array=0-N rescore_array.sbatch <configs.txt> [full|bag40]
source /scratch/heinzlmeier/msi_hack/code/slurm/env.sh
export MSI_GROUP=institution
NAME=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$1")
MODE=${2:-full}
if [ "$MODE" = full ]; then python rescore.py full "$NAME"; else python rescore.py bag "$NAME" "${MODE#bag}"; fi
