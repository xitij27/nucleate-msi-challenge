#!/bin/bash
#SBATCH -J ctl -p htc-el10 -c 4 --mem 24G -t 08:00:00
#SBATCH -o /scratch/heinzlmeier/msi_hack/logs/ctl_%x_%j.log
# usage: sbatch -J <name> control.sbatch <perm|bag|sibling> <config> [args]
source /scratch/heinzlmeier/msi_hack/code/slurm/env.sh
export MSI_GROUP=institution
python rescore.py "$@"
