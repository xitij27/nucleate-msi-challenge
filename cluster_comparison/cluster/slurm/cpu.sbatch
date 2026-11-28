#!/bin/bash
#SBATCH -J cpu -p htc-el10 -c 8 --mem 32G -t 08:00:00
#SBATCH -o /scratch/heinzlmeier/msi_hack/logs/cpu_%x_%j.log
# usage: sbatch -J <name> cpu.sbatch <script.py> <args...>
source /scratch/heinzlmeier/msi_hack/code/slurm/env.sh
python "$@"
