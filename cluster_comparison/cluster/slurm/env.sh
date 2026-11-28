# sourced by every job: everything (env, caches, data, results) lives in private scratch, nothing in /home
export B=/scratch/heinzlmeier/msi_hack
export MSI_HACK=$B MSI_ROOT=$B MSI_COMP=$B/res
export HF_HOME=$B/cache/hf TORCH_HOME=$B/cache/torch PIP_CACHE_DIR=$B/cache/pip XDG_CACHE_HOME=$B/cache/xdg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PYTHONUNBUFFERED=1
umask 077
source $B/envs/msi/bin/activate
cd $B/code
