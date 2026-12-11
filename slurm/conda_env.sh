# Oscar's Slurm cluster name is slurmctld.
if [[ ${SLURM_CLUSTER_NAME:-} == slurmctld ]]; then
    module load miniforge3/25.3.0-3
    source "${MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh"
else
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
conda activate telawm
