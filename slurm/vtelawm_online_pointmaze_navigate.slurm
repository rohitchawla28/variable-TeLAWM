#!/bin/bash
#SBATCH --job-name=dqn-pointmaze-navigate
#SBATCH --partition=gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:geforce_gtx_2080_ti:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=36:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

# Submit from the repo root with medium or large and optionally a subgoal_steps value.
case "${1:-}" in
    medium|large) TASK=pointmaze-$1-navigate-v0 ;;
    *) printf 'Usage: sbatch %s {medium|large} [subgoal_steps]\n' "$0" >&2; exit 2 ;;
esac

SEED=0
SUBGOAL_STEPS=${2:-K}
IQL_CHECKPOINT=output/train/iql_${TASK}_${SEED}_baseline/models/latest.pt
MULTIK_CHECKPOINT=output/train/vtelawm_${TASK}_${SEED}_multik_filmAll/models/latest.pt
# Reuse FilmAll checkpoints saved before the agent was renamed.
if [[ ! -s "$MULTIK_CHECKPOINT" ]]; then
    MULTIK_CHECKPOINT=output/train/telawm_${TASK}_${SEED}_multik_filmAll/models/latest.pt
fi

# Medium FilmAll can be trained with slurm/vtelawm_pointmaze_medium.slurm.
for checkpoint in "$IQL_CHECKPOINT" "$MULTIK_CHECKPOINT"; do
    if [[ ! -s "$checkpoint" ]]; then
        printf 'Missing checkpoint: %s\n' "$checkpoint" >&2
        exit 1
    fi
done

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate telawm

python -u train_online.py \
    "task=$TASK" obs=state agent=dqn "seed=$SEED" compile=false cudagraphs=false \
    "checkpoint=$MULTIK_CHECKPOINT" "telawm.subgoal_steps=$SUBGOAL_STEPS" \
    telawm.latent_dim=2 telawm.learned_prior=true telawm.planning_steps=2 \
    telawm.planning_score=last telawm.subgoal_state=first telawm.n_sg_samples=128 \
    telawm.subgoal_reached_threshold=3 telawm.goal_vicinity_threshold=30 \
    telawm.pretrained_vf=true "telawm.vf_chkpt=$IQL_CHECKPOINT" \
    telawm.pretrained_policy=true "telawm.policy_chkpt=$IQL_CHECKPOINT"
