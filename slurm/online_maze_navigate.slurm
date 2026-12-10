#!/bin/bash
#SBATCH --job-name=online-maze-navigate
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

# Submit from the repo root as: sbatch slurm/online_maze_navigate.slurm STAGE TASK
# STAGE is iql, vtelawm, or dqn; TASK is an AntMaze or HumanoidMaze Navigate ID.
STAGE=${1:-}
TASK=${2:-}
SEED=0
GAMMA=0.999
IQL_N_STEP=1
case "$TASK" in
    antmaze-medium-navigate-v0)
        GAMMA=0.99
        EVAL_K=25
        ;;
    antmaze-large-navigate-v0)
        EVAL_K=50
        ;;
    humanoidmaze-medium-navigate-v0)
        EVAL_K=100
        ;;
    humanoidmaze-large-navigate-v0)
        EVAL_K=100
        IQL_N_STEP=5
        ;;
    *)
        printf 'Unsupported Navigate task: %s\n' "$TASK" >&2
        exit 2
        ;;
esac

if [[ $TASK == antmaze-* ]]; then
    IQL_ALPHA=0.1
    LATENT_DIM=8
    BETA_KL=0.004
    GOAL_VICINITY=30
    OFFLINE_SUBGOAL_STATE=first
else
    IQL_ALPHA=0.4
    LATENT_DIM=21
    BETA_KL=0.04
    GOAL_VICINITY=100
    OFFLINE_SUBGOAL_STATE=final
fi

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate telawm

IQL_CHECKPOINT=output/train/iql_${TASK}_${SEED}_baseline/models/latest.pt
VTELAWM_CHECKPOINT=output/train/vtelawm_${TASK}_${SEED}_multik_filmAll/models/latest.pt
common_args=("task=$TASK" obs=state "seed=$SEED" "gamma=$GAMMA" compile=false cudagraphs=false)
planner_args=(
    "telawm.latent_dim=$LATENT_DIM" "telawm.beta_kl=$BETA_KL" telawm.learned_prior=true
    telawm.planning_steps=2 telawm.planning_score=last telawm.n_sg_samples=128
    telawm.subgoal_reached_threshold=10 "telawm.goal_vicinity_threshold=$GOAL_VICINITY"
    telawm.pretrained_vf=true "telawm.vf_chkpt=$IQL_CHECKPOINT"
    telawm.pretrained_policy=true "telawm.policy_chkpt=$IQL_CHECKPOINT"
)

case "$STAGE" in
    iql)
        python -u train.py "${common_args[@]}" agent=iql steps=1001000 eval_freq=100000 \
            iql.expectile=0.7 "iql.alpha=$IQL_ALPHA" "iql.n_step=$IQL_N_STEP" \
            run_suffix=baseline wandb_name_suffix=_baseline
        ;;
    vtelawm)
        python -u train.py "${common_args[@]}" "${planner_args[@]}" agent=vtelawm \
            steps=1001000 eval_freq=100000 'telawm.train_k_values=[10,25,50,100]' \
            "telawm.lam_timescale=$EVAL_K" "telawm.subgoal_steps=$EVAL_K" \
            "telawm.subgoal_state=$OFFLINE_SUBGOAL_STATE" \
            run_suffix=multik_filmAll wandb_name_suffix=_multik_filmAll

        # Match the online planner settings for the held-fixed K comparisons.
        for K in 10 25 50 100; do
            python -u evaluate.py "${common_args[@]}" "${planner_args[@]}" agent=vtelawm \
                "eval_checkpoint=$VTELAWM_CHECKPOINT" "run_suffix=multik_filmAll_sweep_steps_k$K" \
                "telawm.lam_timescale=$K" "telawm.subgoal_steps=$K" telawm.subgoal_state=first \
                save_video=true num_video_episodes=1
        done
        ;;
    dqn)
        python -u train_online.py "${common_args[@]}" "${planner_args[@]}" agent=dqn \
            "checkpoint=$VTELAWM_CHECKPOINT" telawm.subgoal_steps=K telawm.subgoal_state=first
        ;;
    *)
        printf 'Unsupported training stage: %s\n' "$STAGE" >&2
        exit 2
        ;;
esac
