import os
os.environ['MUJOCO_GL'] = 'egl'
os.environ['LAZY_LEGACY_OP'] = '0'
os.environ['TORCHDYNAMO_INLINE_INBUILT_NN_MODULES'] = '1'

import hydra
import torch

from agents import make_agent
from agents.k_selector import KSelector
from common.ogbench_wrapper import make_env
from common.online import OnlineTrainer, selector_k_values, validate_online_agent
from common.utils.logger import Logger
from common.utils.misc import set_seed
from common.utils.parser import parse_cfg

torch.set_float32_matmul_precision('high')


@hydra.main(config_name='config', config_path='.')
def train_online(cfg):
    """Train a K selector from environment interaction with frozen TeLAWM and IQL."""
    assert torch.cuda.is_available()
    validate_online_agent(cfg)
    subgoal_steps = cfg.telawm.subgoal_steps
    if subgoal_steps != 'K' and (type(subgoal_steps) is not int or subgoal_steps < 1):
        raise ValueError("telawm.subgoal_steps must be a positive integer or K.")
    if cfg.online.env_steps < 1:
        raise ValueError("online.env_steps must be positive.")
    if cfg.num_eval_episodes < 1 or not cfg.eval_task_ids:
        raise ValueError("Online evaluation requires at least one episode and task ID.")
    if not cfg.run_suffix:
        cfg.run_suffix = f'online_steps{subgoal_steps}'
    if not cfg.wandb_name_suffix:
        cfg.wandb_name_suffix = f'_{cfg.run_suffix}'
    cfg.steps = cfg.online.env_steps
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)

    env, eval_env = make_env(cfg), make_env(cfg)
    try:
        agent = make_agent(cfg)
        agent.load(cfg.checkpoint)
        agent.requires_grad_(False).eval()
        k_values = selector_k_values(agent, cfg.online["k_values"])
        selector = KSelector(cfg, k_values, agent.device)
        trainer = OnlineTrainer(cfg, env, eval_env, agent, selector, Logger(cfg))
        trainer.train()
    finally:
        env.close()
        eval_env.close()


if __name__ == '__main__':
    train_online()
