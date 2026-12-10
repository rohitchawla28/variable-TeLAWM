import os
os.environ['MUJOCO_GL'] = 'egl'
os.environ['LAZY_LEGACY_OP'] = '0'
os.environ['TORCHDYNAMO_INLINE_INBUILT_NN_MODULES'] = "1"
os.environ['TORCH_LOGS'] = "+recompiles"
import warnings
warnings.filterwarnings('ignore')
from collections import defaultdict

import numpy as np
import torch
from tensordict.tensordict import TensorDict

import hydra
from tqdm import trange
from termcolor import colored
from moviepy import ImageSequenceClip

from common.ogbench_wrapper import make_env
from agents import make_agent

from common.utils.parser import parse_cfg
from common.utils.misc import set_seed, add_to, flatten, visualize_frame, get_vis_info
from common.utils.logger import frames_list_to_array

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')


def eval_agent(cfg, env, agent):
    obs_mean, obs_std = agent.obs_mean, agent.obs_std

    metrics = {}
    overall_metrics = defaultdict(list)
    frames_list = []

    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos

    for task_id in cfg.eval_task_ids:
        
        cur_metrics = defaultdict(list)
        cur_frames = []
        
        for i in trange(cfg.num_eval_episodes + cfg.num_video_episodes):
            should_render = i >= cfg.num_eval_episodes

            obs, goal_info = env.reset(options=dict(task_id=task_id, render_goal=should_render))
            
            goal = goal_info.get('goal')
            goal = (goal.unsqueeze(0) - obs_mean) / obs_std

            done = False
            step = 0
            ep_reward = 0
            frames = []

            while not done:
                torch.compiler.cudagraph_mark_step_begin()
                obs = (obs.unsqueeze(0) - obs_mean) / obs_std
                action, act_info = agent.act(TensorDict(obs=obs, goal=goal, step=step))
                action = action.squeeze(0).cpu()

                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                ep_reward += reward

                if should_render and (step % cfg.video_frame_skip == 0 or done):
                    vis_info = get_vis_info(cfg, step, goal, next_obs, obs_mean, obs_std, agent, act_info)
                    frames.append(visualize_frame(env, goal_info, vis_info))
                
                obs = next_obs
                step += 1

            if i < cfg.num_eval_episodes:
                info['episode_reward'] = ep_reward
                add_to(cur_metrics, flatten(info))
            else:
                cur_frames.append(np.array(frames))

        frames_list.extend(cur_frames)
        
        for k, v in cur_metrics.items():
            cur_metrics[k] = np.mean(v)

        task_name = task_infos[task_id - 1]['task_name']
        metric_names = ['success', 'success_frac', 'episode_reward']
        metrics.update(
            {f'{task_name}_{k}': v for k, v in cur_metrics.items() if k in metric_names}
        )
        for k, v in cur_metrics.items():
            if k in metric_names:
                overall_metrics[k].append(v)

    for k, v in overall_metrics.items():
            metrics[f'overall_{k}'] = np.mean(v)

    return metrics, frames_list


@hydra.main(config_name='config', config_path='.')
def evaluate(cfg: dict):
    """
    Evaluate an offline agent or a trained TeLAWM K selector.

    Most relevant args:
        `task`: environment/task name
        `agent`: type of agent to evaluate
        `num_eval_episodes`: number of episodes to evaluate on (per task in case of OGBench tasks)
        `seed`: random seed (if 'random' will choose randomly from [0, 50_000], default: 'random')

    See config.yaml for a full list of args.
    """
    assert torch.cuda.is_available()
    assert cfg.num_eval_episodes > 0, 'Must evaluate at least 1 episode.'
    selector_path = cfg.get("online", {}).get("selector_checkpoint")
    if cfg.agent == "dqn" or selector_path:
        from agents.k_selector import KSelector
        from common.online import eval_selector, selector_k_values, validate_online_agent

        validate_online_agent(cfg)
        if not selector_path or cfg.eval_k_sweep or not cfg.eval_task_ids:
            raise ValueError("Greedy selector evaluation requires online.selector_checkpoint, eval_k_sweep=false, and at least one task ID.")
        if not cfg.run_suffix:
            cfg.run_suffix = "online"
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    print(colored(f'Environment: {cfg.task}', 'blue', attrs=['bold']))
    print(colored(f'Observation: {cfg.obs}', 'blue', attrs=['bold']))
    print(colored(f'Agent: {cfg.agent}', 'blue', attrs=['bold']))
    print(colored(f'Checkpoint: {cfg.eval_checkpoint}', 'blue', attrs=['bold']))
    print(colored(f'Evaluation Variant: {cfg.eval_variant_name}', 'blue', attrs=['bold']))

    # Make environment
    env = make_env(cfg)

    # Load agent
    agent = make_agent(cfg)
    assert os.path.exists(cfg.eval_checkpoint), f'Checkpoint {cfg.eval_checkpoint} not found! Must be a valid filepath.'
    agent.load(cfg.eval_checkpoint)
    selector = None
    if selector_path:
        selector_path = cfg.work_dir / selector_path
        selector, agent.subgoal_steps = KSelector.load(selector_path, cfg, agent.device)
        selector_k_values(agent, selector.k_values)
        agent.requires_grad_(False).eval()

    k_values = agent.lam.train_k_values if cfg.eval_k_sweep else [None]
    for k in k_values:
        if k is not None:
            agent.lam_timescale = k

            # reset rng to original seed for each eval w/ new K
            # env local randomness isn't explicitly reset so might not be exactly identical
            set_seed(cfg.seed)
        log_dir = os.path.join(cfg.eval_log_dir, f'k{k}') if k is not None else cfg.eval_log_dir

        if selector is not None:
            metrics, frames_list = eval_selector(cfg, env, agent, selector)
        else:
            metrics, frames_list = eval_agent(cfg, env, agent)
        os.makedirs(log_dir, exist_ok=True)

        with open(os.path.join(log_dir, 'metrics.txt'), "w") as file:
            file.write(f"Evaluation Metrics\n\n")
            file.write(f"checkpoint: {cfg.eval_checkpoint}\n")
            file.write(f"seed: {cfg.seed}\n")
            if selector is not None:
                file.write(f"selector_checkpoint: {selector_path}\n")
                file.write(f"k_values: {selector.k_values}\n")
                file.write(f"subgoal_steps: {agent.subgoal_steps}\n")
            elif cfg.agent in ('telawm', 'vtelawm'):
                file.write(f"lam_timescale: {agent.lam_timescale}\n")
            file.write(f"{cfg.eval_variant_name}\n\n")

            for key, value in metrics.items():
                data = f"{key}: {value}\n"
                file.write(data)
                print(data)

        print(f'Finished evaluating variant: {cfg.eval_variant_name}\n')

        if cfg.save_video and frames_list:
            frames_array = frames_list_to_array(frames_list, n_cols=len(frames_list))
            frames_array = np.transpose(frames_array, (0, 2, 3, 1))
            clip = ImageSequenceClip([frames_array[i] for i in range(len(frames_array))], fps=15)
            clip.write_videofile(os.path.join(log_dir, 'eval_video.mp4'))


if __name__ == '__main__':
    evaluate()
