"""Shared rollouts for training and evaluating the TeLAWM K selector."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import random

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import LazyTensorStorage, ReplayBuffer

from agents.telawm import REPLAN_REASONS
from common.utils.misc import get_vis_info, visualize_frame


@dataclass
class EpisodeResult:
    steps: int = 0
    done: bool = False
    success: bool = False
    episode_return: float = 0.0
    k_counts: Counter = field(default_factory=Counter)
    interval_steps: list = field(default_factory=list)
    subgoal_replans: int = 0
    frames: list = field(default_factory=list)


def validate_online_agent(cfg):
    if cfg.agent not in ("dqn", "telawm") or cfg.obs != "state":
        raise ValueError("Online K selection requires agent=dqn and obs=state.")


def selector_k_values(agent, requested):
    trained = agent.lam.train_k_values
    values = list(trained if requested is None else requested)
    if (not values or any(type(k) is not int or k not in trained for k in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"Selector K values must be a nonempty, unique subset of trained horizons {trained}.")
    return values


def rollout_episode(cfg, env, agent, k_values, select, max_steps, record=None,
                    task_id=None, should_render=False, seed=None):
    """Collect one episode or stop at the remaining primitive interaction budget."""
    options = dict(render_goal=should_render)
    if task_id is not None:
        options["task_id"] = task_id
    obs, goal_info = env.reset(seed=seed, options=options)
    obs_mean, obs_std = agent.obs_mean, agent.obs_std
    goal = (goal_info["goal"].unsqueeze(0) - obs_mean) / obs_std
    episode = EpisodeResult()
    pending = None
    active_k = None
    plan_cost = cfg.online["plan_cost"]

    def finish_decision(next_x, terminal=False):
        x, index, plan_step = pending
        reward = float(episode.success) - plan_cost
        episode.interval_steps.append(episode.steps - plan_step)
        episode.episode_return += reward
        if record is not None:
            record(x, index, reward, next_x, terminal)

    for step in range(max_steps):
        torch.compiler.cudagraph_mark_step_begin()
        normalized_obs = (obs.unsqueeze(0) - obs_mean) / obs_std
        td = TensorDict(obs=normalized_obs, goal=goal, step=step).to(agent.device, non_blocking=True)
        reason = agent.replan_reason(td)
        k = None
        if reason in REPLAN_REASONS:
            x = torch.cat((normalized_obs, goal), dim=-1).squeeze(0)
            if pending is not None:
                finish_decision(x)
                episode.subgoal_replans += int(reason == "reached")
            index = select(x)
            k = k_values[index]
            active_k = k
            pending = (x, index, step)
            episode.k_counts[k] += 1
        elif reason == "direct":
            active_k = None

        action, act_info = agent.act(td, k=k, replan_reason=reason)
        obs, _, terminated, truncated, info = env.step(action.squeeze(0).cpu())
        episode.steps += 1
        episode.success = bool(info["success"])
        episode.done = episode.success or terminated or truncated
        if should_render and (step % cfg.video_frame_skip == 0 or episode.done):
            vis_info = get_vis_info(cfg, step, goal, obs, obs_mean, obs_std, agent, act_info)
            if active_k is not None and "maze" in cfg.task:
                vis_info["plan_k"] = active_k
                if agent.planning_steps >= 2:
                    vis_info["second_subgoal"] = act_info["lam_traj"][2]
            episode.frames.append(visualize_frame(env, goal_info, vis_info))
        if episode.done:
            if pending is not None:
                next_obs = (obs.unsqueeze(0) - obs_mean) / obs_std
                next_x = torch.cat((next_obs, goal), dim=-1).squeeze(0)
                finish_decision(next_x, terminal=True)
            else:
                episode.episode_return = float(episode.success)
            expected_return = float(episode.success) - plan_cost * sum(episode.k_counts.values())
            assert math.isclose(episode.episode_return, expected_return, abs_tol=1e-8)
            break

    return episode


def eval_selector(cfg, env, agent, selector):
    """Evaluate greedy K decisions with the training seed and independent RNG state."""
    episodes, frames = [], []
    metrics = {}
    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
    video_episodes = cfg.num_video_episodes if cfg.save_video else 0
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            random.seed(cfg.seed)
            np.random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            env.action_space.seed(cfg.seed)
            seed = cfg.seed
            for task_id in cfg.eval_task_ids:
                task_successes = 0
                for i in range(cfg.num_eval_episodes + video_episodes):
                    should_render = i >= cfg.num_eval_episodes
                    episode = rollout_episode(
                        cfg, env, agent, selector.k_values, selector.select, cfg.env_episode_length,
                        task_id=task_id, should_render=should_render, seed=seed,
                    )
                    seed = None
                    if should_render:
                        frames.append(np.array(episode.frames))
                    else:
                        episodes.append(episode)
                        task_successes += episode.success
                task_name = task_infos[task_id - 1]["task_name"]
                metrics[f"{task_name}_success"] = task_successes / cfg.num_eval_episodes
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)

    k_counts = Counter()
    for episode in episodes:
        k_counts.update(episode.k_counts)
    successes = [e.steps for e in episodes if e.success]
    intervals = [steps for e in episodes for steps in e.interval_steps]
    planner_calls = sum(k_counts.values())
    replans = sum(max(0, sum(e.k_counts.values()) - 1) for e in episodes)
    metrics.update(
        overall_success=len(successes) / len(episodes),
        planner_calls_per_episode=planner_calls / len(episodes),
        steps_to_success=sum(successes) / len(successes) if successes else math.nan,
        mean_interval_steps=sum(intervals) / len(intervals) if intervals else math.nan,
        subgoal_trigger_fraction=sum(e.subgoal_replans for e in episodes) / replans if replans else math.nan,
    )
    for k in selector.k_values:
        metrics[f"k_fraction/{k}"] = k_counts[k] / planner_calls if planner_calls else math.nan
    return metrics, frames


class OnlineTrainer:
    def __init__(self, cfg, env, eval_env, agent, selector, logger):
        self.cfg = cfg
        self.env = env
        self.eval_env = eval_env
        self.agent = agent
        self.selector = selector
        self.logger = logger
        self.replay = ReplayBuffer(storage=LazyTensorStorage(cfg.online["replay_capacity"], device="cpu"),
                                   batch_size=cfg.online["batch_size"])
        self.completed_decisions = 0
        self.update_metrics = defaultdict(list)

    def epsilon(self):
        warmup = self.cfg.online["warmup_decisions"]
        decay = self.cfg.online["epsilon_decay_decisions"]
        progress = min(1.0, max(0, self.completed_decisions - warmup) / decay)
        return 1.0 + progress * (self.cfg.online["epsilon_end"] - 1.0)

    def _select(self, x):
        return self.selector.select(x, self.epsilon())

    def _record(self, x, index, reward, next_x, terminal):
        self.replay.add(TensorDict(x=x, k_index=index, reward=reward, next_x=next_x, terminal=terminal))
        self.completed_decisions += 1
        if (self.completed_decisions > self.cfg.online["warmup_decisions"]
                and len(self.replay) >= self.cfg.online["batch_size"]):
            for key, value in self.selector.update(self.replay.sample()).items():
                self.update_metrics[key].append(value)

    def save(self, path):
        self.selector.save(path, self.agent.subgoal_steps)

    def _log_eval(self, step):
        metrics, frames = eval_selector(self.cfg, self.eval_env, self.agent, self.selector)
        self.logger.log(dict(metrics, step=step), "eval", frames)

    def train(self):
        budget = self.cfg.online["env_steps"]
        step = 0
        planner_calls = 0
        next_eval = self.cfg.eval_freq if self.cfg.eval_freq > 0 else budget
        seed = self.cfg.seed
        self.env.action_space.seed(seed)
        self._log_eval(step)

        while step < budget:
            episode = rollout_episode(self.cfg, self.env, self.agent, self.selector.k_values,
                                      self._select, budget - step, record=self._record, seed=seed)
            seed = None
            step += episode.steps
            planner_calls += sum(episode.k_counts.values())
            metrics = dict(step=step, env_steps=step, planner_calls=planner_calls, epsilon=self.epsilon())
            if episode.done:
                metrics["episode_return"] = episode.episode_return
            metrics.update({key: float(np.mean(values)) for key, values in self.update_metrics.items()})
            self.update_metrics.clear()
            self.logger.log(metrics, "train")

            if step >= next_eval or step == budget:
                self._log_eval(step)
                if step < budget:
                    self.logger.save_agent(self)
                    next_eval = (step // self.cfg.eval_freq + 1) * self.cfg.eval_freq

        self.logger.finish(self)
