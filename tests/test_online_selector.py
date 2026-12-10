"""CPU tests for decision replay and the online PointMaze wiring."""

import importlib
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf
import torch
from tensordict import TensorDict

from agents.k_selector import KSelector
from common.online import OnlineTrainer, eval_selector, rollout_episode
from test_variable_timescale import config, cpu_agent


def online_config():
    cfg = config()
    cfg.agent = "dqn"
    cfg.seed = 0
    cfg.env_episode_length = 1000
    cfg.online.update(batch_size=2, warmup_decisions=2, epsilon_decay_decisions=2,
                      target_update_freq=2, env_steps=4)
    return cfg


class ScriptedEnv:
    def __init__(self, observations, success=True):
        self.observations = observations
        self.success = success
        self.action_space = Mock()
        self.unwrapped = self
        self.task_infos = [{"task_name": "easy_path"}, {"task_name": "hard_path"}]

    def reset(self, **kwargs):
        self.steps = 0
        return self.obs(0), {"goal": torch.tensor([0., -1.])}

    def obs(self, step):
        return torch.tensor([float(step), float(self.observations[step])])

    def step(self, action):
        self.steps += 1
        done = self.steps == len(self.observations) - 1
        success = done and self.success
        return self.obs(self.steps), -1., success, done and not success, {"success": float(success)}


class OnlineRolloutTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cfg = online_config()
        self.agent = cpu_agent(self.cfg, self.directory.name)
        self.agent.obs_mean, self.agent.obs_std = 0, 1
        self.agent.goal_vicinity_threshold = 1
        self.agent.subgoal_reached_threshold = 1
        # States marked 1 enter direct control, states marked 2 reach a planned subgoal.
        self.agent.vf_detach.forward = lambda obs, goal: torch.where(
            obs[..., 1] == torch.where(goal[..., 1] == -1, 1, 2), 0., -10.)
        self.agent._plan_with_lam = Mock(return_value=torch.tensor([[0., -2.]]))

    def run_episode(self, observations, subgoal_steps, max_steps=20, success=True):
        self.agent.subgoal_steps = subgoal_steps
        events = []

        def select(x):
            events.append(("select", int(x[0])))
            return 0

        def record(x, index, reward, next_x, terminal):
            events.append(("record", int(x[0]), index, reward, int(next_x[0]), terminal))

        episode = rollout_episode(self.cfg, ScriptedEnv(observations, success), self.agent,
                                  [2, 4], select, max_steps, record=record)
        return episode, events

    def test_subgoal_steps_and_update_before_select(self):
        for subgoal_steps, steps in ((3, [0, 3]), ("K", [0, 2, 4])):
            with self.subTest(subgoal_steps=subgoal_steps):
                self.agent._plan_with_lam.reset_mock()
                episode, events = self.run_episode([0] * 7, subgoal_steps)
                self.assertEqual([event[1] for event in events if event[0] == "select"], steps)
                self.assertEqual([event[0] for event in events], ["select", "record"] * len(steps))
                self.assertEqual(events[-1], ("record", steps[-1], 0, 0.99, 6, True))
                self.assertEqual(episode.k_counts, {2: len(steps)})
                self.assertAlmostEqual(episode.episode_return, 1 - 0.01 * len(steps))
                self.assertTrue(all(call.kwargs["k"] == 2 for call in self.agent._plan_with_lam.call_args_list))

    def test_bypass_keeps_the_previous_decision_open(self):
        episode, events = self.run_episode([0, 1, 1, 1], 1)
        self.assertEqual(events, [("select", 0), ("record", 0, 0, 0.99, 3, True)])
        self.assertEqual(episode.interval_steps, [3])

        episode, events = self.run_episode([0, 1, 1, 0, 0], 1)
        self.assertEqual(events[1], ("record", 0, 0, -0.01, 3, False))
        self.assertEqual(events[2], ("select", 3))
        self.assertEqual(episode.interval_steps, [3, 1])

    def test_subgoal_trigger_and_direct_only(self):
        episode, events = self.run_episode([0, 2, 0], "K")
        self.assertEqual(events[1], ("record", 0, 0, -0.01, 1, False))
        self.assertEqual(episode.subgoal_replans, 1)
        episode, events = self.run_episode([1, 1, 1], "K")
        self.assertEqual(events, [])
        self.assertEqual(episode.episode_return, 1.)
        self.assertEqual(episode.k_counts, {})
        _, events = self.run_episode([1, 0, 0], "K")
        self.assertEqual(events[0], ("select", 1))

        self.agent.subgoal_steps = 2
        td = TensorDict(obs=torch.zeros(1, 2), goal=torch.tensor([[0., -1.]]), step=900)
        self.assertEqual(self.agent.replan_reason(td), "direct")

    def test_deadline_and_interrupted_interval(self):
        episode, events = self.run_episode([0] * 4, 10, success=False)
        self.assertEqual(events[-1], ("record", 0, 0, -0.01, 3, True))
        self.assertTrue(episode.done)

        episode, events = self.run_episode([0] * 4, 10, max_steps=2)
        self.assertEqual(events, [("select", 0)])
        self.assertEqual(episode.steps, 2)
        self.assertFalse(episode.done)

    def test_fixed_k_without_explicit_decision(self):
        goal = torch.tensor([[0., -1.]])
        for step in range(5):
            self.agent.act(TensorDict(obs=torch.zeros(1, 2), goal=goal, step=step))
        self.assertEqual(self.agent._plan_with_lam.call_count, 1)
        self.assertEqual(self.agent._plan_with_lam.call_args.kwargs["k"], self.agent.lam_timescale)

    def test_selected_k_reaches_every_imagined_transition(self):
        del self.agent._plan_with_lam  # Exercise the real planner.
        goal = torch.tensor([[0., -1.]])
        for repeat in (False, True):
            self.agent.latent_action_repeat = repeat
            lam = self.agent.lam_detach
            with patch.object(lam, "sample_policy", wraps=lam.sample_policy) as prior, \
                    patch.object(lam, "forward_dynamics", wraps=lam.forward_dynamics) as dynamics:
                self.agent.act(TensorDict(obs=torch.zeros(1, 2), goal=goal, step=0), k=4,
                               replan_reason="start")
            self.assertEqual(dynamics.call_count, self.agent.planning_steps)
            self.assertTrue(all(call.kwargs["k"] == 4 for call in prior.call_args_list + dynamics.call_args_list))
            self.assertEqual(self.agent.lam_timescale, 2)

    def test_eval_reports_task_success_and_excludes_videos(self):
        class EnvWithTaskOutcomes(ScriptedEnv):
            def reset(self, **kwargs):
                options = kwargs["options"]
                self.success = (options["task_id"] == 1) != options["render_goal"]
                return super().reset(**kwargs)

        selector = SimpleNamespace(k_values=[2, 4], select=Mock(return_value=0), update=Mock())
        self.cfg.eval_task_ids = [2, 1]
        self.cfg.num_eval_episodes = self.cfg.num_video_episodes = 1
        self.cfg.save_video = True
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        with patch("common.online.get_vis_info"), patch("common.online.visualize_frame",
                                                       return_value=np.zeros((2, 2, 3), np.uint8)):
            metrics, frames = eval_selector(self.cfg, EnvWithTaskOutcomes([0, 0, 0]), self.agent, selector)
        self.assertEqual(metrics["easy_path_success"], 1.)
        self.assertEqual(metrics["hard_path_success"], 0.)
        self.assertEqual(metrics["overall_success"], 0.5)
        self.assertNotIn("success_rate", metrics)
        self.assertEqual(metrics["planner_calls_per_episode"], 1.)
        self.assertEqual(metrics["steps_to_success"], 2.)
        self.assertEqual(metrics["k_fraction/2"], 1.)
        self.assertEqual(metrics["k_fraction/4"], 0.)
        self.assertEqual(len(frames), 2)
        selector.update.assert_not_called()
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        torch.testing.assert_close(torch.get_rng_state(), torch_state)

    def test_trainer_budget_warmup_and_frozen_model(self):
        self.agent.subgoal_steps = 1
        self.cfg.eval_freq = 0
        self.cfg.save_video = False
        self.cfg.eval_task_ids = [1]
        self.cfg.num_eval_episodes = 1
        self.agent.requires_grad_(False)
        selector = KSelector(self.cfg, [2, 4], "cpu")
        original = {name: param.detach().clone() for name, param in self.agent.named_parameters()}
        train_env = ScriptedEnv([0] * 8)
        logger = Mock()
        eval_progress = []

        def record_eval_progress(metrics, category, frames=None):
            if category == "eval":
                eval_progress.append((metrics["step"], getattr(train_env, "steps", 0), selector.updates))

        logger.log.side_effect = record_eval_progress
        trainer = OnlineTrainer(self.cfg, train_env, ScriptedEnv([0, 0]), self.agent, selector, logger)
        trainer.train()
        self.assertEqual(eval_progress, [(0, 0, 0), (4, 4, 1)])
        self.assertEqual(train_env.steps, 4)
        self.assertEqual(len(trainer.replay), 3)
        self.assertEqual(selector.updates, 1)
        self.assertEqual(trainer.epsilon(), 0.525)
        train_metrics, category = logger.log.call_args_list[1].args
        self.assertEqual(category, "train")
        self.assertEqual(train_metrics["env_steps"], 4)
        self.assertEqual(train_metrics["planner_calls"], 4)
        eval_metrics, category, _ = logger.log.call_args.args
        self.assertEqual(category, "eval")
        self.assertEqual(eval_metrics["step"], 4)
        self.assertEqual(eval_metrics["overall_success"], 1.)
        self.assertEqual(eval_metrics["easy_path_success"], 1.)
        for name, param in self.agent.named_parameters():
            torch.testing.assert_close(param, original[name], rtol=0, atol=0)

    def test_train_checkpoint_can_be_evaluated_by_the_cli(self):
        with patch.dict(sys.modules, {"common.ogbench_wrapper": SimpleNamespace(make_env=None)}):
            train_cli = importlib.import_module("train_online")
            eval_cli = importlib.import_module("evaluate")
        directory = Path(self.directory.name)
        base = directory / "base.pt"
        self.agent.save(base)

        def make_cfg():
            cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "config.yaml")
            cfg.task, cfg.agent, cfg.seed = "pointmaze-medium-navigate-v0", "dqn", 0
            cfg.eval_task_ids, cfg.num_eval_episodes = [1], 1
            cfg.enable_wandb = cfg.save_video = False
            cfg.online.env_steps = 3
            return cfg

        def make_env(cfg):
            cfg.obs_shape, cfg.action_dim, cfg.env_episode_length = (2,), 2, 1000
            env = ScriptedEnv([0, 0, 0])
            env.close = Mock()
            return env

        train_cfg = make_cfg()
        train_cfg.checkpoint = str(base)
        train_cfg.telawm.subgoal_steps = self.agent.subgoal_steps = "K"
        train_cfg.online.k_values = [4, 2]
        with patch("torch.cuda.is_available", return_value=True), \
                patch("hydra.utils.get_original_cwd", return_value=directory), \
                patch.object(train_cli, "make_agent", return_value=self.agent) as make_agent, \
                patch.object(train_cli, "make_env", side_effect=make_env):
            train_cli.train_online.__wrapped__(train_cfg)
        parsed = make_agent.call_args.args[0]
        self.assertEqual(parsed.exp_name + parsed.wandb_name_suffix, "dqn_pointmaze-medium-navigate-v0_online_stepsK")

        suffix = "dqn_pointmaze-medium-navigate-v0_0_online_stepsK"
        checkpoint = directory / "output" / "train" / suffix / "models" / "latest.pt"
        self.assertTrue(checkpoint.exists())

        eval_cfg = make_cfg()
        eval_cfg.eval_checkpoint = str(base)
        eval_cfg.online.selector_checkpoint = str(checkpoint.relative_to(directory))
        eval_cfg.run_suffix = "online_stepsK"
        self.agent.subgoal_steps = 10
        with patch("torch.cuda.is_available", return_value=True), \
                patch("hydra.utils.get_original_cwd", return_value=directory), \
                patch.object(eval_cli, "make_agent", return_value=self.agent), \
                patch.object(eval_cli, "make_env", side_effect=make_env):
            eval_cli.evaluate.__wrapped__(eval_cfg)
        metrics = (directory / "output" / "eval" / suffix / "metrics.txt").read_text()
        self.assertIn("k_values: [4, 2]", metrics)
        self.assertIn("subgoal_steps: K", metrics)
        self.assertIn("overall_success: 1.0", metrics)
        self.assertIn("easy_path_success: 1.0", metrics)


class SelectorTests(unittest.TestCase):
    def test_td_target_hard_sync_and_checkpoint(self):
        cfg = online_config()
        selector = KSelector(cfg, [4, 2], "cpu")
        for network in (selector.dqn, selector.target):
            for parameter in network.parameters():
                parameter.data.zero_()
        selector.target[-1].bias.data.copy_(torch.tensor([3., 4.]))
        batch = TensorDict(x=torch.zeros(2, 4), next_x=torch.zeros(2, 4),
                           k_index=torch.tensor([0, 1]), reward=torch.tensor([1., 0.]),
                           terminal=torch.tensor([True, False]), batch_size=[2])
        result = selector.update(batch)
        self.assertEqual(result["td_loss"], 2.)  # Huber(0, 1) and Huber(0, 4)
        self.assertEqual(result["mean_q_taken"], 0.)
        self.assertEqual(selector.target[-1].bias.tolist(), [3., 4.])
        selector.update(batch)
        torch.testing.assert_close(selector.target[-1].bias, selector.dqn[-1].bias)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            selector.save(path, "K")
            cfg.online["h_dim"] = 32
            restored, subgoal_steps = KSelector.load(path, cfg, "cpu")
            self.assertEqual(subgoal_steps, "K")
            self.assertEqual(restored.k_values, [4, 2])
            self.assertIsInstance(restored.dqn[1], torch.nn.GELU)
            self.assertEqual(restored.h_dim, selector.h_dim)
            torch.testing.assert_close(restored.dqn(batch["x"]), selector.dqn(batch["x"]))

    def test_restore_relu_checkpoint(self):
        cfg = online_config()
        selector = KSelector(cfg, [4, 2], "cpu", activation=torch.nn.ReLU)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            torch.save(dict(online=selector.dqn.state_dict(), k_values=[4, 2],
                            hidden_dim=selector.h_dim, subgoal_steps=10), path)
            restored, subgoal_steps = KSelector.load(path, cfg, "cpu")
        self.assertEqual(subgoal_steps, 10)
        self.assertIsInstance(restored.dqn[1], torch.nn.ReLU)
        x = torch.randn(3, 4)
        torch.testing.assert_close(restored.dqn(x), selector.dqn(x))


if __name__ == "__main__":
    unittest.main()
