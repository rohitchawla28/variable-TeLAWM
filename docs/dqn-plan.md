Online DQN for variable-timescale TeLAWM

Train a discrete K-selector on state observations in pointmaze-medium-navigate-v0. Freeze the pretrained VTeLAWM and IQL checkpoints. Reuse the existing planner, trajectory scoring, subgoal selection, and low-level controller.

Rollout and replay

1. At reset and at each replan, form x = concat(obs, final_goal). For this first run these are the only selector inputs. The DQN outputs one Q-value per entry in the configured K list. Choose an index epsilon-greedily during training and greedily during evaluation.
2. Invoke the VTeLAWM planner once with the current observation, final goal, and selected K. Use its pretrained FiLM conditioning for K. Everything with VTeLAWM should stay as normal. For example, still generate candidate trajectories according to prediction_steps at that K, score them using the existing planner, and take the first or final predicted state of the selected trajectory according to subgoal_state.
3. subgoal_steps parameter should be used like it's been used for VTeLAWM evaluation. Replanning should be able to happen at subgoal_steps=10 or =K or whichever value the config specifies. The frozen low-level controller takes one primitive action at a time toward that subgoal using the latest observation. After each environment step, first check final-goal success or episode end. Otherwise, end the interval when subgoal_steps primitive steps have elapsed or the existing subgoal_reached_threshold criterion fires.
4. At interval end, store one transition (x, k_index, reward, x_next, terminal), where x_next = concat(actual_next_obs, final_goal) before reset and reward = float(final_goal_reached) - plan_cost. Charge once per planner call. Only episode end (including first final-goal success or the task deadline) sets terminal. A subgoal hit or interval expiry allows bootstrapping. After the training update, either reset the finished episode or choose K again from the current observation. Count actual primitive steps for the interaction budget.

Other Notes for Implementation

- Hyperparameters and constants should be kept in config.yaml (following the style of the TeLAWM repo and other implementations)
- Use a fully connected MLP with two 128-unit ReLU hidden layers and a linear output of size len(K_values). Use the same fixed observation and goal preprocessing at training and evaluation.
- Use Adam with learning rate 3e-4, Huber loss, batch size 64, and uniform replay with capacity 50,000 selector transitions. Warm up with 500 uniformly random K decisions. Then linearly decay epsilon from 1.0 to 0.05 over 5,000 further K decisions and hold it there. Treat these as configurable pilot values.
- After warm-up, take one minibatch update per completed interval, including terminal intervals. With selector discount gamma = 1, use target = reward at episode end and target = reward + max(Q_target(x_next)) otherwise. Detach the target and train Q_online(x)[k_index]. Initialize the target as a copy of the online network and hard-copy it every 250 gradient updates.
- Configure the K list, plan cost, and primitive-step training budget
- Verify per episode that return == success - plan_cost * planner_calls, within floating-point tolerance.
- For logging training metrics in WandB:
  - train/env_steps
  - train/planner_calls
  - train/episode_return and train/epsilon
  - train/td_loss: Mean minibatch Huber loss  
  - train/mean_q_taken: predicted Q-value for the replayed action
- For logging eval metrics in WandB:
  - `eval/overall_success` reports the fraction of scored episodes that reach the final goal across all tasks.
  - `eval/<task_name>_success` reports that fraction for each task using the offline evaluation naming convention.
  - eval/planner_calls_per_episode: Mean calls across all evaluation episodes, including failures
  - eval/k_fraction/<K>: Fraction of greedy decisions selecting each K. Reveals whether the DQN uses multiple timescales or settles on a single K
  - eval/steps_to_success: Mean primitive steps among successful episodes. Two policies can succeed with the same number of calls but take different-length paths.
  - eval/mean_interval_steps: Actual primitive steps per decision
  - eval/subgoal_trigger_fraction: fraction of nonterminal replans triggered by reaching the subgoal threshold
