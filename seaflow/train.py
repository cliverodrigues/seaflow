import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from seaflow.env import SeaFlowEnv, summarize_log
from seaflow.policy import SeaPolicy


def compute_gae(rewards, values, terminals, next_value, gamma, gae_lambda):
    # terminals[t] marks that the step at t ended the agent's episode
    rollout_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros_like(next_value)
    for step_idx in reversed(range(rollout_steps)):
        following_value = next_value if step_idx == rollout_steps - 1 else values[step_idx + 1]
        not_done = 1.0 - terminals[step_idx]
        delta = rewards[step_idx] + gamma * following_value * not_done - values[step_idx]
        last_advantage = delta + gamma * gae_lambda * not_done * last_advantage
        advantages[step_idx] = last_advantage
    return advantages


def collect_rollout(policy, env, rollout_steps):
    agent_count = env.agent_count
    rollout = {
        "observations": torch.zeros((rollout_steps, agent_count, env.observations.shape[1])),
        "actions": torch.zeros((rollout_steps, agent_count), dtype=torch.long),
        "log_probs": torch.zeros((rollout_steps, agent_count)),
        "values": torch.zeros((rollout_steps, agent_count)),
        "rewards": torch.zeros((rollout_steps, agent_count)),
        "terminals": torch.zeros((rollout_steps, agent_count)),
    }
    with torch.no_grad():
        for step_idx in range(rollout_steps):
            observations = torch.from_numpy(env.observations.copy())
            action, log_prob, _, value = policy.act(observations)
            env.step(action.numpy().astype(np.int32))
            rollout["observations"][step_idx] = observations
            rollout["actions"][step_idx] = action
            rollout["log_probs"][step_idx] = log_prob
            rollout["values"][step_idx] = value
            rollout["rewards"][step_idx] = torch.from_numpy(env.rewards)
            rollout["terminals"][step_idx] = torch.from_numpy(env.terminals.astype(np.float32))
        _, _, _, rollout["next_value"] = policy.act(torch.from_numpy(env.observations.copy()))
    return rollout


def ppo_update(policy, optimizer, rollout, args, filter_state):
    advantages = rollout["advantages"].flatten()
    returns = (rollout["advantages"] + rollout["values"]).flatten()
    observations = rollout["observations"].flatten(0, 1)
    actions = rollout["actions"].flatten()
    old_log_probs = rollout["log_probs"].flatten()
    kept_idx = torch.arange(advantages.numel())
    if args.adv_filter_enabled:
        current_max = advantages.abs().max().item()
        ema_max = filter_state.get("ema_max")
        beta = args.adv_filter_ewma_beta
        ema_max = current_max if ema_max is None else beta * current_max + (1 - beta) * ema_max
        filter_state["ema_max"] = ema_max
        kept_idx = kept_idx[advantages.abs() >= args.adv_filter_threshold_scale * ema_max]
    stats = {"kept_fraction": kept_idx.numel() / advantages.numel()}
    for _ in range(args.update_epochs):
        permutation = kept_idx[torch.randperm(kept_idx.numel())]
        for start in range(0, permutation.numel(), args.minibatch_size):
            batch_idx = permutation[start : start + args.minibatch_size]
            new_log_prob, entropy, new_value = policy.evaluate_actions(observations[batch_idx], actions[batch_idx])
            log_ratio = new_log_prob - old_log_probs[batch_idx]
            ratio = log_ratio.exp()
            batch_adv = advantages[batch_idx]
            batch_adv = (batch_adv - batch_adv.mean()) / (batch_adv.std() + 1e-8)
            clipped_ratio = ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)
            pg_loss = torch.max(-batch_adv * ratio, -batch_adv * clipped_ratio).mean()
            value_loss = 0.5 * ((new_value - returns[batch_idx]) ** 2).mean()
            loss = pg_loss + args.vf_coef * value_loss - args.ent_coef * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            optimizer.step()
            stats.update(
                pg_loss=pg_loss.item(),
                value_loss=value_loss.item(),
                entropy=entropy.mean().item(),
                approx_kl=((ratio - 1) - log_ratio).mean().item(),
            )
    return stats


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SeaFlow: GigaFlow-style self-play PPO for COLREGs ship navigation")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env-count", type=int, default=32)
    parser.add_argument("--ships-per-env", type=int, default=24)
    parser.add_argument("--max-islands", type=int, default=4)
    parser.add_argument("--world-size-m", type=float, default=8000.0)
    parser.add_argument("--encounter-spawn-probability", type=float, default=0.5)
    parser.add_argument("--scenario-steps", type=int, default=720)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--total-updates", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--update-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=8192)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--adv-filter-enabled", type=int, default=1)
    parser.add_argument("--adv-filter-ewma-beta", type=float, default=0.25)
    parser.add_argument("--adv-filter-threshold-scale", type=float, default=0.01)
    parser.add_argument("--reward-conditioning", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--init-checkpoint", help="policy.pt to continue from, for curriculum stages")
    args = parser.parse_args(argv)
    positive = (args.env_count, args.ships_per_env, args.rollout_steps, args.total_updates, args.minibatch_size)
    if min(positive) <= 0:
        parser.error("env-count, ships-per-env, rollout-steps, total-updates and minibatch-size must be positive")
    return args


def save_checkpoint(policy, args, path):
    torch.save({"policy": policy.state_dict(), "config": vars(args)}, path)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.run_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    with open(os.path.join(args.run_dir, "config.json"), "w") as config_file:
        json.dump(vars(args), config_file, indent=2)
    env = SeaFlowEnv(
        args.env_count,
        args.ships_per_env,
        seed=args.seed,
        reward_conditioning=bool(args.reward_conditioning),
        max_islands=args.max_islands,
        scenario_steps=args.scenario_steps,
        world_size_m=args.world_size_m,
        encounter_spawn_probability=args.encounter_spawn_probability,
    )
    env.reset()
    policy = SeaPolicy()
    if args.init_checkpoint:
        policy.load_state_dict(torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)["policy"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.total_updates)
    filter_state = {}
    start_time = time.time()
    total_transitions = 0
    log_path = os.path.join(args.run_dir, "log.csv")
    with open(log_path, "w", newline="") as log_file:
        log_writer = None
        for update_idx in range(args.total_updates):
            update_start = time.time()
            rollout = collect_rollout(policy, env, args.rollout_steps)
            rollout["advantages"] = compute_gae(
                rollout["rewards"],
                rollout["values"],
                rollout["terminals"],
                rollout["next_value"],
                args.gamma,
                args.gae_lambda,
            )
            stats = ppo_update(policy, optimizer, rollout, args, filter_state)
            scheduler.step()
            total_transitions += args.rollout_steps * env.agent_count
            raw_log = env.pop_log()
            row = {"update": update_idx, "transitions": total_transitions, **summarize_log(raw_log), **stats}
            row["mean_reward"] = rollout["rewards"].mean().item()
            row["sps"] = args.rollout_steps * env.agent_count / (time.time() - update_start)
            if log_writer is None:
                log_writer = csv.DictWriter(log_file, fieldnames=list(row))
                log_writer.writeheader()
            log_writer.writerow(row)
            log_file.flush()
            if update_idx % 10 == 0:
                print(
                    f"[{update_idx:4d}] {total_transitions / 1e6:6.2f}M rew {row['mean_reward']:+.4f} "
                    f"coll/h {row['collisions_per_ship_hour']:.2f} ground/h {row['groundings_per_ship_hour']:.2f} "
                    f"off/h {row['offmap_per_ship_hour']:.2f} goals/h {row['goals_per_ship_hour']:.2f} "
                    f"viol {row['violated_encounter_fraction']:.2f} ent {row['entropy']:.2f} "
                    f"kept {row['kept_fraction']:.2f} sps {row['sps']:.0f} t={time.time() - start_time:.0f}s",
                    flush=True,
                )
            if update_idx % 50 == 0:
                save_checkpoint(policy, args, os.path.join(args.run_dir, "policy.pt"))
    save_checkpoint(policy, args, os.path.join(args.run_dir, "policy.pt"))


if __name__ == "__main__":
    main()
