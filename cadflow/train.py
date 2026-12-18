import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from cadflow.env import ACTION_HEAD_COUNT, MAX_FEATURE_COUNT, OP_DONE, SHAPE_CYLINDER, CadFlowEnv
from cadflow.policy import AXIS_HEAD_IDX, OP_HEAD_IDX, SHAPE_HEAD_IDX, CadPolicy


def relevant_head_mask(actions):
    # heads that change the geometry: shape/intervals only for real ops, axis only for cylinders
    mask = torch.ones(actions.shape, dtype=torch.bool, device=actions.device)
    is_done = actions[:, OP_HEAD_IDX] == OP_DONE
    mask[:, SHAPE_HEAD_IDX:] &= ~is_done[:, None]
    mask[:, AXIS_HEAD_IDX] &= actions[:, SHAPE_HEAD_IDX] == SHAPE_CYLINDER
    return mask


def masked_log_prob(head_log_probs, actions):
    return (head_log_probs * relevant_head_mask(actions)).sum(-1)


def compute_gae(rewards, values, terminals, next_value, gamma, gae_lambda):
    # terminals[t] marks that the step at t ended its episode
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


class CurriculumSchedule:
    """Raises the generator's feature count once the policy solves the current difficulty."""

    def __init__(self, env, start_max_feature_count, promote_solved_rate):
        self.env = env
        self.max_feature_count = start_max_feature_count
        self.promote_solved_rate = promote_solved_rate
        env.set_feature_range(0, self.max_feature_count)

    def update(self, solved_rate):
        if solved_rate < self.promote_solved_rate or self.max_feature_count >= MAX_FEATURE_COUNT:
            return
        self.max_feature_count += 1
        self.env.set_feature_range(0, self.max_feature_count)


def behavior_clone(policy, optimizer, env, update_count, batch_steps, log_writer, start_time):
    # teacher-forced replay of the generator's own programs: synthetic data, no human CAD
    env.reset()
    for update_idx in range(update_count):
        views, scalars, expert = [], [], []
        for _ in range(batch_steps):
            views.append(torch.from_numpy(env.obs_views.copy()))
            scalars.append(torch.from_numpy(env.obs_scalars.copy()))
            expert.append(torch.from_numpy(env.expert_actions.copy()).long())
            env.step(env.expert_actions.copy())
        views, scalars, expert = torch.cat(views), torch.cat(scalars), torch.cat(expert)
        _, head_log_probs, _, _ = policy(views, scalars, actions=expert)
        mask = relevant_head_mask(expert)
        loss = -(head_log_probs * mask).sum() / mask.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        env.pop_log()
        if update_idx % 20 == 0:
            print(f"[bc {update_idx:5d}] loss {loss.item():.4f}  t={time.time() - start_time:.0f}s", flush=True)
            log_writer.writerow({"phase": "bc", "update": update_idx, "bc_loss": loss.item()})


def ppo_update(policy, optimizer, rollout, args, filter_state):
    advantages = rollout["advantages"].flatten()
    returns = (rollout["advantages"] + rollout["values"]).flatten()
    flat = {key: rollout[key].flatten(0, 1) for key in ("views", "scalars", "actions", "log_probs")}
    valid_idx = torch.arange(advantages.numel())
    abs_advantages = advantages.abs()
    if args.adv_filter_enabled:
        current_max = abs_advantages.max().item()
        ema_max = filter_state.get("ema_max")
        ema_max = (
            current_max
            if ema_max is None
            else args.adv_filter_ewma_beta * current_max + (1 - args.adv_filter_ewma_beta) * ema_max
        )
        filter_state["ema_max"] = ema_max
        valid_idx = valid_idx[abs_advantages >= args.adv_filter_threshold_scale * ema_max]
    stats = {"kept_fraction": valid_idx.numel() / advantages.numel()}
    for _ in range(args.update_epochs):
        permutation = valid_idx[torch.randperm(valid_idx.numel())]
        for start in range(0, permutation.numel(), args.minibatch_size):
            batch_idx = permutation[start : start + args.minibatch_size]
            mb_actions = flat["actions"][batch_idx]
            _, head_log_probs, entropy, new_value = policy(
                flat["views"][batch_idx], flat["scalars"][batch_idx], actions=mb_actions
            )
            new_log_prob = masked_log_prob(head_log_probs, mb_actions)
            log_ratio = new_log_prob - flat["log_probs"][batch_idx]
            ratio = log_ratio.exp()
            mb_adv = advantages[batch_idx]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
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


def collect_rollout(policy, env, rollout_steps):
    env_count = env.env_count
    views = torch.zeros((rollout_steps, *env.obs_views.shape), dtype=torch.uint8)
    scalars = torch.zeros((rollout_steps, *env.obs_scalars.shape))
    actions = torch.zeros((rollout_steps, env_count, ACTION_HEAD_COUNT), dtype=torch.long)
    log_probs = torch.zeros((rollout_steps, env_count))
    values = torch.zeros((rollout_steps, env_count))
    rewards = torch.zeros((rollout_steps, env_count))
    terminals = torch.zeros((rollout_steps, env_count))
    with torch.no_grad():
        for step_idx in range(rollout_steps):
            views[step_idx] = torch.from_numpy(env.obs_views)
            scalars[step_idx] = torch.from_numpy(env.obs_scalars)
            chosen, head_log_probs, _, value = policy(views[step_idx], scalars[step_idx])
            actions[step_idx] = chosen
            log_probs[step_idx] = masked_log_prob(head_log_probs, chosen)
            values[step_idx] = value
            env.step(chosen.numpy().astype(np.int32))
            rewards[step_idx] = torch.from_numpy(env.rewards)
            terminals[step_idx] = torch.from_numpy(env.terminals.astype(np.float32))
        _, _, _, next_value = policy(torch.from_numpy(env.obs_views), torch.from_numpy(env.obs_scalars))
    return {
        "views": views,
        "scalars": scalars,
        "actions": actions,
        "log_probs": log_probs,
        "values": values,
        "rewards": rewards,
        "terminals": terminals,
        "next_value": next_value,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="CADFlow: GigaFlow-style self-play training for drawing-to-CAD")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--env-count", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--ppo-updates", type=int, default=200)
    parser.add_argument("--bc-updates", type=int, default=0)
    parser.add_argument("--bc-batch-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--update-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--adv-filter-enabled", type=int, default=1)
    parser.add_argument("--adv-filter-ewma-beta", type=float, default=0.25)
    parser.add_argument("--adv-filter-threshold-scale", type=float, default=0.01)
    parser.add_argument("--max-op-cost", type=float, default=0.05)
    parser.add_argument("--start-max-feature-count", type=int, default=1)
    parser.add_argument("--promote-solved-rate", type=float, default=0.6)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--torch-threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.env_count <= 0 or args.rollout_steps <= 0 or args.minibatch_size <= 0:
        parser.error("env-count, rollout-steps and minibatch-size must be positive")
    if not 0 <= args.start_max_feature_count <= MAX_FEATURE_COUNT:
        parser.error(f"start-max-feature-count must be in [0, {MAX_FEATURE_COUNT}]")
    return args


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.run_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    with open(os.path.join(args.run_dir, "config.json"), "w") as config_file:
        json.dump(vars(args), config_file, indent=2)

    env = CadFlowEnv(args.env_count, seed=args.seed, max_op_cost=args.max_op_cost)
    policy = CadPolicy()
    if args.init_checkpoint:
        policy.load_state_dict(torch.load(args.init_checkpoint, map_location="cpu")["policy"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)
    start_time = time.time()
    log_fields = [
        "phase",
        "update",
        "bc_loss",
        "max_feature_count",
        "episode_count",
        "episode_return",
        "final_iou",
        "solved",
        "program_op_count",
        "target_op_count",
        "invalid_op_count",
        "kept_fraction",
        "pg_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "sps",
    ]
    with open(os.path.join(args.run_dir, "log.csv"), "w", newline="") as log_file:
        log_writer = csv.DictWriter(log_file, fieldnames=log_fields, extrasaction="ignore")
        log_writer.writeheader()
        if args.bc_updates > 0:
            env.set_feature_range(0, MAX_FEATURE_COUNT)
            behavior_clone(policy, optimizer, env, args.bc_updates, args.bc_batch_steps, log_writer, start_time)
        curriculum = CurriculumSchedule(env, args.start_max_feature_count, args.promote_solved_rate)
        env.reset()
        env.pop_log()
        filter_state = {}
        for update_idx in range(args.ppo_updates):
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
            env_log = env.pop_log()
            stats.update(
                env_log,
                phase="ppo",
                update=update_idx,
                max_feature_count=curriculum.max_feature_count,
                sps=args.rollout_steps * args.env_count / (time.time() - update_start),
            )
            log_writer.writerow(stats)
            log_file.flush()
            if update_idx % 5 == 0:
                print(
                    f"[ppo {update_idx:4d}] feat<={curriculum.max_feature_count} iou {env_log['final_iou']:.3f} "
                    f"solved {env_log['solved']:.3f} ops {env_log['program_op_count']:.2f}/{env_log['target_op_count']:.2f} "
                    f"ret {env_log['episode_return']:.2f} kept {stats['kept_fraction']:.2f} ent {stats['entropy']:.2f} "
                    f"sps {stats['sps']:.0f} t={time.time() - start_time:.0f}s",
                    flush=True,
                )
            curriculum.update(env_log["solved"])
            if update_idx % 25 == 0 or update_idx == args.ppo_updates - 1:
                torch.save(
                    {"policy": policy.state_dict(), "config": vars(args)}, os.path.join(args.run_dir, "policy.pt")
                )
    torch.save({"policy": policy.state_dict(), "config": vars(args)}, os.path.join(args.run_dir, "policy.pt"))


if __name__ == "__main__":
    main()
