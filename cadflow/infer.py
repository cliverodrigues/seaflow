import numpy as np
import torch

from cadflow.env import DRAWING_CHANNEL_COUNT, GRID_SIZE, MAX_PROGRAM_OPS, CadFlowEnv
from cadflow.policy import CadPolicy


def load_policy(checkpoint_path):
    policy = CadPolicy()
    policy.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["policy"])
    policy.eval()
    return policy


def propose_programs(policy, drawing, candidate_count, seed, op_cost=0.0):
    """Rolls out candidate_count programs for one drawing (index 0 greedy); each carries its drawing match."""
    if drawing.shape != (DRAWING_CHANNEL_COUNT, GRID_SIZE, GRID_SIZE):
        raise ValueError(f"drawing shape {drawing.shape} != {(DRAWING_CHANNEL_COUNT, GRID_SIZE, GRID_SIZE)}")
    env = CadFlowEnv(candidate_count, seed=seed, max_op_cost=op_cost, fixed_op_cost=op_cost)
    env.reset()
    for env_idx in range(candidate_count):
        env.set_target_drawing(env_idx, drawing)
    torch.manual_seed(seed)
    finished = [None] * candidate_count
    greedy_mask = torch.zeros(candidate_count, dtype=torch.bool)
    greedy_mask[0] = True
    with torch.no_grad():
        for _ in range(MAX_PROGRAM_OPS):
            views, scalars = torch.from_numpy(env.obs_views), torch.from_numpy(env.obs_scalars)
            sampled, _, _, _ = policy(views, scalars)
            greedy, _, _, _ = policy(views[:1], scalars[:1], greedy=True)
            sampled[greedy_mask] = greedy
            env.step(sampled.numpy().astype(np.int32))
            for env_idx in np.flatnonzero(env.terminals):
                finished[env_idx] = finished[env_idx] or env.last_result(int(env_idx))
            if all(result is not None for result in finished):
                break
    if any(result is None for result in finished):
        raise RuntimeError("a rollout did not finish within MAX_PROGRAM_OPS steps")
    return finished


def select_program(candidates, validity_check=None):
    """Picks the best drawing match among candidates that pass validity_check (e.g. single valid STEP solid)."""
    built = [result for result in candidates if result["ops"]]
    ranked = sorted(built, key=lambda result: (-result["view_match"], len(result["ops"])))
    for candidate in ranked:
        if validity_check is None or validity_check(candidate["ops"]):
            return candidate
    return None
