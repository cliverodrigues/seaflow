import argparse
import json
import os
import tempfile

import numpy as np
import torch

from cadflow.env import CadFlowEnv
from cadflow.export import export_step, program_voxels, voxel_iou
from cadflow.infer import load_policy, propose_programs, select_program


HELD_OUT_SEED_OFFSET = 1_000_003
SOLVED_IOU = 0.9


def bounding_box_iou(target_voxels):
    occupied = np.argwhere(target_voxels)
    box = np.zeros_like(target_voxels)
    lo, hi = occupied.min(0), occupied.max(0) + 1
    box[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
    return voxel_iou(box, target_voxels)


def step_is_single_valid_solid(program):
    with tempfile.TemporaryDirectory() as scratch_dir:
        try:
            report = export_step(program, os.path.join(scratch_dir, "candidate.step"))
        except ValueError:
            return False
    return report["valid"] and report["solid_count"] == 1


def evaluate_feature_count(policy, feature_count, part_count, candidate_count, seed, check_step):
    parts = CadFlowEnv(
        part_count,
        seed=HELD_OUT_SEED_OFFSET + seed + feature_count,
        min_feature_count=feature_count,
        max_feature_count=feature_count,
    )
    parts.reset()
    metrics = {
        key: []
        for key in (
            "bbox_iou",
            "greedy_iou",
            "selected_iou",
            "oracle_iou",
            "selected_valid",
            "target_ops",
            "selected_ops",
        )
    }
    for part_idx in range(part_count):
        target_voxels = parts.target_voxels(part_idx)
        candidates = propose_programs(policy, parts.target_drawing(part_idx), candidate_count, seed=seed + part_idx)
        candidate_ious = [
            voxel_iou(program_voxels(result["ops"]), target_voxels) if result["ops"] else 0.0 for result in candidates
        ]
        greedy_iou = candidate_ious[0]
        selected = select_program(candidates, step_is_single_valid_solid if check_step else None)
        metrics["bbox_iou"].append(bounding_box_iou(target_voxels))
        metrics["greedy_iou"].append(greedy_iou)
        metrics["oracle_iou"].append(max(candidate_ious, default=0.0))
        metrics["selected_iou"].append(voxel_iou(program_voxels(selected["ops"]), target_voxels) if selected else 0.0)
        metrics["selected_valid"].append(float(selected is not None))
        metrics["target_ops"].append(len(parts.target_program(part_idx)))
        metrics["selected_ops"].append(len(selected["ops"]) if selected else 0)
    summary = {key: float(np.mean(values)) for key, values in metrics.items()}
    for key in ("greedy_iou", "selected_iou", "oracle_iou", "bbox_iou"):
        summary[key.replace("_iou", "_solved")] = float(np.mean(np.array(metrics[key]) >= SOLVED_IOU))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Held-out synthetic evaluation of a CADFlow policy")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--part-count", type=int, default=50)
    parser.add_argument("--candidate-count", type=int, default=32)
    parser.add_argument("--max-feature-count", type=int, default=6)
    parser.add_argument("--check-step", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    policy = load_policy(args.checkpoint)
    results = {}
    for feature_count in range(args.max_feature_count + 1):
        results[feature_count] = evaluate_feature_count(
            policy, feature_count, args.part_count, args.candidate_count, args.seed, bool(args.check_step)
        )
        row = results[feature_count]
        print(
            f"features={feature_count} bbox {row['bbox_iou']:.3f} greedy {row['greedy_iou']:.3f} "
            f"best-of-{args.candidate_count} {row['selected_iou']:.3f} (oracle {row['oracle_iou']:.3f}) "
            f"solved greedy/selected {row['greedy_solved']:.2f}/{row['selected_solved']:.2f} "
            f"valid {row['selected_valid']:.2f} ops {row['selected_ops']:.1f}/{row['target_ops']:.1f}",
            flush=True,
        )
    if args.output:
        with open(args.output, "w") as output_file:
            json.dump(results, output_file, indent=2)


if __name__ == "__main__":
    main()
