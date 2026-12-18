import os

import numpy as np
import pytest

from cadflow import _engine
from cadflow.adapter import drawing_from_view_images, step_to_voxels
from cadflow.env import ACTION_HEAD_SIZES, GRID_SIZE, MAX_PROGRAM_OPS, CadFlowEnv
from cadflow.export import export_step, program_to_cadquery_script, program_voxels, voxel_iou, voxels_to_drawing


def random_actions(rng, env_count):
    return np.stack([rng.integers(0, size, env_count) for size in ACTION_HEAD_SIZES], 1).astype(np.int32)


def test_same_seed_gives_identical_trajectories():
    rollouts = []
    for _ in range(2):
        env = CadFlowEnv(16, seed=7, max_feature_count=4)
        env.reset()
        rng = np.random.default_rng(0)
        trace = []
        for _ in range(40):
            env.step(random_actions(rng, 16))
            trace.append((env.obs_views.copy(), env.rewards.copy(), env.terminals.copy()))
        rollouts.append(trace)
    for first, second in zip(*rollouts):
        for first_array, second_array in zip(first, second):
            np.testing.assert_array_equal(first_array, second_array)


def test_replaying_generator_program_solves_every_part():
    env = CadFlowEnv(64, seed=3, min_feature_count=0, max_feature_count=6)
    env.reset()
    for _ in range(MAX_PROGRAM_OPS):
        env.step(env.expert_actions.copy())
    log = env.pop_log()
    assert log["episode_count"] >= 64
    assert log["final_iou"] == 1.0
    assert log["solved"] == 1.0


def test_program_voxels_and_drawing_match_engine_target():
    env = CadFlowEnv(8, seed=11, min_feature_count=1, max_feature_count=5)
    env.reset()
    for env_idx in range(8):
        target_voxels = env.target_voxels(env_idx)
        assert voxel_iou(program_voxels(env.target_program(env_idx)), target_voxels) == 1.0
        np.testing.assert_array_equal(voxels_to_drawing(target_voxels), env.target_drawing(env_idx))


@pytest.mark.parametrize(
    "bad_op",
    [
        (2, 0, 0, 0, 1, 0, 1, 0, 1),
        (0, 5, 0, 0, 1, 0, 1, 0, 1),
        (0, 0, 0, 3, 1, 0, 1, 0, 1),
        (0, 0, 0, 0, 16, 0, 1, 0, 1),
    ],
)
def test_external_programs_are_validated(bad_op):
    with pytest.raises(ValueError):
        _engine.program_voxels([bad_op])


def test_external_drawing_and_config_are_validated():
    env = CadFlowEnv(2, seed=0)
    with pytest.raises(ValueError):
        env.set_target_drawing(0, np.full((9, GRID_SIZE, GRID_SIZE), 2, dtype=np.uint8))
    with pytest.raises(ValueError):
        CadFlowEnv(2, seed=0, min_feature_count=3, max_feature_count=1)


def test_external_drawing_mode_rewards_drawing_match():
    env = CadFlowEnv(1, seed=0, fixed_op_cost=0.0)
    full_box = (0, 0, 0, 0, 7, 0, 7, 0, 7)
    drawing = voxels_to_drawing(program_voxels([full_box]))
    env.reset()
    env.set_target_drawing(0, drawing)
    env.step(np.array([full_box], dtype=np.int32))
    assert env.rewards[0] > 0.0
    env.step(np.array([(2, 0, 0, 0, 0, 0, 0, 0, 0)], dtype=np.int32))
    assert env.last_result(0)["view_match"] == pytest.approx(1.0)


def test_step_export_is_valid_and_round_trips_to_voxels(tmp_path):
    env = CadFlowEnv(4, seed=21, min_feature_count=1, max_feature_count=3)
    env.reset()
    for env_idx in range(4):
        program = env.target_program(env_idx)
        step_path = os.path.join(tmp_path, f"part{env_idx}.step")
        report = export_step(program, step_path, voxel_size_mm=1.0)
        assert report["valid"]
        voxels, _, _ = step_to_voxels(step_path, voxel_size_mm=1.0)
        target = env.target_voxels(env_idx)
        shift = np.argwhere(voxels).min(0) - np.argwhere(target).min(0)
        assert voxel_iou(voxels, np.roll(target, tuple(shift), axis=(0, 1, 2))) == 1.0
        namespace = {}
        exec(program_to_cadquery_script(program), namespace)  # noqa: S102
        assert namespace["result"].val().Volume() == pytest.approx(report["volume_mm3"], rel=1e-6)


def test_view_images_adapter_recovers_box_silhouettes():
    pixels_per_unit = 10
    sizes = {"x": 12, "y": 8, "z": 4}
    canvases = []
    for width_key, height_key in (("x", "y"), ("x", "z"), ("y", "z")):
        image = np.full((200, 200), 255, dtype=np.uint8)
        height_px, width_px = sizes[height_key] * pixels_per_unit, sizes[width_key] * pixels_per_unit
        image[20 : 20 + height_px, 30 : 30 + width_px] = 0
        image[22 : 18 + height_px, 32 : 28 + width_px] = 255
        canvases.append(image)
    drawing, pixels_per_voxel = drawing_from_view_images(*canvases)
    silhouette_areas = [int(drawing[3 * view_idx].sum()) for view_idx in range(3)]
    expected_scale = 0.75 * GRID_SIZE / (12 * pixels_per_unit)
    expected_areas = [
        round(12 * expected_scale * pixels_per_unit) * round(8 * expected_scale * pixels_per_unit),
        round(12 * expected_scale * pixels_per_unit) * round(4 * expected_scale * pixels_per_unit),
        round(8 * expected_scale * pixels_per_unit) * round(4 * expected_scale * pixels_per_unit),
    ]
    assert silhouette_areas == expected_areas
    assert pixels_per_voxel == pytest.approx(1.0 / expected_scale)
