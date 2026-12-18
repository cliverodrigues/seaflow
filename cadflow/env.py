import numpy as np

from cadflow import _engine


GRID_SIZE = _engine.GRID_SIZE
ACTION_BINS = _engine.ACTION_BINS
ACTION_HEAD_COUNT = _engine.ACTION_HEAD_COUNT
DRAWING_CHANNEL_COUNT = _engine.DRAWING_CHANNEL_COUNT
OBS_CHANNEL_COUNT = _engine.OBS_CHANNEL_COUNT
OBS_SCALAR_COUNT = _engine.OBS_SCALAR_COUNT
MAX_PROGRAM_OPS = _engine.MAX_PROGRAM_OPS
MAX_FEATURE_COUNT = _engine.MAX_FEATURE_COUNT
OP_ADD, OP_CUT, OP_DONE = _engine.OP_ADD, _engine.OP_CUT, _engine.OP_DONE
SHAPE_BOX, SHAPE_CYLINDER = _engine.SHAPE_BOX, _engine.SHAPE_CYLINDER
# op, shape, axis, then (lo, hi) bins for x, y, z
ACTION_HEAD_SIZES = (_engine.OP_KIND_COUNT, _engine.SHAPE_KIND_COUNT, _engine.AXIS_COUNT) + (ACTION_BINS,) * 6


class CadFlowEnv:
    """Batched CAD construction env: the policy rebuilds a part from its 3-view drawing, one CSG op per step."""

    def __init__(self, env_count, seed, min_feature_count=0, max_feature_count=3, max_op_cost=0.05, fixed_op_cost=-1.0):
        self.env_count = env_count
        self.obs_views = np.zeros((env_count, OBS_CHANNEL_COUNT, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        self.obs_scalars = np.zeros((env_count, OBS_SCALAR_COUNT), dtype=np.float32)
        self.actions = np.zeros((env_count, ACTION_HEAD_COUNT), dtype=np.int32)
        self.rewards = np.zeros(env_count, dtype=np.float32)
        self.terminals = np.zeros(env_count, dtype=np.uint8)
        self.expert_actions = np.zeros((env_count, ACTION_HEAD_COUNT), dtype=np.int32)
        self._handle = _engine.create(
            env_count,
            seed,
            min_feature_count,
            max_feature_count,
            max_op_cost,
            fixed_op_cost,
            self.obs_views,
            self.obs_scalars,
            self.actions,
            self.rewards,
            self.terminals,
            self.expert_actions,
        )

    def reset(self):
        _engine.reset(self._handle)
        return self.obs_views, self.obs_scalars

    def step(self, actions):
        self.actions[:] = actions
        _engine.step(self._handle)
        return self.obs_views, self.obs_scalars, self.rewards, self.terminals

    def set_feature_range(self, min_feature_count, max_feature_count):
        _engine.set_feature_range(self._handle, min_feature_count, max_feature_count)

    def set_target_drawing(self, env_idx, drawing):
        drawing = np.ascontiguousarray(drawing, dtype=np.uint8)
        if drawing.shape != (DRAWING_CHANNEL_COUNT, GRID_SIZE, GRID_SIZE):
            raise ValueError(f"drawing shape {drawing.shape} != {(DRAWING_CHANNEL_COUNT, GRID_SIZE, GRID_SIZE)}")
        _engine.set_target_drawing(self._handle, env_idx, drawing.tobytes())

    def last_result(self, env_idx):
        return _engine.last_result(self._handle, env_idx)

    def target_program(self, env_idx):
        return _engine.target_program(self._handle, env_idx)

    def target_voxels(self, env_idx):
        rows = np.frombuffer(_engine.target_voxels(self._handle, env_idx), dtype=np.uint32).reshape(
            GRID_SIZE, GRID_SIZE
        )
        bits = (rows[:, :, None] >> np.arange(GRID_SIZE, dtype=np.uint32)) & 1
        return bits.astype(bool)  # indexed [z, y, x]

    def target_drawing(self, env_idx):
        return self.obs_views[env_idx, :DRAWING_CHANNEL_COUNT].copy()

    def pop_log(self):
        return _engine.pop_log(self._handle)
