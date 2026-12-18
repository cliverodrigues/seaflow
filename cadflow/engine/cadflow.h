#ifndef CADFLOW_ENGINE_CADFLOW_H
#define CADFLOW_ENGINE_CADFLOW_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "rng.h"

#define GRID_SIZE 32
#define ACTION_BINS 16
#define VOXELS_PER_BIN (GRID_SIZE / ACTION_BINS)
#define AXIS_COUNT 3

#define OP_ADD 0
#define OP_CUT 1
#define OP_DONE 2
#define OP_KIND_COUNT 3

#define SHAPE_BOX 0
#define SHAPE_CYLINDER 1
#define SHAPE_KIND_COUNT 2

#define AXIS_X 0
#define AXIS_Y 1
#define AXIS_Z 2

#define VIEW_TOP 0
#define VIEW_FRONT 1
#define VIEW_SIDE 2
#define VIEW_COUNT 3

#define VIEW_CHANNEL_SILHOUETTE 0
#define VIEW_CHANNEL_VISIBLE_EDGE 1
#define VIEW_CHANNEL_HIDDEN_EDGE 2
#define VIEW_CHANNEL_COUNT 3
#define DRAWING_CHANNEL_COUNT (VIEW_COUNT * VIEW_CHANNEL_COUNT)
#define DRAWING_PIXEL_COUNT (DRAWING_CHANNEL_COUNT * GRID_SIZE * GRID_SIZE)

// target drawing channels first, then the current canvas drawing
#define OBS_CHANNEL_COUNT (2 * DRAWING_CHANNEL_COUNT)
#define OBS_VIEW_BYTES (OBS_CHANNEL_COUNT * GRID_SIZE * GRID_SIZE)
#define OBS_SCALAR_STEP_FRACTION 0
#define OBS_SCALAR_OP_COST 1
#define OBS_SCALAR_COUNT 2

#define ACTION_HEAD_OP 0
#define ACTION_HEAD_SHAPE 1
#define ACTION_HEAD_AXIS 2
#define ACTION_HEAD_FIRST_INTERVAL 3
#define ACTION_HEAD_COUNT (ACTION_HEAD_FIRST_INTERVAL + 2 * AXIS_COUNT)

#define MAX_PROGRAM_OPS 16
#define MAX_FEATURE_COUNT 6
#define MAX_TARGET_OPS (1 + 2 * MAX_FEATURE_COUNT)
#define MAX_ENV_COUNT 65536

#define DEPTH_EDGE_MIN_VOXELS 2
#define EDGE_MATCH_TOLERANCE_PIXELS 1
#define SILHOUETTE_MATCH_WEIGHT 0.5f

#define BASE_BOX_PROBABILITY 0.7f
#define BASE_MIN_BINS 6
#define FEATURE_CUT_PROBABILITY 0.6f
#define FEATURE_CYLINDER_PROBABILITY 0.4f
#define CUT_THROUGH_PROBABILITY 0.5f
#define CUT_EDGE_TOUCH_PROBABILITY 0.3f
#define BOSS_MAX_HEIGHT_BINS 4
#define MIRROR_PROBABILITY 0.35f
#define MAX_FEATURE_ATTEMPTS 32
#define MIN_FEATURE_EFFECT_VOXELS 8
#define MIN_ADD_OVERLAP_VOXELS (VOXELS_PER_BIN * VOXELS_PER_BIN * VOXELS_PER_BIN)
#define MIN_REMAINING_VOLUME_FRACTION 0.4f
#define MAX_FLOOD_ITERATIONS (GRID_SIZE * GRID_SIZE * GRID_SIZE)

#define REWARD_QUALITY_SCALE 10.0f
#define REWARD_INVALID_OP 0.1f
#define REWARD_SOLVED_BONUS 2.0f
#define SOLVED_IOU 0.9f
#define OP_COST_NORM 0.5f

#define CADFLOW_OK 0
#define CADFLOW_ERROR_CONFIG -1

typedef struct {
    int op;
    int shape;
    int axis;
    int lo_bin[AXIS_COUNT];
    int hi_bin[AXIS_COUNT];
} CadOp;

// rows[z][y] holds one bit per x voxel
typedef struct {
    uint32_t rows[GRID_SIZE][GRID_SIZE];
} VoxelGrid;

typedef struct {
    float episode_return;
    float final_quality;
    float final_iou;
    float solved;
    float program_op_count;
    float target_op_count;
    float invalid_op_count;
    float episode_count;
} CadLog;

typedef struct {
    CadOp ops[MAX_PROGRAM_OPS];
    int op_count;
    float quality;
    float iou;
    float view_match;
} CadResult;

typedef struct {
    Rng rng;
    VoxelGrid target;
    VoxelGrid current;
    VoxelGrid shape_scratch;
    VoxelGrid candidate_scratch;
    VoxelGrid flood_scratch;
    CadOp target_program[MAX_TARGET_OPS];
    int target_op_count;
    CadOp program[MAX_PROGRAM_OPS];
    int program_op_count;
    int has_target_voxels;
    uint8_t target_drawing[DRAWING_CHANNEL_COUNT][GRID_SIZE][GRID_SIZE];
    uint8_t current_drawing[DRAWING_CHANNEL_COUNT][GRID_SIZE][GRID_SIZE];
    int depth_front[GRID_SIZE][GRID_SIZE];
    int depth_back[GRID_SIZE][GRID_SIZE];
    int entry_count[GRID_SIZE][GRID_SIZE];
    float quality;
    float op_cost_weight;
    float episode_return;
    int invalid_op_count;
    int step_count;
    CadResult last_result;
    CadLog log;
} CadEnv;

typedef struct {
    int env_count;
    int min_feature_count;
    int max_feature_count;
    float max_op_cost;
    float fixed_op_cost;
    CadEnv *envs;
    uint8_t *obs_views;
    float *obs_scalars;
    const int32_t *actions;
    float *rewards;
    uint8_t *terminals;
    int32_t *expert_actions;
} CadBatch;

static inline int bin_to_voxel_lo(int bin) {
    return bin * VOXELS_PER_BIN;
}

static inline int bin_to_voxel_end(int bin) {
    return (bin + 1) * VOXELS_PER_BIN;
}

static inline uint32_t voxel_span_mask(int voxel_lo, int voxel_end) {
    uint64_t span_mask = ((uint64_t) 1 << voxel_end) - ((uint64_t) 1 << voxel_lo);
    return (uint32_t) span_mask;
}

static inline int grid_voxel(const VoxelGrid *grid, int x, int y, int z) {
    return (int) ((grid->rows[z][y] >> x) & 1u);
}

static inline int grid_volume(const VoxelGrid *grid) {
    int volume = 0;
    for (int z = 0; z < GRID_SIZE; z++) {
        for (int y = 0; y < GRID_SIZE; y++) {
            volume += __builtin_popcount(grid->rows[z][y]);
        }
    }
    return volume;
}

static inline float grid_iou(const VoxelGrid *a, const VoxelGrid *b) {
    int intersection_count = 0;
    int union_count = 0;
    for (int z = 0; z < GRID_SIZE; z++) {
        for (int y = 0; y < GRID_SIZE; y++) {
            intersection_count += __builtin_popcount(a->rows[z][y] & b->rows[z][y]);
            union_count += __builtin_popcount(a->rows[z][y] | b->rows[z][y]);
        }
    }
    if (union_count == 0) {
        return 0.0f;
    }
    return (float) intersection_count / (float) union_count;
}

static inline int op_intervals_valid(const CadOp *op) {
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        if (op->hi_bin[axis] < op->lo_bin[axis]) {
            return 0;
        }
    }
    return 1;
}

static void rasterize_box(const CadOp *op, VoxelGrid *shape) {
    uint32_t x_mask = voxel_span_mask(bin_to_voxel_lo(op->lo_bin[AXIS_X]), bin_to_voxel_end(op->hi_bin[AXIS_X]));
    for (int z = bin_to_voxel_lo(op->lo_bin[AXIS_Z]); z < bin_to_voxel_end(op->hi_bin[AXIS_Z]); z++) {
        for (int y = bin_to_voxel_lo(op->lo_bin[AXIS_Y]); y < bin_to_voxel_end(op->hi_bin[AXIS_Y]); y++) {
            shape->rows[z][y] = x_mask;
        }
    }
}

// circle inscribed in the op's cross-section rectangle, centered, radius = half the shorter side
static void rasterize_cylinder(const CadOp *op, VoxelGrid *shape) {
    int voxel_lo[AXIS_COUNT];
    int voxel_end[AXIS_COUNT];
    float center[AXIS_COUNT];
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        voxel_lo[axis] = bin_to_voxel_lo(op->lo_bin[axis]);
        voxel_end[axis] = bin_to_voxel_end(op->hi_bin[axis]);
        center[axis] = 0.5f * (float) (voxel_lo[axis] + voxel_end[axis]);
    }
    int cross_u = (op->axis + 1) % AXIS_COUNT;
    int cross_v = (op->axis + 2) % AXIS_COUNT;
    float radius = 0.5f * (float) fminf(voxel_end[cross_u] - voxel_lo[cross_u], voxel_end[cross_v] - voxel_lo[cross_v]);
    float radius_squared = radius * radius;
    int span_y = voxel_end[AXIS_Y] - voxel_lo[AXIS_Y];
    int row_count = (voxel_end[AXIS_Z] - voxel_lo[AXIS_Z]) * span_y;
    for (int row_idx = 0; row_idx < row_count; row_idx++) {
        int z = voxel_lo[AXIS_Z] + row_idx / span_y;
        int y = voxel_lo[AXIS_Y] + row_idx % span_y;
        uint32_t row_mask = 0;
        for (int x = voxel_lo[AXIS_X]; x < voxel_end[AXIS_X]; x++) {
            float coord[AXIS_COUNT] = {(float) x + 0.5f, (float) y + 0.5f, (float) z + 0.5f};
            float du = coord[cross_u] - center[cross_u];
            float dv = coord[cross_v] - center[cross_v];
            row_mask |= (du * du + dv * dv <= radius_squared) ? (1u << x) : 0u;
        }
        shape->rows[z][y] = row_mask;
    }
}

static void rasterize_op(const CadOp *op, VoxelGrid *shape) {
    memset(shape, 0, sizeof(*shape));
    if (op->shape == SHAPE_BOX) {
        rasterize_box(op, shape);
        return;
    }
    rasterize_cylinder(op, shape);
}

// returns the number of voxels whose occupancy changed
static int apply_shape(VoxelGrid *grid, const VoxelGrid *shape, int op_kind) {
    int changed_count = 0;
    for (int z = 0; z < GRID_SIZE; z++) {
        for (int y = 0; y < GRID_SIZE; y++) {
            uint32_t before = grid->rows[z][y];
            uint32_t after = (op_kind == OP_ADD) ? (before | shape->rows[z][y]) : (before & ~shape->rows[z][y]);
            changed_count += __builtin_popcount(before ^ after);
            grid->rows[z][y] = after;
        }
    }
    return changed_count;
}

static int shape_effect_count(const VoxelGrid *grid, const VoxelGrid *shape, int op_kind) {
    int effect_count = 0;
    for (int z = 0; z < GRID_SIZE; z++) {
        for (int y = 0; y < GRID_SIZE; y++) {
            uint32_t overlap = grid->rows[z][y] & shape->rows[z][y];
            effect_count += __builtin_popcount(op_kind == OP_ADD ? (shape->rows[z][y] & ~overlap) : overlap);
        }
    }
    return effect_count;
}

// 6-connected flood fill on bit rows from the lowest solid voxel
static int grid_is_single_body(const VoxelGrid *grid, VoxelGrid *flood) {
    memset(flood, 0, sizeof(*flood));
    int seeded = 0;
    for (int cell_idx = 0; cell_idx < GRID_SIZE * GRID_SIZE && !seeded; cell_idx++) {
        uint32_t row = grid->rows[cell_idx / GRID_SIZE][cell_idx % GRID_SIZE];
        flood->rows[cell_idx / GRID_SIZE][cell_idx % GRID_SIZE] = row ? (row & (0u - row)) : 0u;
        seeded = row != 0;
    }
    for (int iteration = 0; iteration < MAX_FLOOD_ITERATIONS; iteration++) {
        int grew = 0;
        for (int cell_idx = 0; cell_idx < GRID_SIZE * GRID_SIZE; cell_idx++) {
            int z = cell_idx / GRID_SIZE;
            int y = cell_idx % GRID_SIZE;
            uint32_t row = flood->rows[z][y];
            uint32_t dilated = row | (row << 1) | (row >> 1);
            dilated |= (y > 0 ? flood->rows[z][y - 1] : 0u) | (y < GRID_SIZE - 1 ? flood->rows[z][y + 1] : 0u);
            dilated |= (z > 0 ? flood->rows[z - 1][y] : 0u) | (z < GRID_SIZE - 1 ? flood->rows[z + 1][y] : 0u);
            uint32_t next = dilated & grid->rows[z][y];
            grew |= next != row;
            flood->rows[z][y] = next;
        }
        if (!grew) {
            break;
        }
    }
    return grid_volume(flood) == grid_volume(grid);
}

// ray voxel for a view: view axis index walks away from the viewer, (row, col) span the image plane
static inline int view_voxel(const VoxelGrid *grid, int view, int row, int col, int ray_step) {
    if (view == VIEW_TOP) {
        return grid_voxel(grid, col, row, GRID_SIZE - 1 - ray_step);
    }
    if (view == VIEW_FRONT) {
        return grid_voxel(grid, col, ray_step, GRID_SIZE - 1 - row);
    }
    return grid_voxel(grid, GRID_SIZE - 1 - ray_step, col, GRID_SIZE - 1 - row);
}

static void compute_view_depths(CadEnv *env, const VoxelGrid *grid, int view) {
    for (int pixel_idx = 0; pixel_idx < GRID_SIZE * GRID_SIZE; pixel_idx++) {
        int row = pixel_idx / GRID_SIZE;
        int col = pixel_idx % GRID_SIZE;
        int first_hit = -1;
        int last_hit = -1;
        int entries = 0;
        int previous_solid = 0;
        for (int ray_step = 0; ray_step < GRID_SIZE; ray_step++) {
            int solid = view_voxel(grid, view, row, col, ray_step);
            entries += solid && !previous_solid;
            first_hit = (solid && first_hit < 0) ? ray_step : first_hit;
            last_hit = solid ? ray_step : last_hit;
            previous_solid = solid;
        }
        env->depth_front[row][col] = first_hit;
        env->depth_back[row][col] = last_hit;
        env->entry_count[row][col] = entries;
    }
}

static void classify_view_pixel(const CadEnv *env, int row, int col, uint8_t *visible_edge, uint8_t *hidden_edge) {
    static const int neighbor_row_offset[4] = {-1, 1, 0, 0};
    static const int neighbor_col_offset[4] = {0, 0, -1, 1};
    int front = env->depth_front[row][col];
    int visible = 0;
    int hidden = 0;
    for (int neighbor_idx = 0; neighbor_idx < 4; neighbor_idx++) {
        int neighbor_row = row + neighbor_row_offset[neighbor_idx];
        int neighbor_col = col + neighbor_col_offset[neighbor_idx];
        int outside = neighbor_row < 0 || neighbor_row >= GRID_SIZE || neighbor_col < 0 || neighbor_col >= GRID_SIZE;
        if (outside || env->depth_front[neighbor_row][neighbor_col] < 0) {
            visible = 1;
            continue;
        }
        visible |= env->depth_front[neighbor_row][neighbor_col] - front >= DEPTH_EDGE_MIN_VOXELS;
        hidden |= env->entry_count[neighbor_row][neighbor_col] != env->entry_count[row][col];
        hidden |= env->depth_back[row][col] - env->depth_back[neighbor_row][neighbor_col] >= DEPTH_EDGE_MIN_VOXELS;
    }
    *visible_edge = (uint8_t) visible;
    *hidden_edge = (uint8_t) (hidden && !visible);
}

static void render_drawing(CadEnv *env, const VoxelGrid *grid, uint8_t drawing[DRAWING_CHANNEL_COUNT][GRID_SIZE][GRID_SIZE]) {
    for (int view = 0; view < VIEW_COUNT; view++) {
        compute_view_depths(env, grid, view);
        uint8_t (*silhouette)[GRID_SIZE] = drawing[view * VIEW_CHANNEL_COUNT + VIEW_CHANNEL_SILHOUETTE];
        uint8_t (*visible_edge)[GRID_SIZE] = drawing[view * VIEW_CHANNEL_COUNT + VIEW_CHANNEL_VISIBLE_EDGE];
        uint8_t (*hidden_edge)[GRID_SIZE] = drawing[view * VIEW_CHANNEL_COUNT + VIEW_CHANNEL_HIDDEN_EDGE];
        for (int pixel_idx = 0; pixel_idx < GRID_SIZE * GRID_SIZE; pixel_idx++) {
            int row = pixel_idx / GRID_SIZE;
            int col = pixel_idx % GRID_SIZE;
            silhouette[row][col] = (uint8_t) (env->depth_front[row][col] >= 0);
            visible_edge[row][col] = 0;
            hidden_edge[row][col] = 0;
            if (!silhouette[row][col]) {
                continue;
            }
            classify_view_pixel(env, row, col, &visible_edge[row][col], &hidden_edge[row][col]);
        }
    }
}

static int edge_has_match_nearby(const uint8_t (*visible)[GRID_SIZE], const uint8_t (*hidden)[GRID_SIZE], int row, int col) {
    for (int row_offset = -EDGE_MATCH_TOLERANCE_PIXELS; row_offset <= EDGE_MATCH_TOLERANCE_PIXELS; row_offset++) {
        for (int col_offset = -EDGE_MATCH_TOLERANCE_PIXELS; col_offset <= EDGE_MATCH_TOLERANCE_PIXELS; col_offset++) {
            int other_row = row + row_offset;
            int other_col = col + col_offset;
            int inside = other_row >= 0 && other_row < GRID_SIZE && other_col >= 0 && other_col < GRID_SIZE;
            if (inside && (visible[other_row][other_col] | hidden[other_row][other_col])) {
                return 1;
            }
        }
    }
    return 0;
}

// symmetric edge recall with pixel tolerance; usable at test time since it needs only the drawing
static float drawing_match(const uint8_t a[DRAWING_CHANNEL_COUNT][GRID_SIZE][GRID_SIZE],
                           const uint8_t b[DRAWING_CHANNEL_COUNT][GRID_SIZE][GRID_SIZE]) {
    float match_sum = 0.0f;
    for (int view = 0; view < VIEW_COUNT; view++) {
        int base_channel = view * VIEW_CHANNEL_COUNT;
        int silhouette_intersection = 0;
        int silhouette_union = 0;
        int a_edge_count = 0, a_edge_matched = 0, b_edge_count = 0, b_edge_matched = 0;
        for (int pixel_idx = 0; pixel_idx < GRID_SIZE * GRID_SIZE; pixel_idx++) {
            int row = pixel_idx / GRID_SIZE;
            int col = pixel_idx % GRID_SIZE;
            silhouette_intersection += a[base_channel][row][col] & b[base_channel][row][col];
            silhouette_union += a[base_channel][row][col] | b[base_channel][row][col];
            int a_edge = a[base_channel + 1][row][col] | a[base_channel + 2][row][col];
            int b_edge = b[base_channel + 1][row][col] | b[base_channel + 2][row][col];
            a_edge_count += a_edge;
            b_edge_count += b_edge;
            a_edge_matched += a_edge && edge_has_match_nearby(b[base_channel + 1], b[base_channel + 2], row, col);
            b_edge_matched += b_edge && edge_has_match_nearby(a[base_channel + 1], a[base_channel + 2], row, col);
        }
        float silhouette_iou = silhouette_union ? (float) silhouette_intersection / (float) silhouette_union : 0.0f;
        float a_recall = a_edge_count ? (float) a_edge_matched / (float) a_edge_count : (float) (b_edge_count == 0);
        float b_recall = b_edge_count ? (float) b_edge_matched / (float) b_edge_count : (float) (a_edge_count == 0);
        float edge_score = 0.5f * (a_recall + b_recall);
        match_sum += SILHOUETTE_MATCH_WEIGHT * silhouette_iou + (1.0f - SILHOUETTE_MATCH_WEIGHT) * edge_score;
    }
    return match_sum / (float) VIEW_COUNT;
}

static void grid_bin_bounds(const VoxelGrid *grid, int lo_bin[AXIS_COUNT], int hi_bin[AXIS_COUNT]) {
    int voxel_lo[AXIS_COUNT] = {GRID_SIZE, GRID_SIZE, GRID_SIZE};
    int voxel_hi[AXIS_COUNT] = {-1, -1, -1};
    for (int z = 0; z < GRID_SIZE; z++) {
        for (int y = 0; y < GRID_SIZE; y++) {
            uint32_t row = grid->rows[z][y];
            if (row == 0) {
                continue;
            }
            int x_lo = __builtin_ctz(row);
            int x_hi = 31 - __builtin_clz(row);
            voxel_lo[AXIS_X] = x_lo < voxel_lo[AXIS_X] ? x_lo : voxel_lo[AXIS_X];
            voxel_hi[AXIS_X] = x_hi > voxel_hi[AXIS_X] ? x_hi : voxel_hi[AXIS_X];
            voxel_lo[AXIS_Y] = y < voxel_lo[AXIS_Y] ? y : voxel_lo[AXIS_Y];
            voxel_hi[AXIS_Y] = y > voxel_hi[AXIS_Y] ? y : voxel_hi[AXIS_Y];
            voxel_lo[AXIS_Z] = z < voxel_lo[AXIS_Z] ? z : voxel_lo[AXIS_Z];
            voxel_hi[AXIS_Z] = z > voxel_hi[AXIS_Z] ? z : voxel_hi[AXIS_Z];
        }
    }
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        lo_bin[axis] = voxel_lo[axis] / VOXELS_PER_BIN;
        hi_bin[axis] = voxel_hi[axis] / VOXELS_PER_BIN;
    }
}

static void sample_sub_interval(Rng *rng, int range_lo, int range_hi, int *out_lo, int *out_hi) {
    int span = range_hi - range_lo + 1;
    int length = 1 + rng_below(rng, span);
    *out_lo = range_lo + rng_below(rng, span - length + 1);
    *out_hi = *out_lo + length - 1;
}

static void sample_base_op(Rng *rng, CadOp *op) {
    op->op = OP_ADD;
    op->shape = rng_uniform_f32(rng) < BASE_BOX_PROBABILITY ? SHAPE_BOX : SHAPE_CYLINDER;
    op->axis = rng_below(rng, AXIS_COUNT);
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        int length = BASE_MIN_BINS + rng_below(rng, ACTION_BINS - BASE_MIN_BINS + 1);
        op->lo_bin[axis] = rng_below(rng, ACTION_BINS - length + 1);
        op->hi_bin[axis] = op->lo_bin[axis] + length - 1;
    }
}

// cross-section inside the part bounds; returns 0 when the feature cannot fit
static int sample_feature_op(Rng *rng, const VoxelGrid *grid, CadOp *op) {
    int bounds_lo[AXIS_COUNT];
    int bounds_hi[AXIS_COUNT];
    grid_bin_bounds(grid, bounds_lo, bounds_hi);
    op->op = rng_uniform_f32(rng) < FEATURE_CUT_PROBABILITY ? OP_CUT : OP_ADD;
    op->shape = rng_uniform_f32(rng) < FEATURE_CYLINDER_PROBABILITY ? SHAPE_CYLINDER : SHAPE_BOX;
    op->axis = rng_below(rng, AXIS_COUNT);
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        sample_sub_interval(rng, bounds_lo[axis], bounds_hi[axis], &op->lo_bin[axis], &op->hi_bin[axis]);
        int touch_edge = op->op == OP_CUT && axis != op->axis && rng_uniform_f32(rng) < CUT_EDGE_TOUCH_PROBABILITY;
        if (touch_edge && rng_below(rng, 2) == 0) {
            op->lo_bin[axis] = bounds_lo[axis];
        } else if (touch_edge) {
            op->hi_bin[axis] = bounds_hi[axis];
        }
    }
    int depth_axis = op->axis;
    if (op->op == OP_CUT) {
        int through = rng_uniform_f32(rng) < CUT_THROUGH_PROBABILITY;
        int from_low_face = rng_below(rng, 2) == 0;
        op->lo_bin[depth_axis] = (through || from_low_face) ? bounds_lo[depth_axis] : op->lo_bin[depth_axis];
        op->hi_bin[depth_axis] = (through || !from_low_face) ? bounds_hi[depth_axis] : op->hi_bin[depth_axis];
        return 1;
    }
    int boss_height = 1 + rng_below(rng, BOSS_MAX_HEIGHT_BINS);
    int room_above = ACTION_BINS - 1 - bounds_hi[depth_axis];
    int room_below = bounds_lo[depth_axis];
    if (room_above <= 0 && room_below <= 0) {
        return 0;
    }
    int grow_above = room_above > 0 && (room_below <= 0 || rng_below(rng, 2) == 0);
    int height = boss_height < (grow_above ? room_above : room_below) ? boss_height : (grow_above ? room_above : room_below);
    op->lo_bin[depth_axis] = grow_above ? bounds_hi[depth_axis] : bounds_lo[depth_axis] - height;
    op->hi_bin[depth_axis] = grow_above ? bounds_hi[depth_axis] + height : bounds_lo[depth_axis];
    return 1;
}

static void mirror_op(const VoxelGrid *grid, const CadOp *op, int mirror_axis, CadOp *mirrored) {
    int bounds_lo[AXIS_COUNT];
    int bounds_hi[AXIS_COUNT];
    grid_bin_bounds(grid, bounds_lo, bounds_hi);
    *mirrored = *op;
    int reflect_sum = bounds_lo[mirror_axis] + bounds_hi[mirror_axis];
    mirrored->lo_bin[mirror_axis] = reflect_sum - op->hi_bin[mirror_axis];
    mirrored->hi_bin[mirror_axis] = reflect_sum - op->lo_bin[mirror_axis];
}

// applies op to the target if it changes enough voxels and keeps enough material; returns 1 when applied
static int try_append_target_op(CadEnv *env, const CadOp *op) {
    rasterize_op(op, &env->shape_scratch);
    int effect_count = shape_effect_count(&env->target, &env->shape_scratch, op->op);
    int volume = grid_volume(&env->target);
    if (effect_count < MIN_FEATURE_EFFECT_VOXELS) {
        return 0;
    }
    // overlap, not mere contact: voxel contact can be a tangent line in the exact B-rep
    if (op->op == OP_ADD && shape_effect_count(&env->target, &env->shape_scratch, OP_CUT) < MIN_ADD_OVERLAP_VOXELS) {
        return 0;
    }
    if (op->op == OP_CUT) {
        env->candidate_scratch = env->target;
        apply_shape(&env->candidate_scratch, &env->shape_scratch, OP_CUT);
        if (!grid_is_single_body(&env->candidate_scratch, &env->flood_scratch)) {
            return 0;
        }
    }
    if (op->op == OP_CUT && (float) (volume - effect_count) < MIN_REMAINING_VOLUME_FRACTION * (float) volume) {
        return 0;
    }
    apply_shape(&env->target, &env->shape_scratch, op->op);
    env->target_program[env->target_op_count++] = *op;
    return 1;
}

// one feature (plus its optional mirror copy); gives up after MAX_FEATURE_ATTEMPTS rejected samples
static void append_random_feature(CadEnv *env) {
    for (int attempt = 0; attempt < MAX_FEATURE_ATTEMPTS; attempt++) {
        CadOp feature_op;
        if (!sample_feature_op(&env->rng, &env->target, &feature_op)) {
            continue;
        }
        CadOp mirrored_op;
        int mirror_axis = (feature_op.axis + 1 + rng_below(&env->rng, 2)) % AXIS_COUNT;
        int wants_mirror = rng_uniform_f32(&env->rng) < MIRROR_PROBABILITY;
        mirror_op(&env->target, &feature_op, mirror_axis, &mirrored_op);
        if (!try_append_target_op(env, &feature_op)) {
            continue;
        }
        if (wants_mirror) {
            try_append_target_op(env, &mirrored_op);
        }
        return;
    }
}

static void generate_target(CadEnv *env, int min_feature_count, int max_feature_count) {
    memset(&env->target, 0, sizeof(env->target));
    env->target_op_count = 0;
    CadOp base_op;
    sample_base_op(&env->rng, &base_op);
    rasterize_op(&base_op, &env->shape_scratch);
    apply_shape(&env->target, &env->shape_scratch, OP_ADD);
    env->target_program[env->target_op_count++] = base_op;
    int feature_count = min_feature_count + rng_below(&env->rng, max_feature_count - min_feature_count + 1);
    for (int feature_idx = 0; feature_idx < feature_count; feature_idx++) {
        append_random_feature(env);
    }
}

static float compute_quality(CadEnv *env) {
    if (env->has_target_voxels) {
        return grid_iou(&env->target, &env->current);
    }
    return drawing_match(env->target_drawing, env->current_drawing);
}

static void write_observation(const CadBatch *batch, int env_idx) {
    const CadEnv *env = &batch->envs[env_idx];
    uint8_t *obs_views = batch->obs_views + (size_t) env_idx * OBS_VIEW_BYTES;
    memcpy(obs_views, env->target_drawing, sizeof(env->target_drawing));
    memcpy(obs_views + sizeof(env->target_drawing), env->current_drawing, sizeof(env->current_drawing));
    float *obs_scalars = batch->obs_scalars + (size_t) env_idx * OBS_SCALAR_COUNT;
    obs_scalars[OBS_SCALAR_STEP_FRACTION] = (float) env->step_count / (float) MAX_PROGRAM_OPS;
    obs_scalars[OBS_SCALAR_OP_COST] = env->op_cost_weight / OP_COST_NORM;
}

static void write_op_action(const CadOp *op, int32_t *action) {
    action[ACTION_HEAD_OP] = op->op;
    action[ACTION_HEAD_SHAPE] = op->shape;
    action[ACTION_HEAD_AXIS] = op->axis;
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        action[ACTION_HEAD_FIRST_INTERVAL + 2 * axis] = op->lo_bin[axis];
        action[ACTION_HEAD_FIRST_INTERVAL + 2 * axis + 1] = op->hi_bin[axis];
    }
}

// teacher-forced expert: the generator's next op, valid only while the agent has replayed it exactly
static void write_expert_action(const CadBatch *batch, int env_idx) {
    const CadEnv *env = &batch->envs[env_idx];
    int32_t *expert_action = batch->expert_actions + (size_t) env_idx * ACTION_HEAD_COUNT;
    if (env->program_op_count < env->target_op_count) {
        write_op_action(&env->target_program[env->program_op_count], expert_action);
        return;
    }
    CadOp done_op = {.op = OP_DONE};
    write_op_action(&done_op, expert_action);
}

static void reset_episode(CadBatch *batch, int env_idx) {
    CadEnv *env = &batch->envs[env_idx];
    if (env->has_target_voxels) {
        generate_target(env, batch->min_feature_count, batch->max_feature_count);
        render_drawing(env, &env->target, env->target_drawing);
    }
    memset(&env->current, 0, sizeof(env->current));
    render_drawing(env, &env->current, env->current_drawing);
    env->program_op_count = 0;
    env->step_count = 0;
    env->invalid_op_count = 0;
    env->episode_return = 0.0f;
    env->op_cost_weight = batch->fixed_op_cost >= 0.0f ? batch->fixed_op_cost
                                                       : batch->max_op_cost * rng_uniform_f32(&env->rng);
    env->quality = compute_quality(env);
}

static void finish_episode(CadEnv *env) {
    float iou = env->has_target_voxels ? grid_iou(&env->target, &env->current) : 0.0f;
    float solved = (float) (env->has_target_voxels && iou >= SOLVED_IOU);
    memcpy(env->last_result.ops, env->program, sizeof(env->program));
    env->last_result.op_count = env->program_op_count;
    env->last_result.quality = env->quality;
    env->last_result.iou = iou;
    env->last_result.view_match = drawing_match(env->target_drawing, env->current_drawing);
    env->log.episode_return += env->episode_return;
    env->log.final_quality += env->quality;
    env->log.final_iou += iou;
    env->log.solved += solved;
    env->log.program_op_count += (float) env->program_op_count;
    env->log.target_op_count += (float) env->target_op_count;
    env->log.invalid_op_count += (float) env->invalid_op_count;
    env->log.episode_count += 1.0f;
}

static void decode_action(const int32_t *action, CadOp *op) {
    op->op = action[ACTION_HEAD_OP];
    op->shape = action[ACTION_HEAD_SHAPE];
    op->axis = action[ACTION_HEAD_AXIS];
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        op->lo_bin[axis] = action[ACTION_HEAD_FIRST_INTERVAL + 2 * axis];
        op->hi_bin[axis] = action[ACTION_HEAD_FIRST_INTERVAL + 2 * axis + 1];
    }
}

// returns the step reward; mutates only the canvas and program
static float apply_agent_op(CadEnv *env, const CadOp *op) {
    if (!op_intervals_valid(op)) {
        env->invalid_op_count++;
        return -REWARD_INVALID_OP - env->op_cost_weight;
    }
    rasterize_op(op, &env->shape_scratch);
    apply_shape(&env->current, &env->shape_scratch, op->op);
    env->program[env->program_op_count++] = *op;
    render_drawing(env, &env->current, env->current_drawing);
    float new_quality = compute_quality(env);
    float reward = REWARD_QUALITY_SCALE * (new_quality - env->quality) - env->op_cost_weight;
    env->quality = new_quality;
    return reward;
}

static void cad_batch_reset(CadBatch *batch) {
    for (int env_idx = 0; env_idx < batch->env_count; env_idx++) {
        reset_episode(batch, env_idx);
        write_observation(batch, env_idx);
        write_expert_action(batch, env_idx);
        batch->rewards[env_idx] = 0.0f;
        batch->terminals[env_idx] = 0;
    }
}

static void cad_batch_step(CadBatch *batch) {
    for (int env_idx = 0; env_idx < batch->env_count; env_idx++) {
        CadEnv *env = &batch->envs[env_idx];
        CadOp op;
        decode_action(batch->actions + (size_t) env_idx * ACTION_HEAD_COUNT, &op);
        float reward = 0.0f;
        int done = op.op == OP_DONE;
        if (!done) {
            reward = apply_agent_op(env, &op);
        }
        env->step_count++;
        done |= env->step_count >= MAX_PROGRAM_OPS;
        reward += (done && env->has_target_voxels && env->quality >= SOLVED_IOU) ? REWARD_SOLVED_BONUS : 0.0f;
        env->episode_return += reward;
        batch->rewards[env_idx] = reward;
        batch->terminals[env_idx] = (uint8_t) done;
        if (done) {
            finish_episode(env);
            reset_episode(batch, env_idx);
        }
        write_observation(batch, env_idx);
        write_expert_action(batch, env_idx);
    }
}

static int cad_batch_validate_config(int env_count, int min_feature_count, int max_feature_count, float max_op_cost,
                                     float fixed_op_cost) {
    if (env_count <= 0 || env_count > MAX_ENV_COUNT) {
        return CADFLOW_ERROR_CONFIG;
    }
    if (min_feature_count < 0 || max_feature_count < min_feature_count || max_feature_count > MAX_FEATURE_COUNT) {
        return CADFLOW_ERROR_CONFIG;
    }
    if (!isfinite(max_op_cost) || max_op_cost < 0.0f || !isfinite(fixed_op_cost)) {
        return CADFLOW_ERROR_CONFIG;
    }
    return CADFLOW_OK;
}

#endif
