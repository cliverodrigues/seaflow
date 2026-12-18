#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>

#include "cadflow.h"

#define BATCH_CAPSULE_NAME "cadflow.CadBatch"
#define BUFFER_SLOT_COUNT 6

typedef struct {
    CadBatch batch;
    Py_buffer buffers[BUFFER_SLOT_COUNT];
    int buffer_count;
} BatchHandle;

static void release_handle(BatchHandle *handle) {
    for (int buffer_idx = 0; buffer_idx < handle->buffer_count; buffer_idx++) {
        PyBuffer_Release(&handle->buffers[buffer_idx]);
    }
    free(handle->batch.envs);
    free(handle);
}

static void capsule_destructor(PyObject *capsule) {
    BatchHandle *handle = PyCapsule_GetPointer(capsule, BATCH_CAPSULE_NAME);
    if (handle != NULL) {
        release_handle(handle);
    }
}

static BatchHandle *handle_from_capsule(PyObject *capsule) {
    return PyCapsule_GetPointer(capsule, BATCH_CAPSULE_NAME);
}

// borrows a writable C-contiguous buffer of exactly expected_bytes
static void *acquire_buffer(BatchHandle *handle, PyObject *array, Py_ssize_t expected_bytes, const char *name) {
    Py_buffer *view = &handle->buffers[handle->buffer_count];
    if (PyObject_GetBuffer(array, view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) != 0) {
        return NULL;
    }
    handle->buffer_count++;
    if (view->len != expected_bytes) {
        PyErr_Format(PyExc_ValueError, "%s has %zd bytes, expected %zd", name, view->len, expected_bytes);
        return NULL;
    }
    return view->buf;
}

static PyObject *py_create(PyObject *Py_UNUSED(self), PyObject *args) {
    int env_count, min_feature_count, max_feature_count;
    unsigned long long seed;
    float max_op_cost, fixed_op_cost;
    PyObject *obs_views, *obs_scalars, *actions, *rewards, *terminals, *expert_actions;
    if (!PyArg_ParseTuple(args, "iKiiffOOOOOO", &env_count, &seed, &min_feature_count, &max_feature_count,
                          &max_op_cost, &fixed_op_cost, &obs_views, &obs_scalars, &actions, &rewards, &terminals,
                          &expert_actions)) {
        return NULL;
    }
    if (cad_batch_validate_config(env_count, min_feature_count, max_feature_count, max_op_cost, fixed_op_cost) !=
        CADFLOW_OK) {
        PyErr_SetString(PyExc_ValueError, "invalid cadflow config: env_count, feature range or op cost out of range");
        return NULL;
    }
    BatchHandle *handle = calloc(1, sizeof(BatchHandle));
    if (handle == NULL) {
        return PyErr_NoMemory();
    }
    CadBatch *batch = &handle->batch;
    batch->envs = calloc((size_t) env_count, sizeof(CadEnv));
    if (batch->envs == NULL) {
        release_handle(handle);
        return PyErr_NoMemory();
    }
    Py_ssize_t envs = env_count;
    batch->obs_views = acquire_buffer(handle, obs_views, envs * OBS_VIEW_BYTES, "obs_views");
    batch->obs_scalars = batch->obs_views ? acquire_buffer(handle, obs_scalars, envs * OBS_SCALAR_COUNT * 4, "obs_scalars") : NULL;
    batch->actions = batch->obs_scalars ? acquire_buffer(handle, actions, envs * ACTION_HEAD_COUNT * 4, "actions") : NULL;
    batch->rewards = batch->actions ? acquire_buffer(handle, rewards, envs * 4, "rewards") : NULL;
    batch->terminals = batch->rewards ? acquire_buffer(handle, terminals, envs, "terminals") : NULL;
    batch->expert_actions =
        batch->terminals ? acquire_buffer(handle, expert_actions, envs * ACTION_HEAD_COUNT * 4, "expert_actions") : NULL;
    if (batch->expert_actions == NULL) {
        release_handle(handle);
        return NULL;
    }
    batch->env_count = env_count;
    batch->min_feature_count = min_feature_count;
    batch->max_feature_count = max_feature_count;
    batch->max_op_cost = max_op_cost;
    batch->fixed_op_cost = fixed_op_cost;
    for (int env_idx = 0; env_idx < env_count; env_idx++) {
        rng_seed(&batch->envs[env_idx].rng, seed * (uint64_t) MAX_ENV_COUNT + (uint64_t) env_idx);
        batch->envs[env_idx].has_target_voxels = 1;
    }
    PyObject *capsule = PyCapsule_New(handle, BATCH_CAPSULE_NAME, capsule_destructor);
    if (capsule == NULL) {
        release_handle(handle);
    }
    return capsule;
}

static PyObject *py_reset(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    cad_batch_reset(&handle->batch);
    Py_RETURN_NONE;
}

static PyObject *py_step(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    cad_batch_step(&handle->batch);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject *py_set_feature_range(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int min_feature_count, max_feature_count;
    if (!PyArg_ParseTuple(args, "Oii", &capsule, &min_feature_count, &max_feature_count)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    CadBatch *batch = &handle->batch;
    if (cad_batch_validate_config(batch->env_count, min_feature_count, max_feature_count, batch->max_op_cost,
                                  batch->fixed_op_cost) != CADFLOW_OK) {
        PyErr_SetString(PyExc_ValueError, "feature range out of [0, MAX_FEATURE_COUNT]");
        return NULL;
    }
    batch->min_feature_count = min_feature_count;
    batch->max_feature_count = max_feature_count;
    Py_RETURN_NONE;
}

static int parse_env_idx(PyObject *capsule, int env_idx, BatchHandle **out_handle) {
    *out_handle = handle_from_capsule(capsule);
    if (*out_handle == NULL) {
        return -1;
    }
    if (env_idx < 0 || env_idx >= (*out_handle)->batch.env_count) {
        PyErr_SetString(PyExc_IndexError, "env_idx out of range");
        return -1;
    }
    return 0;
}

// external drawings switch the env to drawing-match quality; pixels must be 0 or 1
static PyObject *py_set_target_drawing(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int env_idx;
    Py_buffer drawing;
    if (!PyArg_ParseTuple(args, "Oiy*", &capsule, &env_idx, &drawing)) {
        return NULL;
    }
    BatchHandle *handle;
    if (parse_env_idx(capsule, env_idx, &handle) != 0 || drawing.len != DRAWING_PIXEL_COUNT) {
        if (!PyErr_Occurred()) {
            PyErr_Format(PyExc_ValueError, "drawing must have %d bytes", DRAWING_PIXEL_COUNT);
        }
        PyBuffer_Release(&drawing);
        return NULL;
    }
    const uint8_t *pixels = drawing.buf;
    for (Py_ssize_t pixel_idx = 0; pixel_idx < drawing.len; pixel_idx++) {
        if (pixels[pixel_idx] > 1) {
            PyBuffer_Release(&drawing);
            PyErr_SetString(PyExc_ValueError, "drawing pixels must be 0 or 1");
            return NULL;
        }
    }
    CadEnv *env = &handle->batch.envs[env_idx];
    memcpy(env->target_drawing, pixels, DRAWING_PIXEL_COUNT);
    PyBuffer_Release(&drawing);
    env->has_target_voxels = 0;
    env->target_op_count = 0;
    reset_episode(&handle->batch, env_idx);
    write_observation(&handle->batch, env_idx);
    write_expert_action(&handle->batch, env_idx);
    Py_RETURN_NONE;
}

static PyObject *ops_to_list(const CadOp *ops, int op_count) {
    PyObject *op_list = PyList_New(op_count);
    if (op_list == NULL) {
        return NULL;
    }
    for (int op_idx = 0; op_idx < op_count; op_idx++) {
        int32_t action[ACTION_HEAD_COUNT];
        write_op_action(&ops[op_idx], action);
        PyObject *op_tuple = PyTuple_New(ACTION_HEAD_COUNT);
        if (op_tuple == NULL) {
            Py_DECREF(op_list);
            return NULL;
        }
        for (int head_idx = 0; head_idx < ACTION_HEAD_COUNT; head_idx++) {
            PyTuple_SET_ITEM(op_tuple, head_idx, PyLong_FromLong(action[head_idx]));
        }
        PyList_SET_ITEM(op_list, op_idx, op_tuple);
    }
    return op_list;
}

static PyObject *py_last_result(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int env_idx;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &env_idx)) {
        return NULL;
    }
    BatchHandle *handle;
    if (parse_env_idx(capsule, env_idx, &handle) != 0) {
        return NULL;
    }
    const CadResult *result = &handle->batch.envs[env_idx].last_result;
    PyObject *op_list = ops_to_list(result->ops, result->op_count);
    if (op_list == NULL) {
        return NULL;
    }
    return Py_BuildValue("{s:N,s:f,s:f,s:f}", "ops", op_list, "quality", result->quality, "iou", result->iou,
                         "view_match", result->view_match);
}

static PyObject *py_target_program(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int env_idx;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &env_idx)) {
        return NULL;
    }
    BatchHandle *handle;
    if (parse_env_idx(capsule, env_idx, &handle) != 0) {
        return NULL;
    }
    const CadEnv *env = &handle->batch.envs[env_idx];
    return ops_to_list(env->target_program, env->target_op_count);
}

static PyObject *py_target_voxels(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    int env_idx;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &env_idx)) {
        return NULL;
    }
    BatchHandle *handle;
    if (parse_env_idx(capsule, env_idx, &handle) != 0) {
        return NULL;
    }
    const VoxelGrid *grid = &handle->batch.envs[env_idx].target;
    return PyBytes_FromStringAndSize((const char *) grid->rows, sizeof(grid->rows));
}

static int parse_external_op(PyObject *op_sequence, CadOp *op) {
    int32_t action[ACTION_HEAD_COUNT];
    PyObject *fast = PySequence_Fast(op_sequence, "each op must be a sequence");
    if (fast == NULL) {
        return -1;
    }
    if (PySequence_Fast_GET_SIZE(fast) != ACTION_HEAD_COUNT) {
        Py_DECREF(fast);
        PyErr_Format(PyExc_ValueError, "each op needs %d integers", ACTION_HEAD_COUNT);
        return -1;
    }
    for (int head_idx = 0; head_idx < ACTION_HEAD_COUNT; head_idx++) {
        action[head_idx] = (int32_t) PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, head_idx));
    }
    Py_DECREF(fast);
    if (PyErr_Occurred()) {
        return -1;
    }
    decode_action(action, op);
    int kinds_ok = (op->op == OP_ADD || op->op == OP_CUT) && op->shape >= 0 && op->shape < SHAPE_KIND_COUNT &&
                   op->axis >= 0 && op->axis < AXIS_COUNT;
    for (int axis = 0; axis < AXIS_COUNT; axis++) {
        kinds_ok &= op->lo_bin[axis] >= 0 && op->hi_bin[axis] < ACTION_BINS;
    }
    if (!kinds_ok || !op_intervals_valid(op)) {
        PyErr_SetString(PyExc_ValueError, "op has an unknown kind, a bin out of range or lo > hi");
        return -1;
    }
    return 0;
}

static PyObject *py_program_voxels(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *program;
    if (!PyArg_ParseTuple(args, "O", &program)) {
        return NULL;
    }
    PyObject *fast = PySequence_Fast(program, "program must be a sequence of ops");
    if (fast == NULL) {
        return NULL;
    }
    VoxelGrid *grids = calloc(2, sizeof(VoxelGrid));
    if (grids == NULL) {
        Py_DECREF(fast);
        return PyErr_NoMemory();
    }
    PyObject *result = NULL;
    Py_ssize_t op_count = PySequence_Fast_GET_SIZE(fast);
    for (Py_ssize_t op_idx = 0; op_idx < op_count; op_idx++) {
        CadOp op;
        if (parse_external_op(PySequence_Fast_GET_ITEM(fast, op_idx), &op) != 0) {
            goto cleanup;
        }
        rasterize_op(&op, &grids[1]);
        apply_shape(&grids[0], &grids[1], op.op);
    }
    result = PyBytes_FromStringAndSize((const char *) grids[0].rows, sizeof(grids[0].rows));
cleanup:
    free(grids);
    Py_DECREF(fast);
    return result;
}

static PyObject *py_render_drawing(PyObject *Py_UNUSED(self), PyObject *args) {
    Py_buffer voxel_rows;
    if (!PyArg_ParseTuple(args, "y*", &voxel_rows)) {
        return NULL;
    }
    if (voxel_rows.len != (Py_ssize_t) sizeof(((VoxelGrid *) 0)->rows)) {
        PyBuffer_Release(&voxel_rows);
        PyErr_Format(PyExc_ValueError, "voxel rows must have %zu bytes", sizeof(((VoxelGrid *) 0)->rows));
        return NULL;
    }
    CadEnv *scratch_env = calloc(1, sizeof(CadEnv));
    if (scratch_env == NULL) {
        PyBuffer_Release(&voxel_rows);
        return PyErr_NoMemory();
    }
    memcpy(scratch_env->current.rows, voxel_rows.buf, sizeof(scratch_env->current.rows));
    PyBuffer_Release(&voxel_rows);
    render_drawing(scratch_env, &scratch_env->current, scratch_env->current_drawing);
    PyObject *result = PyBytes_FromStringAndSize((const char *) scratch_env->current_drawing, DRAWING_PIXEL_COUNT);
    free(scratch_env);
    return result;
}

static PyObject *py_pop_log(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    BatchHandle *handle = handle_from_capsule(capsule);
    if (handle == NULL) {
        return NULL;
    }
    CadLog total = {0};
    for (int env_idx = 0; env_idx < handle->batch.env_count; env_idx++) {
        CadLog *log = &handle->batch.envs[env_idx].log;
        total.episode_return += log->episode_return;
        total.final_quality += log->final_quality;
        total.final_iou += log->final_iou;
        total.solved += log->solved;
        total.program_op_count += log->program_op_count;
        total.target_op_count += log->target_op_count;
        total.invalid_op_count += log->invalid_op_count;
        total.episode_count += log->episode_count;
        memset(log, 0, sizeof(*log));
    }
    float divisor = total.episode_count > 0.0f ? total.episode_count : 1.0f;
    return Py_BuildValue("{s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f}", "episode_count", total.episode_count, "episode_return",
                         total.episode_return / divisor, "final_quality", total.final_quality / divisor, "final_iou",
                         total.final_iou / divisor, "solved", total.solved / divisor, "program_op_count",
                         total.program_op_count / divisor, "target_op_count", total.target_op_count / divisor,
                         "invalid_op_count", total.invalid_op_count / divisor);
}

static PyMethodDef engine_methods[] = {
    {"create", py_create, METH_VARARGS, NULL},
    {"reset", py_reset, METH_VARARGS, NULL},
    {"step", py_step, METH_VARARGS, NULL},
    {"set_feature_range", py_set_feature_range, METH_VARARGS, NULL},
    {"set_target_drawing", py_set_target_drawing, METH_VARARGS, NULL},
    {"last_result", py_last_result, METH_VARARGS, NULL},
    {"target_program", py_target_program, METH_VARARGS, NULL},
    {"target_voxels", py_target_voxels, METH_VARARGS, NULL},
    {"program_voxels", py_program_voxels, METH_VARARGS, NULL},
    {"render_drawing", py_render_drawing, METH_VARARGS, NULL},
    {"pop_log", py_pop_log, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef engine_module = {
    .m_base = PyModuleDef_HEAD_INIT, .m_name = "_engine", .m_size = -1, .m_methods = engine_methods};

PyMODINIT_FUNC PyInit__engine(void) {
    PyObject *module = PyModule_Create(&engine_module);
    if (module == NULL) {
        return NULL;
    }
    int constants_ok = PyModule_AddIntConstant(module, "GRID_SIZE", GRID_SIZE) == 0 &&
                       PyModule_AddIntConstant(module, "ACTION_BINS", ACTION_BINS) == 0 &&
                       PyModule_AddIntConstant(module, "OBS_CHANNEL_COUNT", OBS_CHANNEL_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "DRAWING_CHANNEL_COUNT", DRAWING_CHANNEL_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "OBS_SCALAR_COUNT", OBS_SCALAR_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "ACTION_HEAD_COUNT", ACTION_HEAD_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "OP_KIND_COUNT", OP_KIND_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "SHAPE_KIND_COUNT", SHAPE_KIND_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "AXIS_COUNT", AXIS_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "MAX_PROGRAM_OPS", MAX_PROGRAM_OPS) == 0 &&
                       PyModule_AddIntConstant(module, "MAX_FEATURE_COUNT", MAX_FEATURE_COUNT) == 0 &&
                       PyModule_AddIntConstant(module, "OP_ADD", OP_ADD) == 0 &&
                       PyModule_AddIntConstant(module, "OP_CUT", OP_CUT) == 0 &&
                       PyModule_AddIntConstant(module, "OP_DONE", OP_DONE) == 0 &&
                       PyModule_AddIntConstant(module, "SHAPE_BOX", SHAPE_BOX) == 0 &&
                       PyModule_AddIntConstant(module, "SHAPE_CYLINDER", SHAPE_CYLINDER) == 0;
    if (!constants_ok) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
