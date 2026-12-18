import numpy as np

from cadflow import _engine
from cadflow.env import ACTION_BINS, GRID_SIZE, OP_ADD, SHAPE_BOX


VOXELS_PER_BIN = GRID_SIZE // ACTION_BINS
AXIS_DIRECTIONS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def program_voxels(program):
    rows = np.frombuffer(_engine.program_voxels(list(program)), dtype=np.uint32).reshape(GRID_SIZE, GRID_SIZE)
    return ((rows[:, :, None] >> np.arange(GRID_SIZE, dtype=np.uint32)) & 1).astype(bool)  # [z, y, x]


def voxels_to_drawing(voxels_zyx):
    if voxels_zyx.shape != (GRID_SIZE, GRID_SIZE, GRID_SIZE):
        raise ValueError(f"voxels must be {GRID_SIZE}^3, got {voxels_zyx.shape}")
    bit_weights = np.left_shift(np.uint32(1), np.arange(GRID_SIZE, dtype=np.uint32))
    rows = (voxels_zyx.astype(np.uint32) * bit_weights).sum(axis=-1, dtype=np.uint64).astype(np.uint32)
    drawing = np.frombuffer(_engine.render_drawing(rows.tobytes()), dtype=np.uint8)
    return drawing.reshape(-1, GRID_SIZE, GRID_SIZE).copy()


def voxel_iou(a, b):
    union_count = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union_count) if union_count else 0.0


def op_to_solid(op, voxel_size_mm):
    import cadquery as cq

    _, shape, axis, *interval_bins = op
    lo_mm = [interval_bins[2 * idx] * VOXELS_PER_BIN * voxel_size_mm for idx in range(3)]
    end_mm = [(interval_bins[2 * idx + 1] + 1) * VOXELS_PER_BIN * voxel_size_mm for idx in range(3)]
    size_mm = [end_mm[idx] - lo_mm[idx] for idx in range(3)]
    if shape == SHAPE_BOX:
        return cq.Solid.makeBox(*size_mm, pnt=cq.Vector(*lo_mm))
    cross_u, cross_v = (axis + 1) % 3, (axis + 2) % 3
    radius_mm = 0.5 * min(size_mm[cross_u], size_mm[cross_v])
    base_mm = [0.5 * (lo_mm[idx] + end_mm[idx]) for idx in range(3)]
    base_mm[axis] = lo_mm[axis]
    return cq.Solid.makeCylinder(
        radius_mm, size_mm[axis], pnt=cq.Vector(*base_mm), dir=cq.Vector(*AXIS_DIRECTIONS[axis])
    )


def program_to_shape(program, voxel_size_mm):
    """Exact B-rep of a CADFlow program: the same CSG tree the policy built, at real scale."""
    shape = None
    for op in program:
        solid = op_to_solid(op, voxel_size_mm)
        if op[0] == OP_ADD:
            shape = solid if shape is None else shape.fuse(solid)
        elif shape is not None:
            shape = shape.cut(solid)
    if shape is None:
        raise ValueError("program builds no material")
    return shape.clean()


def export_step(program, path, voxel_size_mm=1.0):
    """Writes STEP, then re-imports it: validity is judged on the file, as the benchmark does."""
    import cadquery as cq

    shape = program_to_shape(program, voxel_size_mm)
    cq.exporters.export(cq.Workplane().add(shape), path, exportType="STEP")
    imported = cq.importers.importStep(path).val()
    return {"valid": bool(imported.isValid()), "solid_count": len(imported.Solids()), "volume_mm3": imported.Volume()}


def program_to_cadquery_script(program, voxel_size_mm=1.0):
    """Standalone CadQuery source with the feature tree intact, so an LLM or a person can edit it."""
    lines = ["import cadquery as cq", "", "part = None"]
    for op in program:
        lo_mm = [op[3 + 2 * idx] * VOXELS_PER_BIN * voxel_size_mm for idx in range(3)]
        end_mm = [(op[4 + 2 * idx] + 1) * VOXELS_PER_BIN * voxel_size_mm for idx in range(3)]
        size_mm = [end_mm[idx] - lo_mm[idx] for idx in range(3)]
        if op[1] == SHAPE_BOX:
            solid = f"cq.Solid.makeBox({size_mm[0]:g}, {size_mm[1]:g}, {size_mm[2]:g}, pnt=cq.Vector({lo_mm[0]:g}, {lo_mm[1]:g}, {lo_mm[2]:g}))"
        else:
            axis = op[2]
            radius_mm = 0.5 * min(size_mm[(axis + 1) % 3], size_mm[(axis + 2) % 3])
            base_mm = [0.5 * (lo_mm[idx] + end_mm[idx]) for idx in range(3)]
            base_mm[axis] = lo_mm[axis]
            solid = (
                f"cq.Solid.makeCylinder({radius_mm:g}, {size_mm[axis]:g}, pnt=cq.Vector({base_mm[0]:g}, {base_mm[1]:g}, "
                f"{base_mm[2]:g}), dir=cq.Vector{AXIS_DIRECTIONS[axis]})"
            )
        if op[0] == OP_ADD:
            lines.append(f"feature = {solid}")
            lines.append("part = feature if part is None else part.fuse(feature)")
        else:
            lines.append(f"part = part.cut({solid}) if part is not None else None")
    lines.append("result = cq.Workplane().add(part.clean())")
    return "\n".join(lines) + "\n"
