"""Bridges between benchmark files (STEP, drawing views) and CADFlow's 32^3 voxel / 3-view drawing frame."""

import numpy as np

from cadflow.env import GRID_SIZE
from cadflow.export import voxels_to_drawing


PART_FILL_FRACTION = 0.75
RAY_JITTER = 1e-4
TESSELLATION_TOLERANCE_FRACTION = 1e-3
SILHOUETTE_FILL_THRESHOLD = 0.5
LINE_INK_THRESHOLD = 128


def mesh_to_voxels(vertices, triangles, voxel_size, origin):
    """Parity ray casting along x through every (y, z) voxel center; returns occupancy indexed [z, y, x]."""
    tri = vertices[triangles]
    voxels = np.zeros((GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=bool)
    centers_x = origin[0] + (np.arange(GRID_SIZE) + 0.5) * voxel_size
    for z_idx in range(GRID_SIZE):
        ray_z = origin[2] + (z_idx + 0.5) * voxel_size + RAY_JITTER * voxel_size
        for y_idx in range(GRID_SIZE):
            ray_y = origin[1] + (y_idx + 0.5) * voxel_size + 0.7 * RAY_JITTER * voxel_size
            hits_x = ray_triangle_hits(tri, ray_y, ray_z)
            voxels[z_idx, y_idx] = (hits_x[None, :] < centers_x[:, None]).sum(axis=1) % 2 == 1
    return voxels


def ray_triangle_hits(tri, ray_y, ray_z):
    # 2D barycentric test in the yz plane, then interpolate x
    ay, az = tri[:, 0, 1], tri[:, 0, 2]
    by, bz = tri[:, 1, 1], tri[:, 1, 2]
    cy, cz = tri[:, 2, 1], tri[:, 2, 2]
    det = (by - ay) * (cz - az) - (cy - ay) * (bz - az)
    nondegenerate = np.abs(det) > 1e-12
    safe_det = np.where(nondegenerate, det, 1.0)
    u = ((ray_y - ay) * (cz - az) - (cy - ay) * (ray_z - az)) / safe_det
    v = ((by - ay) * (ray_z - az) - (ray_y - ay) * (bz - az)) / safe_det
    inside = nondegenerate & (u >= 0) & (v >= 0) & (u + v <= 1)
    hit_x = tri[:, 0, 0] + u * (tri[:, 1, 0] - tri[:, 0, 0]) + v * (tri[:, 2, 0] - tri[:, 0, 0])
    return hit_x[inside]


def step_to_voxels(step_path, voxel_size_mm=None):
    """Voxelizes a STEP part; by default scaled so its longest side fills PART_FILL_FRACTION of the grid, centered."""
    import cadquery as cq

    shape = cq.importers.importStep(step_path).val()
    bbox = shape.BoundingBox()
    extent = np.array([bbox.xlen, bbox.ylen, bbox.zlen])
    if not np.all(np.isfinite(extent)) or extent.max() <= 0:
        raise ValueError(f"{step_path}: empty or degenerate bounding box")
    voxel_size_mm = voxel_size_mm or extent.max() / (PART_FILL_FRACTION * GRID_SIZE)
    if extent.max() / voxel_size_mm > GRID_SIZE:
        raise ValueError(f"{step_path}: part does not fit the grid at {voxel_size_mm} mm/voxel")
    center = np.array([bbox.center.x, bbox.center.y, bbox.center.z])
    origin = center - 0.5 * GRID_SIZE * voxel_size_mm
    vertices, triangles = shape.tessellate(TESSELLATION_TOLERANCE_FRACTION * extent.max())
    vertices = np.array([vertex.toTuple() for vertex in vertices])
    voxels = mesh_to_voxels(vertices, np.array(triangles), voxel_size_mm, origin)
    return voxels, voxel_size_mm, origin


def step_to_drawing(step_path, voxel_size_mm=None):
    voxels, voxel_size_mm, origin = step_to_voxels(step_path, voxel_size_mm)
    return voxels_to_drawing(voxels), voxel_size_mm, origin


def _fill_holes(mask):
    # background = pixels reachable from the border through non-mask pixels; bounded by pixel count
    outside = np.zeros_like(mask)
    outside[0, :], outside[-1, :], outside[:, 0], outside[:, -1] = ~mask[0, :], ~mask[-1, :], ~mask[:, 0], ~mask[:, -1]
    for _ in range(mask.size):
        grown = outside.copy()
        grown[1:, :] |= outside[:-1, :]
        grown[:-1, :] |= outside[1:, :]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= ~mask
        if (grown == outside).all():
            break
        outside = grown
    return ~outside


def _resample_view(ink, grid_extent_voxels):
    """Crops a view's ink to its bbox and resamples it onto grid_extent_voxels cells, centered in the grid."""
    rows, cols = np.nonzero(ink)
    crop = ink[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    silhouette = _fill_holes(crop)
    out_shape = [max(1, round(grid_extent_voxels[0])), max(1, round(grid_extent_voxels[1]))]
    row_edges = np.linspace(0, crop.shape[0], out_shape[0] + 1).astype(int)
    col_edges = np.linspace(0, crop.shape[1], out_shape[1] + 1).astype(int)
    grid_silhouette = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    grid_edges = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    row_offset, col_offset = (GRID_SIZE - out_shape[0]) // 2, (GRID_SIZE - out_shape[1]) // 2
    for out_row in range(out_shape[0]):
        for out_col in range(out_shape[1]):
            block = (
                slice(row_edges[out_row], max(row_edges[out_row + 1], row_edges[out_row] + 1)),
                slice(col_edges[out_col], max(col_edges[out_col + 1], col_edges[out_col] + 1)),
            )
            grid_silhouette[row_offset + out_row, col_offset + out_col] = (
                silhouette[block].mean() >= SILHOUETTE_FILL_THRESHOLD
            )
            grid_edges[row_offset + out_row, col_offset + out_col] = crop[block].any()
    return grid_silhouette, grid_edges & grid_silhouette


def drawing_from_view_images(top, front, side):
    """Grayscale view crops of one drawing at a shared scale (dark ink on white) to CADFlow's drawing.

    Assumes third-angle views with title block, dimensions and text already removed: top seen from +z
    (x right, y up the page), front from -y (x right, z up), right side from +x (y right, z up).
    Hidden (dashed) lines are not separated yet, so hidden-edge channels stay empty.
    Returns the drawing and drawing pixels per voxel; mm per voxel needs the drawing's scale or a dimension.
    """
    views = [np.asarray(image) < LINE_INK_THRESHOLD for image in (top, front, side)]
    views[0] = views[0][::-1]  # engine top view has row = +y, drawings put +y up
    extents_px = (
        [np.ptp(np.nonzero(view)[0]) + 1 for view in views],
        [np.ptp(np.nonzero(view)[1]) + 1 for view in views],
    )
    longest_px = max(max(extents_px[0]), max(extents_px[1]))
    voxels_per_px = PART_FILL_FRACTION * GRID_SIZE / longest_px
    drawing = np.zeros((9, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    for view_idx, ink in enumerate(views):
        grid_extent = (extents_px[0][view_idx] * voxels_per_px, extents_px[1][view_idx] * voxels_per_px)
        silhouette, edges = _resample_view(ink, grid_extent)
        drawing[3 * view_idx] = silhouette
        drawing[3 * view_idx + 1] = edges
    return drawing, 1.0 / voxels_per_px
