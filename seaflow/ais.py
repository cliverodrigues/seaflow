"""AIS (MarineCadastre CSV format) to SeaFlow replay scenarios, and validated scenario loading."""

import argparse
import csv
import datetime
import math
import os

import numpy as np

from seaflow.env import DT_SECONDS, MAX_SHIPS_PER_ENV


EARTH_RADIUS_M = 6_371_000.0
KNOTS_TO_MPS = 0.514444
SOG_NOT_AVAILABLE_KNOTS = 102.3
COG_NOT_AVAILABLE_DEG = 360.0
MAX_INTERPOLATION_GAP_S = 180.0
MIN_EGO_MEAN_SPEED_MPS = 1.0
MAX_SHIP_LENGTH_M = 600.0
MAX_SHIP_SPEED_MPS = 36.0
SCENARIO_KEYS = ("x_m", "y_m", "heading_rad", "speed_mps", "valid", "length_m", "ego_idx", "world_size_m", "dt_s")


def parse_ais_rows(csv_path, start_time, duration_s, center_lat, center_lon, world_size_m):
    """Yields (mmsi, t_s, x_m, y_m, sog_mps, cog_deg, length_m) for valid reports in the window plus one gap each side."""
    cos_lat = math.cos(math.radians(center_lat))
    half_world_m = 0.5 * world_size_m
    with open(csv_path, newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            try:
                timestamp = datetime.datetime.fromisoformat(row["BaseDateTime"])
                lat, lon = float(row["LAT"]), float(row["LON"])
                sog_knots, cog_deg = float(row["SOG"]), float(row["COG"])
                length_m = float(row["Length"]) if row.get("Length") else math.nan
                mmsi = int(row["MMSI"])
            except (KeyError, ValueError):
                continue
            t_s = (timestamp - start_time).total_seconds()
            usable = (
                -MAX_INTERPOLATION_GAP_S <= t_s <= duration_s + MAX_INTERPOLATION_GAP_S
                and -90.0 <= lat <= 90.0
                and -180.0 <= lon <= 180.0
                and 0.0 <= sog_knots < SOG_NOT_AVAILABLE_KNOTS
                and 0.0 <= cog_deg < COG_NOT_AVAILABLE_DEG
                and 0.0 < length_m <= MAX_SHIP_LENGTH_M
            )
            if not usable:
                continue
            x_m = EARTH_RADIUS_M * cos_lat * math.radians(lon - center_lon) + half_world_m
            y_m = EARTH_RADIUS_M * math.radians(lat - center_lat) + half_world_m
            if 0.0 <= x_m <= world_size_m and 0.0 <= y_m <= world_size_m:
                yield mmsi, t_s, x_m, y_m, sog_knots * KNOTS_TO_MPS, cog_deg, length_m


def resample_track(reports, step_count, dt_s):
    """Linear interpolation onto t = k * dt; samples farther than MAX_INTERPOLATION_GAP_S from a report stay invalid."""
    reports = sorted(reports)
    times = np.array([report[0] for report in reports])
    unique_mask = np.concatenate([[True], np.diff(times) > 0])
    times = times[unique_mask]
    values = np.array([report[1:] for report in reports])[unique_mask]
    grid_s = np.arange(step_count) * dt_s
    upper = np.searchsorted(times, grid_s)
    lower = np.clip(upper - 1, 0, len(times) - 1)
    upper = np.clip(upper, 0, len(times) - 1)
    bracketed = (
        (times[lower] <= grid_s) & (times[upper] >= grid_s) & (times[upper] - times[lower] <= MAX_INTERPOLATION_GAP_S)
    )
    span = np.where(times[upper] > times[lower], times[upper] - times[lower], 1.0)
    weight = np.clip((grid_s - times[lower]) / span, 0.0, 1.0)
    x_m = values[lower, 0] * (1 - weight) + values[upper, 0] * weight
    y_m = values[lower, 1] * (1 - weight) + values[upper, 1] * weight
    speed_mps = values[lower, 2] * (1 - weight) + values[upper, 2] * weight
    # COG is compass (clockwise from north); SeaFlow heading is counterclockwise from east
    cog_lower, cog_upper = np.radians(values[lower, 3]), np.radians(values[upper, 3])
    east = np.sin(cog_lower) * (1 - weight) + np.sin(cog_upper) * weight
    north = np.cos(cog_lower) * (1 - weight) + np.cos(cog_upper) * weight
    heading_rad = np.arctan2(north, east)
    return x_m, y_m, heading_rad, speed_mps, bracketed


def choose_ego(x_m, y_m, valid, speed_mps):
    """The fully observed, moving vessel with the closest approach to any other vessel."""
    best_idx, best_distance_m = None, math.inf
    for ship_idx in range(valid.shape[0]):
        if not valid[ship_idx].all() or speed_mps[ship_idx].mean() < MIN_EGO_MEAN_SPEED_MPS:
            continue
        both_valid = valid & valid[ship_idx]
        distance_m = np.hypot(x_m - x_m[ship_idx], y_m - y_m[ship_idx])
        distance_m[ship_idx] = math.inf
        closest_m = np.where(both_valid, distance_m, math.inf).min()
        if closest_m < best_distance_m:
            best_idx, best_distance_m = ship_idx, closest_m
    return best_idx


def build_scenario(csv_path, start_time, duration_s, center_lat, center_lon, world_size_m, dt_s=DT_SECONDS):
    tracks = {}
    lengths = {}
    for mmsi, t_s, x_m, y_m, speed_mps, cog_deg, length_m in parse_ais_rows(
        csv_path, start_time, duration_s, center_lat, center_lon, world_size_m
    ):
        tracks.setdefault(mmsi, []).append((t_s, x_m, y_m, speed_mps, cog_deg))
        lengths[mmsi] = length_m
    step_count = int(duration_s // dt_s) + 1
    resampled = {
        mmsi: resample_track(reports, step_count, dt_s) for mmsi, reports in tracks.items() if len(reports) >= 2
    }
    kept = [mmsi for mmsi, track in sorted(resampled.items()) if track[4].any()][:MAX_SHIPS_PER_ENV]
    if len(kept) < 2:
        raise ValueError(f"{csv_path}: fewer than two vessels with usable tracks in the window")
    stacked = [np.stack([resampled[mmsi][field_idx] for mmsi in kept]) for field_idx in range(5)]
    x_m, y_m, heading_rad, speed_mps, valid = stacked
    ego_idx = choose_ego(x_m, y_m, valid, speed_mps)
    if ego_idx is None:
        raise ValueError(f"{csv_path}: no moving vessel is observed for the whole window")
    scenario = {
        "x_m": np.where(valid, x_m, 0.0).astype(np.float32),
        "y_m": np.where(valid, y_m, 0.0).astype(np.float32),
        "heading_rad": np.where(valid, heading_rad, 0.0).astype(np.float32),
        "speed_mps": np.where(valid, speed_mps, 0.0).astype(np.float32),
        "valid": valid.astype(np.uint8),
        "length_m": np.array([lengths[mmsi] for mmsi in kept], dtype=np.float32),
        "ego_idx": np.int32(ego_idx),
        "world_size_m": np.float32(world_size_m),
        "dt_s": np.float32(dt_s),
    }
    validate_scenario(scenario)
    return scenario


def validate_scenario(scenario):
    """Rejects anything the engine would refuse, with a readable reason; scenario files are untrusted."""
    missing = [key for key in SCENARIO_KEYS if key not in scenario]
    if missing:
        raise ValueError(f"scenario missing keys {missing}")
    valid = np.asarray(scenario["valid"])
    ship_count, step_count = valid.shape
    if not 2 <= ship_count <= MAX_SHIPS_PER_ENV or step_count < 2:
        raise ValueError(f"scenario has {ship_count} ships and {step_count} steps")
    if float(scenario["dt_s"]) != DT_SECONDS:
        raise ValueError(f"scenario dt {float(scenario['dt_s'])} s != engine dt {DT_SECONDS} s")
    world_size_m = float(scenario["world_size_m"])
    for key in ("x_m", "y_m", "heading_rad", "speed_mps"):
        array = np.asarray(scenario[key])
        if array.shape != valid.shape or not np.isfinite(array[valid > 0]).all():
            raise ValueError(f"scenario {key} has shape {array.shape} or non-finite valid samples")
    inside = (
        (scenario["x_m"] >= 0)
        & (scenario["y_m"] >= 0)
        & (scenario["x_m"] <= world_size_m)
        & (scenario["y_m"] <= world_size_m)
    )
    speeds_ok = (scenario["speed_mps"] >= 0) & (scenario["speed_mps"] <= MAX_SHIP_SPEED_MPS)
    if not (inside & speeds_ok)[valid > 0].all() or not np.isin(valid, (0, 1)).all():
        raise ValueError("scenario has valid samples outside the world, impossible speeds, or non-binary valid flags")
    lengths = np.asarray(scenario["length_m"])
    if lengths.shape != (ship_count,) or not ((lengths > 0) & (lengths <= MAX_SHIP_LENGTH_M)).all():
        raise ValueError("scenario length_m must be [ships] in (0, MAX_SHIP_LENGTH_M]")
    ego_idx = int(scenario["ego_idx"])
    if not 0 <= ego_idx < ship_count or not valid[ego_idx].all():
        raise ValueError("scenario ego_idx out of range or ego not observed for the whole scenario")


def load_scenario(path):
    with np.load(path) as archive:
        scenario = {key: archive[key] for key in archive.files}
    validate_scenario(scenario)
    return scenario


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert a MarineCadastre AIS CSV window into a SeaFlow scenario")
    parser.add_argument("csv_path")
    parser.add_argument("output_path")
    parser.add_argument("--start", required=True, help="ISO time, e.g. 2023-01-01T08:00:00")
    parser.add_argument("--duration-s", type=float, default=1800.0)
    parser.add_argument("--center-lat", type=float, required=True)
    parser.add_argument("--center-lon", type=float, required=True)
    parser.add_argument("--world-size-m", type=float, default=16000.0)
    args = parser.parse_args(argv)
    scenario = build_scenario(
        args.csv_path,
        datetime.datetime.fromisoformat(args.start),
        args.duration_s,
        args.center_lat,
        args.center_lon,
        args.world_size_m,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    np.savez_compressed(args.output_path, **scenario)
    print(
        f"wrote {args.output_path}: {scenario['valid'].shape[0]} ships, {scenario['valid'].shape[1]} steps, ego {int(scenario['ego_idx'])}"
    )


if __name__ == "__main__":
    main()
