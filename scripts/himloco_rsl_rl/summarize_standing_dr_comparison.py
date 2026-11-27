"""Summarize locomotion and actual sampled delays from a paired Go1 run."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch


TERRAIN_NAMES = ("plane", "rough", "slope", "stairs_down", "stairs_up")
CONTRACT = Path(__file__).resolve().parents[2] / "go1_lab_deploy" / "deployment_contract.json"


def training_summary(path, starting_iteration):
    state = torch.load(path, weights_only=True, map_location="cpu")
    rows = []
    with (path.parent / "metrics.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if starting_iteration < row["trainer/iteration"] <= state["iter"]:
                rows.append(row)
    if len(rows) != state["iter"] - starting_iteration:
        raise ValueError(f"Incomplete training metrics between {starting_iteration} and {state['iter']}: {path}")
    keys = (
        "Loss/learning_rate", "Policy/mean_noise_std", "Train/mean_episode_length",
        "Metrics/base_velocity/moving_error_vel_xy", "Metrics/base_velocity/moving_error_vel_yaw",
        "Episode_Termination/base_contact", "Curriculum/terrain_levels", "Episode_Reward/joint_acc",
    )
    windows = [
        {key: value for key, value in row.items()
         if key == "trainer/iteration" or key.startswith(("Curriculum/", "Dynamics/"))}
        for row in rows if "Curriculum/dr_progress" in row
    ]
    return {
        "completed_iterations": len(rows),
        "mean_last_100": {key: mean(row[key] for row in rows[-100:]) for key in keys if key in rows[-1]},
        "final_lr": rows[-1]["Loss/learning_rate"],
        "final_iteration": state["iter"],
        "final_dr_progress": state["training_curriculum"]["schedule"]["progress"],
        "total_timesteps": state["tot_timesteps"],
        "windows": windows,
    }


def valid_window(trace, ids, low, high):
    return ((trace["time"][:, None] > low) & (trace["time"][:, None] <= high)
            & trace["valid"][:, ids])


def locomotion(trace, ids):
    mask = valid_window(trace, ids, 4., 12.)
    if not mask.any():
        return None
    vx, vy, vz = trace["velocity"][:, ids].unbind(-1)
    command = trace["command"][:, ids]
    xy = trace["velocity"][:, ids, :2]
    x, y, z, w = trace["quat"][:, ids].unbind(-1)
    roll = torch.atan2(2. * (w * x + y * z), 1. - 2. * (x.square() + y.square())).rad2deg()
    yaw = torch.atan2(2. * (w * z + x * y), 1. - 2. * (y.square() + z.square()))

    def oscillation(value):
        per_robot = (value * mask).sum(0) / mask.sum(0).clamp_min(1)
        return float((value - per_robot)[mask].square().mean().sqrt())

    forward = command[..., 0]
    straight = mask & (forward.abs() > .15) & (command[..., 1:] == 0.).all(-1)
    sample_idx = torch.searchsorted(trace["time"], trace["time"].new_tensor([2., 12.]))
    complete = trace["valid"][sample_idx[0]:sample_idx[1] + 1, ids].all(0)
    yaw_delta = yaw[sample_idx[1], complete] - yaw[sample_idx[0], complete]
    return {
        "vx_m_s": float(vx[mask].mean()),
        "xy_rmse_m_s": float((xy - command[..., :2])[mask].square().sum(-1).mean().sqrt()),
        "wz_rad_s": float(trace["omega"][:, ids, 2][mask].mean()),
        "roll_oscillation_rms_deg": oscillation(roll),
        "lateral_speed_oscillation_rms_m_s": oscillation(vy),
        "forward_speed_oscillation_rms_m_s": oscillation(vx),
        "vertical_speed_abs_p95_m_s": float(vz[mask].abs().quantile(.95)),
        "heading_change_10s_abs_median_deg": (
            float(torch.atan2(yaw_delta.sin(), yaw_delta.cos()).rad2deg().abs().quantile(.5)) if len(yaw_delta) else None),
        "under_half_command_fraction": (
            float((vx[straight] * forward[straight].sign() < .5 * forward[straight].abs()).float().mean())
            if straight.any() else None),
        "height_m": float(trace["position"][:, ids, 2][mask].mean()),
        "rear_knee_origin_z_p05_m": float(trace["knee_z"][:, ids, 2:][mask].flatten().quantile(.05)),
        "leg_contact_fraction": float((trace["leg_force"][:, ids][mask] > 1.).any(-1).float().mean()),
    }


def support(trace, ids, weight, low, high):
    # Average normal loads over five 50 Hz samples and discard windows cut by a reset.
    valid = valid_window(trace, ids, low, high).unfold(0, 5, 1).all(-1)
    load = trace["foot_load_z"][:, ids].unfold(0, 5, 1).mean(-1)[valid]
    if not len(load):
        return None
    return {"four_feet_fraction": float((load >= .10 * weight).all(-1).float().mean()),
            "mean_foot_load_N": load.mean(0).tolist()}


def terrain_scores(trace, ids, case, metadata, unsafe):
    valid = trace["valid"][:, ids]
    failed = trace["failed"][:, ids]
    origins = torch.tensor(metadata["tile_origins"])[ids]
    xy = trace["position"][:, ids, :2] - origins[:, :2]
    in_lane = valid & ~((xy[..., 1].abs() > 1.) | failed).cummax(0).values
    sign = -1. if case.startswith("backward") else 1.
    reached = in_lane & (sign * xy[..., 0] >= 3.80)
    families = torch.tensor(metadata["terrain_family_by_column"])[metadata["terrain_atlas"][case]["columns"]]
    result = {}
    for i, name in enumerate(TERRAIN_NAMES):
        selected = families == i
        if selected.any():
            result[name] = {
                "trials": int(selected.sum()),
                "passed": int(reached.any(0)[selected].sum()),
                "passed_without_target_violation": int((reached & ~unsafe.cummax(0).values).any(0)[selected].sum()),
                "any_target_violation": int(unsafe.any(0)[selected].sum()),
                "terminated": int(failed.any(0)[selected].sum()),
            }
    return result


def replay_summary(directory, hashes, limits):
    metadata = json.loads((directory / "results.json").read_text())
    assert len(set(metadata["initial_state_sha256"].values())) == 1
    assert metadata["checkpoint_sha256"] == hashes
    traces = torch.load(directory / "trace.pt", map_location="cpu", weights_only=True, mmap=True)
    reports = {}
    for name, trace in traces.items():
        model = {}
        for i, case in enumerate(metadata["cases"]):
            ids = slice(i, None, len(metadata["cases"]))
            valid = trace["valid"][:, ids]
            q = trace["policy_target"][:, ids]
            margin = torch.minimum(q - limits[:, 0], limits[:, 1] - q)
            unsafe = (margin < 0.).any(-1) & valid
            trial = dict(
                trials=valid.shape[1],
                terminated=int(trace["failed"][:, ids].any(0).sum()),
                runs_with_target_violation=int(unsafe.any(0).sum()),
                min_target_margin_rad=float(margin[valid].min()),
            )
            if metadata["terrain"] == "rough":
                trial["terrain"] = terrain_scores(trace, ids, case, metadata, unsafe)
            elif case in ("stand", "move_stop_move"):
                bounds = (2., 20.) if case == "stand" else (8., 10.)
                trial["support"] = support(trace, ids, metadata["body_weight_N"], *bounds)
            else:
                trial["cruise"] = locomotion(trace, ids)
            model[case] = trial
        reports[name] = model
    return {
        "delay_only_ms": metadata.get("action_delay_only_ms"),
        "fixed_dynamics": metadata.get("nominal_dynamics"),
        "terrain": metadata["terrain"],
        "policies": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    manifest = json.loads((directory / "experiment.json").read_text())
    checkpoints = {name: Path(path) for name, path in manifest["checkpoints"].items()}
    assert set(checkpoints) == {"pd", "dr"}
    hashes = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in checkpoints.items()}
    hashes["baseline"] = manifest["source_sha256"]
    limits = torch.tensor(json.loads(CONTRACT.read_text())["deployment_joint_limits_rad"])
    torch.set_num_threads(2)
    result = {
        "reference_type": manifest.get("reference_type", "restarted_short_pd_pilot"),
        "full_dr_training": manifest.get("full_dr_training"),
        "training": {name: training_summary(path, manifest["source_iter"]) for name, path in checkpoints.items()},
        "evaluations": {
            folder.name: replay_summary(folder, hashes, limits)
            for folder in sorted(directory.iterdir()) if (folder / "trace.pt").is_file()
        },
    }
    (directory / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
