"""Resume Go1 actuator DR and compare against the original run at the same budget."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import torch
import yaml

from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum import StandingCurriculumCfg


REPO = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
TASK = "Unitree-Go1-Velocity-PD-Standing-Curriculum"
EXPERIMENT = "go1_rough_pd_standing_dr_comparison"
FLAT_CASES = ("stand", "forward_03", "forward_06", "forward_10", "backward_03", "backward_06",
              "lateral", "lateral_right", "turn", "turn_right", "forward_turn", "move_stop_move")
TERRAIN_CASES = ("forward_03", "forward_06", "backward_03")


def run_logged(script, args, log):
    command = [sys.executable, str(SCRIPTS / script), *args]
    with log.open("x") as stream:
        print(shlex.join(command), file=stream, flush=True)
        print(f"Starting {log.stem}; log: {log}", flush=True)
        subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True)


def write_manifest(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def prepare_checkpoint(args):
    source = args.checkpoint
    trained = torch.load(source, map_location="cpu", weights_only=True)
    iteration = trained["iter"]
    schedule = trained["training_curriculum"]["schedule"]
    if iteration < 250 or schedule["version"] != 1 or schedule["progress"] != 0. or schedule["speed_index"] != 0:
        raise ValueError("Expected a warm 1.0 m/s Go1 standing checkpoint without actuator DR")
    required = ("optimizer_state_dict", "estimator_optimizer_state_dict", "tot_timesteps")
    if any(key not in trained for key in required):
        raise ValueError("Continuation requires both optimizers and the saved training counters")

    reference_iteration = iteration + args.iterations
    reference = source.with_name(f"model_{reference_iteration}.pt")
    if not reference.is_file():
        raise FileNotFoundError(f"Original run has no checkpoint at {reference_iteration}: {reference}")
    original = torch.load(reference, map_location="cpu", weights_only=True)
    original_schedule = original["training_curriculum"]["schedule"]
    if (original["iter"] != reference_iteration or original_schedule["progress"] != 0.
            or original_schedule["speed_index"] != 0):
        raise ValueError("Expected the original PD reference at the same iteration and speed cap")
    with (source.parent / "params" / "agent.yaml").open() as stream:
        rollout_steps = int(yaml.load(stream, Loader=yaml.BaseLoader)["num_steps_per_env"])
    with (source.parent / "params" / "env.yaml").open() as stream:
        source_config = yaml.load(stream, Loader=yaml.BaseLoader)
    source_num_envs = int(source_config["scene"]["num_envs"])
    expected_samples = args.num_envs * rollout_steps * args.iterations
    if args.num_envs != source_num_envs or original["tot_timesteps"] - trained["tot_timesteps"] != expected_samples:
        raise ValueError(f"Budget does not match the original {source_num_envs}-environment run")
    if args.seed != int(source_config["seed"]):
        raise ValueError(f"Expected the original run's environment seed {source_config['seed']}")
    # The warm policy can enter the mild range immediately. Approaching the later
    # caps still requires two passing windows on anchor and randomized episodes.
    milestones = tuple(iteration + offset for offset in (-250, 375, 875, 1500))
    policy_dt = float(source_config["sim"]["dt"]) * int(source_config["decimation"])
    episode_steps = math.ceil(float(source_config["episode_length_s"]) / policy_dt)
    turnover = math.ceil(episode_steps / rollout_steps)
    latest_offset = args.iterations - args.min_full_dr_iterations - turnover - args.check_interval
    latest = iteration + (latest_offset // args.check_interval) * args.check_interval
    if latest < milestones[-1]:
        raise ValueError("The chosen continuation budget cannot cover the ramp and the required full-DR tail")
    config = dict(
        schedule["config"], iterations=milestones, check_interval=args.check_interval, min_standing_heading_ok=0.,
        enable_speed_curriculum=False, latest_full_dr_iteration=latest,
    )
    config = asdict(StandingCurriculumCfg(**config))
    trained["training_curriculum"]["schedule"] = dict(
        schedule, config=config, progress=.10, last_check=iteration, passing=0, failing=0, full_since=None,
    )
    metrics = trained["training_curriculum"]["metrics"]
    trained["training_curriculum"]["metrics"] = {k: [[0.] * len(row) for row in rows] for k, rows in metrics.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    resume = args.output / "resume_dr.pt"
    torch.save(trained, resume)
    metadata = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_iter": iteration,
        "source_timesteps": trained["tot_timesteps"],
        "reference_type": "original_uninterrupted_pd",
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "reference_iter": original["iter"],
        "reference_timesteps": original["tot_timesteps"],
        "initial_ppo_lr": trained["optimizer_state_dict"]["param_groups"][0]["lr"],
        "initial_estimator_lr": trained["estimator_optimizer_state_dict"]["param_groups"][0]["lr"],
        "standing_curriculum": config,
        "starting_dr_progress": .10,
        "min_full_dr_iterations": args.min_full_dr_iterations,
        "episode_turnover_iterations": turnover,
        "resume_checkpoints": {"dr": str(resume)},
    }
    return resume, reference, metadata


def train(checkpoint, metadata, args):
    name_suffix = f"{args.output.name}_dr"
    overrides = [
        f"env.standing_curriculum.{key}={json.dumps(value, separators=(',', ':'))}"
        for key, value in metadata["standing_curriculum"].items()
    ]
    run_logged("train.py", [
        "--headless", "--task", TASK, "--num_envs", str(args.num_envs), "--seed", str(args.seed),
        "--max_iterations", str(args.iterations), "--logger", "tensorboard", "--run_name", name_suffix,
        "--resume", "--checkpoint", str(checkpoint),
        f"agent.experiment_name={EXPERIMENT}", "env.dynamics_profile=curriculum", *overrides,
    ], args.output / "train_dr.log")
    experiment_root = REPO / "logs" / "himloco_rsl_rl" / EXPERIMENT
    run_dir, = experiment_root.glob(f"*_{name_suffix}")
    final_path = run_dir / f"model_{metadata['source_iter'] + args.iterations}.pt"
    saved = torch.load(final_path, map_location="cpu", weights_only=True)
    if saved["iter"] != metadata["reference_iter"] or saved["tot_timesteps"] != metadata["reference_timesteps"]:
        raise ValueError(f"Continuation budget does not match the reference: {final_path}")
    schedule = saved["training_curriculum"]["schedule"]
    if schedule["progress"] != 1. or schedule["full_since"] is None:
        raise ValueError("Continuation finished before reaching full actuator DR")
    full_updates = saved["iter"] - schedule["full_since"] - metadata["episode_turnover_iterations"]
    if full_updates < metadata["min_full_dr_iterations"]:
        raise ValueError(f"Only {full_updates} updates after all episodes could resample full actuator DR")
    turnover_iteration = schedule["full_since"] + metadata["episode_turnover_iterations"]
    full_windows = []
    with (run_dir / "metrics.jsonl").open() as stream:
        for line in stream:
            if '"Dynamics/active_delay_20ms_fraction"' in line:
                row = json.loads(line)
                if row["trainer/iteration"] > turnover_iteration:
                    full_windows.append(row)
    delay_keys = [f"Dynamics/active_delay_{ms}ms_fraction" for ms in (0, 10, 15, 20)]
    if (not full_windows or len(full_windows) < full_updates // args.check_interval
            or any(min(row[key] for key in delay_keys) <= 0. or row["Dynamics/active_delay_5ms_fraction"] != 0.
                   for row in full_windows)):
        raise ValueError("The measured delay histogram does not confirm full actuator DR")
    metadata["full_dr_training"] = {
        "full_since": schedule["full_since"],
        "updates_after_turnover": full_updates,
        "validated_delay_windows": len(full_windows),
        "minimum_observed_delay_fractions": {key: min(row[key] for row in full_windows) for key in delay_keys},
        "last_measured": {key: value for key, value in full_windows[-1].items() if key.startswith("Dynamics/")},
    }
    return final_path


def replay(checkpoints, args):
    start = ["--headless", "--deployment-start", "--seed", str(args.seed), "--baseline", str(args.checkpoint),
             "--candidate", "pd", str(checkpoints["pd"]), "--candidate", "dr", str(checkpoints["dr"])]
    profiles = [("plane_pd", []), ("plane_delay20", ["--action-delay-ms", "20"])]
    if not args.quick_eval:
        profiles += [("plane_delay15", ["--action-delay-ms", "15"]),
                     ("plane_aligned", ["--dynamics", "aligned-nominal"])]
    for name, profile in profiles:
        run_logged("compare_standing_policies.py",
                   [*start, "--replicas", "6", "--extended", "--cases", *FLAT_CASES,
                    *profile, "--output", str(args.output / name)], args.output / f"{name}.log")
    terrain_profiles = [("terrain_pd", [])]
    if not args.quick_eval:
        terrain_profiles.append(("terrain_delay20", ["--action-delay-ms", "20"]))
    for name, profile in terrain_profiles:
        run_logged("compare_standing_policies.py",
                   [*start, "--terrain", "rough", "--rough-levels", "2", "4", "6",
                    "--cases", *TERRAIN_CASES, *profile, "--output", str(args.output / name)],
                   args.output / f"{name}.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=4500,
                        help="Additional DR iterations. The original run must contain a checkpoint at the end.")
    parser.add_argument("--min-full-dr-iterations", type=int, default=2000,
                        help="Minimum full-range updates after all active episodes could resample.")
    parser.add_argument("--check-interval", type=int, default=125)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--quick-eval", action="store_true", help="Skip the additional fixed dynamics replays.")
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.min_full_dr_iterations, args.check_interval) <= 0:
        parser.error("Environment count, training budgets and check interval must be positive")
    args.checkpoint, args.output = args.checkpoint.resolve(strict=True), args.output.resolve()
    resume, reference, metadata = prepare_checkpoint(args)
    metadata.update(num_envs=args.num_envs, additional_iterations=args.iterations,
                    seed=args.seed, checkpoints={"pd": str(reference)})
    manifest = args.output / "experiment.json"
    write_manifest(manifest, metadata)
    checkpoints = {"dr": train(resume, metadata, args), "pd": reference}
    metadata["checkpoints"]["dr"] = str(checkpoints["dr"])
    write_manifest(manifest, metadata)
    replay(checkpoints, args)
    run_logged("summarize_standing_dr_comparison.py", [str(args.output)], args.output / "summary.log")
    print(f"Comparison complete: {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
