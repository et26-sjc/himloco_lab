"""PhysX checks for the standing task with its real training mass/COM randomization."""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
app = AppLauncher(headless=True, device="cuda:0")

import gymnasium as gym
import torch
import warp as wp

from himloco_lab.rsl_rl import HimlocoVecEnvWrapper
from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum_commands import PLANE, STAIRS_DOWN
from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum_env_cfg import Go1PDStandingCurriculumEnvCfg


TASK = "Unitree-Go1-Velocity-PD-Standing-Curriculum"


def check_reset(env, *, full):
    base = env.unwrapped
    robot = base.scene["robot"]
    state = base.standing_measurements
    base.training_curriculum.progress = float(full)
    observations, critic = env.reset()
    assert observations.shape == (env.num_envs, 270) and critic.shape == (env.num_envs, 238)
    assert state.command.effective_standing.all()
    action_term = state.action
    queue = action_term.target_delay
    q0 = robot.data.default_joint_pos.torch
    torch.testing.assert_close(queue._history, q0.expand_as(queue._history))
    torch.testing.assert_close(action_term.processed_actions, q0)
    assert observations[:, 33:45].count_nonzero() == observations[:, 45:].count_nonzero() == 0
    assert base.action_manager.action.count_nonzero() == 0
    assert torch.equal(queue.lags, base.action_lags)
    anchor = base.pd_anchor.clone()
    assert not queue.lags[anchor].any()
    motor = robot.actuators["base_legs"]
    torch.testing.assert_close(motor.stiffness[anchor], torch.full_like(motor.stiffness[anchor], 40.))
    torch.testing.assert_close(motor.damping[anchor], torch.ones_like(motor.damping[anchor]))
    friction = wp.to_torch(robot.root_view.get_dof_friction_properties()).to(env.device)
    assert friction[anchor].count_nonzero() == 0
    if full:
        assert .10 < float(anchor.float().mean()) < .30
        assert set(queue.lags[~anchor].tolist()) == {2, 3, 4}
        assert ((motor.stiffness[~anchor] >= 36.) & (motor.stiffness[~anchor] <= 44.)).all()
        assert ((motor.damping[~anchor] >= .9) & (motor.damping[~anchor] <= 1.1)).all()
        joint_friction = friction[~anchor, :, 0].reshape(-1, 3, 4)
        assert joint_friction.amax() <= .40001
        torch.testing.assert_close(joint_friction[:, 1:] - joint_friction[:, :-1],
                                   torch.full_like(joint_friction[:, 1:], .1), atol=1.e-5, rtol=1.e-5)
        torch.testing.assert_close(friction[..., 0], friction[..., 1])
    else:
        assert anchor.all()
    torch.testing.assert_close(robot.reported_velocity.value(), robot.data.joint_vel.torch)
    assert not robot.reported_velocity._floor_age[anchor].any()
    assert not robot.reported_velocity._alpha[anchor].any()

    grounded = base.grounded_reset.clone()
    assert .30 < float(grounded.float().mean()) < .70
    assert base.scene.env_origins[grounded, 2].unique().numel() > 1
    action = torch.zeros_like(q0)
    result = {"grounded_resets": int(grounded.sum()), "pd_anchor_fraction": float(anchor.float().mean())}
    thigh_calf_peak = 0.
    vertical_peak = 0.
    for tick in range(10):
        _, _, reward, done, *_ = env.step(action)
        assert reward.isfinite().all() and not done[grounded].any()
        assert not state.contact_gate[state.family >= STAIRS_DOWN].any()
        torch.testing.assert_close(state.ramp[grounded], torch.ones_like(state.ramp[grounded]))
        torch.testing.assert_close(state.measured_gate[grounded], state.grounded[grounded].float())
        thigh_calf_peak = max(thigh_calf_peak, float(state.leg_force[grounded].max()))
        vertical_peak = max(vertical_peak, float(robot.data.root_lin_vel_w.torch[grounded, 2].abs().max()))
        if tick in (0, 4):
            result[f"four_feet_step_{tick + 1}"] = float(state.raw_four_feet[grounded].float().mean())
        if tick == 0:
            result["first_step_contact_ready"] = float(state.grounded[grounded].float().mean())
            result["first_step_cold_contact_ready"] = float(state.grounded[~grounded].float().mean())
            result["first_step_grounded_height_min_m"] = float(state.relative_height[grounded, 0].min())
            result["first_step_grounded_height_max_m"] = float(state.relative_height[grounded, 0].max())
            assert not state.measured_gate[~state.grounded].any()
    result.update(thigh_calf_peak_N=thigh_calf_peak, vertical_peak_m_s=vertical_peak)
    assert result["first_step_contact_ready"] >= .9, result
    assert result["four_feet_step_5"] >= .9, result
    assert thigh_calf_peak < 3., result
    assert vertical_peak < .25, result

    # A prior nonzero command starts a fresh stop ramp for an already grounded robot.
    idx = (grounded & state.grounded).nonzero(as_tuple=True)[0][0]
    state.command.vel_command_b[idx, 0] = .30
    state.command._refresh_effective_standing()
    env.step(action)
    state.command.vel_command_b[idx] = 0.
    state.command._refresh_effective_standing()
    for tick in range(1, 21):
        env.step(action)
        torch.testing.assert_close(state.ramp[idx], state.ramp.new_tensor(tick / 20.), atol=1.e-6, rtol=1.e-6)
    return result


def check_commands(base):
    command = base.command_manager.get_term("base_velocity")
    base.training_curriculum.speed_index = 2
    command.whole_episode_standing.zero_()
    ids = torch.arange(base.num_envs, device=base.device)
    family, level = base.standing_terrain.classify(base.scene["robot"].data.root_pos_w.torch[:, :2])
    limits = torch.lerp(
        family.new_tensor([1.5, 1., .85, .65, .60], dtype=torch.float)[family],
        family.new_tensor([1.5, .65, .55, .40, .35], dtype=torch.float)[family],
        ((level - 3.) / 3.).clamp(0., 1.),
    )
    samples = []
    for _ in range(20):
        command.phase.fill_(2)
        command._resample_command(ids)
        command._update_command()
        actual = command.command
        assert (actual[:, 0] <= limits + 1.e-6).all()
        assert not actual[family >= STAIRS_DOWN, 1:].any()
        assert not actual[actual[:, 0] > 1., 1:].any()
        samples.append(actual[:, 0].clone())
    forward = torch.stack(samples)
    assert forward[:, family == PLANE].max() > 1.40
    return {name: float(forward[:, family == i].amax()) for i, name in
            enumerate(("plane", "rough", "slope", "stairs_down", "stairs_up"))}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cfg = Go1PDStandingCurriculumEnvCfg()
    cfg.seed = cfg.scene.terrain.terrain_generator.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    env = HimlocoVecEnvWrapper(gym.make(TASK, cfg=cfg), history_length=5)
    try:
        result = {"num_envs": args.num_envs, "seed": args.seed,
                  "original_pd": check_reset(env, full=False), "full_dr": check_reset(env, full=True),
                  "sampled_forward_max_m_s": check_commands(env.unwrapped)}
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("STANDING_CURRICULUM_CHECKS_OK", flush=True)
    finally:
        env.close()


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
    app.app.close(exit_code=1)
else:
    app.app.close()
