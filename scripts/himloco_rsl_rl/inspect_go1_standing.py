"""Inspect PD baseline posture and effective small commands in real PhysX.

Evaluation only: no reward/control/checkpoint changes. The command cases use the
actual project sampler so the planar deadzone is not approximated in this tool.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--duration', type=float, default=20.)
parser.add_argument('--warmup', type=float, default=2.)
parser.add_argument('--replicas', type=int, default=4)
parser.add_argument('--seed', type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
parser.add_argument('--headless', action='store_true')
args = parser.parse_args()
if args.duration < 20 or args.warmup < 0 or args.replicas < 1:
    parser.error('Require duration >=20, warmup >=0, and replicas >=1')
output = Path(args.output)
if output.exists():
    parser.error('Output already exists; select a new directory')
launcher = AppLauncher(args)
sys.argv = [sys.argv[0]]

import torch
from isaaclab.utils.math import quat_apply_inverse
from himloco_lab.envs import HimlocoManagerBasedRLEnv
from himloco_lab.rsl_rl import HimlocoVecEnvWrapper
from himloco_lab.tasks.locomotion.robots.go1.pd_env_cfg import Go1PDPlayEnvCfg
from himloco_lab.tasks.locomotion.robots.go1.velocity_env_cfg import GO1_JOINT_NAMES
from himloco_lab.utils.checkpoint import load_inference_model

CASES = [
    ('zero_policy', [0., 0., 0.]),
    ('small_x_010', [.10, 0., 0.]),
    ('boundary_x_020', [.20, 0., 0.]),
    ('moving_x_021', [.21, 0., 0.]),
    ('small_x_negative', [-.10, 0., 0.]),
    ('small_x_with_yaw', [.10, 0., .30]),
    ('slow_yaw', [0., 0., .05]),
    ('moving_x_050', [.50, 0., 0.]),
    ('move_stop_move', [.50, 0., 0.]),
    ('default_target_control', [0., 0., 0.]),
]


def load_summary(contact_force_w, body_weight):
    vertical = contact_force_w[..., 2].clamp_min(0.)
    load = vertical / body_weight
    pair_gap = (load[:, 0::2] - load[:, 1::2]).abs()
    return dict(mean_vertical_force_N=vertical.mean(0).tolist(),
                four_feet_ge_10pct_body_weight_fraction=float((load >= 0.10).all(-1).float().mean()),
                front_rear_lr_gap_mean_pct_body_weight=(100. * pair_gap.mean(0)).tolist(),
                front_rear_lr_gap_p95_pct_body_weight=(100. * pair_gap.quantile(0.95, dim=0)).tolist())


class PostureEnv(HimlocoManagerBasedRLEnv):
    """Keep physical terminal samples instead of measuring the automatic reset."""
    def state(self):
        robot = self.scene['robot']
        data = robot.data
        q = data.root_quat_w.torch
        relative = data.body_pos_w.torch[:, self.foot_ids] - data.root_pos_w.torch[:, None]
        feet = quat_apply_inverse(q[:, None].expand(-1, 4, -1), relative)
        forces = self.scene['contact_forces'].data.net_normal_forces_w.torch[:, self.sensor_ids]
        return {
            'q': data.joint_pos.torch.clone(),
            'dq': data.joint_vel.torch.clone(),
            'target': data.joint_pos_target.torch.clone(),
            'torque': data.applied_torque.torch.clone(),
            'position': data.root_pos_w.torch.clone(),
            'velocity': data.root_lin_vel_b.torch.clone(),
            'omega': data.root_ang_vel_b.torch.clone(),
            'gravity': data.projected_gravity_b.torch.clone(),
            'feet_body': feet.clone(),
            'feet_world': data.body_pos_w.torch[:, self.foot_ids].clone(),
            'foot_velocity_w': data.body_lin_vel_w.torch[:, self.foot_ids].clone(),
            'contact_force': forces.clone(),
            'all_body_normal_forces': self.scene['contact_forces'].data.net_normal_forces_w.torch.clone(),
        }

    def _reset_idx(self, ids):
        if getattr(self, '_in_him_step', False) and len(ids):
            self.terminal_state = (ids.clone(), {k: v[ids] for k, v in self.state().items()})
        super()._reset_idx(ids)


def main():
    torch.set_num_threads(4)
    model, audit = load_inference_model(args.checkpoint, args.device)
    cfg = Go1PDPlayEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = len(CASES) * args.replicas
    cfg.sim.device = args.device
    cfg.episode_length_s = args.duration + args.warmup + 10.
    cfg.scene.terrain.terrain_type = 'plane'
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum.terrain_levels = None
    cfg.curriculum.lin_vel_cmd_levels = None
    for name in ('physics_material', 'add_base_mass', 'randomize_rigid_body_com', 'external_force', 'push_robot'):
        setattr(cfg.events, name, None)
    cfg.events.reset_robot_joints.params['position_range'] = (1., 1.)
    cfg.events.reset_robot_joints.params['velocity_range'] = (0., 0.)
    cfg.events.reset_base.params['pose_range'] = {k: (0., 0.) for k in ('x', 'y', 'yaw')}
    cfg.events.reset_base.params['velocity_range'] = {k: (0., 0.) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0., 0.)
    cfg.commands.base_velocity.low_vel_env_lin_x_ranges = (0., 0.)
    cfg.commands.base_velocity.ranges.lin_vel_y = (0., 0.)
    cfg.commands.base_velocity.ranges.ang_vel_z = (0., 0.)
    base = PostureEnv(cfg)
    names = [f'{leg}_foot' for leg in ('FL', 'FR', 'RL', 'RR')]
    robot = base.scene['robot']
    base.foot_ids = [robot.body_names.index(n) for n in names]
    base.sensor_ids = []
    for name in names:
        ids, found = base.scene['contact_forces'].find_sensors(name)
        assert found == [name]
        base.sensor_ids.append(ids[0])
    env = HimlocoVecEnvWrapper(base, history_length=5, privileged_history_length=0)
    try:
        assert robot.joint_names == GO1_JOINT_NAMES
        assert type(cfg.sim.physics).__name__ == 'PhysxCfg'
        actuator = robot.actuators['base_legs']
        assert type(actuator).__name__ == 'IdealPDActuator'
        torch.testing.assert_close(actuator.stiffness, torch.full_like(actuator.stiffness, 40.))
        torch.testing.assert_close(actuator.damping, torch.ones_like(actuator.damping))
        assert (base.physics_dt, base.step_dt) == (.005, .02)
        q0 = robot.data.default_joint_pos.torch.clone()
        zero = torch.zeros(env.num_envs, 12, device=env.device)
        initial = base.state()
        term = base.command_manager.get_term('base_velocity')
        case_id = torch.arange(env.num_envs, device=env.device) // args.replicas
        with torch.inference_mode():
            for _ in range(round(args.warmup / base.step_dt)):
                _, _, _, done, _, _, _ = env.step(zero)
                assert not done.any(), 'Default-position settling terminated'
            settled = base.state()
            active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            failures = torch.zeros_like(active)
            records = []
            tables = {}
            current_phase = None
            for step in range(round(args.duration / base.step_dt)):
                t = step * base.step_dt
                phase = 0 if t < 5 else (1 if t < 15 else 2)
                if phase != current_phase:
                    table = []
                    for index, (label, command) in enumerate(CASES):
                        raw = [0., 0., 0.] if label == 'move_stop_move' and phase == 1 else command
                        ids = (case_id == index).nonzero().flatten()
                        term.cfg.ranges.lin_vel_x = term.cfg.low_vel_env_lin_x_ranges = (raw[0],) * 2
                        term.cfg.ranges.lin_vel_y = (raw[1],) * 2
                        term.cfg.ranges.ang_vel_z = (raw[2],) * 2
                        term._resample_command(ids)
                        effective = term.vel_command_b[ids[0]].tolist()
                        table.append(dict(case=label, requested=raw, effective=effective))
                    term._update_command()
                    tables[str(phase)] = table
                    # Refresh only the current frame on command transitions. No
                    # history shift/reset: past frames keep their real commands.
                    obs = base.observation_manager.compute()
                    env.obs_history_buf[:, :45] = obs['policy']
                    current_phase = phase
                command = term.command.clone()
                obs = env.get_observations()
                assert obs.shape == (env.num_envs, 270) and torch.isfinite(obs).all()
                action = model.act_inference(obs)
                assert action.shape == zero.shape and torch.isfinite(action).all()
                action[case_id == len(CASES) - 1] = 0.
                target = (q0 + .25 * action).clamp(-100., 100.)
                base.terminal_state = None
                _, _, _, done, _, _, _ = env.step(action)
                state = base.state()
                if base.terminal_state is not None:
                    ids, terminal = base.terminal_state
                    for key in state:
                        state[key][ids] = terminal[key]
                for key, value in state.items():
                    if not torch.isfinite(value).all():
                        raise ValueError('Invalid physical state: ' + key)
                torch.testing.assert_close(state['target'][active], target[active], atol=1e-5, rtol=1e-5)
                records.append(dict(**state, command=command, action=action.clone(), valid=active.clone()))
                failures |= active & base.reset_terminated
                active &= ~done
        trace = {key: torch.stack([r[key] for r in records]).cpu() for key in records[0]}
        trace['time'] = torch.arange(len(records)) * base.step_dt
        trace['case_id'] = case_id.cpu()
        trace['q0'] = q0.cpu()
        trace['initial'] = {k: v.cpu() for k, v in initial.items()}
        trace['settled_reference'] = {k: v.cpu() for k, v in settled.items()}
        output.mkdir(parents=True)
        torch.save(trace, output/'trace.pt')
        body_weight = float(robot.data.body_mass.torch[0].sum()) * abs(cfg.sim.gravity[2])
        summary = []
        for index, (label, _) in enumerate(CASES):
            ids = trace['case_id'] == index
            # The move-stop-move case is measured during its stopped interval.
            start, end = (10., 15.) if label == 'move_stop_move' else (args.duration-5., args.duration)
            valid = trace['valid'][:, ids] & (trace['time'][:, None] >= start) & (trace['time'][:, None] < end)
            if not valid.any():
                raise RuntimeError(f'No valid steady samples for {label}')
            def samples(key):
                return trace[key][:, ids][valid]
            q = samples('q'); target = samples('target'); feet = samples('feet_body')
            ref = trace['q0'][ids][0]
            force = samples('contact_force')
            contact = force.norm(dim=-1) > 1.
            tilt = torch.acos((-samples('gravity')[:, 2]).clamp(-1., 1.))
            velocity = samples('velocity')
            summary.append(dict(case=label, window_s=[start, end], effective_command=samples('command')[0].tolist(),
                valid_samples=int(valid.sum()), physical_terminations=int(failures[ids.to(failures.device)].sum()),
                completed_horizon=int(active[ids.to(active.device)].sum()),
                q_mean=q.mean(0).tolist(), target_mean=target.mean(0).tolist(),
                q_minus_default_mean=(q-ref).mean(0).tolist(),
                target_minus_default_mean=(target-ref).mean(0).tolist(),
                q_deviation_l1_sum_mean=float((q-ref).abs().sum(-1).mean()),
                per_joint_tracking_rmse=(q-target).square().mean(0).sqrt().tolist(),
                foot_body_mean=feet.mean(0).tolist(),
                foot_world_z_mean=samples('feet_world')[:, :, 2].mean(0).tolist(),
                front_width_m=float((feet[:, 0, 1]-feet[:, 1, 1]).mean()),
                rear_width_m=float((feet[:, 2, 1]-feet[:, 3, 1]).mean()),
                foot_contact_fraction=contact.float().mean(0).tolist(),
                mean_normal_force_N=force.norm(dim=-1).mean(0).tolist(),
                foot_load=load_summary(force, body_weight),
                all_body_normal_force_mean_N=dict(zip(base.scene['contact_forces'].body_names,
                    samples('all_body_normal_forces').norm(dim=-1).mean(0).tolist())),
                contact_world_xy_speed_mean_m_s=[float(samples('foot_velocity_w')[:, i, :2].norm(dim=-1)[contact[:, i]].mean())
                                               if contact[:, i].any() else None for i in range(4)],
                base_height_mean_m=float(samples('position')[:, 2].mean()),
                body_velocity_mean=velocity.mean(0).tolist(),
                yaw_rate_mean=float(samples('omega')[:, 2].mean()),
                tilt_peak_rad=float(tilt.max())))
        zero_case = trace['case_id'] == 0
        takeover = trace['valid'][:, zero_case] & (trace['time'][:, None] < 2.)
        takeover_load = load_summary(trace['contact_force'][:, zero_case][takeover], body_weight)
        report = dict(checkpoint=audit['path'], checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            seed=args.seed, replicas=args.replicas, physics='PhysX GPU', pd=[40., 1.], physics_dt=.005, policy_dt=.02,
            joint_names=robot.joint_names, foot_names=names, warmup_default_target_s=args.warmup,
            duration_s=args.duration, min_planar_command_norm=term.cfg.min_command_norm, body_weight_N=body_weight,
            zero_command_takeover=dict(window_s=[0., 2.], **takeover_load),
            command_tables=tables, results=summary,
            scope='Noise/DR-free flat diagnostic. Translated replicas share one seed. '
                  'Warmup holds q0; no deployment RAMP or protection state machine is modeled. '
                  'Steady posture windows exclude start/stop transients. Feet are in root-link coordinates.')
        (output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print('STANDING_INSPECTION_OK', output/'results.json', flush=True)
    finally:
        env.close()


try:
    main()
finally:
    launcher.app.close()
