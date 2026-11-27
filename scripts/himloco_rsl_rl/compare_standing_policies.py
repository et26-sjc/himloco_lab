"""Paired PhysX playback and cross-policy starting-pose intervention."""
import argparse
from dataclasses import fields
import hashlib
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--baseline', help='Original PD baseline checkpoint.')
parser.add_argument('--standing', help='Standing posture checkpoint.')
parser.add_argument('--support', help='Evaluate a Standing Support checkpoint alongside the others.')
parser.add_argument('--balance', help='Evaluate a Standing Balance checkpoint alongside the others.')
parser.add_argument('--candidate', nargs=2, action='append', default=[], metavar=('LABEL', 'CHECKPOINT'),
                    help='Evaluate another checkpoint with a unique label. Can be repeated.')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--terrain', choices=('plane', 'rough', 'pose'), default='plane')
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--replicas', type=int, default=8)
parser.add_argument('--extended', action='store_true', help='Include faster forward commands and both turn and lateral directions.')
parser.add_argument('--cases', nargs='+', help='Run only the named command cases.')
parser.add_argument('--forward-speeds', type=float, nargs='+', help='Replay these fixed forward speeds in m/s.')
parser.add_argument('--rough-levels', type=int, nargs='+', help='Test every column of the training terrain at each listed starting level.')
parser.add_argument('--rough-tile', type=int, nargs=2, metavar=('LEVEL', 'COLUMN'),
                    help='Start on this specific tile of the training terrain.')
parser.add_argument('--video', action='store_true', help='Record flat gait playback or a single forward speed on a rough tile.')
parser.add_argument('--video-seconds', type=float, help='Record only the first part of the playback.')
parser.add_argument('--transition-probe', nargs='?', const='start-stop', choices=('start-stop', 'brake'),
                    help='Compare a step with ramps through and above the planar deadzone. '
                         'Use brake to approach all stops with the same forward step.')
parser.add_argument('--staggered-stops', action='store_true',
                    help='Start walking or turning at 2 s, then stagger zero commands across replicas.')
parser.add_argument('--dynamics', choices=('pd', 'aligned-nominal'), default='pd',
                    help='Use the original PD dynamics or the fixed friction, delay and dq profile.')
parser.add_argument('--action-delay-ms', type=int, choices=(5, 10, 15, 20),
                    help='Add a fixed target delivery delay to the original PD dynamics.')
parser.add_argument('--deployment-start', action='store_true',
                    help='Blend from the held standing target for 1 s, then start motion at 2 s.')
AppLauncher.add_app_launcher_args(parser)
parser.add_argument('--headless', action='store_true')
args = parser.parse_args()
if args.action_delay_ms is not None and args.dynamics != 'pd':
    parser.error('--action-delay-ms requires --dynamics pd to isolate target delivery delay')
checkpoints = {name: path for name, path in (
    ('baseline', args.baseline), ('standing', args.standing), ('support', args.support), ('balance', args.balance),
) if path}
for name, path in args.candidate:
    if name in checkpoints:
        parser.error(f'Duplicate checkpoint label {name!r}')
    checkpoints[name] = path
if not checkpoints:
    parser.error('Provide at least one checkpoint')
if args.output.exists() or args.replicas < 1:
    parser.error('Choose a new output directory and at least one replica')
if args.terrain == 'pose' and not args.baseline:
    parser.error('Pose exchange requires --baseline')
if args.rough_levels and args.terrain != 'rough':
    parser.error('--rough-levels requires --terrain rough')
if args.rough_tile and (args.terrain != 'rough' or args.rough_levels):
    parser.error('--rough-tile requires --terrain rough and replaces --rough-levels')
if args.forward_speeds and (
    args.cases or args.staggered_stops or args.transition_probe or args.terrain == 'pose'
    or any(not math.isfinite(speed) or speed <= 0. for speed in args.forward_speeds)
):
    parser.error('--forward-speeds requires positive finite speeds for fixed-command playback')
if args.transition_probe and (args.terrain != 'plane' or args.video or args.extended):
    parser.error('--transition-probe requires a flat rollout without --video or --extended')
if args.staggered_stops and (args.terrain == 'pose' or args.video or args.transition_probe):
    parser.error('--staggered-stops requires ordinary flat or rough playback')
if args.deployment_start and (args.terrain == 'pose' or args.video or args.transition_probe or args.staggered_stops):
    parser.error('--deployment-start requires ordinary flat or rough playback')
if args.video_seconds is not None and (
    not args.video or not math.isfinite(args.video_seconds) or args.video_seconds < 0.1
):
    parser.error('--video-seconds requires --video and at least five policy steps')
if args.video:
    if args.headless or args.terrain == 'pose':
        parser.error('--video requires GUI and flat or rough playback')
    if args.terrain == 'rough' and (not args.rough_tile or len(args.forward_speeds or ()) != 1):
        parser.error('Rough video requires --rough-tile and one --forward-speeds value')
    if args.terrain == 'plane' and args.forward_speeds:
        parser.error('Flat video uses the stand/forward/stop sequence')
    args.enable_cameras = True
    args.visualizer = ['kit']
    args.visualizer_explicit = True
    args.replicas = 1
launcher = AppLauncher(args)

import torch
from isaaclab.utils.math import quat_apply_inverse, euler_xyz_from_quat, wrap_to_pi
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from himloco_lab.envs import HimlocoManagerBasedRLEnv
from himloco_lab.rsl_rl import HimlocoVecEnvWrapper
from himloco_lab.tasks.locomotion.robots.go1.aligned_dynamics import DelayedJointPositionActionCfg
from himloco_lab.tasks.locomotion.robots.go1.pd_env_cfg import Go1PDEnvCfg, Go1PDPlayEnvCfg
from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum_commands import terrain_columns
from himloco_lab.tasks.locomotion.robots.go1.standing_dr_env_cfg import Go1PDStandingSupportDRPlayEnvCfg
from himloco_lab.tasks.locomotion.robots.go1.standing_env_cfg import Go1PDStandingSupportPlayEnvCfg
from himloco_lab.utils.checkpoint import load_inference_model

COMMANDS = {
    'stand': (0., 0., 0.), 'forward_03': (.3, 0., 0.), 'forward_06': (.6, 0., 0.),
    'forward_10': (1., 0., 0.), 'forward_12': (1.2, 0., 0.), 'backward_03': (-.3, 0., 0.),
    'backward_06': (-.6, 0., 0.), 'lateral': (0., .3, 0.), 'turn': (0., 0., .3),
    'forward_turn': (.6, 0., .3), 'move_stop_move': (.6, 0., 0.),
}
EXTRA_COMMANDS = {
    'forward_16': (1.6, 0., 0.), 'forward_20': (2., 0., 0.),
    'lateral_right': (0., -.3, 0.), 'turn_right': (0., 0., -.3),
}
POSE_COMMANDS = {'forward_06': (.6, 0., 0.), 'backward_03': (-.3, 0., 0.)}
TRANSITION_PROFILES = ('step', 'continuous_ramp', 'above_deadzone_ramp')
START_S, STOP_S, RAMP_S = 2., 8., .8
FORWARD_SPEED = .6
MIN_RAMP_SPEED = .22
LEGS = ('FL', 'FR', 'RL', 'RR')
HIP_LINKS = tuple(f'{leg}_hip' for leg in LEGS)
FRONT_HIPS = ('FL_hip_joint', 'FR_hip_joint')
STANDING_HEIGHT_FLOOR_M = .275
SOLO_VIDEO = [
    ('stand', (0., 3.), (0., 0., 0.)),
    ('forward', (3., 8.), (.6, 0., 0.)),
    ('lateral', (8., 12.), (0., .3, 0.)),
    ('turn', (12., 16.), (0., 0., .3)),
    ('backward', (16., 21.), (-.3, 0., 0.)),
    ('stop', (21., 25.), (0., 0., 0.)),
]
PAIRED_VIDEO = [
    ('stand', (0., 3.), (0., 0., 0.)),
    ('forward', (3., 9.), (.6, 0., 0.)),
    ('stop', (9., 13.), (0., 0., 0.)),
    ('backward', (13., 20.), (-.3, 0., 0.)),
]
EXTENDED_VIDEO = [
    ('stand', (0., 3.), (0., 0., 0.)),
    ('forward', (3., 8.), (.6, 0., 0.)),
    ('stop', (8., 12.), (0., 0., 0.)),
    ('backward', (12., 17.), (-.6, 0., 0.)),
    ('turn_left', (17., 20.), (0., 0., .3)),
    ('turn_right', (20., 23.), (0., 0., -.3)),
    ('lateral_left', (23., 26.), (0., .3, 0.)),
    ('lateral_right', (26., 29.), (0., -.3, 0.)),
]
solo_video = args.video and len(checkpoints) == 1
video_sequence = EXTENDED_VIDEO if args.extended else (SOLO_VIDEO if solo_video else PAIRED_VIDEO)
play_duration = video_sequence[-1][1][1] if args.video and args.terrain == 'plane' else 20.
if args.video_seconds is not None:
    play_duration = min(play_duration, args.video_seconds)
if args.staggered_stops:
    play_duration = 12.
LIMITS = [(-.802851455917, .802851455917)] * 4 + [(-1.0471975512, 4.18879020479)] * 4 + [
    (-2.69653369433, -.916297857297)] * 4


def transition_speed(profile, t):
    if t < START_S:
        return 0.
    if profile == 'step':
        return FORWARD_SPEED if t < STOP_S else 0.
    if args.transition_probe == 'brake' and t < STOP_S:
        return FORWARD_SPEED
    if t >= STOP_S + RAMP_S:
        return 0.
    lower = MIN_RAMP_SPEED if profile == 'above_deadzone_ramp' else 0.
    progress = min((t - START_S) / RAMP_S, 1.) if t < STOP_S else 1. - (t - STOP_S) / RAMP_S
    return lower + (FORWARD_SPEED - lower) * progress


class EvalEnv(HimlocoManagerBasedRLEnv):
    def state(self):
        d = self.scene['robot'].data
        q = d.root_quat_w.torch
        local = d.body_pos_w.torch[:, self.feet] - d.root_pos_w.torch[:, None]
        forces = self.scene['contact_forces'].data.net_normal_forces_w.torch
        return {
            'position': d.root_pos_w.torch.clone(), 'quat': q.clone(),
            'velocity': d.root_lin_vel_b.torch.clone(), 'omega': d.root_ang_vel_b.torch.clone(),
            'q': d.joint_pos.torch.clone(), 'dq': d.joint_vel.torch.clone(),
            'target': d.joint_pos_target.torch.clone(),
            'policy_target': self.action_manager.get_term('JointPositionAction').processed_actions.clone(),
            'joint_torque': d.applied_torque.torch.clone(),
            'feet': quat_apply_inverse(q[:, None].expand(-1, 4, -1), local),
            'foot_center_z': d.body_pos_w.torch[:, self.feet, 2].clone(),
            'foot_velocity': d.body_lin_vel_w.torch[:, self.feet].clone(),
            'foot_force': forces[:, self.foot_sensors].norm(dim=-1),
            'foot_load_z': forces[:, self.foot_sensors, 2].clamp_min(0.),
            'leg_force': forces[:, self.leg_sensors].norm(dim=-1),
            'knee_z': d.body_pos_w.torch[:, self.knees, 2].clone(),
            'hip_origin_z': d.body_link_pos_w.torch[:, self.hips, 2].clone(),
        }

    def _reset_idx(self, ids):
        if getattr(self, '_in_him_step', False) and len(ids):
            self.terminal = (ids.clone(), {k: v[ids] for k, v in self.state().items()})
        super()._reset_idx(ids)


def configure(n):
    if args.dynamics == 'aligned-nominal':
        cfg = Go1PDStandingSupportDRPlayEnvCfg()
    elif args.deployment_start:
        cfg = Go1PDStandingSupportPlayEnvCfg()
    else:
        cfg = Go1PDPlayEnvCfg()
    cfg.scene.num_envs = n
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.episode_length_s = play_duration + 7.
    if args.action_delay_ms is not None:
        action = cfg.actions.JointPositionAction
        ticks = args.action_delay_ms / (cfg.sim.dt * 1000.)
        if not math.isclose(ticks, round(ticks)):
            raise ValueError('The target delivery delay must be a whole number of physics steps')
        cfg.actions.JointPositionAction = DelayedJointPositionActionCfg(
            **{field.name: getattr(action, field.name) for field in fields(JointPositionActionCfg)
               if field.name != 'class_type'},
            delay_steps=(round(ticks),),
        )
    cfg.curriculum.terrain_levels = cfg.curriculum.lin_vel_cmd_levels = None
    if args.terrain != 'rough':
        cfg.scene.terrain.terrain_type = 'plane'
        cfg.scene.terrain.terrain_generator = None
        cfg.scene.terrain.max_init_terrain_level = None
    else:
        cfg.scene.terrain.terrain_generator.seed = args.seed
    for name in ('add_base_mass', 'randomize_rigid_body_com', 'external_force', 'push_robot'):
        setattr(cfg.events, name, None)
    if args.deployment_start or args.dynamics == 'aligned-nominal':
        cfg.events.physics_material.params.update(
            static_friction_range=(1., 1.), dynamic_friction_range=(1., 1.), num_buckets=1)
    else:
        cfg.events.physics_material = None
    cfg.events.reset_robot_joints.params.update(position_range=(1., 1.), velocity_range=(0., 0.))
    cfg.events.reset_base.params['pose_range'] = {k: (0., 0.) for k in ('x', 'y', 'yaw')}
    cfg.events.reset_base.params['velocity_range'] = {
        k: (0., 0.) for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}
    command = cfg.commands.base_velocity
    command.heading_command = False
    command.resampling_time_range = (1e9, 1e9)
    command.low_vel_env_lin_x_ranges = command.ranges.lin_vel_x = (0., 0.)
    command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0., 0.)
    if args.video:
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
        from isaaclab_visualizers.kit import KitVisualizerCfg

        eye = (-1.1, -2.6, 1.8) if args.terrain == 'rough' else (2.2, -1.8, 1.3)
        cfg.sim.visualizer_cfgs = [KitVisualizerCfg(origin_type='asset', origin_track_path='robot',
            origin_env_index=0, eye=eye, lookat=(0., 0., 0.))]
        video_steps = round(play_duration / .02)
        cfg.video_recorders = [VideoRecorderCfg(source='visualizer:kit', output_dir=str(args.output/'clips'),
            step_offset=100, video_length=video_steps,
            video_interval=0 if solo_video else video_steps + 100, frame_stride=2, fps=25)]
    return cfg


def inject(env, commands, reset_history=False):
    base = env.unwrapped
    base.command_manager.get_term('base_velocity').vel_command_b.copy_(commands)
    obs = base.observation_manager.compute()
    if reset_history:
        env.obs_history_buf.zero_()
    env.obs_history_buf[:, :45] = obs['policy']
    env.privileged_obs_history_buf[:] = obs['critic']
    torch.testing.assert_close(env.obs_history_buf[:, :3], commands)


def signature(state):
    return hashlib.sha256(torch.cat([state[k] for k in ('position', 'quat', 'q', 'dq', 'velocity', 'omega')],
                                    -1).cpu().numpy().tobytes()).hexdigest()


def capture(env, model, commands_at, seconds, initial=None):
    base = env.unwrapped
    old_commands = None
    rows = []
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    for step in range(round(seconds / base.step_dt)):
        t = step * base.step_dt
        cmd = commands_at(t)
        if old_commands is None or not torch.equal(cmd, old_commands):
            inject(env, cmd, reset_history=initial is not None and step == 0)
            old_commands = cmd.clone()
        action = model.act_inference(env.get_observations())
        if args.deployment_start and t < 1.:
            # During RAMP the real runner feeds back the blended normalized action.
            action = t * action
        base.terminal = None
        _, _, _, done, _, _, _ = env.step(action)
        state = base.state()
        if base.terminal is not None:
            ids, terminal = base.terminal
            for key, value in terminal.items():
                state[key][ids] = value
        rows.append(dict(**state, action=action.clone(), valid=active.clone(), command=cmd.clone(),
                         failed=(active & base.reset_terminated).clone(), done=active & done,
                         out_of_bounds=active & base.termination_manager.get_term('terrain_out_of_bounds')))
        active &= ~done
    trace = {key: torch.stack([r[key] for r in rows]).cpu() for key in rows[0]}
    assert all(torch.isfinite(v).all() for v in trace.values())
    trace['time'] = (torch.arange(len(rows), dtype=torch.float64) + 1) * base.step_dt
    return trace


def straight_path_metrics(trace, ids, start):
    """Ten-second heading and lateral drift for paths that complete the window."""
    end = start + 10.
    time = trace['time']
    window = (time >= start - 1e-9) & (time <= end + 1e-9)
    completed = (trace['valid'][window][:, ids] & ~trace['done'][window][:, ids]).all(0)
    result = dict(window_s=[start, end], completed_replicas=int(completed.sum()))
    if not completed.any():
        return result
    ids = ids[completed]
    quat = trace['quat'][window][:, ids]
    yaw = euler_xyz_from_quat(quat.reshape(-1, 4))[2].reshape(quat.shape[:2])
    heading_change = wrap_to_pi(yaw.diff(dim=0)).sum(dim=0).rad2deg()
    positions = trace['position'][window][:, ids, :2]
    dx, dy = (positions[-1] - positions[0]).unbind(dim=-1)
    lateral = -dx * yaw[0].sin() + dy * yaw[0].cos()
    return dict(**result, yaw_change_signed_mean_deg=float(heading_change.mean()),
                yaw_change_abs_median_deg=float(heading_change.abs().quantile(.5)),
                yaw_change_abs_p95_deg=float(heading_change.abs().quantile(.95)),
                lateral_offset_abs_median_m=float(lateral.abs().quantile(.5)),
                lateral_offset_abs_p95_m=float(lateral.abs().quantile(.95)))


def takeover_hip_height_metrics(trace, ids, valid, initial):
    """Use the hip link origins as fixed left/right landmarks at each end of the trunk."""
    _, replicas = valid.nonzero(as_tuple=True)
    initial_height = initial['hip_origin_z'][ids].reshape(-1, 2, 2).mean(-1)
    height = trace['hip_origin_z'][:, ids][valid].reshape(-1, 2, 2).mean(-1)
    drop = initial_height[replicas] - height
    # With the Go1 forward axis +X and Z upwards, positive pitch lowers the front hips.
    initial_pitch = euler_xyz_from_quat(initial['quat'][ids])[1].rad2deg()
    pitch = euler_xyz_from_quat(trace['quat'][:, ids][valid])[1].rad2deg()
    front_peak_drop = drop[:, 0].argmax()
    return dict(
        hip_link_order=list(HIP_LINKS),
        pair_order=['front', 'rear'],
        height_initial_mean_m=initial_height.mean(0).tolist(),
        height_min_m=height.amin(0).tolist(),
        height_peak_drop_m=drop.amax(0).clamp_min(0.).tolist(),
        rear_height_drop_at_front_peak_drop_m=float(drop[front_peak_drop, 1]),
        front_minus_rear_height_min_m=float((height[:, 0] - height[:, 1]).min()),
        pitch_positive_direction='nose_down',
        pitch_initial_mean_deg=float(initial_pitch.mean()),
        pitch_at_front_peak_drop_deg=float(pitch[front_peak_drop]),
        pitch_nose_down_peak_change_deg=float((pitch - initial_pitch[replicas]).max().clamp_min(0.)),
    )


def takeover_metrics(trace, ids, valid, initial, q0, front_hip_ids, body_weight, terrain):
    """Compare the zero-command takeover with the settled hold before it."""
    hip_reference = q0[front_hip_ids]
    outward_sign = hip_reference.new_tensor([1., -1.])
    target = trace['target'][:, ids, :][valid][:, front_hip_ids]
    measured = trace['q'][:, ids, :][valid][:, front_hip_ids]
    initial_feet = initial['feet'][ids]
    initial_width = initial_feet[:, 0, 1] - initial_feet[:, 1, 1]
    feet = trace['feet'][:, ids]
    width = feet[:, :, 0, 1] - feet[:, :, 1, 1]
    supports = trace['foot_load_z'][:, ids][valid] >= .10 * body_weight
    result = dict(
        front_hip_joint_order=list(FRONT_HIPS),
        front_hip_target_outward_peak_rad=((target - hip_reference) * outward_sign).clamp_min(0.).amax(0).tolist(),
        front_hip_measured_outward_peak_rad=((measured - hip_reference) * outward_sign).clamp_min(0.).amax(0).tolist(),
        front_width_initial_mean_m=float(initial_width.mean()),
        front_width_peak_m=float(width[valid].max()),
        front_width_peak_increase_m=float((width - initial_width)[valid].clamp_min(0.).max()),
        four_foot_support_fraction=supports.all(-1).float().mean().item(),
        min_force_body_weight_fraction=.10,
    )
    if terrain != 'rough':
        initial_height = initial['position'][ids, 2]
        body_height = trace['position'][:, ids, 2]
        result.update(
            height_initial_mean_m=float(initial_height.mean()),
            height_min_m=float(body_height[valid].min()),
            height_peak_drop_m=float((initial_height - body_height)[valid].clamp_min(0.).max()),
            height_floor_m=STANDING_HEIGHT_FLOOR_M,
            height_below_floor_fraction=(body_height[valid] < STANDING_HEIGHT_FLOOR_M).float().mean().item(),
            trunk_at_hips=takeover_hip_height_metrics(trace, ids, valid, initial),
        )
    return result


def summarized(trace, case, ids, window, q0, terrain, front_hip_ids, body_weight, initial=None):
    lo, hi = window
    stamps = trace['time']
    valid = trace['valid'][:, ids] & (stamps[:, None] > lo+1e-9) & (stamps[:, None] <= hi+1e-9)
    failed = trace['failed'][:, ids] & (stamps[:, None] <= hi+1e-9)
    result = dict(case=case, window_s=window, replicas=len(ids), failure_count=int(failed.any(0).sum()),
                  valid_samples=int(valid.sum()))
    if not valid.any():
        return result
    def get(key):
        return trace[key][:, ids][valid]
    v, w, c = get('velocity'), get('omega'), get('command')
    q, target, feet = get('q'), get('target'), get('feet')
    force = get('foot_force')
    contact = force > 1.
    slip = get('foot_velocity')[:, :, :2].norm(dim=-1)
    contact_series = trace['foot_force'][:, ids] > 1.
    uninterrupted = valid.unfold(0, 3, 1).all(-1)
    sustained = contact_series.unfold(0, 3, 1).all(-1) & uninterrupted.unsqueeze(-1)
    swing = (~contact_series).unfold(0, 5, 1)
    swing_onset = ~swing[..., 0] & swing[..., 1:].all(-1) & valid.unfold(0, 5, 1).all(-1).unsqueeze(-1)
    horizontal_speed = trace['foot_velocity'][1:-1, ids, :, :2].norm(dim=-1)
    roll, pitch, _ = euler_xyz_from_quat(get('quat'))
    abs_angle = lambda x: ((x + torch.pi) % (2 * torch.pi) - torch.pi).abs()
    limits = torch.tensor(LIMITS)
    candidate = get('policy_target')
    guarded = (candidate < limits[:, 0]) | (candidate > limits[:, 1])
    result.update(
        xy_rmse=float(((v[:, :2]-c[:, :2]).square().sum(-1).mean()).sqrt()),
        yaw_rmse=float((w[:, 2]-c[:, 2]).square().mean().sqrt()),
        mean_vx=float(v[:, 0].mean()), mean_vy=float(v[:, 1].mean()), mean_wz=float(w[:, 2].mean()),
        vertical_speed_abs_p95_m_s=float(v[:, 2].abs().quantile(.95)),
        command=c[0].tolist(),
        joint_l1_rad=float((q-q0).abs().sum(-1).mean()),
        hip_target_offset=(target[:, :4]-q0[:4]).mean(0).tolist(),
        hip_measured_offset=(q[:, :4]-q0[:4]).mean(0).tolist(),
        tracking_joint_rmse=float((target-q).square().mean().sqrt()),
        target_outside_deploy_fraction=float(guarded.any(-1).float().mean()),
        roll_pitch_rms_deg=[float(abs_angle(x).square().mean().sqrt().rad2deg()) for x in (roll, pitch)],
        height_m=float(get('position')[:, 2].mean()) if terrain != 'rough' else None,
        front_width_m=float((feet[:, 0, 1]-feet[:, 1, 1]).mean()),
        rear_width_m=float((feet[:, 2, 1]-feet[:, 3, 1]).mean()),
        mean_normal_force_N=force.mean(0).tolist(),
        foot_contact_fraction=contact.float().mean(0).tolist(),
        flat_foot_center_z_mean_m=(get('foot_center_z').mean(0).tolist() if terrain != 'rough' else None),
        foot_lift_count=((trace['foot_force'][1:, ids] <= 1.) &
                         (trace['foot_force'][:-1, ids] > 1.) &
                         (valid[1:] & valid[:-1]).unsqueeze(-1)).sum(0).float().mean(0).tolist(),
        stance_world_xy_speed_m_s=[float(slip[:, i][contact[:, i]].mean()) if contact[:, i].any() else None
                                  for i in range(4)],
        sustained_stance_world_xy_speed_m_s=[float(horizontal_speed[:, :, i][sustained[:, :, i]].mean())
                                             if sustained[:, :, i].any() else None for i in range(4)],
        swing_count_min_80ms=swing_onset.sum(0).float().mean(0).tolist(),
        leg_contact_fraction=(get('leg_force') > 1.).any(-1).float().mean().item(),
        rear_knee_origin_z_p05_m=float(get('knee_z')[:, 2:].flatten().quantile(.05)) if terrain != 'rough' else None,
        valid_seconds_mean=float(valid.sum(0).double().mean()) * .02)
    if initial is not None:
        result['takeover'] = takeover_metrics(trace, ids, valid, initial, q0, front_hip_ids, body_weight, terrain)
    if hi - lo >= 10. and (c[0, 0] > 0.) and (c[:, 1:] == 0.).all() and (c[:, 0] == c[0, 0]).all():
        result['straight_path'] = straight_path_metrics(trace, ids, lo)
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cases = POSE_COMMANDS if args.terrain == 'pose' else COMMANDS
    if args.extended and args.terrain != 'pose':
        cases = {**cases, **EXTRA_COMMANDS}
    if args.video and args.terrain == 'plane':
        cases = {'move_stop_move': (.6, 0., 0.)}
    if args.forward_speeds:
        cases = {f'forward_{speed:g}': (speed, 0., 0.) for speed in args.forward_speeds}
    if args.transition_probe:
        cases = dict.fromkeys(TRANSITION_PROFILES, (FORWARD_SPEED, 0., 0.))
    if args.staggered_stops:
        cases = {case: command for case, command in cases.items() if case not in ('stand', 'move_stop_move')}
    if args.cases:
        unknown = set(args.cases) - cases.keys()
        if unknown:
            parser.error(f'Unknown command cases {sorted(unknown)}. Available: {list(cases)}')
        cases = {case: cases[case] for case in args.cases}
    cfg = configure(len(cases) * args.replicas)
    replicas = args.replicas
    if args.rough_levels or args.rough_tile:
        generator = Go1PDEnvCfg().scene.terrain.terrain_generator
        generator.seed = args.seed
        cfg.scene.terrain.terrain_generator = generator
        if args.rough_tile:
            level, column = args.rough_tile
            if not (0 <= level < generator.num_rows and 0 <= column < generator.num_cols):
                parser.error('Select a valid training terrain tile')
    if args.rough_levels:
        if len(set(args.rough_levels)) != len(args.rough_levels) or any(
                not 0 <= level < generator.num_rows for level in args.rough_levels):
            parser.error('Select distinct valid training-terrain rows')
        replicas = len(args.rough_levels) * generator.num_cols
        cfg.scene.num_envs = len(cases) * replicas
    n = cfg.scene.num_envs
    base = EvalEnv(cfg)
    robot = base.scene['robot']
    sensor = base.scene['contact_forces']
    if args.rough_levels or args.rough_tile:
        terrain = base.scene.terrain
    if args.rough_tile:
        terrain.terrain_levels.fill_(level)
        terrain.terrain_types.fill_(column)
        terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    if args.rough_levels:
        slots = torch.arange(n, device=base.device) // len(cases)
        levels_per_column = len(args.rough_levels)
        torch.testing.assert_close(terrain.terrain_types, slots // levels_per_column)
        levels = torch.tensor(args.rough_levels, device=base.device)
        terrain.terrain_levels.copy_(levels[slots % levels_per_column])
        terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
    base.feet = [robot.body_names.index(f'{leg}_foot') for leg in LEGS]
    base.hips = [robot.body_names.index(name) for name in HIP_LINKS]
    base.knees = [robot.body_names.index(f'{leg}_calf') for leg in LEGS]
    base.foot_sensors = [sensor.body_names.index(f'{leg}_foot') for leg in LEGS]
    base.leg_sensors = [sensor.body_names.index(f'{leg}_{part}') for leg in LEGS for part in ('thigh', 'calf')]
    env = HimlocoVecEnvWrapper(base, history_length=5)
    try:
        q0 = robot.data.default_joint_pos.torch[0].cpu()
        front_hip_ids = [robot.joint_names.index(name) for name in FRONT_HIPS]
        body_weight = float(robot.data.body_mass.torch[0].sum()) * abs(cfg.sim.gravity[2])
        assert type(cfg.sim.physics).__name__ == 'PhysxCfg' and base.step_dt == .02
        assert type(robot.actuators['base_legs']).__name__ == 'IdealPDActuator'
        models = {name: load_inference_model(path, env.device)[0] for name, path in checkpoints.items()}
        zeros = torch.zeros(n, 3, device=env.device)
        # Interleave commands so each one sees the terrain atlas across replicas.
        # A contiguous block of env IDs mostly lands in the same terrain column.
        motion = torch.tensor(list(cases.values()), device=env.device).repeat(replicas, 1)
        slots = torch.arange(n, device=env.device)
        case_id = slots % len(cases)
        stop_steps = None
        if args.staggered_stops:
            # Sixteen offsets span 0.9 s at 50 Hz. Each command gets the same offsets.
            offsets = (slots // len(cases)) % 16
            stop_steps = round(6. / base.step_dt) + 3 * offsets
        traces = {}
        rows = []
        initials = {}
        initial_origins = None
        if args.terrain == 'rough':
            initial_origins = base.scene.env_origins.detach().cpu().tolist()
        donors = {}
        def reset():
            base.seed(args.seed)
            env.reset()
            return base.state()
        def hold_nominal():
            for _ in range(100):
                assert not env.step(torch.zeros(n, 12, device=env.device))[3].any()
            return base.state()
        def collect(label, policy, fn, seconds, windows, init=None):
            state = base.state()
            initials[label] = signature(state)
            held_pose = {
                key: state[key].cpu() for key in ('feet', 'position', 'hip_origin_z', 'quat')
            } if args.deployment_start else None
            trace = capture(env, policy, fn, seconds, initial=init)
            traces[label] = trace
            for i, case in enumerate(cases):
                ids = (case_id == i).nonzero().flatten().cpu()
                for window_label, window in windows(case):
                    initial = held_pose if window_label == 'takeover' else None
                    rows.append(dict(run=label, segment=window_label,
                                     **summarized(trace, case, ids, window, q0, args.terrain,
                                                  front_hip_ids, body_weight, initial)))
            print('EVALUATED', label, 'terminations', int(trace['failed'].sum()), flush=True)
            return trace
        if args.terrain == 'pose':
            for label, policy in models.items():
                reset()
                hold_nominal()
                t = capture(env, policy, lambda _: zeros, 6.)
                assert t['valid'][-1].all()
                donors[label] = {k: t[k][-1].to(env.device) for k in ('q', 'quat', 'position')}
            for pose_label, donor in donors.items():
                for label, policy in models.items():
                    default = reset()
                    pos = default['position'].clone()
                    pos[:, 2] = donor['position'][:, 2]
                    robot.write_root_pose_to_sim(torch.cat((pos, donor['quat']), -1))
                    robot.write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device))
                    robot.write_joint_state_to_sim(donor['q'], torch.zeros_like(donor['q']))
                    base.sim.forward()
                    base.scene.update(dt=0.)
                    torch.testing.assert_close(robot.data.joint_pos.torch, donor['q'])
                    torch.testing.assert_close(robot.data.root_pos_w.torch, pos)
                    collect(f'{label}_from_{pose_label}', policy, lambda _: motion, 8.,
                            lambda _: [('first_1s', (0., 1.)), ('first_2s', (0., 2.)),
                                       ('steady', (3., 8.))], init=donor)
                assert len({initials[f'{label}_from_{pose_label}'] for label in models}) == 1
        else:
            dynamic = list(cases).index('move_stop_move') if 'move_stop_move' in cases else None
            def cmd(t):
                if stop_steps is not None:
                    if t < 2.:
                        return zeros
                    return motion.masked_fill((round(t / base.step_dt) >= stop_steps)[:, None], 0.)
                if args.deployment_start and t < 2.:
                    return zeros
                # Start from a common, physically settled position target. The
                # stop sequence gets an extra zero window during the rollout.
                c = motion.clone()
                if args.transition_probe:
                    c[:, 0] = c.new_tensor([transition_speed(case, t) for case in cases]).repeat(replicas)
                    return c
                if args.video and args.terrain == 'plane':
                    for _, (start, end), value in video_sequence:
                        if start <= t < end:
                            return torch.tensor(value, device=env.device).expand_as(c)
                    raise ValueError(f'Unscheduled video time {t}')
                if dynamic is not None and 6 <= t < 10:
                    c[case_id == dynamic] = 0.
                return c
            def windows(case):
                if stop_steps is not None:
                    return [('approach', (3., 6.)), ('all_stopped', (9., 10.))]
                if args.transition_probe:
                    zero_at = STOP_S if case == 'step' else STOP_S + RAMP_S
                    return [('start', (START_S, START_S + 1.6)),
                            ('cruise', (4., 7.5)), ('brake', (STOP_S, STOP_S + 1.6)),
                            ('settled', (zero_at + 2., zero_at + 4.)),
                            ('late_stop', (16., 20.))]
                if args.video and args.terrain == 'plane':
                    return [(label, (start, min(end, play_duration))) for label, (start, end), _ in video_sequence
                            if start < play_duration]
                if case == 'stand':
                    return [('takeover', (0., 2.)), ('steady', (12., 20.))]
                if case == 'move_stop_move':
                    return [('initial_motion', (2., 6.)), ('stopped', (8., 10.)),
                            ('restart', (10., 12.)), ('steady', (12., 20.))]
                if args.deployment_start:
                    return [('takeover', (0., 2.)), ('first_step', (2., 3.)), ('steady', (2., 20.))]
                return [('takeover', (0., 2.)), ('steady', (2., 20.))]
            for label, policy in models.items():
                reset()
                hold_nominal()
                collect(label, policy, cmd, play_duration, windows)
            assert len(set(initials.values())) == 1, initials
        if args.video and len(list((args.output / 'clips').glob('clip_*.mp4'))) != len(models):
            raise RuntimeError(f'Expected one recorded clip per checkpoint in {args.output / "clips"}')
        args.output.mkdir(parents=True, exist_ok=args.video)
        torch.save(traces, args.output/'trace.pt')
        terrain_atlas = None
        if args.terrain == 'rough':
            terrain = base.scene.terrain
            terrain_atlas = {
                case: {'columns': terrain.terrain_types[case_id == i].tolist(),
                       'levels': terrain.terrain_levels[case_id == i].tolist()}
                for i, case in enumerate(cases)
            }
        report = dict(terrain=args.terrain, seed=args.seed, initial_state_sha256=initials, terrain_atlas=terrain_atlas,
                      tile_origins=initial_origins, body_weight_N=body_weight,
                      checkpoint_sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
                                         for k, v in checkpoints.items()},
                      cases=list(cases), results=rows)
        if args.dynamics == 'aligned-nominal':
            report['nominal_dynamics'] = dict(
                joint_friction_nm=cfg.scene.robot.nominal_friction_nm,
                action_delay_s=cfg.actions.JointPositionAction.delay_steps[0] * base.physics_dt,
                dq_shift_ms=cfg.scene.robot.dq_shift_ms, dq_tau_ms=cfg.scene.robot.dq_tau_ms)
        if args.action_delay_ms is not None:
            queue = base.action_manager.get_term('JointPositionAction').target_delay
            assert (queue.lags == round(args.action_delay_ms / (base.physics_dt * 1000.))).all()
            report['action_delay_only_ms'] = args.action_delay_ms
        if args.rough_levels or args.rough_tile:
            report['terrain_family_by_column'] = terrain_columns(generator.sub_terrains, generator.num_cols)
        if args.deployment_start:
            report['deployment_start'] = dict(action_ramp_s=1., first_motion_s=2.)
        if args.transition_probe:
            report['transition_probe'] = dict(mode=args.transition_probe, start_s=START_S, stop_s=STOP_S, ramp_s=RAMP_S,
                                              forward_m_s=FORWARD_SPEED, above_deadzone_min_m_s=MIN_RAMP_SPEED)
        if stop_steps is not None:
            report['staggered_stops'] = dict(step_dt_s=base.step_dt, motion_start_s=2.,
                                             stop_step_by_env=stop_steps.tolist())
        (args.output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print('STANDING_COMPARISON_OK', args.output, flush=True)
    finally:
        env.close()


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    launcher.app.close(exit_code=1)
else:
    launcher.app.close()
