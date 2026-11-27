"""Go1 contact costs for standing and walking."""

import math

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


class StandingFootSupport(ManagerTermBase):
    """Encourage every foot to bear load, then favor left/right balance on flat ground."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._standing_time = torch.zeros(env.num_envs, device=env.device)
        self._support = torch.zeros(env.num_envs, 4, device=env.device)
        self._load = torch.zeros_like(self._support)
        self._body_weight = None
        self._alpha = -math.expm1(-env.step_dt / 0.1)
        self._gravity = abs(env.cfg.sim.gravity[2])

        scanner = env.scene[cfg.params['height_sensor_cfg'].name]
        pattern = scanner.cfg.pattern_cfg
        starts, _ = pattern.func(pattern, 'cpu')
        # Sample the nominal foot area in the yaw-aligned scan, including the front and rear feet.
        in_footprint = (starts[:, 0].abs() <= 0.4001) & (starts[:, 1].abs() <= 0.3001)
        self._footprint_rays = in_footprint.nonzero(as_tuple=True)[0].to(env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._standing_time[ids] = 0.
        self._support[ids] = 0.
        self._load[ids] = 0.

    def __call__(self, env, command_name: str, sensor_cfg: SceneEntityCfg, height_sensor_cfg: SceneEntityCfg,
                 min_load_fraction: float = 0.10, balance_deadband: float = 0.05, balance_scale: float = 0.20,
                 ramp_s: float = 0.3, smooth_balance: bool = False):
        if not math.isfinite(ramp_s) or ramp_s <= 0.:
            raise ValueError('Standing foot support ramp_s must be finite and positive.')
        if self._body_weight is None:
            # Base mass is randomized at startup, after the Isaac Lab reward manager is built.
            self._body_weight = env.scene['robot'].data.body_mass.torch.sum(-1, keepdim=True) * self._gravity

        standing = env.command_manager.get_term(command_name).effective_standing
        self._standing_time.add_(env.step_dt).mul_(standing)
        ramp = (self._standing_time / ramp_s).clamp(max=1.)

        force = env.scene[sensor_cfg.name].data.net_normal_forces_w.torch[:, sensor_cfg.body_ids, 2]
        load = (force / self._body_weight).clamp(0., 1.)
        # Clip support before filtering, so a brief impact cannot replace sustained load.
        self._support.lerp_((load / min_load_fraction).clamp(max=1.), self._alpha)
        self._load.lerp_(load, self._alpha)

        hits = env.scene[height_sensor_cfg.name].data.ray_hits_w.torch[:, self._footprint_rays, 2]
        span = hits.amax(-1) - hits.amin(-1)
        flatness = torch.where(hits.isfinite().all(-1), ((0.08 - span) / 0.06).clamp(0., 1.), 0.)

        shortfall = (1. - self._support).mean(-1)
        # The configured order is FL, FR, RL, RR. Opposite imbalances cannot cancel across pairs.
        pair_difference = (self._load[:, 0::2] - self._load[:, 1::2]).abs()
        imbalance = ((pair_difference - balance_deadband) / 0.20).clamp_min(0.)
        if smooth_balance:
            # Preserve the lower half of the linear curve. The tail approaches 1
            # smoothly and still distinguishes large post-stop load differences.
            tail = (imbalance - 0.5).clamp_min(0.)
            imbalance = imbalance.clamp_max(0.5) - 0.5 * torch.expm1(-2. * tail)
        else:
            imbalance = imbalance.clamp_max(1.)
        imbalance = imbalance.mean(-1)
        balance_gate = flatness * self._support.amin(-1)
        return ramp * ((0.25 + 0.75 * flatness) * shortfall + balance_scale * balance_gate * imbalance)


def stance_slip(env, command_name: str, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """Cost of world-horizontal foot motion during sustained loaded contact."""
    contact = env.scene[sensor_cfg.name].data
    force = contact.net_normal_forces_w.torch[:, sensor_cfg.body_ids, 2]
    established = contact.current_contact_time.torch[:, sensor_cfg.body_ids] >= 0.03
    loaded = ((force - 2.) / 3.).clamp(0., 1.) * established
    foot_speed = env.scene[asset_cfg.name].data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    slip = ((foot_speed - 0.04) / 0.30).clamp(0., 1.)

    command = env.command_manager.get_command(command_name)
    translation = (command[:, :2].norm(dim=-1) - 0.15) / 0.15
    rotation = (command[:, 2].abs() - 0.10) / 0.20
    moving = torch.maximum(translation, rotation).clamp(0., 1.)
    return moving * (loaded * slip).mean(-1)
