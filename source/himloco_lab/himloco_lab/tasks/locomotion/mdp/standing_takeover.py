"""Go1 posture costs for zero-command policy takeover."""

import math

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def front_hip_outward_cost(target, reference, deadband_rad=0.05, scale_rad=0.10):
    """Mean squared excess over the outward deadband for FL then FR."""
    error = target - reference
    outward = torch.stack((error[:, 0], -error[:, 1]), dim=-1)
    return ((outward - deadband_rad) / scale_rad).clamp(0.0, 1.0).square().mean(dim=-1)


def height_shortfall_cost(height, floor, scale_m=0.04):
    """Bounded squared cost below the terrain-relative height floor."""
    return ((floor - height) / scale_m).clamp(0.0, 1.0).square()


def dual_height_shortfall_cost(center_height, front_height, center_floor_m, front_floor_m, scale_m=0.04):
    """Use the worse of the two deficits, so a common drop contributes once."""
    deficit = torch.maximum(center_floor_m - center_height, front_floor_m - front_height)
    return height_shortfall_cost(-deficit, 0.0, scale_m)


def _select_rays(starts, x_min, x_max, y_max, device):
    mask = (starts[:, 0] >= x_min) & (starts[:, 0] <= x_max) & (starts[:, 1].abs() <= y_max)
    indices = mask.nonzero(as_tuple=True)[0]
    if not indices.numel():
        raise ValueError('The Go1 takeover terrain patch has no scanner rays.')
    return indices.to(device)


def _ray_starts(env, sensor_cfg):
    pattern = env.scene[sensor_cfg.name].cfg.pattern_cfg
    return pattern.func(pattern, 'cpu')[0]


def _flatness(hits):
    finite = hits.isfinite()
    values = torch.where(finite, hits, 0.0)
    span = values.amax(dim=-1) - values.amin(dim=-1)
    return ((0.08 - span) / 0.06).clamp(0.0, 1.0) * finite.all(dim=-1)


class StandingFrontHipTarget(ManagerTermBase):
    """Penalize outward front-hip requests at zero command on level ground."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        starts = _ray_starts(env, cfg.params['height_sensor_cfg'])
        self._footprint = _select_rays(starts, -0.4001, 0.4001, 0.3001, env.device)

    def __call__(self, env, command_name: str, action_name: str, asset_cfg: SceneEntityCfg,
                 height_sensor_cfg: SceneEntityCfg, deadband_rad: float = 0.05, scale_rad: float = 0.10):
        # This task preserves the same joint order in the action and articulation.
        # Read the absolute target after scaling and clipping, before the delay queue.
        target = env.action_manager.get_term(action_name).processed_actions[:, asset_cfg.joint_ids]
        reference = env.scene[asset_cfg.name].data.default_joint_pos.torch[:, asset_cfg.joint_ids]
        standing = env.command_manager.get_term(command_name).effective_standing
        hits = env.scene[height_sensor_cfg.name].data.ray_hits_w.torch[:, self._footprint, 2]
        return front_hip_outward_cost(target, reference, deadband_rad, scale_rad) * standing * _flatness(hits)


class StandingHeightFloor(ManagerTermBase):
    """Encourage trunk clearance at the center and front during level stance."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        starts = _ray_starts(env, cfg.params['height_sensor_cfg'])
        self._footprint = _select_rays(starts, -0.4001, 0.4001, 0.3001, env.device)
        # The front hips are about 0.19 m ahead of the trunk in the yaw-aligned grid.
        self._front = _select_rays(starts, 0.0999, 0.3001, 0.2001, env.device)
        self._standing_time = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self._standing_time[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, command_name: str, asset_cfg: SceneEntityCfg, height_sensor_cfg: SceneEntityCfg,
                 base_height_sensor_cfg: SceneEntityCfg, center_floor_m: float = 0.275, front_floor_m: float = 0.281,
                 scale_m: float = 0.04, ramp_s: float = 0.3):
        if not math.isfinite(ramp_s) or ramp_s <= 0.0:
            raise ValueError('The Go1 takeover height ramp must be finite and positive.')
        standing = env.command_manager.get_term(command_name).effective_standing
        self._standing_time.add_(env.step_dt).mul_(standing)
        ramp = (self._standing_time / ramp_s).clamp(max=1.0)

        wide_hits = env.scene[height_sensor_cfg.name].data.ray_hits_w.torch[..., 2]
        center_hits = env.scene[base_height_sensor_cfg.name].data.ray_hits_w.torch[..., 2]
        front_hits = wide_hits[:, self._front]
        center_valid = center_hits.isfinite()
        front_valid = front_hits.isfinite()
        center_ground = torch.where(center_valid, center_hits, 0.0).mean(dim=-1)
        front_ground = torch.where(front_valid, front_hits, 0.0).mean(dim=-1)
        terrain_weight = _flatness(wide_hits[:, self._footprint]) * center_valid.all(dim=-1) * front_valid.all(dim=-1)

        data = env.scene[asset_cfg.name].data
        center_height = data.root_pos_w.torch[:, 2] - center_ground
        front_height = data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2].mean(dim=-1) - front_ground
        cost = dual_height_shortfall_cost(center_height, front_height, center_floor_m, front_floor_m, scale_m)
        return cost * ramp * terrain_weight
