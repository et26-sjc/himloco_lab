"""Expose the Go1 policy to the zero-yaw forward commands used in deployment."""
import math

import torch
from isaaclab.utils import configclass

from .standing_commands import StandingVelocityCommand
from .standing_commands_cfg import StandingVelocityCommandCfg


class StraightVelocityCommand(StandingVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0. <= cfg.straight_probability <= 1.:
            raise ValueError('straight_probability must be in [0, 1]')
        low, high = cfg.straight_vx_range
        if not (max(0., cfg.min_command_norm) < low <= high < math.inf):
            raise ValueError('straight_vx_range must be finite, forward, and above the planar deadzone')
        self.is_straight_env = torch.zeros_like(self.is_standing_env)
        self._straight_steps = torch.zeros_like(self._moving_steps)

    def _resample_command(self, env_ids):
        ids = self._ids(env_ids)
        super()._resample_command(ids)
        self.is_straight_env[ids] = False
        if self.cfg.straight_probability == 0.:
            return

        low, high = self.cfg.straight_vx_range
        vx = self.vel_command_b[ids, 0]
        eligible = ~self.is_standing_env[ids] & (vx >= low) & (vx <= high)
        selected = ids[eligible & (torch.rand(len(ids), device=self.device) < self.cfg.straight_probability)]
        # Keep the sampled forward speed and duration. A zero yaw-rate command
        # remains zero even when the robot drifts away from its sampled heading.
        self.vel_command_b[selected, 1:] = 0.
        self.is_heading_env[selected] = False
        self.is_straight_env[selected] = True

    def _update_metrics(self):
        super()._update_metrics()
        self._straight_steps += self.is_straight_env

    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        if not len(ids):
            return {}
        straight, moving = torch.stack((self._straight_steps[ids].sum(), self._moving_steps[ids].sum())).tolist()
        metrics = super().reset(ids)
        self._straight_steps[ids] = 0.
        if moving > 0.:
            metrics['straight_motion_fraction'] = straight / moving
        return metrics


@configclass
class StraightVelocityCommandCfg(StandingVelocityCommandCfg):
    class_type: type = StraightVelocityCommand
    straight_probability: float = 0.20  # conditional on eligible forward segments
    straight_vx_range: tuple[float, float] = (0.25, 1.0)  # m/s
