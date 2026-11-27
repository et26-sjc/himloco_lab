"""Penalize persistent heading drift during explicitly sampled straight motion."""
import math

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi


class StraightYawDrift(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        window = cfg.params['window_s']
        deadband = cfg.params['deadband_rad_s']
        scale = cfg.params['scale_rad_s']
        if not (0. < window < math.inf and 0. <= deadband < math.inf and 0. < scale < math.inf):
            raise ValueError('Straight yaw drift requires a positive finite window and scale, and a finite deadband >= 0.')
        self._window_steps = max(1, round(window / env.step_dt))
        self._window_duration = self._window_steps * env.step_dt
        self._deltas = torch.zeros((self._window_steps, env.num_envs), device=env.device)
        self._sum = torch.zeros_like(self._deltas[0])
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._previous_heading = torch.full_like(self._sum, torch.nan)
        self._command_counter = torch.full_like(self._count, -1)
        self._cursor = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._sum[ids] = 0.
        self._count[ids] = 0
        self._previous_heading[ids] = torch.nan
        self._command_counter[ids] = -1

    def __call__(self, env, command_name: str, asset_cfg: SceneEntityCfg, height_sensor_cfg: SceneEntityCfg,
                 window_s: float, deadband_rad_s: float, scale_rad_s: float):
        term = env.command_manager.get_term(command_name)
        command = term.command
        straight = term.is_straight_env & (command[:, 0] > 0.) & (command[:, 1:] == 0.).all(dim=-1)

        # Fade the cost out as the ground under the body becomes less level.
        heights = env.scene[height_sensor_cfg.name].data.ray_hits_w.torch[..., 2]
        relief = heights.amax(dim=-1) - heights.amin(dim=-1)
        flatness = torch.where(heights.isfinite().all(dim=-1), ((0.08 - relief) / 0.06).clamp(0., 1.), 0.)

        heading = env.scene[asset_cfg.name].data.heading_w.torch
        delta = wrap_to_pi(heading - self._previous_heading)
        usable = straight & (flatness > 0.) & delta.isfinite()
        same_segment = usable & (term.command_counter == self._command_counter)
        self._count.mul_(same_segment)
        self._sum.mul_(same_segment)

        # During refill, entries from a previous segment are overwritten before
        # they participate in the sum. Partial reset leaves other rows intact.
        slot = self._deltas[self._cursor]
        self._sum.sub_(torch.where(self._count == self._window_steps, slot, 0.))
        slot.copy_(torch.where(usable, delta, 0.))
        self._sum.add_(slot)
        self._count.add_(usable).clamp_(max=self._window_steps)
        self._cursor = (self._cursor + 1) % self._window_steps
        self._previous_heading.copy_(heading)
        self._command_counter.copy_(term.command_counter)

        yaw_rate = self._sum.abs() / self._window_duration
        excess = ((yaw_rate - deadband_rad_s) / scale_rad_s).clamp(0., 1.)
        return excess.square() * flatness * (self._count == self._window_steps)
