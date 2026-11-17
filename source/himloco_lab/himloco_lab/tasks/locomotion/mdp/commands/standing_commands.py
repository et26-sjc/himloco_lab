"""Standing coverage for the isolated Go1 PD posture experiment."""
from __future__ import annotations

import torch

from .commands import UniformLevelVelocityCommand


class StandingVelocityCommand(UniformLevelVelocityCommand):
    """Initial stop -> move -> middle stop -> ordinary motion sampling.

    A random subset of episodes stays stopped throughout. All buffers belong to
    individual environments: partial resets cannot restart another env's schedule.
    Play can disable scheduling while retaining effective-zero-command semantics.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        for name in ('initial_stand_time_range', 'middle_stand_time_range', 'first_motion_time_range'):
            low, high = getattr(cfg, name)
            if not (0 < low <= high):
                raise ValueError(f'Invalid {name}: {(low, high)}')
        if not 0 <= cfg.rel_standing_envs <= 1:
            raise ValueError('rel_standing_envs must be a probability')
        if cfg.zero_linear_epsilon < 0 or cfg.zero_yaw_epsilon < 0:
            raise ValueError('Zero-command tolerances must be nonnegative')
        self.phase = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.whole_episode_standing = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.effective_standing = torch.zeros_like(self.whole_episode_standing)
        self._standing_steps = torch.zeros(self.num_envs, device=self.device)
        self._standing_pose_sum = torch.zeros_like(self._standing_steps)
        self._moving_steps = torch.zeros_like(self._standing_steps)
        self._moving_error_xy = torch.zeros_like(self._standing_steps)
        self._moving_error_yaw = torch.zeros_like(self._standing_steps)

    def _ids(self, env_ids):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)[env_ids]
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        if not len(ids):
            return {}
        # Snapshot completed-episode diagnostics before the native reset logs and
        # zeros counters. Pure standing episodes must not log fake zero motion error.
        total = float(self._step_count[ids].sum())
        standing = float(self._standing_steps[ids].sum())
        moving = float(self._moving_steps[ids].sum())
        extra = {}
        if total > 0:
            extra['standing_fraction'] = standing / total
            extra['standing_seconds'] = float(self._standing_steps[ids].mean()) * self._env.step_dt
        if standing > 0:
            extra['standing_posture_l1'] = float(self._standing_pose_sum[ids].sum()) / standing
        if moving > 0:
            extra['moving_error_vel_xy'] = float(self._moving_error_xy[ids].sum()) / moving
            extra['moving_error_vel_yaw'] = float(self._moving_error_yaw[ids].sum()) / moving
        self.phase[ids] = -1
        if self.cfg.standing_schedule:
            self.whole_episode_standing[ids] = torch.rand(len(ids), device=self.device) < self.cfg.rel_standing_envs
        else:
            self.whole_episode_standing[ids] = False
        result = super().reset(ids)
        for buf in (self._standing_steps, self._standing_pose_sum, self._moving_steps,
                    self._moving_error_xy, self._moving_error_yaw):
            buf[ids] = 0
        result.update(extra)
        return result

    def _resample_command(self, env_ids):
        ids = self._ids(env_ids)
        super()._resample_command(ids)
        if self.cfg.standing_schedule:
            self.phase[ids] = (self.phase[ids] + 1).clamp(max=3)
            for phase, duration in ((0, self.cfg.initial_stand_time_range),
                                    (1, self.cfg.first_motion_time_range),
                                    (2, self.cfg.middle_stand_time_range)):
                selected = ids[self.phase[ids] == phase]
                self.time_left[selected] = torch.empty(len(selected), device=self.device).uniform_(*duration)
            self.is_standing_env[ids] = self.whole_episode_standing[ids] | (
                (self.phase[ids] == 0) | (self.phase[ids] == 2)
            )
            # No resampling is necessary in all-standing episodes; native reset
            # starts their next schedule. This also avoids hidden heading changes.
            self.time_left[ids[self.whole_episode_standing[ids]]] = 1.e9
        else:
            self.is_standing_env[ids] = False
        self.vel_command_b[ids[self.is_standing_env[ids]]] = 0.
        self._refresh_effective_standing()

    def _refresh_effective_standing(self):
        self.effective_standing.copy_(
            (self.vel_command_b[:, :2].norm(dim=-1) <= self.cfg.zero_linear_epsilon)
            & (self.vel_command_b[:, 2].abs() <= self.cfg.zero_yaw_epsilon)
        )

    def _update_command(self):
        super()._update_command()
        # Heading must never overwrite a scheduled stop. Natural planar deadzone
        # stops count too, but a nonzero yaw command (even 0.05rad/s) is motion.
        self.vel_command_b[self.is_standing_env] = 0.
        self._refresh_effective_standing()

    def _update_metrics(self):
        super()._update_metrics()
        stand = self.effective_standing
        moving = ~stand
        posture = (self.robot.data.joint_pos.torch - self.robot.data.default_joint_pos.torch).abs().sum(-1)
        self._standing_steps += stand
        self._standing_pose_sum += posture * stand
        self._moving_steps += moving
        self._moving_error_xy += (
            self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b.torch[:, :2]
        ).norm(dim=-1) * moving
        self._moving_error_yaw += (
            self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b.torch[:, 2]
        ).abs() * moving
