"""Physics-rate target delivery and reported joint velocity for the Go1 PD task."""

import math

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


class PositionTargetDelay:
    """One delay per robot. Partial resets prefill only those robots' queues."""

    def __init__(self, hold_target: torch.Tensor, delay_steps: tuple[int, ...]):
        if not delay_steps or any(type(step) is not int or step < 0 for step in delay_steps):
            raise ValueError("Action delays must be nonnegative integer physics steps")
        self.hold_target = hold_target
        self.choices = torch.tensor(delay_steps, device=hold_target.device)
        self.lags = torch.empty(len(hold_target), dtype=torch.long, device=hold_target.device)
        self._rows = torch.arange(len(hold_target), device=hold_target.device)
        self._history = hold_target.repeat(max(delay_steps) + 1, 1, 1)
        self._cursor = 0
        self.reset(slice(None))

    def reset(self, ids, lags=None):
        count = len(self._rows[ids])
        if lags is None:
            lags = (self.choices[0] if len(self.choices) == 1 else
                    self.choices[torch.randint(len(self.choices), (count,), device=self.lags.device)])
        self.lags[ids] = lags
        self._history[:, ids] = self.hold_target[ids]

    def step(self, target: torch.Tensor) -> torch.Tensor:
        self._history[self._cursor].copy_(target)
        delivered = self._history[(self._cursor - self.lags) % len(self._history), self._rows]
        self._cursor = (self._cursor + 1) % len(self._history)
        return delivered


class ReportedJointVelocity:
    """Low-pass the mechanical velocity, then read the fractional-age history."""

    def __init__(self, initial: torch.Tensor, dt: float, shift_ms: float, tau_ms: float, max_scale: float):
        if not all(math.isfinite(x) and x >= 0 for x in (shift_ms, tau_ms)) or dt <= 0 or max_scale <= 0:
            raise ValueError("Reported velocity requires nonnegative timing and a positive physics step/scale")
        self._age_steps = shift_ms / (dt * 1000.0)
        self._tau_over_dt = tau_ms / (dt * 1000.0)
        self._filtered = initial.clone()
        self._history = initial.repeat(math.floor(self._age_steps * max_scale) + 2, 1, 1)
        self._rows = torch.arange(len(initial), device=initial.device)
        self._floor_age = torch.zeros_like(self._rows)
        self._fraction = initial.new_zeros((len(initial), 1))
        self._alpha = torch.zeros_like(self._fraction)
        self._cursor = 0

    def reset(self, ids, mechanical: torch.Tensor, scale: torch.Tensor):
        age = self._age_steps * scale
        self._floor_age[ids] = age[:, 0].floor().long()
        self._fraction[ids] = age.frac()
        if self._tau_over_dt:
            tau_steps = (self._tau_over_dt * scale).clamp_min(torch.finfo(scale.dtype).tiny)
            self._alpha[ids] = (-1.0 / tau_steps).exp()
        else:
            self._alpha[ids] = 0.
        self._filtered[ids] = mechanical
        self._history[:, ids] = mechanical

    def step(self, mechanical: torch.Tensor):
        self._filtered.lerp_(mechanical, 1.0 - self._alpha)
        self._cursor = (self._cursor + 1) % len(self._history)
        self._history[self._cursor].copy_(self._filtered)

    def value(self) -> torch.Tensor:
        newer = self._cursor - self._floor_age
        return torch.lerp(self._history[newer % len(self._history), self._rows],
                          self._history[(newer - 1) % len(self._history), self._rows], self._fraction)


class DelayedJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        hold_target = self._asset.data.default_joint_pos.torch[:, self._joint_ids].clone()
        self.target_delay = PositionTargetDelay(hold_target, cfg.delay_steps)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.target_delay.reset(ids, lags=self._reset_lags(ids))
        self._processed_actions[ids] = self.target_delay.hold_target[ids]

    def _reset_lags(self, ids):
        return None

    def apply_actions(self):
        delivered = self.target_delay.step(self.processed_actions)
        self._asset.actuators.target_command.set_position_index(value=delivered, joint_ids=self._joint_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_steps: tuple[int, ...] = (2, 3, 4)


def reported_joint_velocity(env) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.reported_velocity.value() - robot.data.default_joint_vel.torch


def reset_aligned_dynamics(env, env_ids):
    env.scene["robot"].reset_aligned_dynamics(env_ids)
