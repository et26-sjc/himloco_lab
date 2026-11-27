"""Reset-time PD dynamics and a physics-rate acceleration integral."""

import torch

from .aligned_articulation import Go1AlignedArticulation


class Go1StandingCurriculumArticulation(Go1AlignedArticulation):
    def _initialize_impl(self):
        super()._initialize_impl()
        self._acceleration_sum = self.data.default_joint_pos.torch.new_zeros(self.num_instances)
        self._acceleration_samples = 0
        self._collect_acceleration = False

    def begin_policy_step(self):
        self._acceleration_sum.zero_()
        self._acceleration_samples = 0
        self._collect_acceleration = True

    def update(self, dt):
        super().update(dt)
        if dt > 0. and self._collect_acceleration:
            self._acceleration_sum.add_(self.data.joint_acc.torch.square().sum(-1))
            self._acceleration_samples += 1

    def acceleration_cost(self, expected_steps):
        if self._acceleration_samples != expected_steps:
            raise RuntimeError(f"Expected {expected_steps} Go1 physics updates per action, got {self._acceleration_samples}")
        return self._acceleration_sum / expected_steps

    def reset_with_curriculum(self, ids, amplitude, gain_range, *, nominal):
        qd = self.data.joint_vel.torch[ids]
        scale = qd.new_ones((len(ids), 1))
        if nominal:
            friction = self._nominal_friction.expand_as(qd)
            kp, kd = scale, scale
        else:
            u = torch.rand_like(scale)
            friction = torch.lerp(self._friction_ranges[:, 0], self._friction_ranges[:, 1], u) * amplitude
            scale = scale.uniform_(*self.cfg.dq_scale_range) * amplitude
            gain = 1. + (2. * torch.rand((len(ids), 2), device=self.device) - 1.) * (gain_range * (amplitude > 0.))
            kp, kd = gain[:, :1], gain[:, 1:]
        self.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=friction.contiguous(), joint_dynamic_friction_coeff=friction.contiguous(),
            joint_viscous_friction_coeff=torch.zeros_like(qd), env_ids=ids,
        )
        self.reported_velocity.reset(ids, qd, scale)
        motor = self.actuators["base_legs"]
        motor.stiffness[ids] = self._default_kp[ids] * kp
        motor.damping[ids] = self._default_kd[ids] * kd
