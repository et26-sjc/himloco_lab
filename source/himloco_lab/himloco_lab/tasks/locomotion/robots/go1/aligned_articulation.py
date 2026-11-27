"""PhysX-specific hooks for Go1 passive friction and velocity reporting."""

import math

import torch
from isaaclab.sim import SimulationContext
from isaaclab_physx.assets import Articulation

from .aligned_dynamics import ReportedJointVelocity


class Go1AlignedArticulation(Articulation):
    def _initialize_impl(self):
        super()._initialize_impl()
        cfg = self.cfg
        scales = (cfg.dq_scale_range, cfg.pd_gain_scale_range)
        if any(not (0 < low <= high < math.inf) for low, high in scales):
            raise ValueError("Go1 alignment scale ranges must be finite, positive, and ordered")
        if any(not (0 <= low <= high < math.inf) for low, high in cfg.friction_ranges_nm.values()):
            raise ValueError("Go1 friction ranges must be finite, nonnegative, and ordered")
        joints = [tuple(name.split("_")[:2]) for name in self.joint_names]
        self._friction_ranges = self.data.default_joint_vel.torch.new_tensor(
            [cfg.friction_ranges_nm[kind] for _, kind in joints])
        self._nominal_friction = self._friction_ranges.new_tensor(
            [cfg.nominal_friction_nm[kind][int(leg in ("RL", "RR"))] for leg, kind in joints])
        if not torch.isfinite(self._nominal_friction).all() or (self._nominal_friction < 0).any():
            raise ValueError("Nominal Go1 friction must be finite and nonnegative")
        dt = SimulationContext.instance().get_physics_dt()
        self.reported_velocity = ReportedJointVelocity(
            self.data.default_joint_vel.torch, dt, cfg.dq_shift_ms, cfg.dq_tau_ms,
            max(1.0, cfg.dq_scale_range[1]),
        )
        motor = self.actuators["base_legs"]
        self._default_kp, self._default_kd = motor.stiffness.clone(), motor.damping.clone()

    def update(self, dt: float):
        super().update(dt)
        if dt > 0.0:
            self.reported_velocity.step(self.data.joint_vel.torch)

    def reset_aligned_dynamics(self, env_ids):
        # The reset event follows joint state writes and pre-reset final_obs.
        # Seed the next episode's report with its own mechanical velocity.
        qd = self.data.joint_vel.torch[env_ids]
        if self.cfg.randomize_alignment:
            u = torch.rand_like(qd[:, :1])
            fc = torch.lerp(self._friction_ranges[:, 0], self._friction_ranges[:, 1], u)
            low, high = self.cfg.dq_scale_range
            dq_scale = torch.empty_like(u).uniform_(low, high)
        else:
            fc = self._nominal_friction.expand_as(qd)
            dq_scale = torch.ones_like(qd[:, :1])

        self.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=fc.contiguous(), joint_dynamic_friction_coeff=fc.contiguous(),
            joint_viscous_friction_coeff=torch.zeros_like(qd), env_ids=env_ids,
        )
        self.reported_velocity.reset(env_ids, qd, dq_scale)
        low, high = self.cfg.pd_gain_scale_range
        if self.cfg.randomize_alignment and (low, high) != (1.0, 1.0):
            kp_kd = qd.new_empty((len(qd), 2)).uniform_(low, high)
            motor = self.actuators["base_legs"]
            motor.stiffness[env_ids] = self._default_kp[env_ids] * kp_kd[:, :1]
            motor.damping[env_ids] = self._default_kd[env_ids] * kp_kd[:, 1:]
