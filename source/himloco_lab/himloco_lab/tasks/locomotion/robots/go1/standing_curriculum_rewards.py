"""PhysX contact, takeover gates, and terrain-relative rewards for Go1 PD."""

import math
import torch

from isaaclab.utils.math import wrap_to_pi

from .standing_curriculum_commands import STAIRS_DOWN
from .standing_env_cfg import GO1_FOOT_NAMES

LEG_LINKS = tuple(f"{leg}_{segment}" for leg in ("FL", "FR", "RL", "RR") for segment in ("thigh", "calf"))


def stance_height_cost(heights):
    """Center takes priority, symmetry between the two ends, no double-counted drop."""
    deficit = ((.28 - heights) / .04).clamp(0., 1.).square()
    return .30 * deficit[:, 0] + .10 * (deficit[:, 1:].amax(-1) - deficit[:, 0]).clamp_min(0.)


def leg_contact_cost(leg_force):
    """Input [env, physics tick, leg] has the larger norm of thigh/calf per leg."""
    return ((leg_force - 3.) / 9.).clamp(0., 1.).mean(dim=(1, 2))


def foot_support_sample(contact_history, foot_ids, body_weight):
    """Two adjacent physics samples of vertical load on the named feet."""
    foot_forces = contact_history[:, :, foot_ids, 2].clamp_min(0.)
    loaded = foot_forces.sum(-1) >= .25 * body_weight
    ready = (loaded[:, :-1] & loaded[:, 1:]).any(-1)
    return ready, (foot_forces[:, 0] / body_weight).clamp(0., 1.)


class StandingMeasurements:
    """One physical sample per native policy step, shared by the reward terms."""

    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        self.contacts = env.scene["contact_forces"]
        self.foot_ids = [self.contacts.body_names.index(name) for name in GO1_FOOT_NAMES]
        self.ground_contacts = [env.scene[f"ground_contact_{name}"] for name in LEG_LINKS]
        self.hip_ids = [self.robot.body_names.index(f"{leg}_hip") for leg in ("FL", "FR", "RL", "RR")]
        self.scanner = env.scene["height_scanner"]
        self.center_scanner = env.scene["base_height_scanner"]
        pattern = self.scanner.cfg.pattern_cfg
        starts, _ = pattern.func(pattern, "cpu")
        x, y = starts[:, :2].T
        footprint = (x.abs() <= .4001) & (y.abs() <= .3001)
        patch = (x.abs() >= .0999) & (x.abs() <= .3001) & (y.abs() <= .2001)
        self.footprint, self.front, self.rear = (mask.nonzero(as_tuple=True)[0].to(env.device)
                                                 for mask in (footprint, patch & (x > 0), patch & (x < 0)))
        self.xy = starts[footprint, :2].to(env.device)
        self.plane_fit = torch.linalg.pinv(starts[footprint, :2]).to(env.device)
        self.action = env.action_manager.get_term("JointPositionAction")
        self.command = env.command_manager.get_term("base_velocity")
        self.alpha = -math.expm1(-env.step_dt / .1)
        zeros = torch.zeros(env.num_envs, device=env.device)
        self.grounded = zeros.bool()
        self.was_standing = zeros.bool()
        self.has_motion = zeros.bool()
        self.stand_time = zeros.clone()
        self.command_time = zeros.clone()
        self.previous_command_counter = zeros.long() - 1
        self.yaw_reference = zeros.clone()
        self.episode_steps = zeros.long()
        self.filtered_support = zeros[:, None].expand(-1, 4).clone()
        self.filtered_load = self.filtered_support.clone()
        self._sample_step = -1
        is_hip = torch.tensor(["_hip_" in name for name in self.robot.joint_names], device=env.device)
        self.pose_deadband = torch.where(is_hip, .08, .06)
        self.pose_scale = torch.where(is_hip, .12, .20)
        self.pose_weight = torch.where(is_hip, 2., 1.)
        self.pose_weight /= self.pose_weight.sum()

    def reset(self, ids):
        for field in (self.grounded, self.was_standing, self.has_motion, self.stand_time, self.command_time,
                      self.yaw_reference, self.episode_steps, self.filtered_load, self.filtered_support):
            field[ids] = 0
        self.previous_command_counter[ids] = -1

    def begin_step(self):
        self.episode_steps += 1
        self.standing = self.command.effective_standing
        entering = self.standing & ~self.was_standing
        torch.where(entering, self.robot.data.heading_w.torch, self.yaw_reference, out=self.yaw_reference)
        self.was_standing.copy_(self.standing)
        self.has_motion |= ~self.standing
        self.stand_time.add_(self.env.step_dt).mul_(self.standing)
        self.ramp = self.standing * torch.where(self.has_motion, (self.stand_time / .4).clamp(max=1.), 1.)
        self.command_time.mul_(self.command.command_counter == self.previous_command_counter).add_(self.env.step_dt)
        self.previous_command_counter.copy_(self.command.command_counter)

    def sample(self):
        if self._sample_step == self.env.common_step_counter:
            return self
        self._sample_step = self.env.common_step_counter
        data = self.robot.data
        if not hasattr(self, "body_weight"):
            self.body_weight = data.body_mass.torch.sum(-1, keepdim=True) * abs(self.env.cfg.sim.gravity[2])
        history = self.contacts.data.net_normal_forces_w_history.torch
        identified, current_load = foot_support_sample(history, self.foot_ids, self.body_weight)
        first_ground = identified & ~self.grounded
        self.grounded |= identified
        self.measured_gate = self.grounded * self.ramp
        support = (current_load / .10).clamp(max=1.)
        self.filtered_support.lerp_(support, self.alpha)
        self.filtered_load.lerp_(current_load, self.alpha)
        torch.where(first_ground[:, None], support, self.filtered_support, out=self.filtered_support)
        torch.where(first_ground[:, None], current_load, self.filtered_load, out=self.filtered_load)
        self.raw_four_feet = (current_load >= .10).all(-1)
        self.four_feet = (self.filtered_load >= .10).all(-1)
        self.yaw_error = wrap_to_pi(data.heading_w.torch - self.yaw_reference).abs()
        self.family, _ = self.env.standing_terrain.classify(data.root_pos_w.torch[:, :2])
        stairs = self.family >= STAIRS_DOWN

        z = self.scanner.data.ray_hits_w.torch[..., 2]
        heights = z[:, self.footprint]
        valid = heights.isfinite().all(-1)
        heights = torch.where(valid[:, None], heights, 0.)
        span = heights.amax(-1) - heights.amin(-1)
        self.flatness = ((.08 - span) / .06).clamp(0., 1.) * valid
        self.posture_flatness = self.flatness * (~stairs | (span <= .02001))
        centered = heights - heights.mean(dim=-1, keepdim=True)
        residual = centered - ((centered @ self.plane_fit.T) @ self.xy.T)
        relief = residual.amax(-1) - residual.amin(-1)
        self.contact_gate = ((.06 - relief) / .04).clamp(0., 1.) * valid * ~stairs
        self.leg_force = torch.stack([
            sensor.data.normal_force_matrix_w_history.torch[:, :self.env.cfg.decimation, 0, 0].norm(dim=-1)
            for sensor in self.ground_contacts
        ], dim=-1).unflatten(-1, (4, 2)).amax(-1)
        self.bad_contact = (self.leg_force > 3.).any(dim=(1, 2))
        self.relative_height, self.height_valid = self.relative_heights()
        self.env.standing_metrics.record(self)
        return self

    def relative_heights(self):
        narrow = self.center_scanner.data.ray_hits_w.torch[..., 2]
        wide = self.scanner.data.ray_hits_w.torch[..., 2]
        front, rear = wide[:, self.front], wide[:, self.rear]
        valid = narrow.isfinite().all(-1) & front.isfinite().all(-1) & rear.isfinite().all(-1)
        ground = torch.stack((narrow.mean(-1), front.mean(-1), rear.mean(-1)), dim=-1)
        hip_z = self.robot.data.body_link_pos_w.torch[:, self.hip_ids, 2]
        body = torch.cat((self.robot.data.root_pos_w.torch[:, 2:3], hip_z.unflatten(-1, (2, 2)).mean(-1)), -1)
        return torch.where(valid[:, None], body - ground, .28), valid


def mean_joint_acceleration(env):
    return env.scene["robot"].acceleration_cost(env.cfg.decimation)


def terrain_leg_contact(env):
    state = env.standing_measurements.sample()
    return leg_contact_cost(state.leg_force) * state.contact_gate


def loaded_standing_feet(env):
    state = env.standing_measurements.sample()
    shortfall = (1. - state.filtered_support).mean(-1)
    pair_gap = (state.filtered_load[:, 0::2] - state.filtered_load[:, 1::2]).abs()
    imbalance = ((pair_gap - .05) / .20).clamp(0., 1.).mean(-1)
    balance_gate = state.posture_flatness * state.filtered_support.amin(-1)
    return state.measured_gate * ((.25 + .75 * state.posture_flatness) * shortfall
                                  + .20 * balance_gate * imbalance)


def bilateral_standing_pose(env):
    state = env.standing_measurements.sample()
    data = state.robot.data
    q0 = data.default_joint_pos.torch
    relative = torch.stack((state.action.processed_actions - q0, data.joint_pos.torch - q0), dim=-2)
    excess = (relative.abs() - state.pose_deadband).clamp_min(0.) / state.pose_scale
    huber = torch.where(excess < 1., .5 * excess.square(), excess - .5)
    target, measured = (huber * state.pose_weight).sum(-1).unbind(-1)
    return (.25 + .75 * state.posture_flatness) * (.30 * state.ramp * target + .70 * state.measured_gate * measured)


def three_point_standing_height(env):
    state = env.standing_measurements.sample()
    return (state.measured_gate * state.posture_flatness * state.height_valid
            * stance_height_cost(state.relative_height))


def standing_heading_and_tilt(env):
    state = env.standing_measurements.sample()
    tilt = (-state.robot.data.projected_gravity_b.torch[:, 2]).clamp(-1., 1.).acos()
    yaw = ((state.yaw_error - math.radians(5.)).clamp_min(0.) / .25).square()
    tilt = ((tilt - math.radians(3.)).clamp_min(0.) / .18).square()
    return state.measured_gate * state.posture_flatness * (.10 * yaw / (1. + yaw) + .06 * tilt / (1. + tilt))
