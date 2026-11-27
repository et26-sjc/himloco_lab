"""Go1 curriculum task using native Isaac Lab stepping and terminal observations."""

import math

import torch

from himloco_lab.envs import HimlocoManagerBasedRLEnv

from .standing_curriculum import STAT_NAMES, StandingCurriculum
from .standing_curriculum_commands import PLANE, StandingTerrain
from .standing_curriculum_rewards import StandingMeasurements
from .velocity_env_cfg import GO1_JOINT_NAMES


class StandingMetrics:
    """Keep pooled, time-weighted online statistics in GPU buffers."""

    def __init__(self, env):
        self.env = env
        self.requested_distance = torch.zeros(env.num_envs, device=env.device)
        self.travel_progress = torch.zeros_like(self.requested_distance)
        self.max_spawn_radius = torch.zeros_like(self.requested_distance)
        self.counts = torch.zeros((2, len(STAT_NAMES)), device=env.device)
        self.takeover = torch.zeros((2, 15), device=env.device)
        self.command_counts = torch.zeros((5, 6), device=env.device)

    def reset(self, ids):
        self.requested_distance[ids] = 0.
        self.travel_progress[ids] = 0.
        self.max_spawn_radius[ids] = 0.

    def record(self, sample):
        env = self.env
        command = sample.command.command
        data = sample.robot.data
        velocity = data.root_lin_vel_b.torch[:, :2]
        demand = command[:, :2].norm(dim=-1)
        translating = demand > .15
        self.requested_distance.add_(demand * translating * env.step_dt)
        projection = (velocity * command[:, :2]).sum(-1) / demand.clamp_min(.15)
        self.travel_progress.add_(projection * translating * env.step_dt)
        radius = (data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]).abs().amax(-1)
        torch.maximum(self.max_spawn_radius, radius * translating, out=self.max_spawn_radius)

        flat = (sample.family == PLANE) & (sample.posture_flatness >= .95)
        steady = sample.stand_time >= .6
        stand = flat & sample.standing & steady
        square_on = (command[:, 1:].abs() < .05).all(-1)
        forward_cmd = command[:, 0]
        settled_motion = flat & square_on & (sample.command_time >= .6)
        slow = settled_motion & (forward_cmd.abs() >= .2499) & (forward_cmd.abs() <= .3501)
        forward, backward = slow & (forward_cmd > 0.), slow & (forward_cmd < 0.)
        tracking_ok = ((velocity - command[:, :2]).norm(dim=-1) <= .15) & (projection >= .67 * demand)
        heading_ok = sample.yaw_error < math.radians(5.)
        tail = settled_motion & (forward_cmd >= .90)
        tail_ok = ((velocity - command[:, :2]).norm(dim=-1) <= .25) & (projection >= .72 * demand)
        rows = torch.stack((
            stand, stand & sample.four_feet, stand & heading_ok,
            forward, forward & tracking_ok, backward, backward & tracking_ok, slow & sample.bad_contact,
            flat & env.reset_buf, flat & env.reset_terminated, tail, tail & tail_ok & ~sample.bad_contact,
        ), dim=-1).float()
        self.counts[0].add_((rows * env.pd_anchor[:, None]).sum(0))
        self.counts[1].add_((rows * ~env.pd_anchor[:, None]).sum(0))

        first_step = (sample.episode_steps == 1) & sample.standing
        step_100ms = (sample.episode_steps == round(.10 / env.step_dt)) & sample.standing
        valid_height = sample.height_valid & flat
        height = sample.relative_height[:, 0]
        stood = stand & valid_height
        moving = translating & valid_height & (sample.command_time >= .6)
        diagnostic = torch.stack((
            first_step, first_step & sample.grounded, first_step & sample.raw_four_feet,
            step_100ms, step_100ms & sample.raw_four_feet,
            stood, stood & sample.four_feet, stood * height, stood & (height < .282),
            stood & ~heading_ok, stood & heading_ok & (sample.yaw_error >= math.radians(4.)),
            moving, moving * height, moving & (height < .24), moving & sample.bad_contact,
        ), dim=-1).float()
        self.takeover[0].add_((diagnostic * ~env.grounded_reset[:, None]).sum(0))
        self.takeover[1].add_((diagnostic * env.grounded_reset[:, None]).sum(0))
        if env.common_step_counter % 10 == 0:
            # Sample policy time, including short and aborted trajectories.
            active = ~sample.standing
            commands = torch.stack((
                active, active & (forward_cmd >= 1.), active & (forward_cmd > 1.2),
                active & (forward_cmd < -.15),
                active & (forward_cmd.abs() < .05) & (command[:, 1].abs() > .15),
                active & ~translating & (command[:, 2].abs() > .10),
            ), dim=-1).float()
            self.command_counts.index_add_(0, sample.family, commands)

    def flush(self):
        counts = self.counts.cpu().tolist()
        diagnostic = self.takeover.cpu().tolist()
        command_counts = self.command_counts.cpu().tolist()
        self.counts.zero_()
        self.takeover.zero_()
        self.command_counts.zero_()
        metrics = {}
        for label, row in zip(("cold", "grounded"), diagnostic):
            first, ready, first_four, at100, four100, stand, four, h, near_floor, yaw, yaw_border, moving, hm, low, legs = row
            prefix = f"Standing/{label}"
            metrics[f"{prefix}/first_step_samples"] = first
            if first:
                metrics[f"{prefix}/first_step_grounded"] = ready / first
                metrics[f"{prefix}/first_step_four_feet"] = first_four / first
            if at100:
                metrics[f"{prefix}/four_feet_at_100ms"] = four100 / at100
            if stand:
                metrics[f"{prefix}/steady_four_feet"] = four / stand
                metrics[f"{prefix}/steady_height_m"] = h / stand
                metrics[f"{prefix}/height_at_or_below_28p2cm"] = near_floor / stand
                metrics[f"{prefix}/heading_over_5deg"] = yaw / stand
                metrics[f"{prefix}/heading_4_to_5deg"] = yaw_border / stand
            if moving:
                metrics[f"{prefix}/moving_height_m"] = hm / moving
                metrics[f"{prefix}/moving_below_24cm"] = low / moving
                metrics[f"{prefix}/moving_leg_contact"] = legs / moving
        family_names = ("plane", "rough", "slope", "stairs_down", "stairs_up")
        fields = ("forward_at_least_1", "forward_over_1p2", "backward", "lateral", "turn")
        for label, (total, *positions) in zip(family_names, command_counts):
            if total:
                metrics[f"Commands/{label}/moving_samples"] = total
                metrics.update({f"Commands/{label}/{name}_fraction": count / total
                                for name, count in zip(fields, positions)})
        return counts, metrics

    def state_dict(self):
        return {"counts": self.counts.cpu().tolist(), "takeover": self.takeover.cpu().tolist(),
                "commands": self.command_counts.cpu().tolist()}

    def load_state_dict(self, state):
        self.counts.copy_(self.counts.new_tensor(state["counts"]))
        self.takeover.copy_(self.takeover.new_tensor(state["takeover"]))
        self.command_counts.copy_(self.command_counts.new_tensor(state["commands"]))


class Go1StandingCurriculumEnv(HimlocoManagerBasedRLEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        self.training_curriculum = StandingCurriculum(cfg.standing_curriculum)
        if cfg.dynamics_profile not in ("curriculum", "pd", "nominal"):
            raise ValueError("Go1 dynamics_profile must be curriculum, pd, or nominal.")
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        self._standing_robot = self.scene["robot"]
        if self._standing_robot.joint_names != GO1_JOINT_NAMES:
            raise RuntimeError("The measured Go1 stance requires the named Lab joint order.")
        self.standing_terrain = StandingTerrain(self)
        self.grounded_reset = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.pd_anchor = torch.ones_like(self.grounded_reset)
        self.action_lags = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.standing_metrics = StandingMetrics(self)
        self.standing_measurements = StandingMeasurements(self)

    def step(self, action):
        self._standing_robot.begin_policy_step()
        self.standing_measurements.begin_step()
        return super().step(action)

    def _reset_idx(self, env_ids):
        # Native terrain progression needs the completed episode's traveled distance.
        super()._reset_idx(env_ids)
        self.standing_metrics.reset(env_ids)
        self.standing_measurements.reset(env_ids)

    def update_training_curriculum(self, iteration):
        curriculum = self.training_curriculum
        if not curriculum.due(iteration):
            return {}
        counts, metrics = self.standing_metrics.flush()
        allow_dr = self.cfg.dynamics_profile == "curriculum"
        metrics.update(self.actuator_dynamics_metrics())
        metrics.update(curriculum.update(iteration, counts, has_randomized=allow_dr and curriculum.progress > 0.,
                                         allow_dr=allow_dr))
        return metrics

    def actuator_dynamics_metrics(self):
        """Measure the dynamics assigned to the active environments before changing the schedule."""
        lags = self.standing_measurements.action.target_delay.lags
        histogram = torch.bincount(lags, minlength=5).float() / self.num_envs
        fractions = torch.cat((self.pd_anchor.float().mean().reshape(1), histogram)).tolist()
        metrics = {"Dynamics/active_pd_anchor_fraction": fractions[0]}
        physics_step_ms = self.physics_dt * 1000.
        for steps, fraction in enumerate(fractions[1:]):
            metrics[f"Dynamics/active_delay_{steps * physics_step_ms:g}ms_fraction"] = fraction
        return metrics

    def training_curriculum_state_dict(self):
        return {"schedule": self.training_curriculum.state_dict(), "metrics": self.standing_metrics.state_dict()}

    def load_training_curriculum_state_dict(self, state):
        self.training_curriculum.load_state_dict(state["schedule"])
        self.standing_metrics.load_state_dict(state["metrics"])
