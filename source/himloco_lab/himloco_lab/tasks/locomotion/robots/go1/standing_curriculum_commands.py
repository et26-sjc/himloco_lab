"""Terrain-conditioned speed sampling and distance-based terrain progression."""

import torch

from isaaclab.utils import configclass
from himloco_lab.tasks.locomotion.mdp.commands.standing_commands import StandingVelocityCommand
from himloco_lab.tasks.locomotion.mdp.commands.standing_commands_cfg import StandingVelocityCommandCfg

PLANE, ROUGH, SLOPE, STAIRS_DOWN, STAIRS_UP = range(5)
TERRAIN_FAMILY = {
    "flat": PLANE, "hf_slope_with_noise": ROUGH, "discrete_obstacles": ROUGH,
    "hf_pyramid_slope": SLOPE, "hf_pyramid_slope_inv": SLOPE,
    "pyramid_stairs": STAIRS_DOWN, "pyramid_stairs_inv": STAIRS_UP,
}


def terrain_columns(sub_terrains, num_cols):
    """Match the Isaac Lab curriculum generator's deterministic column selection."""
    cumulative = []
    total = sum(cfg.proportion for cfg in sub_terrains.values())
    for cfg in sub_terrains.values():
        cumulative.append((cumulative[-1] if cumulative else 0.) + cfg.proportion / total)
    families = [TERRAIN_FAMILY[name] for name in sub_terrains]
    return [families[next(i for i, upper in enumerate(cumulative) if col / num_cols + .001 < upper)]
            for col in range(num_cols)]


class StandingTerrain:
    def __init__(self, env):
        self.terrain = env.scene.terrain
        self.device = env.device
        self.generator = self.terrain.cfg.terrain_generator
        if self.generator is not None:
            cfg = self.generator
            if not cfg.curriculum:
                raise ValueError("Go1 standing command sampling needs deterministic terrain columns.")
            self.families = torch.tensor(terrain_columns(cfg.sub_terrains, cfg.num_cols), device=env.device)
            self.tile_size = self.terrain.terrain_origins.new_tensor(cfg.size)
            self.lower_xy = self.terrain.terrain_origins[0, 0, :2] - self.tile_size / 2.

    def classify(self, xy):
        if self.generator is None:
            zeros = torch.zeros(len(xy), device=self.device, dtype=torch.long)
            return zeros, zeros
        row, col = torch.floor((xy - self.lower_xy) / self.tile_size).long().unbind(-1)
        inside = (row >= 0) & (row < self.generator.num_rows) & (col >= 0) & (col < len(self.families))
        family = torch.where(inside, self.families[col.clamp(0, len(self.families) - 1)], PLANE)
        return family, row.clamp(0, self.generator.num_rows - 1)


class StandingTerrainVelocityCommand(StandingVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if not self.cfg.standing_schedule:
            return  # Play uses the explicit command ranges, including --velocity.
        ids = self._ids(env_ids)
        ids = ids[~self.is_standing_env[ids]]
        if not len(ids):
            return
        family, level = self._env.standing_terrain.classify(self.robot.data.root_pos_w.torch[ids, :2])
        bins, value, sign_choice, lateral, yaw = torch.rand((5, len(ids)), device=self.device)
        sign = torch.where(sign_choice < .5, -1., 1.)
        easy = bins.new_tensor([1., 1., .85, .65, .60])[family]
        difficult = bins.new_tensor([1., .65, .55, .40, .35])[family]
        max_vx = torch.lerp(easy, difficult, ((level - 3.) / 3.).clamp(0., 1.))
        plane = family == PLANE
        easy_motion = family <= ROUGH
        max_vx = torch.where(plane, self._env.training_curriculum.forward_cap, max_vx)
        common_max = torch.minimum(bins.new_tensor([.80, .60, .50, .35, .35])[family], max_vx)
        vx = .20 + value * (common_max - .20)
        # Keep a distinct cruise bucket alongside the tail and the slow probes.
        tail = bins < .15
        tail_low = torch.where(plane, torch.minimum(max_vx, max_vx.new_tensor(.95))
                               + .05 * (max_vx > 1.), common_max)
        vx = torch.where(tail, torch.lerp(tail_low, max_vx, value), vx)
        cruise = easy_motion & (bins >= .15) & (bins < .40)
        slow_forward = easy_motion & (bins >= .40) & (bins < .52)
        slow_backward = easy_motion & (bins >= .52) & (bins < .64)
        side = easy_motion & (bins >= .64) & (bins < .74)
        turn = easy_motion & (bins >= .74) & (bins < .82)
        mixed = easy_motion & (bins >= .82) & (bins < .94)
        backward = (easy_motion & (bins >= .94)) | ((family == SLOPE) & (bins >= .92))
        vx = torch.where(cruise, .35 + value * (common_max - .35), vx)
        vx = torch.where(slow_forward, .25 + .10 * value, vx)
        vx = torch.where(slow_backward, -(.25 + .10 * value), vx)
        vx = torch.where(backward, -(.22 + value * bins.new_tensor([.43, .25, .16, 0., 0.])[family]), vx)
        vx = torch.where(side | turn, 0., vx)
        vy = torch.where(side, sign * (.18 + .17 * lateral), torch.where(mixed, .40 * (lateral - .5), 0.))
        wz = torch.where(turn, sign * (.20 + .40 * yaw), torch.where(mixed, .7 * (yaw - .5), 0.))
        self.vel_command_b[ids] = torch.stack((vx, vy, wz), dim=-1)
        self.vel_command_b[ids, :2] *= (
            self.vel_command_b[ids, :2].norm(dim=-1, keepdim=True) > self.cfg.min_command_norm)
        self.is_heading_env[ids] &= mixed


@configclass
class StandingTerrainVelocityCommandCfg(StandingVelocityCommandCfg):
    class_type: type = StandingTerrainVelocityCommand


def standing_terrain_levels(env, env_ids):
    """Count only the effective translation; pure standing/turning leave the row unchanged."""
    terrain = env.scene.terrain
    stats = env.standing_metrics
    if terrain.terrain_origins is None:
        return 0.
    required = stats.requested_distance[env_ids]
    progress = stats.travel_progress[env_ids]
    family = env.standing_terrain.families[terrain.terrain_types[env_ids]]
    movement = (required >= 1.) & (family != PLANE)
    # The stairs spawn on a central platform (~1.3 m half-width). Progress must
    # include at least two treads. The distance requirement still allows .2 m/s episodes.
    useful_distance = torch.where(family >= STAIRS_DOWN, 1.90, 1.75)
    traversed = stats.max_spawn_radius[env_ids] >= useful_distance
    failure = env.termination_manager.terminated[env_ids]
    up = movement & traversed & (progress >= .75 * required) & ~failure
    down = movement & ~up & ((progress < .45 * required) | failure)
    terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()
