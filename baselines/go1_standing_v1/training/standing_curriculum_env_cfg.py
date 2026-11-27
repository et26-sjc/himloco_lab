"""Go1 PD standing curriculum, with the original PPO and observation contract."""

from dataclasses import fields
import copy

from isaaclab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import MeshPlaneTerrainCfg
from isaaclab.utils import configclass

from himloco_lab.tasks.locomotion.velocity_env_cfg import EventCfg

from .aligned_dynamics import DelayedJointPositionAction
from .standing_curriculum import StandingCurriculumCfg
from .standing_curriculum_commands import StandingTerrainVelocityCommandCfg, standing_terrain_levels
from .standing_curriculum_reset import reset_curriculum_dynamics, reset_grounded_stance
from .standing_curriculum_rewards import (
    LEG_LINKS, bilateral_standing_pose, loaded_standing_feet, mean_joint_acceleration,
    standing_heading_and_tilt, terrain_leg_contact, three_point_standing_height,
)
from .standing_dr_env_cfg import configure_alignment
from .standing_env_cfg import Go1PDStandingSupportEnvCfg, Go1PDStandingSupportPlayEnvCfg, StandingSupportRewardsCfg


class CurriculumPositionAction(DelayedJointPositionAction):
    def _reset_lags(self, ids):
        return self._env.action_lags[ids]


def make_curriculum_articulation(cfg):
    # Load the Kit-bound PhysX class after AppLauncher has initialized.
    from .standing_curriculum_dynamics import Go1StandingCurriculumArticulation

    return Go1StandingCurriculumArticulation(cfg)


@configclass
class StandingCurriculumEventsCfg(EventCfg):
    grounded_stance = EventTermCfg(func=reset_grounded_stance, mode="reset", params={"fraction": .50})
    curriculum_dynamics = EventTermCfg(func=reset_curriculum_dynamics, mode="reset")


@configclass
class StandingCurriculumRewardsCfg(StandingSupportRewardsCfg):
    feet_height_body = None
    joint_acc = RewardTermCfg(func=mean_joint_acceleration, weight=-6.e-8)
    terrain_leg_contact = RewardTermCfg(func=terrain_leg_contact, weight=-.30)
    standing_joint_pose = RewardTermCfg(func=bilateral_standing_pose, weight=-.06)
    standing_foot_support = RewardTermCfg(func=loaded_standing_feet, weight=-.25)
    standing_height_floor = RewardTermCfg(func=three_point_standing_height, weight=-1.)
    standing_heading_tilt = RewardTermCfg(func=standing_heading_and_tilt, weight=-1.)
    stance_slip = None


def configure_standing_curriculum(cfg, *, play):
    configure_alignment(cfg, randomize=not play)
    cfg.scene.robot.class_type = make_curriculum_articulation
    action = cfg.actions.JointPositionAction
    action.class_type = CurriculumPositionAction
    action.delay_steps = (0, 1, 2, 3, 4)
    command = cfg.commands.base_velocity
    cfg.commands.base_velocity = StandingTerrainVelocityCommandCfg(**{
        field.name: copy.deepcopy(getattr(command, field.name))
        for field in fields(command) if field.name != "class_type"
    })
    cfg.commands.base_velocity.min_command_norm = .15
    if not play:
        cfg.commands.base_velocity.ranges.ang_vel_z = (-.60, .60)
        cfg.commands.base_velocity.rel_heading_envs = .50
    cfg.curriculum.lin_vel_cmd_levels = None
    if not play:
        cfg.curriculum.terrain_levels = CurriculumTermCfg(func=standing_terrain_levels)

    terrain = cfg.scene.terrain
    generator = terrain.terrain_generator
    generator.curriculum = True  # Deterministic type columns are also used during Play.
    previous = generator.sub_terrains
    generator.sub_terrains = {
        "flat": MeshPlaneTerrainCfg(proportion=.30),
        "hf_slope_with_noise": previous["hf_slope_with_noise"].replace(proportion=.20, slope_range=(0., .15)),
        "discrete_obstacles": previous["discrete_obstacles"].replace(proportion=.05),
        "hf_pyramid_slope": previous["hf_pyramid_slope"].replace(proportion=.10),
        "hf_pyramid_slope_inv": previous["hf_pyramid_slope_inv"].replace(proportion=.10),
        "pyramid_stairs": previous["pyramid_stairs"].replace(proportion=.15),
        "pyramid_stairs_inv": previous["pyramid_stairs_inv"].replace(proportion=.10),
    }
    cfg.scene.contact_forces.history_length = cfg.decimation + 1
    for name in LEG_LINKS:
        setattr(cfg.scene, f"ground_contact_{name}", ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{name}", update_period=cfg.sim.dt,
            history_length=cfg.decimation, filter_prim_paths_expr=[f"{terrain.prim_path}/terrain/mesh"],
        ))
    if play:
        cfg.events.grounded_stance.params["fraction"] = 1.
        cfg.events.physics_material.params.update(
            static_friction_range=(1., 1.), dynamic_friction_range=(1., 1.), num_buckets=1,
        )


@configclass
class Go1PDStandingCurriculumEnvCfg(Go1PDStandingSupportEnvCfg):
    rewards: StandingCurriculumRewardsCfg = StandingCurriculumRewardsCfg()
    events: StandingCurriculumEventsCfg = StandingCurriculumEventsCfg()
    standing_curriculum: StandingCurriculumCfg = StandingCurriculumCfg()
    dynamics_profile: str = "curriculum"

    def __post_init__(self):
        super().__post_init__()
        configure_standing_curriculum(self, play=False)


@configclass
class Go1PDStandingCurriculumPlayEnvCfg(Go1PDStandingSupportPlayEnvCfg):
    rewards: StandingCurriculumRewardsCfg = StandingCurriculumRewardsCfg()
    events: StandingCurriculumEventsCfg = StandingCurriculumEventsCfg()
    standing_curriculum: StandingCurriculumCfg = StandingCurriculumCfg()
    dynamics_profile: str = "pd"

    def __post_init__(self):
        super().__post_init__()
        configure_standing_curriculum(self, play=True)
