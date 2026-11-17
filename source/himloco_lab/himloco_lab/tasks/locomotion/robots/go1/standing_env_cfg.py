"""Isolated standing/posture task: the proven PD robot and rough MDP are shared."""
import copy
from dataclasses import fields

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from himloco_lab.tasks.locomotion.mdp.commands import StandingVelocityCommandCfg
from himloco_lab.tasks.locomotion.mdp.standing_rewards import standing_joint_pose_l1
from himloco_lab.tasks.locomotion.velocity_env_cfg import RewardsCfg
from .pd_env_cfg import Go1PDEnvCfg, Go1PDPlayEnvCfg


@configclass
class StandingRewardsCfg(RewardsCfg):
    standing_joint_pose = RewardTermCfg(
        func=standing_joint_pose_l1, weight=-0.05,
        params={'command_name': 'base_velocity', 'deadband': 0.03,
                'asset_cfg': SceneEntityCfg('robot', joint_names='.*')},
    )


def standing_command_cfg(original, schedule=True):
    cfg = StandingVelocityCommandCfg()
    for field in fields(original):
        if field.name not in ('class_type', 'rel_standing_envs'):
            setattr(cfg, field.name, copy.deepcopy(getattr(original, field.name)))
    cfg.standing_schedule = schedule
    cfg.rel_standing_envs = 0.1 if schedule else 0.
    return cfg


@configclass
class Go1PDStandingEnvCfg(Go1PDEnvCfg):
    rewards: StandingRewardsCfg = StandingRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = standing_command_cfg(self.commands.base_velocity)


@configclass
class Go1PDStandingPlayEnvCfg(Go1PDPlayEnvCfg):
    rewards: StandingRewardsCfg = StandingRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = standing_command_cfg(self.commands.base_velocity, schedule=False)
