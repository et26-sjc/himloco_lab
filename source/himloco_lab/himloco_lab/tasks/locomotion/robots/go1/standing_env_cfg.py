"""Isolated standing/posture task: the proven PD robot and rough MDP are shared."""
import copy
from dataclasses import fields

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from himloco_lab.tasks.locomotion.mdp.commands import StandingVelocityCommandCfg
from himloco_lab.tasks.locomotion.mdp.commands.straight_commands import StraightVelocityCommandCfg
from himloco_lab.tasks.locomotion.mdp.standing_rewards import standing_joint_pose_l1
from himloco_lab.tasks.locomotion.mdp.standing_support import StandingFootSupport, stance_slip
from himloco_lab.tasks.locomotion.mdp.straight_yaw_drift import StraightYawDrift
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


GO1_FOOT_NAMES = ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']


@configclass
class StandingSupportRewardsCfg(StandingRewardsCfg):
    standing_foot_support = RewardTermCfg(
        func=StandingFootSupport, weight=-0.25,
        params={'command_name': 'base_velocity',
                'sensor_cfg': SceneEntityCfg('contact_forces', body_names=GO1_FOOT_NAMES, preserve_order=True),
                'height_sensor_cfg': SceneEntityCfg('height_scanner'),
                'min_load_fraction': 0.10, 'balance_deadband': 0.05, 'balance_scale': 0.20},
    )
    stance_slip = RewardTermCfg(
        func=stance_slip, weight=0.0,
        params={'command_name': 'base_velocity',
                'sensor_cfg': SceneEntityCfg('contact_forces', body_names=GO1_FOOT_NAMES, preserve_order=True),
                'asset_cfg': SceneEntityCfg('robot', body_names=GO1_FOOT_NAMES, preserve_order=True)},
    )


@configclass
class Go1PDStandingSupportEnvCfg(Go1PDStandingEnvCfg):
    rewards: StandingSupportRewardsCfg = StandingSupportRewardsCfg()


@configclass
class Go1PDStandingSupportPlayEnvCfg(Go1PDStandingPlayEnvCfg):
    rewards: StandingSupportRewardsCfg = StandingSupportRewardsCfg()


@configclass
class StandingBalanceRewardsCfg(StandingSupportRewardsCfg):
    def __post_init__(self):
        super().__post_init__()
        self.standing_foot_support.params.update(smooth_balance=True, ramp_s=0.3)


@configclass
class Go1PDStandingBalanceEnvCfg(Go1PDStandingSupportEnvCfg):
    rewards: StandingBalanceRewardsCfg = StandingBalanceRewardsCfg()


@configclass
class Go1PDStandingBalancePlayEnvCfg(Go1PDStandingSupportPlayEnvCfg):
    rewards: StandingBalanceRewardsCfg = StandingBalanceRewardsCfg()


@configclass
class Go1PDStandingStraightEnvCfg(Go1PDStandingBalanceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        command = self.commands.base_velocity
        self.commands.base_velocity = StraightVelocityCommandCfg(**{
            field.name: copy.deepcopy(getattr(command, field.name))
            for field in fields(command) if field.name != 'class_type'
        })


@configclass
class StandingStraightYawRewardsCfg(StandingBalanceRewardsCfg):
    straight_yaw_drift = RewardTermCfg(
        func=StraightYawDrift, weight=-0.03,
        params={'command_name': 'base_velocity', 'asset_cfg': SceneEntityCfg('robot'),
                'height_sensor_cfg': SceneEntityCfg('base_height_scanner'),
                'window_s': 0.5, 'deadband_rad_s': 0.005, 'scale_rad_s': 0.05},
    )


@configclass
class Go1PDStandingStraightYawEnvCfg(Go1PDStandingStraightEnvCfg):
    rewards: StandingStraightYawRewardsCfg = StandingStraightYawRewardsCfg()
