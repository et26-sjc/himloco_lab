"""Go1 Standing Support takeover experiment and its dynamics control."""

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from himloco_lab.tasks.locomotion.mdp.standing_takeover import StandingFrontHipTarget, StandingHeightFloor

from .standing_dr_env_cfg import Go1PDStandingSupportDREnvCfg
from .standing_env_cfg import Go1PDStandingSupportEnvCfg, StandingSupportRewardsCfg


@configclass
class StandingTakeoverRewardsCfg(StandingSupportRewardsCfg):
    standing_front_hip_target = RewardTermCfg(
        func=StandingFrontHipTarget,
        weight=-0.15,
        params={
            'command_name': 'base_velocity',
            'action_name': 'JointPositionAction',
            'asset_cfg': SceneEntityCfg(
                'robot', joint_names=['FL_hip_joint', 'FR_hip_joint'], preserve_order=True),
            'height_sensor_cfg': SceneEntityCfg('height_scanner'),
            'deadband_rad': 0.05,
            'scale_rad': 0.10,
        },
    )
    standing_height_floor = RewardTermCfg(
        func=StandingHeightFloor,
        weight=-0.15,
        params={
            'command_name': 'base_velocity',
            'asset_cfg': SceneEntityCfg('robot', body_names=['FL_hip', 'FR_hip'], preserve_order=True),
            'height_sensor_cfg': SceneEntityCfg('height_scanner'),
            'base_height_sensor_cfg': SceneEntityCfg('base_height_scanner'),
            'center_floor_m': 0.275,
            'front_floor_m': 0.281,
            'scale_m': 0.04,
            'ramp_s': 0.3,
        },
    )


@configclass
class Go1PDStandingTakeoverEnvCfg(Go1PDStandingSupportEnvCfg):
    rewards: StandingTakeoverRewardsCfg = StandingTakeoverRewardsCfg()


@configclass
class Go1PDStandingTakeoverDREnvCfg(Go1PDStandingSupportDREnvCfg):
    rewards: StandingTakeoverRewardsCfg = StandingTakeoverRewardsCfg()
