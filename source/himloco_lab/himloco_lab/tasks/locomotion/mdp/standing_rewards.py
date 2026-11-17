"""Soft nominal posture cost only for the final, effective zero command."""
from isaaclab.managers import SceneEntityCfg
import torch


def standing_joint_pose_l1(env, command_name: str, deadband: float = 0.03,
                           asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')):
    if deadband < 0:
        raise ValueError('Joint posture deadband must be nonnegative')
    robot = env.scene[asset_cfg.name]
    error = (robot.data.joint_pos.torch[:, asset_cfg.joint_ids]
             - robot.data.default_joint_pos.torch[:, asset_cfg.joint_ids]).abs()
    # Do not punish normal load-dependent PD tracking offsets inside this band.
    cost = torch.clamp(error - deadband, min=0.).sum(-1)
    term = env.command_manager.get_term(command_name)
    return cost * term.effective_standing
