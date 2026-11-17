"""The standing experiment inherits all original velocity sampling ranges."""
from isaaclab.utils import configclass

from .commands_cfg import UniformLevelVelocityCommandCfg
from .standing_commands import StandingVelocityCommand


@configclass
class StandingVelocityCommandCfg(UniformLevelVelocityCommandCfg):
    class_type: type = StandingVelocityCommand
    standing_schedule: bool = True
    # Unlike the legacy sampler, rel_standing_envs is used here: it selects
    # all-standing EPISODES at reset, rather than permanently reserving env IDs.
    rel_standing_envs: float = 0.1
    initial_stand_time_range: tuple[float, float] = (1., 2.)
    first_motion_time_range: tuple[float, float] = (6., 8.)
    middle_stand_time_range: tuple[float, float] = (1., 2.)
    zero_linear_epsilon: float = 1.e-6  # m/s; numerical zero, not a new deadzone
    zero_yaw_epsilon: float = 1.e-6  # rad/s
