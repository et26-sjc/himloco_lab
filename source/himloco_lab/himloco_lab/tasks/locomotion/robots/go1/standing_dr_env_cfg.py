"""Standing Support with independently configurable actuator and report dynamics."""

from collections.abc import Callable
from dataclasses import fields

from isaaclab.assets import ArticulationCfg
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from himloco_lab.tasks.locomotion.velocity_env_cfg import EventCfg

from .aligned_dynamics import DelayedJointPositionActionCfg, reported_joint_velocity, reset_aligned_dynamics
from .standing_env_cfg import Go1PDStandingSupportEnvCfg, Go1PDStandingSupportPlayEnvCfg


def make_aligned_articulation(cfg):
    # Import the backend only after AppLauncher has initialized Kit.
    from .aligned_articulation import Go1AlignedArticulation

    return Go1AlignedArticulation(cfg)


@configclass
class Go1AlignedArticulationCfg(ArticulationCfg):
    class_type: Callable = make_aligned_articulation
    randomize_alignment: bool = True
    friction_ranges_nm: dict[str, tuple[float, float]] = {
        "hip": (0.0, 0.2), "thigh": (0.1, 0.3), "calf": (0.2, 0.4),
    }
    nominal_friction_nm: dict[str, tuple[float, float]] = {
        "hip": (0.134704, 0.185037), "thigh": (0.271561, 0.165533), "calf": (0.461305, 0.324121),
    }
    dq_shift_ms: float = 7.0
    dq_tau_ms: float = 2.0
    dq_scale_range: tuple[float, float] = (0.9, 1.1)
    pd_gain_scale_range: tuple[float, float] = (1.0, 1.0)


@configclass
class Go1AlignedEventsCfg(EventCfg):
    # This term follows the existing reset of robot joints.
    reset_aligned_dynamics = EventTermCfg(func=reset_aligned_dynamics, mode="reset")


def configure_alignment(cfg, randomize: bool):
    original_robot = cfg.scene.robot
    cfg.scene.robot = Go1AlignedArticulationCfg(
        **{field.name: getattr(original_robot, field.name) for field in fields(ArticulationCfg)
           if field.name != "class_type"},
        randomize_alignment=randomize,
    )
    original_action = cfg.actions.JointPositionAction
    cfg.actions.JointPositionAction = DelayedJointPositionActionCfg(
        **{field.name: getattr(original_action, field.name) for field in fields(JointPositionActionCfg)
           if field.name != "class_type"},
        delay_steps=(2, 3, 4) if randomize else (4,),
    )
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.joint_vel_rel.func = reported_joint_velocity


@configclass
class Go1PDStandingSupportDREnvCfg(Go1PDStandingSupportEnvCfg):
    events: Go1AlignedEventsCfg = Go1AlignedEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        configure_alignment(self, randomize=True)


@configclass
class Go1PDStandingSupportDRPlayEnvCfg(Go1PDStandingSupportPlayEnvCfg):
    events: Go1AlignedEventsCfg = Go1AlignedEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        configure_alignment(self, randomize=False)
        self.events.physics_material.params.update(
            static_friction_range=(1.0, 1.0), dynamic_friction_range=(1.0, 1.0), num_buckets=1,
        )
        self.events.reset_base.params["pose_range"].update(x=(0.0, 0.0), y=(0.0, 0.0))
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
