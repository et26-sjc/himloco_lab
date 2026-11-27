"""Official Go1 USD with the official actuator network."""
import gymnasium as gym

for suffix, config in (("", "Go1EnvCfg"), ("-Play", "Go1PlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDEnvCfg"), ("-Play", "Go1PDPlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pd_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDPPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingEnvCfg"), ("-Play", "Go1PDStandingPlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDStandingPPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingSupportEnvCfg"), ("-Play", "Go1PDStandingSupportPlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing-Support{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDStandingSupportPPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingSupportDREnvCfg"), ("-Play", "Go1PDStandingSupportDRPlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing-Support-DR{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_dr_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDStandingSupportDRPPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingTakeover"), ("-DR", "Go1PDStandingTakeoverDR")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing-Takeover{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_takeover_env_cfg:{config}EnvCfg",
            "himloco_rsl_rl_cfg": f"himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:{config}PPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingCurriculumEnvCfg"), ("-Play", "Go1PDStandingCurriculumPlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing-Curriculum{suffix}",
        entry_point=f"{__name__}.standing_curriculum_env:Go1StandingCurriculumEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_curriculum_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDStandingCurriculumPPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingBalanceEnvCfg"), ("-Play", "Go1PDStandingBalancePlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing-Balance{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDStandingBalancePPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingStraightEnvCfg"), ("-Play", "Go1PDStandingBalancePlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing-Straight{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDStandingStraightPPORunnerCfg",
        },
    )

for suffix, config in (("", "Go1PDStandingStraightYawEnvCfg"), ("-Play", "Go1PDStandingBalancePlayEnvCfg")):
    gym.register(
        id=f"Unitree-Go1-Velocity-PD-Standing-Straight-Yaw{suffix}",
        entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.standing_env_cfg:{config}",
            "himloco_rsl_rl_cfg": "himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg:Go1PDStandingStraightYawPPORunnerCfg",
        },
    )
