# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from himloco_lab.rsl_rl.config import HIMOnPolicyRunnerCfg, HIMPPPOAlgorithmCfg, HIMPPOActorCriticCfg

@configclass
class PPORunnerCfg(HIMOnPolicyRunnerCfg):
    num_steps_per_env = 100
    max_iterations = 15000
    save_interval = 100
    experiment_name = "go2_rough"
    history_length = 5
    policy = HIMPPOActorCriticCfg(
        actor_hidden_dims = [512, 256, 128],
        critic_hidden_dims = [512, 256, 128],
        init_noise_std = 1.0,
        activation = 'elu', # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        normalize_obs = False,  # Enable observation normalization for numerical stability
    )
    algorithm = HIMPPPOAlgorithmCfg(
        value_loss_coef = 1.0,
        use_clipped_value_loss = True,
        clip_param = 0.2,
        entropy_coef = 0.01,
        num_learning_epochs = 5,
        num_mini_batches = 4, # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 1.0e-3, #5.e-4
        schedule = 'adaptive', # could be adaptive, fixed
        gamma = 0.99,
        lam = 0.95,
        desired_kl = 0.01,
        max_grad_norm = 1.0,
    )

@configclass
class Go1PPORunnerCfg(PPORunnerCfg):
    experiment_name = "go1_rough"
    max_iterations = 10000
    privileged_history_length = 0


@configclass
class Go1PDPPORunnerCfg(Go1PPORunnerCfg):
    experiment_name = "go1_rough_pd"


@configclass
class Go1PDStandingPPORunnerCfg(Go1PDPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing"


@configclass
class Go1PDStandingSupportPPORunnerCfg(Go1PDStandingPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_support"


@configclass
class Go1PDStandingSupportDRPPORunnerCfg(Go1PDStandingSupportPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_support_dr"


@configclass
class Go1PDStandingTakeoverPPORunnerCfg(Go1PDStandingSupportPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_takeover"


@configclass
class Go1PDStandingTakeoverDRPPORunnerCfg(Go1PDStandingTakeoverPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_takeover_dr"


@configclass
class Go1PDStandingCurriculumPPORunnerCfg(Go1PDStandingSupportPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_curriculum"
    max_iterations = 12000
    save_interval = 500


@configclass
class Go1PDStandingBalancePPORunnerCfg(Go1PDStandingSupportPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_balance"


@configclass
class Go1PDStandingStraightPPORunnerCfg(Go1PDStandingBalancePPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_straight"


@configclass
class Go1PDStandingStraightYawPPORunnerCfg(Go1PDStandingStraightPPORunnerCfg):
    experiment_name = "go1_rough_pd_standing_straight_yaw"
