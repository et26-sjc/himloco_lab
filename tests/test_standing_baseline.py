"""Actual sampler/reward tests on CPU buffers, without a simulator or fake math."""
import unittest
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from isaaclab.managers import SceneEntityCfg

import himloco_lab.tasks  # noqa: F401
from himloco_lab.tasks.locomotion.mdp.standing_rewards import standing_joint_pose_l1
from himloco_lab.tasks.locomotion.robots.go1.pd_env_cfg import Go1PDEnvCfg, Go1PDPlayEnvCfg
from himloco_lab.tasks.locomotion.robots.go1.standing_env_cfg import (
    Go1PDStandingBalanceEnvCfg, Go1PDStandingBalancePlayEnvCfg, Go1PDStandingEnvCfg,
    Go1PDStandingPlayEnvCfg, Go1PDStandingStraightEnvCfg,
)
from himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg import (
    Go1PDPPORunnerCfg, Go1PDStandingBalancePPORunnerCfg, Go1PDStandingPPORunnerCfg,
    Go1PDStandingStraightPPORunnerCfg,
)


def command(n=16, schedule=True, fraction=0., heading=True, cfg=None):
    if cfg is None:
        cfg = Go1PDStandingEnvCfg().commands.base_velocity
    cfg.debug_vis = False
    cfg.standing_schedule = schedule
    cfg.rel_standing_envs = fraction
    cfg.heading_command = heading
    cfg.initial_stand_time_range = (.04, .04)
    cfg.first_motion_time_range = (.06, .06)
    cfg.middle_stand_time_range = (.04, .04)
    cfg.resampling_time_range = (.1, .1)
    cfg.low_vel_env_lin_x_ranges = cfg.ranges.lin_vel_x = (.5, .5)
    cfg.ranges.lin_vel_y = (0., 0.)
    cfg.ranges.ang_vel_z = (.3, .3)
    proxy = lambda x: NS(torch=x)
    robot = NS(data=NS(heading_w=proxy(torch.zeros(n)), root_lin_vel_b=proxy(torch.zeros(n, 3)),
        root_ang_vel_b=proxy(torch.zeros(n, 3)), joint_pos=proxy(torch.zeros(n, 12)),
        default_joint_pos=proxy(torch.zeros(n, 12))))
    env = NS(num_envs=n, device='cpu', step_dt=.02, scene={'robot': robot}, extras={},
             sim=NS(vis_marker_registry=NS(clear_debug_vis_callback=lambda _: None)))
    term = cfg.class_type(cfg, env)
    env.command_manager = NS(get_term=lambda _: term)
    term.reset()
    return term, env


class StandingContracts(unittest.TestCase):
    def test_original_configs_unchanged_except_commands_and_one_reward(self):
        for old, new in ((Go1PDEnvCfg, Go1PDStandingEnvCfg), (Go1PDPlayEnvCfg, Go1PDStandingPlayEnvCfg)):
            a, b = old().to_dict(), new().to_dict()
            old_commands, new_commands = a.pop('commands'), b.pop('commands')
            for key, value in old_commands['base_velocity'].items():
                if key not in ('class_type', 'rel_standing_envs'):
                    self.assertEqual(value, new_commands['base_velocity'][key], key)
            cost = b['rewards'].pop('standing_joint_pose')
            self.assertEqual(cost['weight'], -.05)
            self.assertEqual(cost['params']['deadband'], .03)
            self.assertEqual(a, b)
        a, b = Go1PDPPORunnerCfg().to_dict(), Go1PDStandingPPORunnerCfg().to_dict()
        a.pop('experiment_name'); b.pop('experiment_name')
        self.assertEqual(a, b)
        self.assertFalse(b['resume'])
        self.assertFalse(Go1PDStandingPlayEnvCfg().commands.base_velocity.standing_schedule)
        self.assertEqual(Go1PDEnvCfg().commands.base_velocity.class_type.__name__, 'UniformLevelVelocityCommand')
        self.assertIn('standing_env_cfg:', gym.spec('Unitree-Go1-Velocity-PD-Standing').kwargs['env_cfg_entry_point'])
        self.assertIn('pd_env_cfg:', gym.spec('Unitree-Go1-Velocity-PD').kwargs['env_cfg_entry_point'])

    def test_each_episode_starts_stopped_and_heading_cannot_override(self):
        c, _ = command()
        self.assertTrue(c.effective_standing.all())
        c.heading_target[:] = 1.5
        c._update_command()
        self.assertTrue((c.command == 0).all())
        seen = set()
        for _ in range(20):
            seen.add(int(c.phase[0])); c.compute(.02)
            if c.phase[0] in (0, 2):
                self.assertTrue((c.command == 0).all())
            else:
                self.assertTrue((c.command[:, 0] == .5).all())
        self.assertEqual(seen, {0, 1, 2, 3})

    def test_random_episode_selection_and_partial_reset(self):
        torch.manual_seed(19)
        c, _ = command(n=4096, fraction=.1)
        self.assertTrue(.07 < float(c.whole_episode_standing.float().mean()) < .13)
        first = c.whole_episode_standing.clone()
        for _ in range(25):
            c.compute(.02)
        self.assertTrue((c.command[first] == 0).all())
        self.assertTrue((c.phase[~first] == 3).all())
        old_phase = c.phase.clone(); old_time = c.time_left.clone(); old_cmd = c.command.clone()
        ids = torch.arange(0, 4096, 2)
        c.reset(ids)
        self.assertTrue((c.command[ids] == 0).all())
        torch.testing.assert_close(c.phase[1::2], old_phase[1::2])
        torch.testing.assert_close(c.time_left[1::2], old_time[1::2])
        torch.testing.assert_close(c.command[1::2], old_cmd[1::2])
        self.assertTrue((first[ids] != c.whole_episode_standing[ids]).any())
        before = c.command.clone()
        self.assertEqual(c.reset([]), {})
        torch.testing.assert_close(c.command, before)

    def test_planar_deadzone_zero_and_yaw_are_different(self):
        c, _ = command(schedule=False, heading=False)
        ids = torch.arange(c.num_envs)
        c.cfg.low_vel_env_lin_x_ranges = c.cfg.ranges.lin_vel_x = (.1, .1)
        c.cfg.ranges.ang_vel_z = (0., 0.)
        c._resample_command(ids); c._update_command()
        self.assertTrue(c.effective_standing.all())
        c.cfg.ranges.ang_vel_z = (.05, .05)
        c._resample_command(ids); c._update_command()
        self.assertFalse(c.effective_standing.any())
        self.assertTrue((c.command[:, :2] == 0).all())
        self.assertTrue((c.command[:, 2] == .05).all())
        # Low measured velocity must not turn a nonzero command into "standing".
        c.vel_command_b[:, 0] = .21
        c.vel_command_b[:, 2] = 0.
        c._update_command()
        self.assertFalse(c.effective_standing.any())

    def test_posture_cost_deadband_joint_selection_and_motion_mask(self):
        c, env = command()
        selected = SceneEntityCfg('robot'); selected.joint_ids = [0, 4]
        pose = env.scene['robot'].data.joint_pos.torch
        pose[:, 0] = .02; pose[:, 4] = .08; pose[:, 9] = 1.
        cost = standing_joint_pose_l1(env, 'base_velocity', asset_cfg=selected)
        torch.testing.assert_close(cost, torch.full_like(cost, .05))
        self.assertTrue((-0.05 * cost < 0).all())
        c.vel_command_b[:, 2] = .05; c.is_standing_env[:] = False; c._refresh_effective_standing()
        self.assertTrue((standing_joint_pose_l1(env, 'base_velocity', asset_cfg=selected) == 0).all())

    def test_diagnostics_omit_motion_error_without_motion_samples(self):
        c, _ = command(fraction=1.)
        for _ in range(10):
            c.compute(.02)
        log = c.reset()
        self.assertAlmostEqual(log['standing_fraction'], 1.)
        self.assertAlmostEqual(log['standing_seconds'], .2, places=6)
        self.assertNotIn('moving_error_vel_xy', log)


class StraightContracts(unittest.TestCase):
    def test_only_command_sampling_and_experiment_name_change(self):
        balance = Go1PDStandingBalanceEnvCfg().to_dict()
        straight = Go1PDStandingStraightEnvCfg().to_dict()
        config = straight['commands']['base_velocity']
        self.assertEqual(config.pop('straight_probability'), .20)
        self.assertEqual(config.pop('straight_vx_range'), (.25, 1.))
        self.assertTrue(config['class_type'].endswith(':StraightVelocityCommand'))
        config['class_type'] = balance['commands']['base_velocity']['class_type']
        self.assertEqual(straight, balance)
        agent = Go1PDStandingStraightPPORunnerCfg().to_dict()
        self.assertEqual(agent.pop('experiment_name'), 'go1_rough_pd_standing_straight')
        balance_agent = Go1PDStandingBalancePPORunnerCfg().to_dict()
        balance_agent.pop('experiment_name')
        self.assertEqual(agent, balance_agent)
        task = 'Unitree-Go1-Velocity-PD-Standing-Straight'
        for suffix, env_type in (('', Go1PDStandingStraightEnvCfg), ('-Play', Go1PDStandingBalancePlayEnvCfg)):
            registry = gym.spec(task + suffix).kwargs
            self.assertTrue(registry['env_cfg_entry_point'].endswith(':' + env_type.__name__))
            self.assertTrue(registry['himloco_rsl_rl_cfg'].endswith(':Go1PDStandingStraightPPORunnerCfg'))
        self.assertFalse(Go1PDStandingBalancePlayEnvCfg().commands.base_velocity.standing_schedule)

    def test_sampled_fraction_and_heading_are_per_segment(self):
        torch.manual_seed(19)
        c, env = command(n=4096, cfg=Go1PDStandingStraightEnvCfg().commands.base_velocity)
        self.assertFalse(c.is_straight_env.any())
        c.cfg.ranges.lin_vel_y = (.25, .25)
        ids = torch.arange(c.num_envs)
        c._resample_command(ids)
        straight = c.is_straight_env.clone()
        fraction = float(straight.float().mean())
        self.assertTrue(.18 < fraction < .22)
        self.assertTrue((c.phase == 1).all())
        yaw = env.scene['robot'].data.heading_w.torch
        yaw[:] = 1.3
        c._update_command()
        torch.testing.assert_close(c.command[straight], torch.tensor([[.5, 0., 0.]]).expand(int(straight.sum()), -1))
        self.assertFalse(c.is_heading_env[straight].any())
        self.assertTrue(c.is_heading_env[~straight].all())
        self.assertTrue((c.command[~straight, 1:] == torch.tensor([.25, .3])).all())
        self.assertFalse(c.effective_standing.any())
        c.compute(.02)
        self.assertAlmostEqual(c.reset()['straight_motion_fraction'], fraction)
        self.assertTrue(c.effective_standing.all())
        self.assertFalse(c.is_straight_env.any())

    def test_stops_partial_resets_and_velocity_band(self):
        c, _ = command(cfg=Go1PDStandingStraightEnvCfg().commands.base_velocity)
        c.cfg.straight_probability = 1.
        ids = torch.arange(c.num_envs)
        c.whole_episode_standing[0] = True
        c._resample_command(ids)
        self.assertFalse(c.is_straight_env[0])
        self.assertTrue(c.is_straight_env[1:].all())
        c.reset([1])
        self.assertTrue(c.effective_standing[1])
        self.assertTrue(c.is_straight_env[2:].all())
        c._resample_command(ids[2:])
        self.assertTrue(c.effective_standing[2:].all())
        self.assertFalse(c.is_straight_env[2:].any())
        for vx, expected in ((-.6, False), (.20, False), (.25, True), (1., True), (1.2, False)):
            with self.subTest(vx=vx):
                c.cfg.low_vel_env_lin_x_ranges = c.cfg.ranges.lin_vel_x = (vx, vx)
                c.phase[2:] = 2
                c._resample_command(ids[2:])
                c._update_command()
                self.assertTrue((c.is_straight_env[2:] == expected).all())
                self.assertTrue((c.is_heading_env[2:] != expected).all())


if __name__ == '__main__':
    unittest.main()
