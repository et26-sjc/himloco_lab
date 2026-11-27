"""Regression checks for the Go1 straight-motion heading cost."""
import math
from types import SimpleNamespace as NS
import unittest

import gymnasium as gym
import torch
from isaaclab.utils.math import wrap_to_pi

import himloco_lab.tasks  # noqa: F401
from himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg import (
    Go1PDStandingStraightPPORunnerCfg, Go1PDStandingStraightYawPPORunnerCfg,
)
from himloco_lab.tasks.locomotion.mdp.straight_yaw_drift import StraightYawDrift
from himloco_lab.tasks.locomotion.robots.go1.standing_env_cfg import (
    Go1PDStandingStraightEnvCfg, Go1PDStandingStraightYawEnvCfg,
)


class StraightYawDriftTests(unittest.TestCase):
    def setUp(self):
        cfg = Go1PDStandingStraightYawEnvCfg().rewards.straight_yaw_drift
        self.heading = torch.zeros(4)
        self.heights = torch.zeros(4, 2, 3)
        self.command = NS(command=torch.tensor([[0.6, 0., 0.]] * 4),
                          is_straight_env=torch.ones(4, dtype=torch.bool),
                          command_counter=torch.ones(4, dtype=torch.long))
        self.env = NS(num_envs=4, device='cpu', step_dt=.02,
                      command_manager=NS(get_term=lambda _: self.command),
                      scene={'robot': NS(data=NS(heading_w=NS(torch=self.heading))),
                             'base_height_scanner': NS(data=NS(ray_hits_w=NS(torch=self.heights)))})
        self.reward = StraightYawDrift(cfg, self.env)
        self.params = cfg.params

    def sample(self):
        return self.reward(self.env, **self.params)

    def advance(self, delta):
        self.heading.copy_(wrap_to_pi(self.heading + delta))
        return self.sample()

    def test_config_only_adds_one_training_reward(self):
        straight = Go1PDStandingStraightEnvCfg().to_dict()
        candidate = Go1PDStandingStraightYawEnvCfg().to_dict()
        reward = candidate['rewards'].pop('straight_yaw_drift')
        self.assertEqual(reward['weight'], -.03)
        self.assertEqual(candidate, straight)
        expected = Go1PDStandingStraightPPORunnerCfg().to_dict()
        expected['experiment_name'] = 'go1_rough_pd_standing_straight_yaw'
        self.assertEqual(Go1PDStandingStraightYawPPORunnerCfg().to_dict(), expected)
        task = 'Unitree-Go1-Velocity-PD-Standing-Straight-Yaw'
        self.assertTrue(gym.spec(task).kwargs['env_cfg_entry_point'].endswith(':Go1PDStandingStraightYawEnvCfg'))
        self.assertTrue(gym.spec(task + '-Play').kwargs['env_cfg_entry_point'].endswith(':Go1PDStandingBalancePlayEnvCfg'))

    def test_window_wrap_deadband_and_cap(self):
        self.heading[:] = torch.tensor([math.pi-.001, -math.pi+.001, 0., 0.])
        self.assertFalse(self.sample().any())
        delta = .02 * torch.tensor([.03, -.03, .004, .2])
        for _ in range(24):
            self.assertFalse(self.advance(delta).any())
        expected = torch.tensor([.25, .25, 0., 1.])
        for _ in range(28):
            torch.testing.assert_close(self.advance(delta), expected, atol=3.e-4, rtol=0.)

    def test_periodic_heading_wobble_averages_out(self):
        self.sample()
        for step in range(1, 77):
            self.heading.fill_(.05 * math.sin(2 * math.pi * step / 25))
            self.assertFalse(self.sample().any())

    def test_new_segment_and_partial_reset_clear_only_their_own_windows(self):
        delta = .02 * torch.tensor([.04] * 4)
        self.sample()
        for _ in range(25):
            full = self.advance(delta)
        self.assertTrue((full > 0.).all())
        self.command.command_counter[0] += 1
        self.reward.reset([1])
        self.heading[1] = -2.
        torch.testing.assert_close(self.advance(delta), full * torch.tensor([0., 0., 1., 1.]), atol=3.e-4, rtol=0.)
        for _ in range(24):
            cost = self.advance(delta)
        torch.testing.assert_close(cost, full * torch.tensor([1., 0., 1., 1.]), atol=3.e-4, rtol=0.)
        torch.testing.assert_close(self.advance(delta), full, atol=3.e-4, rtol=0.)

    def test_standing_turning_lateral_and_unselected_forward_cost_zero(self):
        self.sample()
        for _ in range(25):
            active = self.advance(.001)
        self.assertTrue((active > 0.).all())
        self.command.command[:, :] = torch.tensor([[0., 0., 0.], [.6, 0., .2], [.6, .1, 0.], [.6, 0., 0.]])
        self.command.is_straight_env[-1] = False
        self.assertFalse(self.advance(.001).any())
        self.command.command[:, :] = torch.tensor([.6, 0., 0.])
        self.command.is_straight_env[:] = True
        self.assertFalse(self.advance(.001).any())

    def test_terrain_gate_and_invalid_values(self):
        self.heights[:, 1, 2] = torch.tensor([0., .05, .10, torch.inf])
        self.sample()
        for _ in range(25):
            cost = self.advance(.002)
        torch.testing.assert_close(cost, torch.tensor([1., .5, 0., 0.]))
        self.heights[2:, 1, 2] = 0.
        self.heading[0] = torch.nan
        self.assertTrue(torch.isfinite(self.sample()).all())
        self.assertTrue((self.advance(.002)[2:] == 0.).all())


if __name__ == '__main__':
    unittest.main()
