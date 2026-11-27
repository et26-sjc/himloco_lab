"""Contact reward regressions for the Go1 PD standing support task."""

import unittest
from types import SimpleNamespace as NS

import gymnasium as gym
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import patterns

from himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg import (
    Go1PDStandingBalancePPORunnerCfg,
    Go1PDStandingSupportPPORunnerCfg,
)
from himloco_lab.tasks.locomotion.mdp.standing_support import StandingFootSupport, stance_slip
from himloco_lab.tasks.locomotion.robots.go1.standing_env_cfg import (
    Go1PDStandingBalanceEnvCfg,
    Go1PDStandingBalancePlayEnvCfg,
    Go1PDStandingEnvCfg,
    Go1PDStandingPlayEnvCfg,
    Go1PDStandingSupportEnvCfg,
    Go1PDStandingSupportPlayEnvCfg,
)


def support_case(loads, zero_command=None, terrain_relief=None):
    loads = torch.tensor(loads, dtype=torch.float32)
    n = len(loads)
    pattern = patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0])
    starts, _ = pattern.func(pattern, 'cpu')
    hits = starts.unsqueeze(0).repeat(n, 1, 1)
    if terrain_relief is not None:
        center = starts[:, :2].norm(dim=-1).argmin()
        hits[:, center, 2] = torch.tensor(terrain_relief)
    sensor_cfg = SceneEntityCfg('contact_forces')
    sensor_cfg.body_ids = [3, 0, 4, 2]
    forces = torch.zeros(n, 5, 3)
    forces[:, sensor_cfg.body_ids, 2] = loads
    env = NS(num_envs=n, device='cpu', step_dt=0.02, cfg=NS(sim=NS(gravity=(0., 0., -10.))),
             scene={'robot': NS(data=NS(body_mass=NS(torch=torch.full((n, 2), 5.)))),
                    'contact_forces': NS(data=NS(net_normal_forces_w=NS(torch=forces))),
                    'height_scanner': NS(cfg=NS(pattern_cfg=pattern), data=NS(ray_hits_w=NS(torch=hits)))},
             command_manager=NS(get_term=lambda _: NS(effective_standing=torch.tensor(
                 [True] * n if zero_command is None else zero_command))))
    params = dict(command_name='base_velocity', sensor_cfg=sensor_cfg, height_sensor_cfg=SceneEntityCfg('height_scanner'))
    return env, StandingFootSupport(NS(params=params), env), params


class StandingSupportContracts(unittest.TestCase):
    def test_tasks_only_add_reward_terms(self):
        for previous, support in ((Go1PDStandingEnvCfg, Go1PDStandingSupportEnvCfg),
                                  (Go1PDStandingPlayEnvCfg, Go1PDStandingSupportPlayEnvCfg)):
            original, modified = previous().to_dict(), support().to_dict()
            reward = modified['rewards'].pop('standing_foot_support')
            self.assertEqual(reward['weight'], -0.25)
            self.assertEqual(reward['params']['sensor_cfg']['body_names'], ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'])
            self.assertTrue(reward['params']['sensor_cfg']['preserve_order'])
            self.assertEqual(modified['rewards'].pop('stance_slip')['weight'], 0.)
            self.assertEqual(original, modified)
        self.assertIn('Go1PDStandingSupportEnvCfg',
                      gym.spec('Unitree-Go1-Velocity-PD-Standing-Support').kwargs['env_cfg_entry_point'])

    def test_balance_tasks_only_change_the_load_difference_curve(self):
        for suffix, support, balance in (
            ('', Go1PDStandingSupportEnvCfg, Go1PDStandingBalanceEnvCfg),
            ('-Play', Go1PDStandingSupportPlayEnvCfg, Go1PDStandingBalancePlayEnvCfg),
        ):
            expected = support().to_dict()
            support_params = expected['rewards']['standing_foot_support']['params']
            self.assertNotIn('smooth_balance', support_params)
            self.assertNotIn('ramp_s', support_params)
            support_params.update(smooth_balance=True, ramp_s=0.3)
            self.assertEqual(balance().to_dict(), expected)
            spec = gym.spec(f'Unitree-Go1-Velocity-PD-Standing-Balance{suffix}')
            self.assertTrue(spec.kwargs['env_cfg_entry_point'].endswith(f':{balance.__name__}'))
            self.assertTrue(spec.kwargs['himloco_rsl_rl_cfg'].endswith(':Go1PDStandingBalancePPORunnerCfg'))
        expected_agent = Go1PDStandingSupportPPORunnerCfg().to_dict()
        expected_agent['experiment_name'] = 'go1_rough_pd_standing_balance'
        self.assertEqual(Go1PDStandingBalancePPORunnerCfg().to_dict(), expected_agent)

    def test_pair_balance_floor_terrain_and_command_masks(self):
        env, term, params = support_case(
            [[28, 28, 22, 22], [15, 37, 35, 13], [23, 44, 33, 0],
             [23, 44, 33, 0], [15, 37, 35, 13], [23, 44, 33, 0]],
            zero_command=[True, True, True, False, True, True],
            terrain_relief=[0., 0., 0., 0., 0.10, float('inf')],
        )
        for _ in range(100):
            cost = term(env, **params)
        torch.testing.assert_close(cost, torch.tensor([0., 0.17, 0.25, 0., 0., 0.0625]), atol=1e-6, rtol=1e-6)

    def test_smooth_balance_distinguishes_large_imbalances(self):
        env, term, params = support_case(
            [[15, 15, 55, 15], [15, 15, 50, 20], [15, 15, 42, 28], [15, 15, 36, 34], [15, 15, 20, 50]],
        )
        for _ in range(100):
            clipped = term(env, **params)
        smooth = term(env, **params, smooth_balance=True)
        torch.testing.assert_close(clipped[0], clipped[1])
        self.assertTrue(0. < smooth[2] < smooth[1] < smooth[0] < clipped[0])
        torch.testing.assert_close(smooth[2:4], clipped[2:4])
        self.assertAlmostEqual(float(smooth[3]), 0., places=6)
        torch.testing.assert_close(smooth[1], smooth[4])

    def test_ramp_override_reaches_same_full_cost(self):
        env, term, params = support_case([[25, 25, 50, 0]])
        long_env, long_term, long_params = support_case([[25, 25, 50, 0]])
        for step in range(1, 21):
            short_ramp = term(env, **params, smooth_balance=True)
            long_ramp = long_term(long_env, **long_params, smooth_balance=True, ramp_s=0.4)
            if step == 15:
                torch.testing.assert_close(long_ramp, short_ramp * 0.75)
        torch.testing.assert_close(long_ramp, short_ramp)
        with self.assertRaisesRegex(ValueError, 'ramp_s'):
            term(env, **params, ramp_s=0.)

    def test_contact_impulse_and_partial_reset(self):
        env, term, params = support_case([[30, 30, 40, 0], [30, 30, 40, 0]])
        for _ in range(100):
            sustained = term(env, **params)
        # One step of arbitrarily large impact only counts as one step of support.
        env.scene['contact_forces'].data.net_normal_forces_w.torch[0, 2, 2] = 1e6
        impact = term(env, **params)
        self.assertGreater(float(impact[0]), 0.20)
        term.reset(env_ids=[0])
        self.assertEqual(float(term._support[0].sum()), 0.)
        self.assertEqual(float(term._standing_time[0]), 0.)
        torch.testing.assert_close(term(env, **params)[1], sustained[1])

    def test_slip_requires_sustained_load_and_motion_command(self):
        env, _, params = support_case([[20, 20, 20, 20]] * 4)
        sensor = env.scene['contact_forces'].data
        sensor.current_contact_time = NS(torch=torch.full((4, 5), 0.04))
        # Asset body indices are independent of contact sensor indices.
        asset_cfg = SceneEntityCfg('robot')
        asset_cfg.body_ids = [2, 4, 5, 0]
        speed = torch.zeros(4, 6, 3)
        speed[:, 2, 0] = 0.34
        env.scene['robot'].data.body_lin_vel_w = NS(torch=speed)
        sensor.net_normal_forces_w.torch[1, 3, 2] = 0.
        sensor.current_contact_time.torch[2, 3] = 0.02
        env.command_manager.get_command = lambda _: torch.tensor([[0.3, 0., 0.]] * 3 + [[0., 0., 0.]])
        cost = stance_slip(env, 'base_velocity', params['sensor_cfg'], asset_cfg)
        torch.testing.assert_close(cost, torch.tensor([0.25, 0., 0., 0.]))


if __name__ == '__main__':
    unittest.main()
