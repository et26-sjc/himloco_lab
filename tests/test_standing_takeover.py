"""CPU regression checks for the Go1 standing takeover costs."""

import unittest
from types import SimpleNamespace

import torch
from isaaclab.sensors import patterns

from himloco_lab.tasks.locomotion.mdp.standing_takeover import (
    StandingFrontHipTarget,
    StandingHeightFloor,
    dual_height_shortfall_cost,
    front_hip_outward_cost,
    height_shortfall_cost,
)
from himloco_lab.tasks.locomotion.robots.go1.standing_dr_env_cfg import Go1PDStandingSupportDREnvCfg
from himloco_lab.tasks.locomotion.robots.go1.standing_env_cfg import Go1PDStandingSupportEnvCfg
from himloco_lab.tasks.locomotion.robots.go1.standing_takeover_env_cfg import (
    Go1PDStandingTakeoverDREnvCfg,
    Go1PDStandingTakeoverEnvCfg,
)


class StandingTakeoverCosts(unittest.TestCase):
    def test_front_hip_penalizes_only_outward_motion_for_each_side(self):
        reference = torch.tensor([0.10, -0.10])
        offsets = torch.tensor([
            [0.00, 0.00],
            [0.04, -0.04],
            [-0.40, 0.40],
            [0.10, 0.00],
            [0.00, -0.10],
            [0.10, -0.10],
            [0.80, -0.90],
            [0.90, 0.90],
        ])
        expected = torch.tensor([0., 0., 0., 0.125, 0.125, 0.25, 1., 0.5])
        torch.testing.assert_close(front_hip_outward_cost(reference + offsets, reference), expected)

    def test_front_hip_uses_configured_deadband_and_scale(self):
        reference = torch.tensor([[0.10, -0.12], [0.14, -0.10]])
        target = reference + torch.tensor([[0.10, -0.10], [0.02, -0.02]])
        cost = front_hip_outward_cost(target, reference, deadband_rad=0.02, scale_rad=0.16)
        torch.testing.assert_close(cost, torch.tensor([0.25, 0.]))

    def test_height_cost_is_low_only_squared_and_bounded(self):
        heights = torch.tensor([0.30, 0.275, 0.255, 0.235, 0.20])
        cost = height_shortfall_cost(heights, floor=0.275)
        torch.testing.assert_close(cost, torch.tensor([0., 0., 0.25, 1., 1.]))

    def test_height_uses_separate_floor_for_each_environment(self):
        heights = torch.tensor([0.27, 0.27, 0.27])
        floors = torch.tensor([0.255, 0.28, 0.29])
        cost = height_shortfall_cost(heights, floor=floors, scale_m=0.02)
        torch.testing.assert_close(cost, torch.tensor([0., 0.25, 1.]))

    def test_center_and_front_shortfalls_charge_only_the_worse_one(self):
        center = torch.tensor([0.30, 0.255, 0.265, 0.255, 0.20])
        front = torch.tensor([0.30, 0.271, 0.261, 0.261, 0.20])
        cost = dual_height_shortfall_cost(center, front, center_floor_m=0.275, front_floor_m=0.281)
        torch.testing.assert_close(cost, torch.tensor([0., 0.25, 0.25, 0.25, 1.]))

    def test_standing_terrain_gate_front_ground_and_partial_reset(self):
        num_envs = 6
        hips = SimpleNamespace(name='robot', joint_ids=[4, 1], body_ids=[3, 0])
        levels = torch.tensor([0.50, 0.10, 0.20, 0.10, 0.20, 0.20])

        def scanner(pattern_cfg):
            starts, _ = pattern_cfg.func(pattern_cfg, 'cpu')
            hits = starts.expand(num_envs, -1, -1).clone()
            hits[..., 2] = levels[:, None]
            return SimpleNamespace(cfg=SimpleNamespace(pattern_cfg=pattern_cfg),
                                   data=SimpleNamespace(ray_hits_w=SimpleNamespace(torch=hits)))

        wide = scanner(patterns.GridPatternCfg(resolution=0.10, size=[1.6, 1.0]))
        narrow = scanner(patterns.GridPatternCfg(resolution=0.05, size=[0.3, 0.4]))
        hits = wide.data.ray_hits_w.torch
        front_x = (hits[0, :, 0] >= 0.09) & (hits[0, :, 0] <= 0.31)
        hits[0, front_x, 2] += 0.01
        hits[4, front_x, 2] = torch.inf
        hits[5, front_x, 2] += 0.20

        reference = torch.zeros(num_envs, 6)
        reference[:, hips.joint_ids] = torch.tensor([0.10, -0.10])
        target = reference.clone()
        target[:, hips.joint_ids] += torch.tensor([0.15, -0.15])
        position = torch.zeros(num_envs, 3)
        position[:, 2] = levels + torch.tensor([0.255, 0.30, 0.30, 0.20, 0.20, 0.20])
        links = torch.zeros(num_envs, 4, 3)
        links[:, hips.body_ids, 2] = (levels + torch.tensor([0.271, 0.261, 0.30, 0.20, 0.20, 0.20]))[:, None]
        command = SimpleNamespace(effective_standing=torch.tensor([True, True, True, False, True, True]))
        env = SimpleNamespace(
            num_envs=num_envs,
            device='cpu',
            step_dt=0.10,
            action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(processed_actions=target)),
            command_manager=SimpleNamespace(get_term=lambda _: command),
            scene={
                'robot': SimpleNamespace(data=SimpleNamespace(
                    default_joint_pos=SimpleNamespace(torch=reference), root_pos_w=SimpleNamespace(torch=position),
                    root_link_pos_w=SimpleNamespace(torch=position), body_link_pos_w=SimpleNamespace(torch=links))),
                'wide': wide,
                'narrow': narrow,
            },
        )
        common_params = dict(command_name='cmd', asset_cfg=hips, height_sensor_cfg=SimpleNamespace(name='wide'))
        hip_params = dict(common_params, action_name='action')
        height_params = dict(common_params, base_height_sensor_cfg=SimpleNamespace(name='narrow'))
        hip_reward = StandingFrontHipTarget(SimpleNamespace(params=hip_params), env)
        height_reward = StandingHeightFloor(SimpleNamespace(params=height_params), env)
        torch.testing.assert_close(hip_reward(env, **hip_params), torch.tensor([1., 1., 1., 0., 0., 0.]))

        expected = torch.tensor([0.25, 0.25, 0., 0., 0., 0.])
        for step in range(1, 4):
            torch.testing.assert_close(height_reward(env, **height_params), expected * (step / 3.))
        height_reward.reset([0])
        expected[0] /= 3.
        torch.testing.assert_close(height_reward(env, **height_params), expected)

    def test_variants_add_only_takeover_costs_to_their_parents(self):
        for variant, original in ((Go1PDStandingTakeoverEnvCfg, Go1PDStandingSupportEnvCfg),
                                  (Go1PDStandingTakeoverDREnvCfg, Go1PDStandingSupportDREnvCfg)):
            cfg = variant().to_dict()
            reward = cfg['rewards'].pop('standing_front_hip_target')
            self.assertEqual(reward['params']['asset_cfg']['joint_names'], ['FL_hip_joint', 'FR_hip_joint'])
            self.assertEqual(reward['weight'], -0.15)
            height_reward = cfg['rewards'].pop('standing_height_floor')
            self.assertEqual(height_reward['params']['asset_cfg']['body_names'], ['FL_hip', 'FR_hip'])
            self.assertEqual(height_reward['weight'], -0.15)
            self.assertEqual(cfg, original().to_dict())


if __name__ == '__main__':
    unittest.main()
