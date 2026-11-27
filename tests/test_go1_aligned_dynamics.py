"""Check timing, partial resets and isolation from the original Support task."""

import math
import unittest

import gymnasium as gym
import torch

import himloco_lab.tasks  # noqa: F401
from himloco_lab.tasks.locomotion.agents.himloco_rsl_rl_cfg import (
    Go1PDStandingSupportDRPPORunnerCfg, Go1PDStandingSupportPPORunnerCfg,
)
from himloco_lab.tasks.locomotion.robots.go1.aligned_dynamics import PositionTargetDelay, ReportedJointVelocity
from himloco_lab.tasks.locomotion.robots.go1.standing_dr_env_cfg import (
    Go1PDStandingSupportDREnvCfg, Go1PDStandingSupportDRPlayEnvCfg,
)
from himloco_lab.tasks.locomotion.robots.go1.standing_env_cfg import Go1PDStandingSupportEnvCfg


class Go1AlignedDynamicsTests(unittest.TestCase):
    def test_physics_tick_delivery_and_standing_target_on_reset(self):
        q0 = torch.tensor([[0.3, -1.2], [0.4, -1.3], [0.5, -1.4]])
        lags = torch.tensor([2, 3, 4])
        delay = PositionTargetDelay(q0, (2, 3, 4))
        delay.lags.copy_(lags)
        for step in range(9):
            published = q0 + (step // 4 + 1) * 0.1
            offsets = torch.where(step < lags, 0, (step - lags) // 4 + 1).reshape(-1, 1) * 0.1
            torch.testing.assert_close(delay.step(published), q0 + offsets)
        delay.reset([1])
        observed = delay.step(q0 + 0.4)
        torch.testing.assert_close(observed, q0 + torch.tensor([[0.2], [0.], [0.2]]))

    def test_nominal_fractional_velocity_report(self):
        initial = torch.zeros(2, 12)
        report = ReportedJointVelocity(initial, 0.005, 7.0, 2.0, 1.1)
        report.reset(slice(None), initial, torch.ones(2, 1))
        frames = [initial]
        alpha = math.exp(-0.005 / 0.002)
        for number in range(1, 10):
            qd = torch.ones_like(initial) * number
            report.step(qd)
            frames.append(alpha * frames[-1] + (1 - alpha) * qd)
            expected = 0.6 * frames[max(number - 1, 0)] + 0.4 * frames[max(number - 2, 0)]
            torch.testing.assert_close(report.value(), expected)
        before = report.value().clone()
        report.reset([0], torch.full((1, 12), -4.), torch.full((1, 1), 1.1))
        torch.testing.assert_close(report.value()[0], torch.full((12,), -4.))
        torch.testing.assert_close(report.value()[1], before[1])

    def test_zero_delay_and_filter(self):
        initial = torch.zeros(2, 12)
        report = ReportedJointVelocity(initial, 0.005, 0., 0., 1.)
        report.reset(slice(None), initial, torch.ones(2, 1))
        raw = initial + 1.5
        report.step(raw)
        torch.testing.assert_close(report.value(), raw)
        delay = PositionTargetDelay(initial, (0,))
        torch.testing.assert_close(delay.step(raw), raw)

    def test_experimental_task_changes_only_dynamics_and_joint_velocity_source(self):
        parent = Go1PDStandingSupportEnvCfg().to_dict()
        train = Go1PDStandingSupportDREnvCfg()
        candidate = train.to_dict()
        for field in ('class_type', 'friction_ranges_nm', 'nominal_friction_nm', 'randomize_alignment',
                      'dq_shift_ms', 'dq_tau_ms', 'dq_scale_range', 'pd_gain_scale_range'):
            candidate['scene']['robot'].pop(field)
        candidate['scene']['robot']['class_type'] = parent['scene']['robot']['class_type']
        candidate_action = candidate['actions']['JointPositionAction']
        self.assertEqual(candidate_action.pop('delay_steps'), (2, 3, 4))
        candidate_action['class_type'] = parent['actions']['JointPositionAction']['class_type']
        candidate['events'].pop('reset_aligned_dynamics')
        self.assertGreater(list(train.events.to_dict()).index('reset_aligned_dynamics'),
                           list(train.events.to_dict()).index('reset_robot_joints'))
        for key in ('policy', 'critic'):
            term = candidate['observations'][key]['joint_vel_rel']
            self.assertTrue(term['func'].endswith(':reported_joint_velocity'))
            term['func'] = parent['observations'][key]['joint_vel_rel']['func']
        self.assertEqual(candidate, parent)
        self.assertTrue(train.scene.robot.randomize_alignment)

        nominal = Go1PDStandingSupportDRPlayEnvCfg()
        self.assertFalse(nominal.scene.robot.randomize_alignment)
        self.assertEqual(nominal.actions.JointPositionAction.delay_steps, (4,))
        self.assertEqual(nominal.events.physics_material.params['static_friction_range'], (1., 1.))
        base_runner = Go1PDStandingSupportPPORunnerCfg().to_dict()
        base_runner['experiment_name'] = 'go1_rough_pd_standing_support_dr'
        self.assertEqual(Go1PDStandingSupportDRPPORunnerCfg().to_dict(), base_runner)
        task = 'Unitree-Go1-Velocity-PD-Standing-Support-DR'
        self.assertTrue(gym.spec(task).kwargs['env_cfg_entry_point'].endswith(':Go1PDStandingSupportDREnvCfg'))
        self.assertTrue(gym.spec(task + '-Play').kwargs['env_cfg_entry_point'].endswith(':Go1PDStandingSupportDRPlayEnvCfg'))


if __name__ == '__main__':
    unittest.main()
