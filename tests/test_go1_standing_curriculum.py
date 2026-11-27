"""Regression checks for Go1's contact budgets and checkpointed curriculum."""

import unittest
from types import SimpleNamespace

import torch

from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum import StandingCurriculum, StandingCurriculumCfg
from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum_commands import (
    PLANE, ROUGH, STAIRS_UP, standing_terrain_levels, terrain_columns,
)
from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum_env_cfg import Go1PDStandingCurriculumEnvCfg
from himloco_lab.tasks.locomotion.robots.go1.standing_curriculum_rewards import (
    foot_support_sample, leg_contact_cost, stance_height_cost,
)
from himloco_lab.tasks.locomotion.robots.go1.standing_env_cfg import Go1PDStandingSupportEnvCfg


def sample_moving_commands(family, count=16000):
    """Run the production sampler and heading update against CPU state buffers."""
    cfg = Go1PDStandingCurriculumEnvCfg().commands.base_velocity
    robot = SimpleNamespace(data=SimpleNamespace(
        root_pos_w=SimpleNamespace(torch=torch.zeros(count, 3)),
        heading_w=SimpleNamespace(torch=torch.full((count,), .37)),
    ))
    env = SimpleNamespace(
        num_envs=count, device="cpu", scene={"robot": robot},
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda _: None)),
        standing_terrain=SimpleNamespace(classify=lambda xy: (
            torch.full((len(xy),), family), torch.zeros(len(xy), dtype=torch.long))),
        training_curriculum=SimpleNamespace(forward_cap=1.),
    )
    term = cfg.class_type(cfg, env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        term.phase.fill_(2)
        term._resample_command(torch.arange(count))
    raw_yaw = term.command[:, 2].clone()
    term._update_command()
    return term.command, term.is_heading_env, raw_yaw


class StandingCurriculumTest(unittest.TestCase):
    def test_advance_floor_speed_and_checkpoint(self):
        cfg = StandingCurriculumCfg()
        state = StandingCurriculum(cfg)
        good = [2000, 1910, 1920, 2000, 1800, 2000, 1600, 12, 50, 2, 2000, 1800]
        changed = 0
        for iteration in range(250, 5250, 250):
            previous = (state.progress, state.forward_cap)
            state.update(iteration, [good, good], has_randomized=state.progress > 0.)
            changed += state.progress != previous[0]
            self.assertFalse(state.progress != previous[0] and state.forward_cap != previous[1])
            if iteration <= 4000:
                self.assertEqual(state.delay_probabilities[-1], 0.)
        self.assertGreater(changed, 10)
        self.assertAlmostEqual(state.progress, 1.)
        self.assertAlmostEqual(state.gain_range, .10)
        self.assertEqual(state.full_since, 5000)
        self.assertEqual(state.delay_probabilities, (0., 0., 1./3., 1./3., 1./3.))
        copy = StandingCurriculum(cfg)
        copy.load_state_dict(state.state_dict())
        self.assertEqual(copy.state_dict(), state.state_dict())
        for iteration in range(5250, 6750, 250):
            state.update(iteration, [good, good], has_randomized=True)
        self.assertEqual(state.forward_cap, 1.5)

    def test_legacy_checkpoint_and_fixed_speed_dr(self):
        legacy = StandingCurriculum(StandingCurriculumCfg()).state_dict()
        del legacy["config"]["enable_speed_curriculum"]
        del legacy["config"]["latest_full_dr_iteration"]
        restored = StandingCurriculum(StandingCurriculumCfg())
        restored.load_state_dict(legacy)
        self.assertEqual(restored.forward_cap, 1.0)

        cfg = StandingCurriculumCfg(enable_speed_curriculum=False, min_standing_heading_ok=0.)
        state = StandingCurriculum(cfg)
        good_except_heading = [2000, 1910, 1000, 2000, 1800, 2000, 1600, 12, 50, 2, 2000, 1800]
        for iteration in range(250, 6750, 250):
            state.update(iteration, [good_except_heading, good_except_heading], has_randomized=state.progress > 0.)
        self.assertEqual(state.progress, 1.)
        self.assertEqual(state.forward_cap, 1.0)
        restored = StandingCurriculum(cfg.replace(iterations=list(cfg.iterations)))
        restored.load_state_dict(state.state_dict())
        self.assertEqual(restored.state_dict(), state.state_dict())

    def test_required_dr_ramp_reaches_and_holds_full_range(self):
        cfg = StandingCurriculumCfg(iterations=(0, 100, 300, 500), check_interval=50,
                                    latest_full_dr_iteration=750, enable_speed_curriculum=False)
        state = StandingCurriculum(cfg)
        bad = [2000, 500, 1000, 2000, 600, 2000, 600, 400, 50, 20, 2000, 500]
        for iteration in range(50, 1001, 50):
            metrics = state.update(iteration, [bad, bad], has_randomized=state.progress > 0.)
            self.assertEqual(state.progress, metrics["Curriculum/dr_required_progress"])
            self.assertLessEqual(state.progress, metrics["Curriculum/dr_permitted_progress"])
            if iteration == 550:
                self.assertEqual(state.progress, .65)
        self.assertEqual(state.progress, 1.)
        self.assertEqual(state.full_since, 750)
        self.assertEqual(metrics["Curriculum/dr_full_range_updates"], 250)
        self.assertEqual(state.forward_cap, 1.)
        self.assertEqual(state.delay_probabilities, (0., 0., 1./3., 1./3., 1./3.))

    def test_insufficient_data_holds_and_repeated_falls_retreat(self):
        cfg = StandingCurriculumCfg()
        state = StandingCurriculum(cfg)
        state.progress = .65
        good = [2000, 1910, 1920, 2000, 1800, 2000, 1600, 12, 50, 2, 2000, 1800]
        state.update(4500, [good, [0]*12], has_randomized=True)
        self.assertEqual(state.progress, .65)
        bad = good.copy()
        bad[9] = 12  # Early falls stay in the episode denominator.
        state.update(4750, [good, bad], has_randomized=True)
        self.assertEqual(state.progress, .65)
        state.update(5000, [good, bad], has_randomized=True)
        self.assertAlmostEqual(state.progress, .60)
        self.assertIsNone(state.full_since)

    def test_contact_and_height_are_bounded_and_bilateral(self):
        force = torch.zeros(3, 4, 4)
        force[0, 0, 0] = 120.  # One brief spike, one leg, one physics substep.
        force[1, :, :2] = 20.  # Sustained contact on two legs.
        force[2] = 3.
        torch.testing.assert_close(leg_contact_cost(force), torch.tensor([1./16., .5, 0.]))
        heights = torch.tensor([[.27, .29, .26], [.27, .26, .29], [.27, .27, .27], [.28, .28, .28]])
        torch.testing.assert_close(stance_height_cost(heights), torch.tensor([.0375, .0375, .01875, 0.]))

    def test_regular_straight_commands_have_a_dedicated_bucket(self):
        for family, vmax, minimum in ((PLANE, .8, .20), (ROUGH, .60, .18)):
            actual, heading, _ = sample_moving_commands(family)
            vx, vy, wz = actual.T
            cruise = (vx >= .4) & (vx < vmax) & (vy == 0.) & (wz == 0.) & ~heading
            self.assertGreater(float(cruise.float().mean()), minimum)
            self.assertTrue(.16 < float((vx < 0.).float().mean()) < .20)

    def test_mixed_commands_include_direct_and_closed_loop_yaw(self):
        actual, heading, raw_yaw = sample_moving_commands(PLANE)
        vx, vy, wz = actual.T
        mixed = (vx > .15) & (vy != 0.)
        heading_share = float(heading[mixed].float().mean())
        self.assertTrue(.45 < heading_share < .55)
        direct = mixed & ~heading
        self.assertTrue(direct.any())
        torch.testing.assert_close(wz[direct], raw_yaw[direct])
        self.assertTrue((wz[mixed & heading] != raw_yaw[mixed & heading]).any())

    def test_first_stair_fall_downgrades_after_effective_translation(self):
        changes = []
        terrain = SimpleNamespace(
            terrain_origins=torch.zeros(1, 2, 3), terrain_levels=torch.ones(5),
            terrain_types=torch.tensor([0, 0, 0, 0, 1]),
            update_env_origins=lambda ids, up, down: changes.append((up, down)),
        )
        env = SimpleNamespace(
            scene=SimpleNamespace(terrain=terrain),
            standing_terrain=SimpleNamespace(families=torch.tensor([STAIRS_UP, PLANE])),
            standing_metrics=SimpleNamespace(
                requested_distance=torch.tensor([1.7, 0., 2., 1.7, 2.]),
                travel_progress=torch.tensor([1.6, 0., 1.9, 1.6, .1]),
                max_spawn_radius=torch.tensor([1.6, 0., 2., 1.6, .3]),
            ),
            termination_manager=SimpleNamespace(terminated=torch.tensor([True, True, False, False, True])),
        )
        standing_terrain_levels(env, torch.arange(5))
        up, down = changes[0]
        torch.testing.assert_close(up, torch.tensor([False, False, True, False, False]))
        torch.testing.assert_close(down, torch.tensor([True, False, False, False, False]))

    def test_knee_contact_and_isolated_foot_impulses_do_not_latch(self):
        history = torch.zeros(3, 5, 5, 3)
        history[0, :, 1, 2] = 300.
        history[1, :2, 2, 2] = 26.
        history[2, [0, 2], 2, 2] = 26.
        ready, load = foot_support_sample(history, [0, 2, 3, 4], torch.full((3, 1), 100.))
        torch.testing.assert_close(ready, torch.tensor([False, True, False]))
        torch.testing.assert_close(load[:, 1], torch.tensor([0., .26, .26]))

    def test_new_task_does_not_modify_support(self):
        new = Go1PDStandingCurriculumEnvCfg()
        old = Go1PDStandingSupportEnvCfg()
        generator = new.scene.terrain.terrain_generator
        self.assertEqual([terrain_columns(generator.sub_terrains, generator.num_cols).count(i)
                          for i in range(5)], [6, 5, 4, 3, 2])
        self.assertIsNone(new.rewards.feet_height_body)
        self.assertEqual(new.rewards.terrain_leg_contact.weight, -.30)
        self.assertEqual(new.rewards.joint_acc.weight, -6.e-8)
        self.assertEqual(old.rewards.feet_height_body.weight, -.01)
        self.assertEqual(old.rewards.joint_acc.weight, -2.5e-7)


if __name__ == "__main__":
    unittest.main()
