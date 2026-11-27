"""Reproducible Go1 integration audit including real PPO, autoreset and exports."""
import argparse
import sys
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--num_envs', type=int, default=32)
parser.add_argument('--task', choices=['Unitree-Go1-Velocity', 'Unitree-Go1-Velocity-PD',
                                     'Unitree-Go1-Velocity-PD-Standing',
                                     'Unitree-Go1-Velocity-PD-Standing-Straight',
                                     'Unitree-Go1-Velocity-PD-Standing-Straight-Yaw'],
                    default='Unitree-Go1-Velocity')
parser.add_argument('--flat', action='store_true', help='Nominal flat scene for standing/schedule diagnostics.')
parser.add_argument('--output', default='logs/go1_validation')
AppLauncher.add_app_launcher_args(parser)
parser.add_argument('--headless', action='store_true')
args = parser.parse_args()
launcher = AppLauncher(args)

import json
import unittest
import gymnasium as gym
import numpy as np
import torch
import onnxruntime as ort
import himloco_lab.tasks
from himloco_lab.rsl_rl import HIMOnPolicyRunner, HimlocoVecEnvWrapper
from himloco_lab.tasks.locomotion.robots.go1.velocity_env_cfg import GO1_JOINT_NAMES
from himloco_lab.utils import export_himloco_policy_as_jit, export_himloco_policy_as_onnx
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry


def main():
    torch.set_num_threads(4)
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[2] / 'tests'), pattern='test_him_contracts.py')
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError('HIM contract tests failed')
    cfg = load_cfg_from_registry(args.task, 'env_cfg_entry_point')
    cfg.scene.num_envs = args.num_envs; cfg.seed = 1
    cfg.scene.terrain.terrain_generator.seed = cfg.seed
    cfg.observations.policy.enable_corruption = False
    if args.flat:
        cfg.scene.terrain.terrain_type = 'plane'
        cfg.scene.terrain.terrain_generator = None
        cfg.scene.terrain.max_init_terrain_level = None
        cfg.curriculum.terrain_levels = None
        cfg.curriculum.lin_vel_cmd_levels = None
        cfg.events.reset_robot_joints.params['position_range'] = (1., 1.)
        for name in ('physics_material', 'add_base_mass', 'randomize_rigid_body_com', 'external_force', 'push_robot'):
            setattr(cfg.events, name, None)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    env = HimlocoVecEnvWrapper(gym.make(args.task, cfg=cfg), history_length=5)
    robot = env.unwrapped.scene['robot']
    assert (env.num_one_step_obs, env.num_obs, env.num_privileged_obs, env.num_actions) == (45, 270, 238, 12)
    assert robot.joint_names == GO1_JOINT_NAMES, robot.joint_names
    expected_default = torch.tensor([.1, -.1, .1, -.1, .8, .8, 1., 1., -1.5, -1.5, -1.5, -1.5], device=env.device)
    torch.testing.assert_close(robot.data.default_joint_pos.torch[0], expected_default)
    assert 'trunk' in robot.body_names
    scanner = env.unwrapped.scene['height_scanner']
    assert scanner.data.ray_hits_w.torch.shape == (args.num_envs, 187, 3)
    assert torch.isfinite(scanner.data.ray_hits_w.torch).all()
    torch.testing.assert_close(scanner.data.pos_w.torch[:, 2], robot.data.root_pos_w.torch[:, 2])
    assert (env.get_privileged_observations()[:, 51:] < 4.9).any()
    from himloco_lab.tasks.locomotion.robots.go2.velocity_env_cfg import RobotEnvCfg as Go2EnvCfg
    go2 = Go2EnvCfg()
    assert 'GO2HV' in go2.scene.robot.actuators
    assert go2.scene.height_scanner.prim_path.endswith('/base')
    expected_actuator = 'IdealPDActuator' if '-PD' in args.task else 'ActuatorNetMLP'
    assert type(robot.actuators['base_legs']).__name__ == expected_actuator
    assert torch.isfinite(env.get_observations()).all()
    assert torch.count_nonzero(env.get_observations()[:, 45:]) == 0
    # Native XYZW orientation and projected gravity agree, including live root state.
    gravity = torch.tensor([0., 0., -1.], device=env.device).expand(args.num_envs, -1)
    torch.testing.assert_close(quat_apply_inverse(robot.data.root_quat_w.torch, gravity), robot.data.projected_gravity_b.torch)
    schedule_audit = None
    if args.flat and getattr(cfg.commands.base_velocity, 'standing_schedule', False):
        command = env.unwrapped.command_manager.get_term('base_velocity')
        self_standing = command.whole_episode_standing.clone()
        seen_middle = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        seen_motion = torch.zeros_like(seen_middle)
        standing_steps = torch.zeros(env.num_envs, device=env.device)
        straight_steps = torch.zeros_like(standing_steps)
        has_straight = hasattr(command, 'is_straight_env')
        assert command.effective_standing.all() and (command.command == 0).all()
        for _ in range(1000):
            _, _, _, done, _, _, _ = env.step(torch.zeros(env.num_envs, 12, device=env.device))
            # Timeout at20s is expected; phase tracking below records observations
            # before it, and native reset must start another zero-command episode.
            seen_middle |= command.phase == 2
            seen_motion |= command.phase == 1
            standing_steps += command.effective_standing
            assert (command.command[command.is_standing_env] == 0).all()
            torch.testing.assert_close(command.effective_standing,
                (command.command[:, :2].norm(dim=-1) <= 1.e-6) & (command.command[:, 2].abs() <= 1.e-6))
            if done.any():
                assert command.effective_standing[done].all()
            if has_straight:
                straight = command.is_straight_env
                straight_steps += straight
                low, high = command.cfg.straight_vx_range
                assert (command.command[straight, 1:] == 0.).all()
                assert ((command.command[straight, 0] >= low) & (command.command[straight, 0] <= high)).all()
                assert not (straight & (command.is_heading_env | command.effective_standing)).any()
        assert seen_motion[~self_standing].all() and seen_middle[~self_standing].all()
        assert (standing_steps > 0).all()
        schedule_audit = dict(initial_standing_episodes=int(self_standing.sum()),
                              motion_then_stop_count=int((seen_motion & seen_middle).sum()),
                              standing_steps_min=float(standing_steps.min()))
        if has_straight:
            schedule_audit['straight_env_count'] = int((straight_steps > 0).sum())
            schedule_audit['straight_step_count'] = int(straight_steps.sum())
        env.reset()
    # Force all rows to timeout. A distinctive action proves final_obs precedes reset.
    env.episode_length_buf[:] = env.max_episode_length - 1
    action = torch.full((args.num_envs, 12), 0.137, device=env.device)
    obs, critic, rewards, done, infos, ids, terminal = env.step(action)
    assert done.all() and len(ids) == args.num_envs
    # Deliberately artificial episode_length_buf must not dilute reward rates.
    # There has been exactly one real step since reset, irrespective of the timeout offset.
    torch.testing.assert_close(sum(infos['him_episode'].values()), rewards.mean()/env.unwrapped.step_dt,
                               atol=1e-4, rtol=1e-4)
    from himloco_lab.utils import export_deploy_cfg as deploy_first
    from himloco_lab.utils import export_deploy_cfg as deploy_second
    assert callable(deploy_first) and deploy_first is deploy_second
    torch.testing.assert_close(terminal[:, 33:45], action[ids])
    torch.testing.assert_close(critic[:, 33:45], torch.zeros_like(action))
    assert torch.count_nonzero(obs[:, 45:]) == 0
    assert torch.count_nonzero(env.unwrapped.pre_pre_action) == 0
    torch.testing.assert_close(critic[:, :45], obs[:, :45])
    assert env.unwrapped.observation_manager.group_obs_dim['critic'] == (238,)
    agent = load_cfg_from_registry(args.task, 'himloco_rsl_rl_cfg')
    runner = HIMOnPolicyRunner(env, agent.to_dict(), log_dir=str(output), device=env.device)
    model = runner.alg.actor_critic
    actor_before = model.actor[0].weight.detach().clone()
    estimator_before = model.estimator.encoder[0].weight.detach().clone()
    runner.learn(1)
    assert not torch.equal(actor_before, model.actor[0].weight)
    assert not torch.equal(estimator_before, model.estimator.encoder[0].weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    inputs = env.get_observations().clone()
    torch.save({'lab_observations': inputs.cpu()}, output / 'rollout_observations.pt')
    with torch.inference_mode():
        expected = runner.get_inference_policy()(inputs).clone()
    checkpoint = output / 'model_1.pt'
    loaded = HIMOnPolicyRunner(env, agent.to_dict(), device=env.device)
    loaded.load(str(checkpoint))
    assert loaded.current_learning_iteration == 1
    assert loaded.alg.optimizer.state and loaded.alg.actor_critic.estimator.optimizer.state
    with torch.inference_mode():
        torch.testing.assert_close(loaded.get_inference_policy()(inputs), expected, rtol=0, atol=0)
    exported = output / 'exported'
    export_himloco_policy_as_jit(model, str(exported))
    export_himloco_policy_as_onnx(model, str(exported))
    sample = inputs[:1].cpu()
    with torch.inference_mode():
        reference = model.act_inference(inputs[:1]).cpu()
        jit = torch.jit.load(str(exported / 'policy.pt'))(sample)
    torch.testing.assert_close(jit, reference, atol=2e-5, rtol=2e-5)
    encoder = ort.InferenceSession(str(exported / 'encoder.onnx'), providers=['CPUExecutionProvider'])
    policy = ort.InferenceSession(str(exported / 'policy.onnx'), providers=['CPUExecutionProvider'])
    encoded = encoder.run(None, {'obs_history': sample.numpy()})[0]
    onnx = policy.run(None, {'obs': np.concatenate((sample.numpy()[:, :45], encoded), axis=-1)})[0]
    np.testing.assert_allclose(onnx, reference.numpy(), atol=2e-5, rtol=2e-5)
    result = dict(status='passed', task=args.task, num_envs=args.num_envs, policy=45, history=270, critic=238, action=12,
                  joint_names=robot.joint_names, body_names=robot.body_names,
                  default_joint_pos=robot.data.default_joint_pos.torch[0].tolist(),
                  actuator=type(robot.actuators['base_legs']).__name__,
                  actor_max_delta=(actor_before-model.actor[0].weight).abs().max().item(),
                  estimator_max_delta=(estimator_before-model.estimator.encoder[0].weight).abs().max().item(),
                  jit_max_error=(jit-reference).abs().max().item(),
                  onnx_max_error=float(np.max(np.abs(onnx-reference.numpy()))),
                  timeout_count=int(infos['time_outs'].sum()), unit_tests=suite.countTestCases())
    result['standing_schedule_audit'] = schedule_audit
    (output / 'validation.json').write_text(json.dumps(result, indent=2))
    print('GO1_VALIDATION_OK', json.dumps(result))
    env.close()

try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    # SimulationApp.close() terminates the process directly; print errors first.
    launcher.app.close(exit_code=1)
else:
    launcher.app.close()
