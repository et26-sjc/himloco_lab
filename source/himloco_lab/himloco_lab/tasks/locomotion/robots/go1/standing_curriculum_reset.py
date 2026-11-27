"""Reconstruct a load-bearing nominal PD pose on the actual spawn surface."""

import torch

from isaaclab.utils.math import quat_apply_yaw, quat_mul, yaw_quat
from isaaclab.utils.warp import raycast_mesh

# PhysX Go1 USD, nominal Kp=40/Kd=1, after 2 s holding q0 on plane.
# Joint order is hip/thigh/calf then FL, FR, RL, RR, as for the training action.
STANDING_Q = (
    .10656701, -.10575807, .10748538, -.10669627,
    .82181907, .82294631, .99817544, .99779141,
    -1.62019360, -1.61841428, -1.60599530, -1.60395122,
)
STANDING_Z = .30215704
STANDING_ROTATION = (-.00056697, -.00402203, .00043054, .99999171)  # XYZW
STANDING_FOOT_XY = ((.1868, .1574), (.1865, -.1575), (-.2434, .1569), (-.2433, -.1578))


def reset_grounded_stance(env, env_ids, *, fraction, max_relief_m=.005):
    """Use a shared-mesh query after native pose reset; preserve untouched cold samples."""
    env.grounded_reset[env_ids] = False
    if not len(env_ids) or fraction <= 0.:
        return
    selected = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
    if not len(selected):
        return
    robot = env.scene["robot"]
    data = robot.data
    position = data.root_link_pos_w.torch[selected]
    quat = yaw_quat(data.root_link_quat_w.torch[selected])
    # Check the center and the whole sole area, not only a single point per foot.
    offsets = position.new_tensor(STANDING_FOOT_XY)
    pads = position.new_tensor([(0., 0.), (.02, 0.), (-.02, 0.), (0., .02), (0., -.02)])
    footprint = (offsets[:, None] + pads).flatten(0, 1)
    footprint = torch.cat((footprint, footprint.new_zeros((1, 2))), dim=0)
    rays = footprint.new_zeros((len(selected), len(footprint), 3))
    rays[..., :2] = footprint
    rays = quat_apply_yaw(quat[:, None].expand(-1, len(footprint), -1).reshape(-1, 4),
                          rays.reshape(-1, 3)).reshape_as(rays)
    rays.add_(position[:, None, :])
    rays[..., 2] += 2.
    down = torch.zeros_like(rays)
    down[..., 2] = -1.
    sensor = env.scene["height_scanner"]
    mesh = sensor.meshes[(sensor.cfg.mesh_prim_paths[0], sensor.device)]
    heights = raycast_mesh(rays, down, mesh, max_dist=4.)[0][..., 2]
    ground = heights.amax(-1)
    safe = heights.isfinite().all(-1) & ((ground - heights.amin(-1)) <= max_relief_m)
    ids = selected[safe]
    if not len(ids):
        return
    position = position[safe]
    position[:, 2] = ground[safe] + STANDING_Z
    orientation = quat_mul(quat[safe], position.new_tensor(STANDING_ROTATION).expand(len(ids), -1))
    robot.write_root_pose_to_sim_index(root_pose=torch.cat((position, orientation), -1), env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=position.new_zeros((len(ids), 6)), env_ids=ids)
    joint_pos = position.new_tensor(STANDING_Q).expand(len(ids), -1).contiguous()
    robot.write_joint_state_to_sim_index(position=joint_pos, velocity=torch.zeros_like(joint_pos), env_ids=ids)
    env.grounded_reset[ids] = True


def reset_curriculum_dynamics(env, env_ids):
    if not len(env_ids):
        return
    state = env.training_curriculum
    profile = env.cfg.dynamics_profile
    nominal = profile == "nominal"
    randomized = profile == "curriculum" and state.progress > 0.
    amplitude = torch.zeros((len(env_ids), 1), device=env.device)
    if randomized:
        keep_pd = torch.rand(len(env_ids), device=env.device) < state.cfg.anchor_probability
        probabilities = amplitude.new_tensor(state.delay_probabilities)
        lags = torch.multinomial(probabilities, len(env_ids), replacement=True)
        amplitude[:, 0] = (~keep_pd) * state.progress
        env.action_lags[env_ids] = lags.masked_fill(keep_pd, 0)
        env.pd_anchor[env_ids] = keep_pd
    else:
        env.action_lags[env_ids] = 4 if nominal else 0
        env.pd_anchor[env_ids] = not nominal
    env.scene["robot"].reset_with_curriculum(env_ids, amplitude, state.gain_range, nominal=nominal)
