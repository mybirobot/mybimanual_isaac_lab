# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Reset event of the cube-in-box task."""

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz, sample_uniform

__all__ = ["reset_beside_box"]


def reset_beside_box(env, env_ids, x_range, y_range, yaw_range, asset_cfg=SceneEntityCfg("object")):
    """Put the object at rest on the table, to the left or to the right of the box with equal chance.

    ``x_range`` is the position in the environment frame [m], ``y_range`` the distance from the midplane of the robot.
    """
    asset = env.scene[asset_cfg.name]
    pose = asset.data.default_root_pose.torch[env_ids].clone()
    count, device = pose.shape[0], pose.device
    side = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    pose[:, 0] = sample_uniform(*x_range, (count,), device)
    pose[:, 1] = side * sample_uniform(*y_range, (count,), device)
    pose[:, :3] += env.scene.env_origins[env_ids]
    zero = torch.zeros(count, device=device)
    pose[:, 3:7] = quat_from_euler_xyz(zero, zero, sample_uniform(*yaw_range, (count,), device))
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(count, 6, device=device), env_ids=env_ids)
