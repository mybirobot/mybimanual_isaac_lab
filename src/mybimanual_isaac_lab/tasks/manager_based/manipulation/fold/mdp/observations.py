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

"""Named points of a rectangular towel, and the observations of the folding task."""

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

__all__ = ["towel_corners_w", "towel_keypoints_b", "towel_tcp_position_b"]


def _towel_nodes(env, rows, columns, asset_cfg):
    """Indices of the nodes on an even grid over the flat towel, shape (rows, columns).

    Rows run from the edge near the robot to the far edge, columns from the right (-y) to the left (+y).
    """
    cache = env.__dict__.setdefault("_towel_nodes", {})
    key = (asset_cfg.name, rows, columns)
    if key not in cache:
        flat = env.scene[asset_cfg.name].data.default_nodal_state_w.torch[0, :, :2]
        low, high = flat.amin(dim=0), flat.amax(dim=0)
        x = torch.linspace(float(low[0]), float(high[0]), rows, device=flat.device)
        y = torch.linspace(float(low[1]), float(high[1]), columns, device=flat.device)
        grid = torch.stack(torch.meshgrid(x, y, indexing="ij"), dim=-1).view(-1, 2)
        cache[key] = torch.cdist(grid, flat).argmin(dim=1).view(rows, columns)
    return cache[key]


def towel_corners_w(env, asset_cfg=SceneEntityCfg("towel")):
    """World positions of the corners, shape (num_envs, 2, 2, 3): near or far edge, then right or left side."""
    nodes = _towel_nodes(env, 2, 2, asset_cfg)
    return env.scene[asset_cfg.name].data.nodal_pos_w.torch[:, nodes]


def _in_root_frame(env, points_w, robot_cfg):
    robot = env.scene[robot_cfg.name].data
    count = points_w.shape[1]
    position = robot.root_pos_w.torch.repeat_interleave(count, dim=0)
    rotation = robot.root_quat_w.torch.repeat_interleave(count, dim=0)
    points_b, _ = subtract_frame_transforms(position, rotation, points_w.reshape(-1, 3))
    return points_b.view(env.num_envs, -1)


def towel_keypoints_b(env, rows, columns, robot_cfg=SceneEntityCfg("robot"), asset_cfg=SceneEntityCfg("towel")):
    """A grid of towel nodes, corners included, in the root frame of the robot.

    The Isaac Lab cloth task observes 20 nodes drawn at random in each episode. Here the nodes are fixed, so that the
    policy knows which ones are the corners and the observation has a left-right mirror image.
    """
    nodes = _towel_nodes(env, rows, columns, asset_cfg).flatten()
    return _in_root_frame(env, env.scene[asset_cfg.name].data.nodal_pos_w.torch[:, nodes], robot_cfg)


def towel_tcp_position_b(env, hand, robot_cfg=SceneEntityCfg("robot"), ee_frame_cfg=SceneEntityCfg("ee_frame")):
    """Position of the TCP of ``hand``, a target frame of the TCP sensor, in the root frame of the robot."""
    frame = env.scene[ee_frame_cfg.name].data
    index = frame.target_frame_names.index(hand)
    return _in_root_frame(env, frame.target_pos_w.torch[:, index : index + 1], robot_cfg)
