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

"""Observations of the cube-in-box task: those of ``ur7e-pick-place`` (see ``rewards.py``), for two hands.

All positions are in the root frame of the robot. ``hand`` is the name of a target frame of the TCP sensor.
"""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

__all__ = [
    "box_position_in_robot_root_frame",
    "object_to_box",
    "tcp_position_in_robot_root_frame",
    "tcp_to_object",
    "box_target_w",
]


def box_target_w(env, rest_height, box_cfg=SceneEntityCfg("box")):
    """World position of the center of a cube resting in the middle of the box.

    ``rest_height`` is the height of that point above the origin of the box.
    """
    target = env.scene[box_cfg.name].data.root_pos_w.torch.clone()
    target[:, 2] += rest_height
    return target


def _in_root_frame(env, position_w, robot_cfg):
    robot = env.scene[robot_cfg.name].data
    return subtract_frame_transforms(robot.root_pos_w.torch, robot.root_quat_w.torch, position_w)[0]


def _tcp_w(env, hand, ee_frame_cfg):
    frame = env.scene[ee_frame_cfg.name].data
    return frame.target_pos_w.torch[:, frame.target_frame_names.index(hand)]


def tcp_position_in_robot_root_frame(
    env, hand, robot_cfg=SceneEntityCfg("robot"), ee_frame_cfg=SceneEntityCfg("ee_frame")
):
    """Where the TCP of ``hand`` is."""
    return _in_root_frame(env, _tcp_w(env, hand, ee_frame_cfg), robot_cfg)


def box_position_in_robot_root_frame(
    env, rest_height, robot_cfg=SceneEntityCfg("robot"), box_cfg=SceneEntityCfg("box")
):
    """Where the cube has to go."""
    return _in_root_frame(env, box_target_w(env, rest_height, box_cfg), robot_cfg)


def tcp_to_object(
    env,
    hand,
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
    ee_frame_cfg=SceneEntityCfg("ee_frame"),
):
    """Vector from the TCP of ``hand`` to the object."""
    object_b = _in_root_frame(env, env.scene[object_cfg.name].data.root_pos_w.torch, robot_cfg)
    return object_b - tcp_position_in_robot_root_frame(env, hand, robot_cfg, ee_frame_cfg)


def object_to_box(
    env,
    rest_height,
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
    box_cfg=SceneEntityCfg("box"),
):
    """Vector from the object to where it has to go."""
    object_b = _in_root_frame(env, env.scene[object_cfg.name].data.root_pos_w.torch, robot_cfg)
    return box_position_in_robot_root_frame(env, rest_height, robot_cfg, box_cfg) - object_b
