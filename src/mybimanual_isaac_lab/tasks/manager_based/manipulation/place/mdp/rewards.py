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
#
# The rewards are adapted from https://github.com/mgvillafane/ur7e-pick-place (commit d7b93f1), under this license:
#
# BSD 3-Clause License
#
# Copyright (c) 2026, ur7e-pick-place contributors
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Rewards of the cube-in-box task, taken from ``ur7e-pick-place``.

That project trained a UR7e with PPO on Isaac Lab 3.0 to place a cube on a target, and reports 320 of 320 cycles
without a failure. The stages, the formulas and the weights are its own; each stage pays more than the one before:

    reach the cube -> lift it -> carry it over the target -> lower it -> let go -> back off

Changes for this task:

* The target is the middle of an open box instead of a point on the table.
* The robot has two hands. The hand nearer to the cube counts, as in the cube lift of this package, and the cube is
  released when every hand near it is open.
* Away from the box, a lifted cube pays only while a hand holds it, as in that cube lift. The UR7e moves at up to
  1 rad/s; these arms are fast enough to throw, and without the condition the policy learned to toss the cube at the
  box.
"""

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

from ...lift.mdp.rewards import _object_is_held
from .observations import box_target_w

__all__ = ["carry_to_box", "gripper_pointing_down", "object_in_box", "object_lifted_or_over_box", "retreat_from_box"]


def _nearest_hand(env, object_cfg, ee_frame_cfg):
    """Position and orientation of the TCP nearest to the object."""
    frame = env.scene[ee_frame_cfg.name].data
    tcp_w, quat_w = frame.target_pos_w.torch, frame.target_quat_w.torch
    distance = (tcp_w - env.scene[object_cfg.name].data.root_pos_w.torch[:, None]).norm(dim=-1)
    rows, hand = torch.arange(env.num_envs, device=env.device), distance.argmin(dim=1)
    return tcp_w[rows, hand], quat_w[rows, hand]


def _pointing_down(quat_w):
    # The x axis of a TCP frame points out of the gripper.
    axis = torch.zeros(quat_w.shape[0], 3, device=quat_w.device)
    axis[:, 0] = 1.0
    down = -quat_apply(quat_w, axis)[:, 2]
    return ((1.0 + down) / 2.0) ** 2


def gripper_pointing_down(env, object_cfg=SceneEntityCfg("object"), ee_frame_cfg=SceneEntityCfg("ee_frame")):
    """One when the hand nearer to the cube points straight down, 0.25 when it is level, zero when it points up."""
    return _pointing_down(_nearest_hand(env, object_cfg, ee_frame_cfg)[1])


def _over_box(env, rest_height, object_cfg, box_cfg):
    """Object position, target position, and the horizontal distance between them."""
    object_w = env.scene[object_cfg.name].data.root_pos_w.torch
    target_w = box_target_w(env, rest_height, box_cfg)
    return object_w, target_w, (object_w[:, :2] - target_w[:, :2]).norm(dim=1)


def object_lifted_or_over_box(
    env,
    minimal_height,
    rest_height,
    descend_radius,
    max_ee_distance,
    object_cfg=SceneEntityCfg("object"),
    box_cfg=SceneEntityCfg("box"),
    ee_frame_cfg=SceneEntityCfg("ee_frame"),
):
    """One while the cube is held above ``minimal_height`` or is within ``descend_radius`` of the target horizontally.

    It is held while a TCP is closer to it than ``max_ee_distance``.

    Without the second case, lowering the cube would switch this reward off before the cube counts as placed, and the
    policy would learn to hover over the box.
    """
    object_w, _, distance_xy = _over_box(env, rest_height, object_cfg, box_cfg)
    lifted = (object_w[:, 2] > minimal_height) & _object_is_held(env, max_ee_distance, object_cfg, ee_frame_cfg)
    return (lifted | (distance_xy < descend_radius)).float()


def carry_to_box(
    env,
    std,
    minimal_height,
    rest_height,
    hover_height,
    descend_radius,
    max_ee_distance,
    object_cfg=SceneEntityCfg("object"),
    box_cfg=SceneEntityCfg("box"),
    ee_frame_cfg=SceneEntityCfg("ee_frame"),
):
    """Bring the cube to its carry goal, with a tanh kernel.

    The goal is ``hover_height`` above the target while the cube is far away, which clears the walls, and slides down
    to the target as the cube comes within ``descend_radius`` of it horizontally. It pays under the same conditions as
    :func:`object_lifted_or_over_box`.
    """
    object_w, goal_w, distance_xy = _over_box(env, rest_height, object_cfg, box_cfg)
    lifted = (object_w[:, 2] > minimal_height) & _object_is_held(env, max_ee_distance, object_cfg, ee_frame_cfg)
    active = lifted | (distance_xy < descend_radius)
    goal_w[:, 2] += hover_height * (distance_xy / descend_radius).clamp(0.0, 1.0)
    return active.float() * (1.0 - torch.tanh((object_w - goal_w).norm(dim=1) / std))


def object_in_box(
    env,
    rest_height,
    xy_threshold,
    z_threshold,
    max_speed,
    gripper_open_below,
    hand_distance,
    gripper_cfg,
    object_cfg=SceneEntityCfg("object"),
    box_cfg=SceneEntityCfg("box"),
    ee_frame_cfg=SceneEntityCfg("ee_frame"),
):
    """One while the cube rests on the floor of the box and has been let go; also the success signal.

    A hand has let go when its gripper joint is below ``gripper_open_below`` or its TCP is farther than
    ``hand_distance`` from the cube. ``gripper_cfg`` lists the gripper joints in the order of the TCP frames.
    """
    object_w, target_w, distance_xy = _over_box(env, rest_height, object_cfg, box_cfg)
    inside = (distance_xy < xy_threshold) & ((object_w[:, 2] - target_w[:, 2]).abs() < z_threshold)
    still = env.scene[object_cfg.name].data.root_lin_vel_w.torch.norm(dim=1) < max_speed
    gripper = env.scene[gripper_cfg.name].data.joint_pos.torch[:, gripper_cfg.joint_ids]
    distance = (env.scene[ee_frame_cfg.name].data.target_pos_w.torch - object_w[:, None]).norm(dim=-1)
    released = ((gripper < gripper_open_below) | (distance > hand_distance)).all(dim=1)
    return (inside & still & released).float()


def retreat_from_box(
    env,
    std,
    retreat_height,
    placed_params,
    object_cfg=SceneEntityCfg("object"),
    ee_frame_cfg=SceneEntityCfg("ee_frame"),
):
    """Once the cube is placed, rest the hand ``retreat_height`` above it, pointing down.

    ``placed_params`` are the parameters of :func:`object_in_box`.
    """
    tcp_w, quat_w = _nearest_hand(env, object_cfg, ee_frame_cfg)
    goal_w = env.scene[object_cfg.name].data.root_pos_w.torch.clone()
    goal_w[:, 2] += retreat_height
    near = 1.0 - torch.tanh((tcp_w - goal_w).norm(dim=1) / std)
    return object_in_box(env, **placed_params) * near * _pointing_down(quat_w)
