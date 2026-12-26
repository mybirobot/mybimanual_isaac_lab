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
# Modified from OpenArm Isaac Lab 0.2.0 (Enactic, Inc.) for the mybimanual robot; see NOTICE.

"""Left-right mirror of the two-arm tasks (reach, cube lifting and placing, tray lifting, towel
folding) for RSL-RL symmetry augmentation.

The robot is mirror-symmetric about the xz plane of its root frame; its hands mirror to within 0.23 mm. Mirroring swaps
the two arms and grippers and reflects every position through that plane. A left joint maps to the same joint of the
right arm with the sign in ``ARM_JOINT_SIGN``: right = sign * left.
"""

import re

import torch
from tensordict import TensorDict

from .assets.mybimanual import ARM_JOINT_SIGN


def _mirror_joint(name):
    """Name and sign of the mirrored joint. A joint of neither arm mirrors to itself.

    The cranks turn the same way in both hands. The left finger of one hand mirrors to the right finger of the other,
    and both slide along the same axis.
    """
    side, _, rest = name.partition("_")
    other = {"left": "right", "right": "left"}.get(side)
    if other is not None:
        if rest in ARM_JOINT_SIGN:
            return f"{other}_{rest}", ARM_JOINT_SIGN[rest]
        if rest == "gripper":
            return f"{other}_gripper", 1.0
        if rest in ("slider_l", "slider_r"):
            return f"{other}_slider_" + {"l": "r", "r": "l"}[rest[-1]], -1.0
    return name, 1.0


def _joint_block(names):
    """Index and sign lists that mirror values ordered like ``names``."""
    index, sign = [], []
    for name in names:
        other, s = _mirror_joint(name)
        index.append(names.index(other))
        sign.append(s)
    return index, sign


def _action_terms(env):
    """Joint names and binary flags of each action term, by term name, in action-vector order."""
    manager = env.action_manager
    terms = {}
    for term_name in manager.active_terms:
        term = manager.get_term(term_name)
        terms[term_name] = (list(term._joint_names), [type(term).__name__.startswith("Binary")] * term.action_dim)
    return terms


def _action_mirror(env):
    """Index and sign lists that mirror the action vector.

    Each arm term moves to the other arm's term with the joint signs. A binary gripper command keeps its sign:
    negative closes either gripper.
    """
    names, binary = [], []
    for term_names, term_binary in _action_terms(env).values():
        names += term_names
        binary += term_binary
    index, sign = _joint_block(names)
    return index, [1.0 if b else s for s, b in zip(sign, binary)]


def _swap_side(name):
    """``name`` with "left" and "right" exchanged."""
    return re.sub(r"left|right", lambda m: {"left": "right", "right": "left"}[m.group(0)], name)


def _observation_keys(env, cfg, size):
    """Keys of the values of an observation term, each with the key of its mirror image and the sign of that image.

    Mirroring a value means taking the value with the mirror key, times the sign. Terms that the two-arm reach keeps
    per arm (joint positions and velocities, pose commands, last actions) mirror into the other arm's term.
    """
    robot = env.scene["robot"]
    func = cfg.func.__name__
    if func in ("joint_pos_rel", "joint_vel_rel"):
        ids = cfg.params["asset_cfg"].joint_ids
        ids = range(len(robot.joint_names))[ids] if isinstance(ids, slice) else ids
        keys = []
        for name in (robot.joint_names[i] for i in ids):
            other, sign = _mirror_joint(name)
            keys.append(((func, name), (func, other), sign))
        return keys
    if func == "last_action":
        terms = _action_terms(env)
        action_name = cfg.params.get("action_name")
        selected = [action_name] if action_name else list(terms)
        keys = []
        for term_name in selected:
            for name, binary in zip(*terms[term_name]):
                other, sign = _mirror_joint(name)
                keys.append((("action", name), ("action", other), 1.0 if binary else sign))
        return keys
    if func == "generated_commands":
        # Position, then the orientation as (x, y, z, w): reflecting through the xz plane negates y of the
        # position and x and z of the quaternion. A command of one arm mirrors into the other arm's command.
        command = cfg.params["command_name"]
        signs = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
        return [((command, k), (_swap_side(command), k), signs[k]) for k in range(size)]
    if func == "towel_keypoints_b":
        # A grid of points, row by row; the columns run from side to side.
        rows, columns = cfg.params["rows"], cfg.params["columns"]
        points = [(row, column) for row in range(rows) for column in range(columns)]
        return [
            ((func, row, column, k), (func, row, columns - 1 - column, k), s)
            for row, column in points
            for k, s in enumerate([1.0, -1.0, 1.0])
        ]
    if func in ("tcp_position_in_robot_root_frame", "tcp_to_object", "towel_tcp_position_b"):
        # One hand's vector mirrors into the other hand's. The frame of the left hand may be called just "end_effector".
        frames = env.scene["ee_frame"].data.target_frame_names
        other = frames[1 - frames.index(cfg.params["hand"])]
        return [((func, cfg.params["hand"], k), (func, other, k), s) for k, s in enumerate([1.0, -1.0, 1.0])]
    if func in ("object_position_in_robot_root_frame", "box_position_in_robot_root_frame", "object_to_box"):
        return [((func, k), (func, k), s) for k, s in enumerate([1.0, -1.0, 1.0])]
    if func == "root_quat_w":
        # An orientation as (x, y, z, w). The robot root is not rotated in the world, so this is the root frame.
        return [((func, k), (func, k), s) for k, s in enumerate([-1.0, 1.0, -1.0, 1.0])]
    raise ValueError(f"No left-right mirror for the observation term ({func}).")


def _observation_mirror(env, group):
    """Index and sign lists that mirror the concatenated observation ``group``."""
    manager = env.observation_manager
    keys = []
    for name, cfg, dims in zip(
        manager.active_terms[group], manager._group_obs_term_cfgs[group], manager.group_obs_term_dim[group]
    ):
        term_keys = _observation_keys(env, cfg, dims[-1])
        if len(term_keys) != dims[-1]:
            raise ValueError(f"The mirror of '{name}' has {len(term_keys)} values, the term {dims[-1]}.")
        keys += term_keys
    position = {key: i for i, (key, _, _) in enumerate(keys)}
    missing = [image for _, image, _ in keys if image not in position]
    if missing:
        raise ValueError(f"The observation group '{group}' lacks the mirror images {missing[:4]}.")
    return [position[image] for _, image, _ in keys], [sign for _, _, sign in keys]


@torch.no_grad()
def mirror_left_right(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """Return the observations and actions followed by their left-right mirrors, for RSL-RL's symmetry augmentation."""
    env = env.unwrapped
    cache = getattr(env, "_left_right_mirror", None)
    if cache is None:
        cache = env._left_right_mirror = {}

    def apply(key, values, build):
        if key not in cache:
            index, sign = build()
            cache[key] = (torch.tensor(index, device=values.device), torch.tensor(sign, device=values.device))
        index, sign = cache[key]
        return torch.cat([values, values[:, index] * sign.to(values.dtype)], dim=0)

    obs_aug = None
    if obs is not None:
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            obs_aug[group] = apply(("obs", group), obs[group], lambda g=group: _observation_mirror(env, g))
    actions_aug = None
    if actions is not None:
        actions_aug = apply("actions", actions, lambda: _action_mirror(env))
    return obs_aug, actions_aug
