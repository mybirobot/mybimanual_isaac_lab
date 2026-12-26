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
# ``fold_closeness`` and ``FoldProgress`` are adapted from two Apache-2.0 projects:
#   https://github.com/lehome-official/lehome-challenge, garment_bi_v2.py (``_get_rewards``) and
#   success_checker_chanllege.py (``check_pant_long``);
#   https://github.com/IliaLarchenko/lehome_solution, dataset_writer.py (``compute_dense_reward``).
# ``reach_corner`` is ``deformable_ee_distance`` of Isaac Lab, BSD-3-Clause, limited to one corner of the towel.

"""Rewards of the towel folding task.

Reaching and lifting come from the cloth lift of Isaac Lab (``Isaac-Lift-Cloth-Franka``), folding from the LeHome
Challenge 2026 on folding garments with two arms in Isaac Sim. LeHome folds long pants in half: two pairs of points must
meet, and two pairs along the fold must stay apart so that the garment does not bunch up. A towel folded in half has the
same four conditions, with its corners as the points.
"""

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .observations import towel_corners_w

__all__ = ["FoldProgress", "fold_closeness", "reach_corner", "towel_folded"]


def reach_corner(env, std, hand, asset_cfg=SceneEntityCfg("towel"), ee_frame_cfg=SceneEntityCfg("ee_frame")):
    """Bring the TCP of ``hand`` ("left" or "right") to the near corner on its side, with a tanh kernel."""
    frame = env.scene[ee_frame_cfg.name].data
    tcp_w = frame.target_pos_w.torch[:, frame.target_frame_names.index(hand)]
    corner_w = towel_corners_w(env, asset_cfg)[:, 0, 1 if hand == "left" else 0]
    return 1.0 - torch.tanh((tcp_w - corner_w).norm(dim=1) / std)


def _distances(env, asset_cfg):
    """Distances of the pairs that have to meet (near to far corner, per side) and of those that have to stay apart
    (right to left corner, per edge)."""
    corners = towel_corners_w(env, asset_cfg)
    return (corners[:, 0] - corners[:, 1]).norm(dim=-1), (corners[:, :, 0] - corners[:, :, 1]).norm(dim=-1)


def fold_closeness(env, meet_distance, apart_distance, asset_cfg=SceneEntityCfg("towel")):
    """The dense reward of LeHome: 0.9 when all four conditions hold, less the farther they are from holding.

    A pair that has to meet counts exp(-3 * excess), with its distance beyond ``meet_distance`` relative to that
    distance; the two make up 80% of the reward, and the worse one weighs in extra. LeHome adds 0.1 on success, which
    is a separate term here.

    One formula differs. For a pair that has to stay apart, LeHome computes 1 - exp(-1.5 * (1 - d / d_min)), which grows
    as the points come together and so rewards bunching. Here it is 1 - exp(-1.5 * d / d_min).
    """
    meet, apart = _distances(env, asset_cfg)
    met = torch.exp(-3.0 * ((meet - meet_distance) / meet_distance).clamp(min=0.0))
    primary = met.mean(dim=1) ** 0.7 * met.amin(dim=1) ** 0.3
    ratio = apart / apart_distance
    secondary = torch.where(ratio >= 1.0, 1.0, 1.0 - torch.exp(-1.5 * ratio)).mean(dim=1)
    return 0.9 * (0.8 * primary + 0.2 * secondary)


def towel_folded(
    env, meet_distance, apart_distance, gripper_open_below, gripper_cfg, asset_cfg=SceneEntityCfg("towel")
):
    """One when the towel is folded in half and both hands have let go of it.

    The four distance conditions are those of LeHome. They also hold while the hands still carry the towel, so both
    gripper joints have to be below ``gripper_open_below`` as well, as in the cube-in-box task.
    """
    meet, apart = _distances(env, asset_cfg)
    gripper = env.scene[gripper_cfg.name].data.joint_pos.torch[:, gripper_cfg.joint_ids]
    folded = (meet <= meet_distance).all(dim=1) & (apart >= apart_distance).all(dim=1)
    return (folded & (gripper < gripper_open_below).all(dim=1)).float()


class FoldProgress(ManagerTermBase):
    """Reward each new smallest distance between the pairs that have to meet; it adds up to one over a full fold.

    This is the gradual reward with which the winner of the simulation round of LeHome trained: the share of the way
    from the distance at the start of the episode to ``meet_distance``, counted on the running minimum, so that moving
    back and forth earns nothing. It is a rate, so the sum does not depend on the length of the time step.

    The original also takes the reward back at the end of a failed episode, which needs the whole episode in hand and
    is left out.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._start = torch.full((env.num_envs, 2), torch.nan, device=env.device)
        self._smallest = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        self._start[slice(None) if env_ids is None else env_ids] = torch.nan

    def __call__(self, env, meet_distance, asset_cfg=SceneEntityCfg("towel")):
        distance = torch.nan_to_num(_distances(env, asset_cfg)[0], nan=1.0e3, posinf=1.0e3)
        # The first step of an episode sets the start; the towel is laid out flat by the reset before it.
        first = torch.isnan(self._start)
        self._start = torch.where(first, distance, self._start)
        self._smallest = torch.where(first, distance, self._smallest)
        closest = torch.minimum(self._smallest, distance.clamp(min=meet_distance))
        gain = (self._smallest - closest) / (self._start - meet_distance).clamp(min=1.0e-3)
        self._smallest = closest
        return gain.mean(dim=1) / env.step_dt
