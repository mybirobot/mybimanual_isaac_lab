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

"""Drawer opening with the left arm of the custom two-arm robot."""

import torch

from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from mybimanual_isaac_lab.tasks.manager_based.manipulation.assets.mybimanual import (
    ARM_JOINT_NAMES,
    ARM_JOINTS,
    FINGER_BODIES,
    GRIPPER_CLOSED,
    GRIPPER_JOINT,
    MYBIMANUAL_CFG,
    OPEN_FINGERTIP_OFFSET,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.mybimanual_common import (
    add_reset_offsets,
    gripper_action_cfg,
    joints_cfg,
    tcp_frames_cfg,
    use_nonfinite_guard,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.training_terms import use_joint_speed_limits

from ... import mdp
from ...cabinet_env_cfg import FRAME_MARKER_SMALL_CFG, CabinetEnvCfg

# The handle is 0.446 m above the floor. 0.18 m below the base, the left hand can follow it with the gripper level over
# the whole 0.4 m of the drawer.
BASE_HEIGHT = 0.626
CABINET_POS = (0.71, 0.15, 0.3)


# ``use_nonfinite_guard`` ends an episode whose physics went NaN, but two terms of this task need their own filter.
class FiniteOpenDrawerBonus(mdp.open_drawer_bonus):
    """``open_drawer_bonus`` with non-finite values as zero: ``use_finite_rewards`` wraps plain functions only."""

    def __call__(self, env, asset_cfg, success_threshold):
        reward = super().__call__(env, asset_cfg, success_threshold)
        self.best_drawer_pos = torch.nan_to_num(self.best_drawer_pos, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)


def finite_rel_ee_drawer_distance(env):
    """``rel_ee_drawer_distance`` with non-finite values as zero.

    The frame sensors still hold the poses of the step before in the first observation after a reset.
    """
    return torch.nan_to_num(mdp.rel_ee_drawer_distance(env), nan=0.0, posinf=0.0, neginf=0.0)


@configclass
class MybimanualCabinetEnvCfg(CabinetEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = MYBIMANUAL_CFG.copy()
        self.scene.robot.init_state.pos = (0.0, 0.0, BASE_HEIGHT)
        # The right arm hangs beside the base, away from the drawer.
        self.scene.robot.init_state.joint_pos.update(dict.fromkeys(ARM_JOINTS["right"], 0.0))
        self.scene.robot.init_state.joint_pos.update({"right_hip_pitch_joint": 0.6, "right_knee_joint": -1.2})
        self.scene.cabinet.init_state.pos = CABINET_POS

        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=ARM_JOINTS["left"],
            preserve_order=True,
            scale=1.0,
            use_default_offset=True,
            alpha=0.1,
        )
        self.actions.gripper_action = gripper_action_cfg("left")

        for term in (self.observations.policy.joint_pos, self.observations.policy.joint_vel):
            term.params["asset_cfg"] = joints_cfg([*ARM_JOINTS["left"], GRIPPER_JOINT["left"]])
        self.terminations.unstable_physics.params["asset_cfg"] = joints_cfg(ARM_JOINTS["left"])
        self.rewards.joint_pos_limits.params["asset_cfg"] = joints_cfg(ARM_JOINTS["left"])
        use_joint_speed_limits(self, ARM_JOINTS["left"])
        # No action drives the right arm, so reset also restores its position targets.
        self.events.reset_all.params = {"reset_joint_targets": True}
        self.events.reset_robot_joints = None
        add_reset_offsets(self.events, dict.fromkeys(ARM_JOINT_NAMES, (-0.1, 0.1)), sides=("left",))

        # FrameTransformer lists targets in body order: the TCP on the hand, then the left finger, then the right one.
        # The rewards want the left finger above the handle and the right one below.
        self.scene.ee_frame = tcp_frames_cfg({"left": "ee_tcp"})
        self.scene.ee_frame.visualizer_cfg = FRAME_MARKER_SMALL_CFG.replace(
            prim_path="/Visuals/EndEffectorFrameTransformer"
        )
        for body, name, side in zip(FINGER_BODIES["left"], ("tool_leftfinger", "tool_rightfinger"), (-1.0, 1.0)):
            self.scene.ee_frame.target_frames.append(
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + body,
                    name=name,
                    # The inner face of the fingertip.
                    offset=OffsetCfg(pos=(0.0035, side * 0.035, -0.078)),
                )
            )

        # The TCP frame approaches along x, and its y axis points from the right finger to the left one.
        self.rewards.align_ee_handle.params = {"approach_axis": 0, "up_axis_sign": 1.0}
        self.rewards.approach_gripper_handle.params["offset"] = OPEN_FINGERTIP_OFFSET
        # The term pays for ``open_joint_pos`` minus the joint position. This gripper closes towards positive angles,
        # so its sign changes, and the scale gives it the range it has with the two 0.044 m fingers of OpenArm V1.
        self.rewards.grasp_handle.params["open_joint_pos"] = 0.0
        self.rewards.grasp_handle.params["asset_cfg"] = joints_cfg([GRIPPER_JOINT["left"]])
        self.rewards.grasp_handle.weight *= -2 * 0.044 / GRIPPER_CLOSED
        self.rewards.open_drawer_bonus.func = FiniteOpenDrawerBonus
        self.observations.policy.rel_ee_drawer_distance.func = finite_rel_ee_drawer_distance
        use_nonfinite_guard(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-0.35, 1.25, 1.15), lookat=(0.3, 0.1, 0.5))
