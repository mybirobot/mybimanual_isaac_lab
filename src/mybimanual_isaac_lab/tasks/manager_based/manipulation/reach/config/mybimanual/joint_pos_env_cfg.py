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

"""Bimanual reach with the custom two-arm robot: both TCPs track pose targets in front of the robot."""

from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from mybimanual_isaac_lab.tasks.manager_based.manipulation.assets.mybimanual import (
    ARM_JOINTS,
    BOTH_ARMS,
    GRIPPER_JOINT,
    MYBIMANUAL_CFG,
    ROOT_BODY,
    SIDES,
    TCP_SITES,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.mybimanual_common import (
    joints_cfg,
    use_nonfinite_guard,
    use_self_collision_failure,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.training_terms import (
    joint_band_penalty,
    use_joint_speed_limits,
)

from ...reach_env_cfg import ReachEnvCfg
from ...reach_setup import reset_offset_cfg, set_tcp_targets, success_cfg


@configclass
class MybimanualReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = MYBIMANUAL_CFG.copy()

        # Targets relative to the base. Inverse kinematics reaches all of this box within the inner 90% of the joint
        # ranges. The hands are 19 cm wide, so the targets keep 12 cm from the midplane: closer, two of them could
        # ask for colliding hands.
        set_tcp_targets(
            self,
            TCP_SITES,
            (0.0, 0.0, 0.0, 1.0),
            ROOT_BODY,
            pos_x=(0.25, 0.40),
            origin_body=ROOT_BODY,
            origin_offset=(0.0, 0.0, 0.0),
        )
        for side in SIDES:
            ranges = getattr(self.commands, f"{side}_ee_pose").ranges
            ranges.pos_y = (0.12, 0.25) if side == "left" else (-0.25, -0.12)
            ranges.pos_z = (-0.28, -0.17)
            setattr(
                self.actions,
                f"{side}_arm_action",
                GravityCompensatedJointPositionActionCfg(
                    asset_name="robot",
                    joint_names=ARM_JOINTS[side],
                    preserve_order=True,
                    scale=0.5,
                    use_default_offset=True,
                ),
            )
            getattr(self.observations.policy, f"{side}_joint_pos").params["asset_cfg"] = joints_cfg(ARM_JOINTS[side])
            getattr(self.observations.policy, f"{side}_joint_vel").params["asset_cfg"] = joints_cfg(ARM_JOINTS[side])
            getattr(self.rewards, f"{side}_joint_vel").params["asset_cfg"] = joints_cfg(ARM_JOINTS[side])

        # The start offsets of the OpenArm reach: 0.5 rad on the shoulder pitch and 0.2 rad on the other arm joints.
        shoulders = [ARM_JOINTS[side][0] for side in SIDES]
        self.events.reset_robot_joints = reset_offset_cfg([j for j in BOTH_ARMS if j not in shoulders], -0.2, 0.2)
        self.events.reset_shoulders = reset_offset_cfg(shoulders, -0.5, 0.5)
        self.events.reset_fingers = reset_offset_cfg([*GRIPPER_JOINT.values(), ".*_slider_.*"], 0.0, 0.0)

        self.rewards.success = success_cfg(["left_ee_pose", "right_ee_pose"])
        self.rewards.joint_pos_limits = joint_band_penalty(BOTH_ARMS)
        use_self_collision_failure(self, threshold=1.0)
        use_joint_speed_limits(self, BOTH_ARMS)
        use_nonfinite_guard(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.25, 0.75, 1.45), lookat=(0.1, 0.0, 1.0))
