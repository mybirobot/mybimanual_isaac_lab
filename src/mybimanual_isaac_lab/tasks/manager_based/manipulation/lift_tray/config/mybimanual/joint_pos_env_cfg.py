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

"""Tray lifting with both hands of the custom two-arm robot, as in the OpenArm V2 task."""

from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from mybimanual_isaac_lab.tasks.manager_based.manipulation.assets.mybimanual import (
    ARM_JOINTS,
    BOTH_ARMS,
    FINGER_BODIES,
    GRIPPER_JOINT,
    HAND_BODY,
    MYBIMANUAL_CFG,
    READY_POSE,
    TABLE_BELOW_BASE,
    TABLE_TOP,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.mybimanual_common import (
    TABLE_CFG,
    gripper_action_cfg,
    joints_cfg,
    tcp_frames_cfg,
    use_self_collision_failure,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.training_terms import (
    use_finite_rewards,
    use_joint_speed_limits,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.tabletop import REFERENCE_TABLE_TOP, shift_heights

from ...lift_tray_env_cfg import TrayLiftEnvCfg


@configclass
class MybimanualTrayLiftEnvCfg(TrayLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = MYBIMANUAL_CFG.copy()
        self.scene.robot.init_state.joint_pos.update(READY_POSE)
        self.scene.table = TABLE_CFG.copy()
        self.scene.ee_frame = tcp_frames_cfg({"left": "left_tcp", "right": "right_tcp"})
        fingers = [*FINGER_BODIES["left"], *FINGER_BODIES["right"]]
        palms = [HAND_BODY["left"], HAND_BODY["right"]]
        for name, bodies in (("finger_contacts", fingers), ("palm_contacts", palms)):
            sensor = ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/(" + "|".join(bodies) + ")",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
            )
            setattr(self.scene, name, sensor)

        for side in ("left", "right"):
            arm = getattr(self.actions, f"{side}_arm_action")
            arm.joint_names, arm.preserve_order = ARM_JOINTS[side], True
            setattr(self.actions, f"{side}_gripper_action", gripper_action_cfg(side))
        driven = [*BOTH_ARMS, *GRIPPER_JOINT.values()]
        for term in (self.observations.policy.joint_pos, self.observations.policy.joint_vel):
            term.params["asset_cfg"] = joints_cfg(driven)

        # The table of this robot is higher, and the arms are shorter: the tray starts closer to the robot and its
        # goals are 8 to 15 cm above the table, where both hands reach the handles in the inner 90% of the joint ranges.
        raised = TABLE_TOP - REFERENCE_TABLE_TOP
        _, _, z = self.scene.object.init_state.pos
        self.scene.object.init_state.pos = (0.30, 0.0, z + raised)
        self.events.reset_object_position.params["pose_range"] = {
            "x": (-0.04, 0.04),
            "y": (-0.03, 0.03),
            "yaw": (-0.2, 0.2),
        }
        self.events.reset_all.params = {"reset_joint_targets": True}
        command = self.commands.object_pose
        command.body_name = HAND_BODY["left"]
        command.ranges.pos_x = (0.26, 0.34)
        command.ranges.pos_y = (-0.05, 0.05)
        command.ranges.pos_z = (0.08 - TABLE_BELOW_BASE, 0.15 - TABLE_BELOW_BASE)

        use_joint_speed_limits(self, BOTH_ARMS)
        self.terminations.joint_speed.params["count_nonfinite"] = False
        use_self_collision_failure(self)
        # Wraps the rewards that were just added.
        use_finite_rewards(self)
        for group in (self.rewards, self.terminations):
            for term in vars(group).values():
                if term is not None:
                    term.params = shift_heights(term.params, raised)
        # The base configuration has wrapped its rewards already, so their own parameters are one level down.
        self.rewards.joint_vel.params["params"]["asset_cfg"] = joints_cfg(driven)
        self.rewards.joint_pos_limits.params["params"]["asset_cfg"] = joints_cfg(BOTH_ARMS)
        self.rewards.grasping_handles.params["params"]["finger_bodies"] = fingers
        self.rewards.contact_force.params["params"].update(finger_bodies=fingers, palm_bodies=palms)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.5, 1.3, 1.7), lookat=(0.25, 0.0, 0.85))
