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

"""Cube lifting with either hand of the custom two-arm robot, as in the OpenArm V2 task."""

from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from mybimanual_isaac_lab.tasks.manager_based.manipulation.assets.mybimanual import (
    ARM_JOINTS,
    BOTH_ARMS,
    GRIPPER_JOINT,
    HAND_BODY,
    MYBIMANUAL_CFG,
    READY_POSE,
    TABLE_BELOW_BASE,
    TABLE_TOP,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.mybimanual_common import (
    TABLE_CFG,
    add_reset_offsets,
    gripper_action_cfg,
    joints_cfg,
    tcp_frames_cfg,
    use_nonfinite_guard,
    use_self_collision_failure,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.training_terms import (
    joint_band_penalty,
    use_joint_speed_limits,
)

from ... import mdp
from ...lift_env_cfg import LiftEnvCfg

CUBE_HALF_SIZE = 0.024


def _arm_action(side):
    # Relative targets, as in the OpenArm lift: each action moves the arm from where it is, by at most 0.1 rad per
    # joint and step. Without gravity compensation the policy holds the arms up itself.
    return GravityCompensatedJointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS[side], preserve_order=True, scale=0.1, incremental=True
    )


@configclass
class MybimanualCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = MYBIMANUAL_CFG.copy()
        self.scene.robot.init_state.joint_pos.update(READY_POSE)
        self.scene.table = TABLE_CFG.copy()
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.ee_frame = tcp_frames_cfg({"left": "end_effector", "right": "right_end_effector"})
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.30, 0.0, TABLE_TOP + CUBE_HALF_SIZE + 0.006)),
            spawn=UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
                scale=(0.8, 0.8, 0.8),
                rigid_props=PhysxRigidBodyCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
            ),
        )

        self.actions.arm_action = _arm_action("left")
        self.actions.gripper_action = gripper_action_cfg("left")
        self.actions.right_arm_action = _arm_action("right")
        self.actions.right_gripper_action = gripper_action_cfg("right")

        driven = [*BOTH_ARMS, *GRIPPER_JOINT.values()]
        for term in (self.observations.policy.joint_pos, self.observations.policy.joint_vel, self.rewards.joint_vel):
            term.params["asset_cfg"] = joints_cfg(driven)
        self.terminations.abnormal_robot.params["asset_cfg"] = joints_cfg(BOTH_ARMS)

        # The hands hover above the table, so the offsets of the shoulder, elbow and wrist pitch keep them up, and the
        # roll and yaw offsets keep them apart: in 1500 random starts no part came closer than 8 cm to the table and
        # the arms never touched.
        self.events.reset_all.params = {"reset_joint_targets": True}
        self.events.reset_robot_joints = None
        self.events.reset_shoulder = None
        add_reset_offsets(
            self.events,
            {
                "hip_pitch_joint": (-0.4, 0.0),
                "hip_roll_joint": (-0.2, 0.05),
                "hip_yaw_joint": (-0.05, 0.2),
                "knee_joint": (0.0, 0.2),
                "wrist_pitch_joint": (-0.2, 0.0),
                "wrist_roll": (-0.2, 0.2),
                "wrist_yaw": (-0.2, 0.2),
            },
        )
        self.events.reset_object_position.params["pose_range"] = {
            "x": (-0.06, 0.06),
            "y": (-0.22, 0.22),
            "z": (0.0, 0.0),
        }

        # Goals 10 to 25 cm above the table on the cube's side, in the frame of the base.
        command = self.commands.object_pose
        command.body_name = HAND_BODY["left"]
        command.ranges.pos_x = (0.24, 0.36)
        command.ranges.pos_y = (0.05, 0.22)
        command.ranges.pos_z = (0.10 - TABLE_BELOW_BASE, 0.25 - TABLE_BELOW_BASE)
        self.commands.object_pose = mdp.SameSideUniformPoseCommandCfg(
            **{k: getattr(command, k) for k in command.__dataclass_fields__ if k != "class_type"}
        )

        lifted = {"minimal_height": TABLE_TOP + CUBE_HALF_SIZE + 0.016}
        rewards = self.rewards
        for term in (rewards.lifting_object, rewards.object_goal_tracking, rewards.object_goal_tracking_fine_grained):
            term.params.update(lifted)
        rewards.success.params["params"].update(lifted)
        self.terminations.object_dropping.params["minimum_height"] = TABLE_TOP - 0.05

        rewards.joint_pos_limits = joint_band_penalty(BOTH_ARMS)
        use_joint_speed_limits(self, BOTH_ARMS)
        use_self_collision_failure(self)
        use_nonfinite_guard(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.5, 1.3, 1.7), lookat=(0.25, 0.0, 0.85))
