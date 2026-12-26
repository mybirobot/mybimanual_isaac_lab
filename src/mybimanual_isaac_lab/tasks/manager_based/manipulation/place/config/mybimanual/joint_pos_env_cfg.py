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

"""Picking up a cube with either hand of the custom two-arm robot and placing it in an open box.

The robot, the table, the cube, the actions, the smoothness and the safety terms are those of the cube lift. The stages
of the reward, the timing and the observation noise are those of ``ur7e-pick-place``; see ``place/mdp/rewards.py``.
"""

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim import CollisionPropertiesCfg, MassPropertiesCfg, PreviewSurfaceCfg, RigidBodyPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from mybimanual_isaac_lab.tasks.manager_based.manipulation.assets.mybimanual import (
    BOTH_ARMS,
    GRIPPER_JOINT,
    TABLE_TOP,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.lift.config.mybimanual.joint_pos_env_cfg import (
    CUBE_HALF_SIZE,
    MybimanualCubeLiftEnvCfg,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.mybimanual_common import (
    joints_cfg,
    use_nonfinite_guard,
    use_self_collision_failure,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.training_terms import (
    SuccessBonus,
    joint_band_penalty,
    set_penalty_curriculum,
    use_joint_speed_limits,
)

from ... import mdp

BOX = mdp.OpenBoxCfg(
    rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
    mass_props=MassPropertiesCfg(mass=1.0),
    collision_props=CollisionPropertiesCfg(),
    visual_material=PreviewSurfaceCfg(diffuse_color=(0.2, 0.45, 0.75)),
)
# Center of the cube above the origin of the box when it rests on the floor of the box, and above the table.
REST_IN_BOX = BOX.size[2] / 2 + CUBE_HALF_SIZE
# The cube counts as lifted 1.6 cm above the table, as in the cube lift that this robot learned to 100%. With the 4 cm
# of ``ur7e-pick-place`` the policy never found the grasp: the lifts it stumbled on ended at about 2 cm and paid
# nothing, and it settled on holding the open hand around the cube.
LIFTED = TABLE_TOP + CUBE_HALF_SIZE + 0.016
# Farthest the cube's center can be from the middle of the box with the cube flat on the floor.
INSIDE = BOX.size[0] / 2 - BOX.wall_thickness - CUBE_HALF_SIZE
HOVER_HEIGHT = 0.10
# ``ur7e-pick-place`` lowers the cube within 5 cm of its target. Here it is everywhere the cube fits in the box, so
# that a placed cube always pays more (at least 25 + 15 + 12) than one held over the box (at most 15 + 16 + 5).
DESCEND_RADIUS = INSIDE
HANDS = {"left": "end_effector", "right": "right_end_effector"}

PLACED = {
    "rest_height": REST_IN_BOX,
    "xy_threshold": INSIDE,
    "z_threshold": 0.01,
    "max_speed": 0.05,
    "gripper_open_below": 0.3,
    "hand_distance": 0.10,
    "gripper_cfg": joints_cfg(GRIPPER_JOINT.values()),
    "object_cfg": SceneEntityCfg("object"),
    "box_cfg": SceneEntityCfg("box"),
    "ee_frame_cfg": SceneEntityCfg("ee_frame"),
}


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        left_tcp_position = ObsTerm(func=mdp.tcp_position_in_robot_root_frame, params={"hand": HANDS["left"]})
        right_tcp_position = ObsTerm(func=mdp.tcp_position_in_robot_root_frame, params={"hand": HANDS["right"]})
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame, noise=Unoise(n_min=-0.005, n_max=0.005))
        box_position = ObsTerm(func=mdp.box_position_in_robot_root_frame, params={"rest_height": REST_IN_BOX})
        left_tcp_to_object = ObsTerm(func=mdp.tcp_to_object, params={"hand": HANDS["left"]})
        right_tcp_to_object = ObsTerm(func=mdp.tcp_to_object, params={"hand": HANDS["right"]})
        object_to_box = ObsTerm(func=mdp.object_to_box, params={"rest_height": REST_IN_BOX})
        actions = ObsTerm(func=mdp.last_action, clip=(-5.0, 5.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """Stages and weights of ``ur7e-pick-place``, smoothness of the cube lift."""

    reach = RewTerm(func=mdp.object_ee_distance, weight=1.0, params={"std": 0.1})
    gripper_down = RewTerm(func=mdp.gripper_pointing_down, weight=0.5)
    lift = RewTerm(
        func=mdp.object_lifted_or_over_box,
        weight=15.0,
        params={
            "minimal_height": LIFTED,
            "rest_height": REST_IN_BOX,
            "descend_radius": DESCEND_RADIUS,
            "max_ee_distance": 0.06,
        },
    )
    carry = RewTerm(
        func=mdp.carry_to_box,
        weight=16.0,
        params={
            "std": 0.3,
            "minimal_height": LIFTED,
            "rest_height": REST_IN_BOX,
            "hover_height": HOVER_HEIGHT,
            "descend_radius": DESCEND_RADIUS,
            "max_ee_distance": 0.06,
        },
    )
    carry_fine = RewTerm(
        func=mdp.carry_to_box,
        weight=5.0,
        params={
            "std": 0.05,
            "minimal_height": LIFTED,
            "rest_height": REST_IN_BOX,
            "hover_height": HOVER_HEIGHT,
            "descend_radius": DESCEND_RADIUS,
            "max_ee_distance": 0.06,
        },
    )
    # Logs Metrics/success_rate: the share of episodes in which the cube was placed.
    placed = RewTerm(func=SuccessBonus, weight=25.0, params={"condition": mdp.object_in_box, "params": PLACED})
    retreat = RewTerm(
        func=mdp.retreat_from_box, weight=5.0, params={"std": 0.1, "retreat_height": 0.15, "placed_params": PLACED}
    )
    # The smoothness terms of the cube lift, which rise with the success rate. The constant, weaker ones of
    # ``ur7e-pick-place`` let the noise of the policy grow without bound, above all on the arm that has nothing to do.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-0.005)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": joints_cfg(BOTH_ARMS)})


@configclass
class CurriculumCfg:
    """``set_penalty_curriculum`` adds the terms."""


@configclass
class MybimanualCubeBoxEnvCfg(MybimanualCubeLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 8.0
        # The box is at the middle, where both hands reach it, and 5 cm walls keep the cube in.
        self.scene.box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.36, 0.0, TABLE_TOP + BOX.size[2] / 2)),
            spawn=BOX,
        )
        self.events.reset_box_position = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("box"),
            },
        )
        self.events.reset_object_position = EventTerm(
            func=mdp.reset_beside_box,
            mode="reset",
            params={"x_range": (0.22, 0.34), "y_range": (0.18, 0.27), "yaw_range": (-0.785, 0.785)},
        )

        self.commands.object_pose = None
        self.curriculum = CurriculumCfg()
        self.observations = ObservationsCfg()
        driven = joints_cfg([*BOTH_ARMS, *GRIPPER_JOINT.values()])
        self.observations.policy.joint_pos.params["asset_cfg"] = driven
        self.observations.policy.joint_vel.params["asset_cfg"] = driven

        self.rewards = RewardsCfg()
        self.rewards.joint_pos_limits = joint_band_penalty(BOTH_ARMS)
        set_penalty_curriculum(self, {"action_rate": -1e-1, "joint_vel": -1e-1}, success_term="placed")
        use_joint_speed_limits(self, BOTH_ARMS)
        use_self_collision_failure(self)
        use_nonfinite_guard(self)
