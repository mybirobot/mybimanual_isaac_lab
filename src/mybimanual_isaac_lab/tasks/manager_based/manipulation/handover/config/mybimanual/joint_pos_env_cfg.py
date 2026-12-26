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

"""The ball handover with the custom two-arm robot in front of a table.

The rules and rewards are those of the OpenArm V2 Cell task. There is no enclosure here: the ball may not touch the
base of the robot instead, so that it is caught by the right hand and not off the body.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from mybimanual_isaac_lab.tasks.manager_based.manipulation.assets.mybimanual import (
    ARM_JOINTS,
    ARM_LINK_BODIES,
    BOTH_ARMS,
    FINGER_BODIES,
    GRIPPER_JOINT,
    MYBIMANUAL_CFG,
    READY_POSE,
    ROOT_BODY,
    TABLE_TOP,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.mybimanual_common import (
    TABLE_CFG,
    gripper_action_cfg,
    joints_cfg,
    table_contact_sensor_cfg,
    tcp_frames_cfg,
    use_self_collision_failure,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.training_terms import (
    set_penalty_curriculum,
    use_finite_rewards,
    use_joint_speed_limits,
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.tabletop import REFERENCE_TABLE_TOP, shift_heights

from ... import mdp
from ...handover_env_cfg import BALL_REST, HELD, HandoverEnvCfg

# The arm bodies whose contact with the tabletop is penalised: all but the left fingers, which pick the ball up there.
TABLE_CONTACT_BODIES = [*ARM_LINK_BODIES["left"], *ARM_LINK_BODIES["right"], *FINGER_BODIES["right"]]
# The ball-table contact force that counts as the ball resting on the table [N]; the ball weighs 1 N.
BALL_TABLE_FORCE = 0.2


@configclass
class MybimanualHandoverEnvCfg(HandoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        step_dt = self.sim.dt * self.decimation
        self.scene.robot = MYBIMANUAL_CFG.copy()
        self.scene.robot.init_state.joint_pos.update(READY_POSE)
        self.scene.table = TABLE_CFG.copy()
        self.scene.ee_frame = tcp_frames_cfg({"left": "left_tcp", "right": "right_tcp"})
        for side in ("left", "right"):
            arm = getattr(self.actions, f"{side}_arm_action")
            arm.joint_names, arm.preserve_order = ARM_JOINTS[side], True
            # The arm joint targets move at most at the joint speed limits.
            arm.max_speed_ratio = 1.0
            setattr(self.actions, f"{side}_gripper_action", gripper_action_cfg(side))
        driven = joints_cfg([*BOTH_ARMS, *GRIPPER_JOINT.values()])
        for term in (self.observations.policy.joint_pos, self.observations.policy.joint_vel):
            term.params["asset_cfg"] = driven.copy()

        # The ball starts on the left side of the table, within reach of the left arm.
        raised = TABLE_TOP - REFERENCE_TABLE_TOP
        _, _, z = self.scene.object.init_state.pos
        self.scene.object.init_state.pos = (0.30, 0.20, z + raised)
        self.events.reset_object_position.params["pose_range"] = {"x": (-0.04, 0.04), "y": (-0.05, 0.05)}
        self.events.reset_all.params = {"reset_joint_targets": True}

        # The rules of the handover end the episode as a failure: the ball touches the base; or, once lifted, it
        # presses on the table; or the right gripper holds it while it presses on the table.
        ball = "{ENV_REGEX_NS}/Object"
        self.scene.object.spawn.activate_contact_sensors = True
        self.scene.ball_contact = ContactSensorCfg(
            prim_path=ball,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/" + ROOT_BODY],
            history_length=self.decimation,
        )
        self.scene.ball_table_contact = table_contact_sensor_cfg(ball, self.decimation)
        self.terminations.ball_rules = DoneTerm(
            func=mdp.ball_rules,
            params={
                "rest_height": BALL_REST,
                "table_sensor_cfg": SceneEntityCfg("ball_table_contact"),
                "structure_sensor_cfg": SceneEntityCfg("ball_contact"),
                "table_force": BALL_TABLE_FORCE,
                **HELD,
            },
        )
        # The tabletop is higher than the reference table of the base configuration.
        for group in (self.rewards, self.terminations):
            for term in vars(group).values():
                if term is not None:
                    term.params = shift_heights(term.params, raised)

        rewards = self.rewards
        rewards.joint_vel.params["asset_cfg"] = driven.copy()
        rewards.joint_pos_limits.params["asset_cfg"] = joints_cfg(BOTH_ARMS)
        rewards.arms_home.params["asset_cfg"] = joints_cfg(BOTH_ARMS)
        rewards.arms_home_fine_grained.params["asset_cfg"] = joints_cfg(BOTH_ARMS)
        rewards.shoulder_roll.params["asset_cfg"] = joints_cfg(["left_hip_roll_joint", "right_hip_roll_joint"])
        rewards.right_arm_waiting.params["asset_cfg"] = joints_cfg(ARM_JOINTS["right"])
        self.terminations.unstable_physics.params["asset_cfg"] = joints_cfg(BOTH_ARMS)
        # As in the OpenArm V2 Cell task: the ball's height pays only while a gripper holds it or it flies from one;
        # pressing an arm on the table costs; the throw pays for its distance, and for its flight time once
        # the task is solved.
        air = SceneEntityCfg("ball_contact")
        rewards.ball_height.params["air_sensor_cfg"] = air
        self.scene.table_contact = table_contact_sensor_cfg(
            "{ENV_REGEX_NS}/Robot/(" + "|".join(TABLE_CONTACT_BODIES) + ")", self.decimation
        )
        rewards.table_contact = RewTerm(
            func=mdp.body_contact_force,
            params={
                "body_names": TABLE_CONTACT_BODIES,
                "max_force": 100.0,
                "sensor_cfg": SceneEntityCfg("table_contact"),
            },
            weight=-0.1,
        )
        rewards.catch_flight = RewTerm(
            func=mdp.catch_flight, params={"max_time": 0.2, "air_sensor_cfg": air.copy(), **HELD}, weight=0.0
        )
        rewards.throw_distance = RewTerm(
            func=mdp.throw_distance, params={"max_distance": 0.25, "air_sensor_cfg": air.copy(), **HELD}, weight=5.0
        )
        rewards.giver_pickup.weight = 5.0 / step_dt
        rewards.early_termination.weight = -10.0 / step_dt

        use_self_collision_failure(self)
        use_joint_speed_limits(self, BOTH_ARMS)
        self.curriculum.penalties = None
        set_penalty_curriculum(
            self, {"action_rate": -1e-1, "received_joint_vel": -1e-1, "catch_flight": 10.0 / step_dt}
        )
        # physics_error ends the episodes with a non-finite state; they are not speed failures, and their rewards
        # in that step count as zero.
        self.terminations.joint_speed.params["count_nonfinite"] = False
        use_finite_rewards(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.5, 1.3, 1.7), lookat=(0.25, 0.0, 0.85))
