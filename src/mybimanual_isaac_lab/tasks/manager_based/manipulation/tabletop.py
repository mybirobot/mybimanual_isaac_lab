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

"""Scene, actions and events shared by the tray lift and the ball handover."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from .assets.mybimanual import ARM_JOINTS, MYBIMANUAL_CFG, READY_POSE
from .joint_actions import GravityCompensatedJointPositionActionCfg
from .mybimanual_common import TABLE_CFG, gripper_action_cfg, tcp_frames_cfg
from .physics import ManipulationPhysicsCfg, manipulation_newton_mjwarp_cfg
from .training_terms import PenaltiesBySuccess

# The base configurations of the two tasks keep the heights of OpenArm, whose tabletop is at 0.36 m. The robot
# configurations move them onto this robot's table with ``shift_heights``.
REFERENCE_TABLE_TOP = 0.36

ROBOT_CFG = MYBIMANUAL_CFG.copy()
ROBOT_CFG.init_state.joint_pos.update(READY_POSE)


@configclass
class TabletopSceneCfg(InteractiveSceneCfg):
    """The robot in front of a table. Tasks add the object."""

    robot: ArticulationCfg = ROBOT_CFG
    ee_frame = tcp_frames_cfg({"left": "left_tcp", "right": "right_tcp"})
    object: RigidObjectCfg = None
    table = TABLE_CFG.copy()
    plane = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1000.0),
    )


def _arm_action(side):
    return GravityCompensatedJointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINTS[side],
        preserve_order=True,
        scale=0.5,
        use_default_offset=True,
        # Without smoothing the exploration noise moves every joint target by about half a radian
        # per step, and the arms hit the table hard enough to destabilize the solver.
        alpha=0.1,
    )


@configclass
class ActionsCfg:
    """Seven joint targets per arm, then one open/close command per gripper."""

    left_arm_action = _arm_action("left")
    right_arm_action = _arm_action("right")
    left_gripper_action = gripper_action_cfg("left")
    right_gripper_action = gripper_action_cfg("right")


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("object")},
    )


@configclass
class CurriculumCfg:
    # The smoothness penalties grow with the success rate and reach these finals at 50%. On a fixed step count they
    # arrived before the two-arm task was learned.
    penalties = CurrTerm(
        func=PenaltiesBySuccess,
        params={"final_weights": {"action_rate": -1e-2, "joint_vel": -1e-3}},
    )


def configure_simulation(cfg):
    """A 50 Hz policy on a physics step that is steady on both backends."""
    cfg.sim.dt = 0.004
    cfg.decimation = 5
    cfg.sim.render_interval = cfg.decimation
    physx = PhysxCfg(
        bounce_threshold_velocity=0.01,
        gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
        gpu_total_aggregate_pairs_capacity=16 * 1024,
        friction_correlation_distance=0.00625,
    )
    cfg.sim.physics = ManipulationPhysicsCfg(
        isaacsim_physx=physx, newton_mjwarp=manipulation_newton_mjwarp_cfg(), default=physx
    )


def shift_heights(params, offset):
    """Copy of term parameters with every world height moved by ``offset``."""
    shifted = {}
    for name, value in params.items():
        if isinstance(value, dict):
            shifted[name] = shift_heights(value, offset)
        elif name in ("minimal_height", "minimum_height", "rest_height"):
            shifted[name] = value + offset
        else:
            shifted[name] = value
    return shifted
