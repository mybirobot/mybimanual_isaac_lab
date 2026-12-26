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

"""The custom two-arm robot ``mybimanual``: RobStride arms with seven joints each and crank-driven parallel grippers.

``scripts/build_usd.py`` builds the USD from ``Mybimanual/urdf/mybimanual.urdf``. Differences from OpenArm V2
that the task configurations account for:

* The elbow (``knee_joint``) bends towards negative angles.
* The gripper joint is zero when open and 1.82 rad when closed; OpenArm's is zero when closed.
* The hands are 19 cm wide across the finger rails, so two hands side by side need 20 cm between their TCPs.
* The robot root is ``base_link`` between the shoulders, not a pedestal on the floor.
"""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim.utils import clone
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

USD_PATH = Path(__file__).resolve().parent / "Mybimanual/usd/mybimanual.usd"
SIDES = ("left", "right")

# The seven joints of an arm from the shoulder to the hand, as ``<side>_<name>``.
ARM_JOINT_NAMES = (
    "hip_pitch_joint",
    "hip_roll_joint",
    "hip_yaw_joint",
    "knee_joint",
    "wrist_pitch_joint",
    "wrist_roll",
    "wrist_yaw",
)
# With right = sign * left, the right arm is the mirror image of the left one.
ARM_JOINT_SIGN = dict(zip(ARM_JOINT_NAMES, (1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0)))
ARM_JOINTS = {side: [f"{side}_{name}" for name in ARM_JOINT_NAMES] for side in SIDES}
BOTH_ARMS = ARM_JOINTS["left"] + ARM_JOINTS["right"]
# The crank drives the gripper; the finger slides follow it.
GRIPPER_JOINT = {side: f"{side}_gripper" for side in SIDES}
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, 1.82
# Distance of an open fingertip from the gripper centerline.
OPEN_FINGERTIP_OFFSET = 0.05

ROOT_BODY = "base_link"
HAND_BODY = {side: f"{side}_gripper_base_1" for side in SIDES}
FINGER_BODIES = {side: [f"{side}_l_gripper_1", f"{side}_r_gripper_1"] for side in SIDES}
# The bodies of an arm that collide. The crank is inside the hand and has no collider.
ARM_LINK_BODIES = {
    side: [
        f"{side}_{name}"
        for name in (
            "hip_pitch_link_1",
            "hip_roll_link_1",
            "hip_yaw_link_1",
            "knee_link_1",
            "wrist_pitch_1",
            "wrist_roll_link_1",
            "gripper_base_1",
        )
    ]
    for side in SIDES
}
# x points out of the gripper, y from the right finger to the left one, z is normal to the finger plane.
TCP_SITES = {side: f"{HAND_BODY[side]}/{side}_tcp" for side in SIDES}


def arm_pose(values):
    """Joint positions of both arms from the seven of the left arm, shoulder to hand; the right arm mirrors them."""
    pose = {}
    for name, value in zip(ARM_JOINT_NAMES, values, strict=True):
        pose[f"left_{name}"] = value
        pose[f"right_{name}"] = value * ARM_JOINT_SIGN[name]
    return pose


# Grippers level and pointing forward, TCPs at (0.35, +-0.17, -0.20) from the base.
FORWARD_POSE = arm_pose((0.17, -0.13, 0.18, -1.50, -0.24, -0.15, -0.16))
# Grippers pointing forward and 20 degrees down, TCPs at (0.30, +-0.17, -0.21) from the base: 14 cm above a table that
# is TABLE_BELOW_BASE below the base.
READY_POSE = arm_pose((0.34, -0.20, 0.23, -2.17, 0.63, -0.23, -0.20))

# Table and base height of the MuJoCo scene of this robot.
TABLE_TOP = 0.75
TABLE_BELOW_BASE = 0.35
BASE_HEIGHT = TABLE_TOP + TABLE_BELOW_BASE


@clone
def spawn_mybimanual(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the robot with the finger coupling in the units of the active physics backend.

    The finger slides follow the crank by a ratio that the USD states in m/rad, as the URDF does. Newton reads it that
    way. PhysX takes the angle of a revolute leader in degrees, and would close the fingers within 2 degrees.
    """
    from pxr import Usd, UsdPhysics

    from isaaclab.sim import SimulationContext
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
    from isaaclab_physx.physics import PhysxCfg

    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    if isinstance(SimulationContext.instance().cfg.physics, PhysxCfg):
        for joint in Usd.PrimRange(prim):
            if joint.IsA(UsdPhysics.PrismaticJoint) and joint.GetAttribute("newton:mimicCoef1"):
                ratio = joint.GetAttribute("newton:mimicCoef1")
                ratio.Set(ratio.Get() * math.radians(1.0))
    return prim


def spawn_mybimanual_for_cloth(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the robot with signed distance fields on the colliders of the hands.

    Newton needs them to collide the faces and edges of a cloth, and not just its nodes, with a mesh.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    prim = spawn_mybimanual(prim_path, cfg, translation, orientation, **kwargs)
    hands = {body for side in SIDES for body in (HAND_BODY[side], *FINGER_BODIES[side])}
    for collider in Usd.PrimRange(prim):
        path = str(collider.GetPath()).split("/")
        if collider.IsA(UsdGeom.Mesh) and collider.HasAPI(UsdPhysics.CollisionAPI) and hands.intersection(path):
            # Newton takes one of the two representations.
            collider.RemoveAppliedSchema("NewtonMeshCollisionAPI")
            collider.AddAppliedSchema("NewtonSDFCollisionAPI")
            collider.CreateAttribute("newton:sdfMaxResolution", Sdf.ValueTypeNames.Int).Set(64)
    return prim


MYBIMANUAL_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        func=spawn_mybimanual,
        # Bodies pushed into each other separate at a bounded speed instead of being thrown apart.
        rigid_props=PhysxRigidBodyCfg(max_depenetration_velocity=5.0),
        articulation_props=[
            PhysxArticulationCfg(enabled_self_collisions=True),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, BASE_HEIGHT),
        joint_pos={**FORWARD_POSE, ".*_gripper": GRIPPER_OPEN, ".*_slider_.*": 0.0},
    ),
    # Stiffness and armature are those of the MuJoCo model of this robot. The damping is the critical one it uses,
    # limited to 5 Nm s/rad, the most the RobStride motors accept. Effort and speed limits are those of the URDF.
    actuators={
        "shoulder": ImplicitActuatorCfg(  # RS02
            joint_names_expr=[".*_hip_pitch_joint", ".*_hip_roll_joint"],
            stiffness=80.0,
            damping=5.0,
            armature=0.01,
            joint_effort_limit=17.0,
            joint_velocity_limit=20.0,
        ),
        "elbow": ImplicitActuatorCfg(  # RS00
            joint_names_expr=[".*_knee_joint"],
            stiffness=60.0,
            damping=5.0,
            armature=0.01,
            joint_effort_limit=14.0,
            joint_velocity_limit=20.0,
        ),
        "wrist_pitch": ImplicitActuatorCfg(  # RS00
            joint_names_expr=[".*_wrist_pitch_joint"],
            stiffness=40.0,
            damping=2.1,
            armature=0.01,
            joint_effort_limit=14.0,
            joint_velocity_limit=20.0,
        ),
        "rotation": ImplicitActuatorCfg(  # RS05
            joint_names_expr=[".*_hip_yaw_joint", ".*_wrist_roll", ".*_wrist_yaw"],
            stiffness={".*_hip_yaw_joint": 40.0, ".*_wrist_roll": 20.0, ".*_wrist_yaw": 20.0},
            damping={".*_hip_yaw_joint": 1.5, ".*_wrist_roll": 1.1, ".*_wrist_yaw": 0.95},
            armature=0.01,
            joint_effort_limit=5.5,
            joint_velocity_limit=20.0,
        ),
        # 1 Nm on the crank presses the two fingers together with 36 N.
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=[".*_gripper"],
            stiffness=5.0,
            damping=0.45,
            armature=0.01,
            joint_effort_limit=1.0,
            joint_velocity_limit=5.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
