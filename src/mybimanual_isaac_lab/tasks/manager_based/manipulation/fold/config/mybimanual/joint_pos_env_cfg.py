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

"""Folding a towel in half with both hands of the custom two-arm robot.

The towel lies on a low stand with its near edge hanging over, and each hand starts level in front of a near corner with
one finger above the towel and one below. The policy has to grasp both corners, carry them over the far corners and lay
them down. A parallel gripper this wide cannot reliably pinch a towel that lies flat on a table: of 27 scripted grasps,
3 held. From the stand all 16 held. The Isaac Lab cloth task lays its cloth over supports as well.

The scene needs Newton: MuJoCo Warp moves the robot and VBD the towel, coupled as in ``Isaac-Lift-Cloth-Franka``. That
coupling has no contact sensors, so unlike the other tasks this one does not end an episode when the arms touch.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.assets.deformable_object import DeformableObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.physics import NewtonCfg, NewtonCollisionPipelineCfg, NewtonSoftContactCfg, VBDSolverCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg, NewtonDeformableBodyPropertiesCfg
from isaaclab_newton.sim.spawners.materials import NewtonSurfaceDeformableBodyMaterialCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from isaaclab_tasks.utils import PresetCfg

from mybimanual_isaac_lab.tasks.manager_based.manipulation.assets.mybimanual import (
    ARM_JOINTS,
    BOTH_ARMS,
    FINGER_BODIES,
    GRIPPER_JOINT,
    HAND_BODY,
    MYBIMANUAL_CFG,
    SIDES,
    TABLE_TOP,
    arm_pose,
    spawn_mybimanual_for_cloth,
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
)
from mybimanual_isaac_lab.tasks.manager_based.manipulation.physics import manipulation_newton_mjwarp_cfg
from mybimanual_isaac_lab.tasks.manager_based.manipulation.training_terms import (
    SuccessBonus,
    joint_band_penalty,
    use_joint_speed_limits,
)

from ... import mdp

# Size of the towel, from the near to the far edge and from side to side, and where its middle is.
TOWEL_SIZE = (0.20, 0.28)
TOWEL_X = 0.35
STAND_HEIGHT = 0.13
STAND_TOP = TABLE_TOP + STAND_HEIGHT
# How far the near edge of the towel hangs over the stand.
OVERHANG = 0.035

# Hands level in front of the near corners, rolled so that the fingers open up and down, with the gripper motors on the
# outside. The TCPs are at (0.195, +-0.10) and at the height of the stand.
START_POSE = arm_pose((0.87, 0.10, 0.01, -1.62, -0.81, -0.05, -1.46))

# The distances of LeHome for long pants, as shares of those between the same points of the flat garment: 24 cm of 96 cm
# to meet, and 34 cm of 50 cm to stay apart.
FOLD = {
    "meet_distance": 0.25 * TOWEL_SIZE[0],
    "apart_distance": 0.68 * TOWEL_SIZE[1],
    "asset_cfg": SceneEntityCfg("towel"),
}
FOLDED = {**FOLD, "gripper_open_below": 0.3, "gripper_cfg": joints_cfg(GRIPPER_JOINT.values())}

ENV = "/World/envs/env_[^/]+"
SURFACES = [f"{ENV}/Table", f"{ENV}/Stand"]
HANDS = [f"{ENV}/Robot/(.*/)?{body}" for side in SIDES for body in (HAND_BODY[side], *FINGER_BODIES[side])]


def _coupled_physics():
    robot = manipulation_newton_mjwarp_cfg().solver_cfg
    robot.ls_iterations = 50
    return NewtonCfg(
        solver_cfg=CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(name="rigid", solver_cfg=robot, bodies=[f"{ENV}/Robot", *SURFACES]),
                CouplerEntryCfg(
                    name="soft",
                    solver_cfg=VBDSolverCfg(
                        iterations=10,
                        rigid_body_contact_buffer_size=256,
                        rigid_body_particle_contact_buffer_size=1024,
                        # The layers of the folded towel have to rest on each other.
                        particle_enable_self_contact=True,
                        particle_self_contact_radius=0.003,
                        particle_self_contact_margin=0.004,
                    ),
                    all_particles=True,
                    include_static_shapes=True,
                ),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source="rigid",
                    destination="soft",
                    bodies=[*HANDS, *SURFACES],
                    collide_interval=1,
                    collision_pipeline=NewtonCollisionPipelineCfg(enable_rigid_soft_full_surface_contact=True),
                    # The towel feels the hands but does not push back. With the feedback on, touching it threw these
                    # light, softly driven arms off, or made their simulation diverge.
                    proxy_relaxation=0.0,
                )
            ],
            iterations=1,
        ),
        soft_contact_cfg=NewtonSoftContactCfg(soft_contact_ke=8.0e3, soft_contact_kd=1.0e-2, soft_contact_mu=10.0),
        num_substeps=2,
    )


@configclass
class TowelPhysicsCfg(PresetCfg):
    """The solvers and contact settings of ``Isaac-Lift-Cloth-Franka``, under the same name."""

    newton_mjwarp_vbd_proxy: NewtonCfg = _coupled_physics()
    default: NewtonCfg = newton_mjwarp_vbd_proxy


def _surface_cfg(name, spawn, position):
    """A fixed box. It is a kinematic body and not a static collider, which could belong to one of the two solvers only:
    the towel and the arms both have to rest on it."""
    spawn = spawn.replace(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
    )
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name, init_state=RigidObjectCfg.InitialStateCfg(pos=position), spawn=spawn
    )


def _robot_cfg():
    robot = MYBIMANUAL_CFG.copy()
    robot.spawn.func = spawn_mybimanual_for_cloth
    robot.init_state.joint_pos.update(START_POSE)
    # As in the Isaac Lab cloth task, gravity does not pull on the arm, whose soft drives would sag by 4 cm. Newton
    # ignores ``disable_gravity`` and needs ``gravcomp``.
    robot.spawn.rigid_props = [
        PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        MujocoRigidBodyCfg(gravcomp=1.0),
    ]
    return robot


@configclass
class TowelSceneCfg(InteractiveSceneCfg):
    robot = _robot_cfg()
    ee_frame = tcp_frames_cfg({"left": "left", "right": "right"})
    table = _surface_cfg("Table", TABLE_CFG.spawn, TABLE_CFG.init_state.pos)
    stand = _surface_cfg(
        "Stand",
        TABLE_CFG.spawn.replace(
            size=(0.23, 0.36, STAND_HEIGHT), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.4, 0.6))
        ),
        (TOWEL_X - TOWEL_SIZE[0] / 2 + OVERHANG + 0.115, 0.0, TABLE_TOP + STAND_HEIGHT / 2),
    )
    # The material of the Isaac Lab cloth task with a tenth of its bending stiffness: with 0.5 the fold itself stands
    # 3 cm high and pushes the layers apart. The mesh has 17 x 17 nodes.
    towel = DeformableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Towel",
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(TOWEL_X, 0.0, STAND_TOP + 0.004)),
        spawn=sim_utils.MeshRectangleCfg(
            size=TOWEL_SIZE,
            edge_refinement=16.0,
            deformable_props=NewtonDeformableBodyPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.85, 0.1)),
            physics_material=NewtonSurfaceDeformableBodyMaterialCfg(
                density=1.0, particle_radius=0.002, tri_ke=5e2, tri_ka=5e2, tri_kd=1e-3, edge_ke=0.05, edge_kd=1e-3
            ),
        ),
    )
    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1000.0)
    )


def _arm_action(side):
    # As in the cube lift: each action moves the arm from where it is, by at most 0.1 rad per joint and step.
    return GravityCompensatedJointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS[side], preserve_order=True, scale=0.1, incremental=True
    )


@configclass
class ActionsCfg:
    arm_action = _arm_action("left")
    gripper_action = gripper_action_cfg("left")
    right_arm_action = _arm_action("right")
    right_gripper_action = gripper_action_cfg("right")


DRIVEN = joints_cfg([*BOTH_ARMS, *GRIPPER_JOINT.values()])


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": DRIVEN})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": DRIVEN})
        left_tcp_position = ObsTerm(func=mdp.towel_tcp_position_b, params={"hand": "left"})
        right_tcp_position = ObsTerm(func=mdp.towel_tcp_position_b, params={"hand": "right"})
        towel = ObsTerm(func=mdp.towel_keypoints_b, params={"rows": 5, "columns": 5})
        actions = ObsTerm(func=mdp.last_action, clip=(-5.0, 5.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    reset_towel = EventTerm(
        func=mdp.reset_nodal_state_uniform,
        mode="reset",
        params={
            "position_range": {"x": (-0.01, 0.01), "y": (-0.015, 0.015), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("towel"),
        },
    )


@configclass
class RewardsCfg:
    """The weights of reaching (5 for the two hands together), lifting, success and action rate are those of
    ``Isaac-Lift-Cloth-Franka``; ``closeness`` takes the place and the weight of its goal tracking."""

    reach_left = RewTerm(func=mdp.reach_corner, weight=2.5, params={"std": 0.1, "hand": "left"})
    reach_right = RewTerm(func=mdp.reach_corner, weight=2.5, params={"std": 0.1, "hand": "right"})
    lift = RewTerm(
        func=mdp.deformable_lifting,
        weight=5.0,
        params={"std": 0.1, "minimal_height": STAND_TOP + 0.01, "asset_cfg": SceneEntityCfg("towel")},
    )
    # Bringing the corners all the way together once pays as much as one second of success.
    progress = RewTerm(func=mdp.FoldProgress, weight=20.0, params={"meet_distance": FOLD["meet_distance"]})
    closeness = RewTerm(func=mdp.fold_closeness, weight=2.0, params=FOLD)
    # Logs Metrics/success_rate: the share of episodes in which the towel was folded and let go.
    success = RewTerm(func=SuccessBonus, weight=20.0, params={"condition": mdp.towel_folded, "params": FOLDED})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-3)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    towel_out_of_bounds = DoneTerm(
        func=mdp.deformable_outside_bounds,
        params={
            "x_bounds": (0.0, 0.75),
            "y_bounds": (-0.4, 0.4),
            "z_bounds": (TABLE_TOP - 0.02, TABLE_TOP + 0.6),
            "asset_cfg": SceneEntityCfg("towel"),
        },
    )


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 15000}
    )


@configclass
class MybimanualTowelFoldEnvCfg(ManagerBasedRLEnvCfg):
    scene: TowelSceneCfg = TowelSceneCfg(num_envs=1024, env_spacing=2.0, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 8.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.physics = TowelPhysicsCfg()
        offsets = dict.fromkeys(("hip_pitch_joint", "knee_joint", "wrist_pitch_joint"), (-0.03, 0.03))
        add_reset_offsets(self.events, offsets)

        self.rewards.joint_pos_limits = joint_band_penalty(BOTH_ARMS)
        use_joint_speed_limits(self, BOTH_ARMS)
        use_nonfinite_guard(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.4, 1.1, 1.6), lookat=(0.3, 0.0, 0.9))
