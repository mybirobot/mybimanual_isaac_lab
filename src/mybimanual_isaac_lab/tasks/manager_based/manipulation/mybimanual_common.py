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

"""Setup shared by the tasks of the custom ``mybimanual`` robot (see ``assets/mybimanual.py``)."""

import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg

from isaaclab_tasks.utils import preset

from .assets.mybimanual import (
    ARM_JOINT_SIGN,
    ARM_LINK_BODIES,
    FINGER_BODIES,
    GRIPPER_CLOSED,
    GRIPPER_JOINT,
    GRIPPER_OPEN,
    ROOT_BODY,
    SIDES,
    TABLE_TOP,
    TCP_SITES,
)
from .site_frames import SiteFrameTransformerCfg
from .training_terms import on_newton, partner_contacts, terminated_by, use_finite_rewards

# The table starts 0.1 m in front of the robot's base, close enough to keep a pushed object on it.
TABLE_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, TABLE_TOP / 2)),
    spawn=sim_utils.CuboidCfg(
        size=(0.8, 1.2, TABLE_TOP),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.5, 0.45)),
    ),
)


def joints_cfg(names):
    """The given robot joints, in this order."""
    return SceneEntityCfg("robot", joint_names=list(names), preserve_order=True)


def tcp_frames_cfg(names):
    """Frame transformer on the TCP sites; ``names`` maps the side to the frame name."""
    return SiteFrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + ROOT_BODY,
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES[side], name=name)
            for side, name in names.items()
        ],
    )


def table_contact_sensor_cfg(prim_path, history_length):
    """Contact sensor on the bodies of ``prim_path`` that reports only the contacts with the table.

    The table is a static collider. PhysX filters for its prim; Newton's prim filter matches rigid bodies only, so
    there the table is matched as a shape.
    """
    physx = ContactSensorCfg(
        prim_path=prim_path,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Table/geometry/mesh"],
        history_length=history_length,
    )
    newton = ContactSensorCfg(
        prim_path=prim_path,
        filter_shape_prim_expr=["{ENV_REGEX_NS}/Table(/.*)?"],
        history_length=history_length,
    )
    return preset(default=physx, isaacsim_physx=physx, newton_mjwarp=newton)


def gripper_action_cfg(side):
    """Open or close the gripper on the sign of the output; negative closes."""
    joint = GRIPPER_JOINT[side]
    return mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[joint],
        open_command_expr={joint: GRIPPER_OPEN},
        close_command_expr={joint: GRIPPER_CLOSED},
    )


def add_reset_offsets(events, ranges, sides=SIDES):
    """Start the arm joints at their default plus uniform offsets, at rest.

    ``ranges`` gives the offsets of the left arm by joint name; the right arm gets their mirror image. The terms run
    after ``reset_scene_to_default`` and are named ``reset_<joint>``.
    """
    for side in sides:
        for name, (low, high) in ranges.items():
            sign = ARM_JOINT_SIGN[name] if side == "right" else 1.0
            term = EventTerm(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=[f"{side}_{name}"]),
                    "position_range": tuple(sorted((sign * low, sign * high))),
                    "velocity_range": (0.0, 0.0),
                },
            )
            setattr(events, f"reset_{side}_{name}", term)


def use_self_collision_failure(cfg, threshold=0.0):
    """End an episode as a failure with a penalty of 10 when an arm touches the robot harder than ``threshold`` [N].

    It counts contacts with the other arm, the base and other parts of the same arm. The USD excludes the pairs that
    overlap by design, and the two fingers of one gripper may touch. Call it after the physics step and the
    decimation are set.
    """
    cfg.scene.robot.spawn.activate_contact_sensors = True
    fingers = {side: FINGER_BODIES[side] for side in SIDES}
    links = ARM_LINK_BODIES["left"] + ARM_LINK_BODIES["right"]
    bodies = [ROOT_BODY, *links, *fingers["left"], *fingers["right"]]

    def sensor(names, partners):
        return ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/(" + "|".join(names) + ")",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/" + partner for partner in partners],
            history_length=cfg.decimation,
        )

    # A contact sensor gives all its bodies the same partners, so the fingers of each gripper have their own.
    sensors = {"arm_self_contact": sensor(links, bodies)}
    for side in SIDES:
        sensors[f"{side}_finger_self_contact"] = sensor(fingers[side], [b for b in bodies if b not in fingers[side]])
    for name, sensor_cfg in sensors.items():
        setattr(cfg.scene, name, sensor_cfg)
    cfg.terminations.self_contact = DoneTerm(
        func=partner_contacts, params={"threshold": threshold, "sensor_names": list(sensors)}
    )
    cfg.rewards.collision = RewTerm(
        func=terminated_by, params={"term_keys": ["self_contact"]}, weight=-10.0 / (cfg.sim.dt * cfg.decimation)
    )


def nonfinite_physics(env):
    """Whether the state of any articulation, rigid object or deformable is not finite; ``nonfinite_state`` explains the
    cause."""
    bad = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    values = []
    for asset in env.scene.articulations.values():
        values += [asset.data.joint_pos, asset.data.joint_vel]
    for asset in env.scene.rigid_objects.values():
        values += [asset.data.root_pos_w, asset.data.root_quat_w, asset.data.root_lin_vel_w, asset.data.root_ang_vel_w]
    for asset in env.scene.deformable_objects.values():
        values.append(asset.data.nodal_pos_w)
    for value in values:
        bad |= ~torch.isfinite(value.torch).flatten(1).all(dim=1)
    return bad


def clear_broken_solver_rows(env, env_ids):
    """Reset event: clear the constraint Jacobian of the environments that ``physics_error`` ended.

    MuJoCo Warp 3.12 keeps NaN entries in ``efc.J`` from one step to the next, and the solver reset of Isaac Lab does
    not clear them: most environments that broke down from a single NaN joint position did so again after every reset.
    """
    if not on_newton(env):
        return
    from isaaclab_newton.physics import NewtonManager

    data = getattr(NewtonManager._solver, "mjw_data", None)
    broken = env.termination_manager.get_term("physics_error").nonzero().flatten()
    if data is not None and broken.numel() > 0:
        wp.to_torch(data.efc.J)[broken] = 0.0


def use_nonfinite_guard(cfg):
    """Keep one environment whose physics goes NaN on Newton from stopping the training.

    Its episode ends like a time-out, its rewards in that step count as zero, and it starts again from a clean solver.
    Call it last, after ``use_joint_speed_limits``: it wraps the rewards, which moves their parameters one level down.
    Rewards that are classes are not wrapped and have to return finite values themselves.
    """
    cfg.terminations.physics_error = DoneTerm(func=nonfinite_physics, time_out=True)
    cfg.terminations.joint_speed.params["count_nonfinite"] = False
    cfg.events.clear_broken_solver_rows = EventTerm(func=clear_broken_solver_rows, mode="reset")
    use_finite_rewards(cfg)
