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

"""Build ``assets/Mybimanual/usd/mybimanual.usd`` from the URDF. Run it again whenever the URDF or a mesh changes.

    python scripts/build_usd.py

It needs neither Isaac Sim nor a GPU. Compared with a plain URDF import, the USD

* merges the links that fixed joints hold together (motors, battery), and names each body after its first link that
  is not a motor, so the hand is ``left_gripper_base_1`` and not ``RS05_5_1``;
* keeps all bodies directly below the robot prim, as the OpenArm assets do, which the contact sensors rely on;
* collides with convex hulls of at most 64 vertices, and with a flat pad on each finger: the finger tapers, so
  its hull would touch an object along a line at the tip only;
* carries a ``<side>_tcp`` site in the hand with the axes of the OpenArm V2 grasp sites: x out of the gripper, y from
  the right finger to the left one, z normal to the finger plane;
* couples the two finger slides to the crank as the URDF mimic joints state, and gives the gripper the MuJoCo contact
  settings that the OpenArm grippers get on Newton;
* excludes the pairs of bodies whose hulls overlap by design (see ``overlapping_pairs``).

The joint names, axes, limits and signs are those of the URDF.
"""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ASSET_DIR = (
    Path(__file__).resolve().parents[1] / "src/mybimanual_isaac_lab/tasks/manager_based/manipulation/assets/Mybimanual"
)
MAX_HULL_VERTICES = 64
ARMATURE = 0.01
FRICTION = 1.0
PAD_FRICTION = 1.5
# The finger pads of the MuJoCo model of this robot: center and half size in the frame of the left finger (``_l_``).
# Its inner face is flush with the innermost point of the finger. The other finger mirrors it.
PAD_CENTER = np.array([0.00345, -0.02924, -0.06631])
PAD_HALF_SIZE = np.array([0.01432, 0.00588, 0.01739])
# TCP axes in the hand frame, in columns: x out of the gripper (-z of the hand), y along +y, z along +x.
TCP_ROTATION = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def origin_matrix(element):
    pose = np.eye(4)
    origin = element.find("origin") if element is not None else None
    if origin is not None:
        pose[:3, :3] = rpy_matrix([float(v) for v in origin.get("rpy", "0 0 0").split()])
        pose[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return pose


def load_mesh(element, urdf_dir):
    """The mesh of a visual or collision element, in the link frame."""
    source = element.find("geometry/mesh")
    mesh = trimesh.load(urdf_dir / source.get("filename"), force="mesh")
    mesh.apply_scale([float(v) for v in source.get("scale", "1 1 1").split()])
    mesh.apply_transform(origin_matrix(element))
    return mesh


def reduced_hull(vertices, limit=MAX_HULL_VERTICES):
    """Convex hull with at most ``limit`` vertices: the support points of evenly spread directions."""
    hull = trimesh.convex.convex_hull(np.asarray(vertices))
    count = limit
    while len(hull.vertices) > limit:
        i = np.arange(count) + 0.5
        polar, azimuth = np.arccos(1 - 2 * i / count), math.pi * (1 + 5**0.5) * i
        directions = np.stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1)
        support = np.unique((hull.vertices @ directions.T).argmax(axis=0))
        candidate = trimesh.convex.convex_hull(hull.vertices[support])
        if len(candidate.vertices) <= limit:
            return candidate
        count -= 4
    return hull


def hand_hulls(gripper_base, motor):
    """The hand as three convex parts: palm with motor, finger rail and camera mount. One hull would fill the space
    between the wrist and the ends of the rail."""
    parts = sorted(gripper_base.split(only_watertight=False), key=lambda part: len(part.faces), reverse=True)
    housing, camera_mount = parts[0], next(p for p in parts[1:] if p.bounds[1][0] > 0.09)
    split = -0.06
    palm = trimesh.intersections.slice_mesh_plane(housing, [0, 0, 1], [0, 0, split])
    rail = trimesh.intersections.slice_mesh_plane(housing, [0, 0, -1], [0, 0, split])
    return [
        reduced_hull(np.concatenate([palm.vertices, motor.vertices])),
        reduced_hull(rail.vertices),
        reduced_hull(camera_mount.vertices),
    ]


class Robot:
    """Bodies and joints of the URDF with the fixed joints merged."""

    def __init__(self, urdf_path):
        root = ET.parse(urdf_path).getroot()
        urdf_dir = Path(urdf_path).parent
        links = {link.get("name"): link for link in root.findall("link")}
        joints = root.findall("joint")
        children = {joint.find("child").get("link") for joint in joints}
        fixed = {}
        for joint in joints:
            if joint.get("type") == "fixed":
                fixed.setdefault(joint.find("parent").get("link"), []).append(joint)

        self.bodies, self.link_pose = {}, {}  # link_pose: link name -> (body name, pose in the body frame)
        base = next(name for name in links if name not in children)
        heads = [base] + [j.find("child").get("link") for j in joints if j.get("type") != "fixed"]
        for head in heads:
            group, stack = {head: np.eye(4)}, [head]
            while stack:
                parent = stack.pop()
                for joint in fixed.get(parent, []):
                    child = joint.find("child").get("link")
                    group[child] = group[parent] @ origin_matrix(joint)
                    stack.append(child)
            name = next((link for link in group if not link.startswith("RS")), head)
            to_body = np.linalg.inv(group[name])
            for link, pose in group.items():
                self.link_pose[link] = (name, to_body @ pose)
            self.bodies[name] = self._body(name, list(group), links, urdf_dir)

        self.joints = {}
        for joint in joints:
            if joint.get("type") == "fixed":
                continue
            parent_body, parent_pose = self.link_pose[joint.find("parent").get("link")]
            child_body, child_pose = self.link_pose[joint.find("child").get("link")]
            limit, mimic = joint.find("limit"), joint.find("mimic")
            self.joints[joint.get("name")] = {
                "type": joint.get("type"),
                "parent": parent_body,
                "child": child_body,
                "pose0": parent_pose @ origin_matrix(joint),
                "pose1": child_pose,
                "axis": np.array([float(v) for v in joint.find("axis").get("xyz").split()]),
                "lower": float(limit.get("lower")),
                "upper": float(limit.get("upper")),
                "effort": float(limit.get("effort")),
                "velocity": float(limit.get("velocity")),
                "mimic": None
                if mimic is None
                else (mimic.get("joint"), float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0))),
            }

        # World pose of every body with all joints at zero, and the order from the base outwards.
        self.pose = {self.link_pose[base][0]: np.eye(4)}
        self.base = self.link_pose[base][0]
        pending = list(self.joints.values())
        while pending:
            joint = next(j for j in pending if j["parent"] in self.pose)
            pending.remove(joint)
            self.pose[joint["child"]] = self.pose[joint["parent"]] @ joint["pose0"] @ np.linalg.inv(joint["pose1"])

    def _body(self, name, group, links, urdf_dir):
        masses, centers, inertias, visuals, collisions = [], [], [], [], {}
        for link in group:
            pose, inertial = self.link_pose[link][1], links[link].find("inertial")
            if inertial is not None:
                frame = pose @ origin_matrix(inertial)
                i = {k: float(v) for k, v in inertial.find("inertia").attrib.items()}
                tensor = np.array(
                    [[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]]
                )
                masses.append(float(inertial.find("mass").get("value")))
                centers.append(frame[:3, 3])
                inertias.append(frame[:3, :3] @ tensor @ frame[:3, :3].T)
            for visual in links[link].findall("visual"):
                visuals.append(load_mesh(visual, urdf_dir).apply_transform(pose))
            for collision in links[link].findall("collision"):
                collisions[link] = load_mesh(collision, urdf_dir).apply_transform(pose)
        mass = sum(masses)
        center = sum(m * c for m, c in zip(masses, centers)) / mass
        inertia = sum(
            i + m * ((c - center) @ (c - center) * np.eye(3) - np.outer(c - center, c - center))
            for m, c, i in zip(masses, centers, inertias)
        )
        if "gripper_base" in name:
            motor = next(mesh for link, mesh in collisions.items() if link.startswith("RS"))
            hulls = hand_hulls(collisions[name], motor)
        elif "crank" in name:
            hulls = []  # inside the hand
        else:
            hulls = [reduced_hull(mesh.vertices) for mesh in collisions.values()]
        pads = []
        if name.endswith(("_l_gripper_1", "_r_gripper_1")):
            mirror = np.array([1.0, 1.0 if "_l_gripper" in name else -1.0, 1.0])
            pads.append((PAD_CENTER * mirror, PAD_HALF_SIZE))
        return {
            "mass": mass,
            "center": center,
            "inertia": inertia,
            "visual": trimesh.util.concatenate(visuals),
            "hulls": hulls,
            "pads": pads,
        }

    def driven_joints(self):
        return [name for name, joint in self.joints.items() if joint["mimic"] is None]


def mujoco_model(robot, exclude=(), base_height=0.0):
    """The robot in MuJoCo with the colliders of the USD, for overlap checks and kinematics."""
    import mujoco

    spec = mujoco.MjSpec()
    spec.compiler.autolimits = True
    handles = {}
    remaining = [robot.base] + [joint["child"] for joint in robot.joints.values()]
    joint_of = {joint["child"]: (name, joint) for name, joint in robot.joints.items()}
    while remaining:
        name = next(n for n in remaining if n == robot.base or joint_of[n][1]["parent"] in handles)
        remaining.remove(name)
        body = robot.bodies[name]
        if name == robot.base:
            handle = spec.worldbody.add_body(name=name, pos=[0, 0, base_height])
        else:
            joint_name, joint = joint_of[name]
            pose = joint["pose0"] @ np.linalg.inv(joint["pose1"])
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, pose[:3, :3].flatten())
            handle = handles[joint["parent"]].add_body(name=name, pos=pose[:3, 3], quat=quat)
            slide = joint["type"] == "prismatic"
            handle.add_joint(
                name=joint_name,
                type=mujoco.mjtJoint.mjJNT_SLIDE if slide else mujoco.mjtJoint.mjJNT_HINGE,
                pos=joint["pose1"][:3, 3],
                axis=joint["pose1"][:3, :3] @ joint["axis"],
                range=[joint["lower"], joint["upper"]] if slide else np.degrees([joint["lower"], joint["upper"]]),
                armature=ARMATURE,
            )
        handles[name] = handle
        inertia = body["inertia"]
        handle.explicitinertial = True
        handle.mass, handle.ipos = body["mass"], body["center"]
        handle.fullinertia = [*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2]]
        for i, hull in enumerate(body["hulls"]):
            spec.add_mesh(name=f"{name}_{i}", uservert=hull.vertices.flatten(), userface=hull.faces.flatten())
            handle.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_{i}")
        for center, half in body["pads"]:
            handle.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, size=half)
    for link, (body, pose) in robot.link_pose.items():
        if link.endswith("_tcp"):
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (pose[:3, :3] @ TCP_ROTATION).flatten())
            handles[body].add_site(name=link, pos=pose[:3, 3], quat=quat)
    for name, joint in robot.joints.items():
        if joint["mimic"]:
            leader, ratio, offset = joint["mimic"]
            equality = spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=name, name2=leader)
            equality.data[:5] = [offset, ratio, 0, 0, 0]
    for a, b in exclude:
        spec.add_exclude(bodyname1=a, bodyname2=b)
    return spec.compile()


def set_joints(model, data, robot, values):
    """Put the driven joints at ``values`` (name to position, zero by default); the mimic joints follow."""
    import mujoco

    for name in robot.driven_joints():
        data.qpos[model.joint(name).qposadr[0]] = values.get(name, 0.0)
    for name, joint in robot.joints.items():
        if joint["mimic"]:
            leader, ratio, offset = joint["mimic"]
            data.qpos[model.joint(name).qposadr[0]] = offset + ratio * values.get(leader, 0.0)
    mujoco.mj_forward(model, data)


def contact_pairs(model, data):
    """Pairs of touching bodies with their deepest penetration."""
    pairs = {}
    for contact in data.contact[: data.ncon]:
        bodies = [model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2)]
        pair = tuple(sorted(bodies))
        pairs[pair] = min(pairs.get(pair, 0.0), contact.dist)
    return pairs


def overlapping_pairs(robot, samples=4000, seed=0):
    """Pairs of bodies to exclude from collision.

    Bodies joined by a joint, bodies of one gripper that move past each other, and close neighbours along one arm (at
    most two joints between them) whose hulls overlap at zero or in a tenth of random poses: there the overlap comes
    from the hull approximation and the CAD fits, and not from the pose.
    """
    import mujoco

    parent = {joint["child"]: joint["parent"] for joint in robot.joints.values()}

    def chain(name):
        result = [name]
        while name in parent:
            name = parent[name]
            result.append(name)
        return result

    pairs = {tuple(sorted(pair)) for pair in parent.items()}
    for side in ("left", "right"):
        pairs.add(tuple(sorted((f"{side}_crank_1", f"{side}_l_gripper_1"))))
        pairs.add(tuple(sorted((f"{side}_crank_1", f"{side}_r_gripper_1"))))
    model = mujoco_model(robot, exclude=pairs)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    set_joints(model, data, robot, {})
    at_zero, counts = set(contact_pairs(model, data)), {}
    for _ in range(samples):
        values = {n: rng.uniform(robot.joints[n]["lower"], robot.joints[n]["upper"]) for n in robot.driven_joints()}
        set_joints(model, data, robot, values)
        for pair in contact_pairs(model, data):
            counts[pair] = counts.get(pair, 0) + 1
    for pair in at_zero | set(counts):
        chains = [chain(name) for name in pair]
        close = any(b in c and c.index(b) <= 3 for c, b in ((chains[0], pair[1]), (chains[1], pair[0])))
        share = counts.get(pair, 0) / samples
        if close and (pair in at_zero or share > 0.1):
            pairs.add(pair)
            print(f"  excluded {pair[0]} - {pair[1]}: at zero {pair in at_zero}, in {share:.0%} of random poses")
        elif pair in at_zero:
            raise ValueError(f"{pair} touch with all joints at zero, but are not neighbours")
    # Treat both arms alike.
    mirrored = {tuple(sorted((mirror_body(a), mirror_body(b)))) for a, b in pairs}
    return sorted(pairs | mirrored)


def mirror_body(name):
    """Name of the mirror image of a body: the sides change places, and the left finger becomes a right one."""
    if name.startswith(("left_", "right_")):
        side, rest = name.split("_", 1)
        rest = {"l_gripper_1": "r_gripper_1", "r_gripper_1": "l_gripper_1"}.get(rest, rest)
        return {"left": "right", "right": "left"}[side] + "_" + rest
    return name


def write_usd(robot, pairs, path):
    import newton_usd_schemas  # noqa: F401  (registers the Newton schemas)
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    def quat(matrix):
        q = Gf.Matrix4d(Gf.Matrix3d(*np.asarray(matrix).T.flatten().tolist()), Gf.Vec3d(0)).ExtractRotationQuat()
        return Gf.Quatf(q.GetNormalized())

    def vec(values):
        return Gf.Vec3f(*(float(v) for v in values))

    def place(prim, position, rotation):
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(float(v) for v in position)))
        xform.AddOrientOp().Set(quat(rotation))

    def add_mesh(prim_path, mesh):
        geom = UsdGeom.Mesh.Define(stage, prim_path)
        geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
        geom.CreateFaceVertexCountsAttr(Vt.IntArray(len(mesh.faces), 3))
        geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh.faces, dtype=np.int32).flatten()))
        geom.CreateExtentAttr(Vt.Vec3fArray([vec(mesh.bounds[0]), vec(mesh.bounds[1])]))
        geom.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        return geom.GetPrim()

    def physics_material(name, friction):
        material = UsdShade.Material.Define(stage, f"{root_path}/Looks/{name}")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(friction)
        api.CreateDynamicFrictionAttr(friction)
        api.CreateRestitutionAttr(0.0)
        material.GetPrim().AddAppliedSchema("NewtonMaterialAPI")
        for attribute in ("newton:torsionalFriction", "newton:rollingFriction"):
            material.GetPrim().CreateAttribute(attribute, Sdf.ValueTypeNames.Float).Set(0.01)
        return material

    def look(name, color):
        material = UsdShade.Material.Define(stage, f"{root_path}/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{root_path}/Looks/{name}/shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def author_mujoco(prim, schema, values):
        prim.AddAppliedSchema(schema)
        for key, value in values.items():
            kind = Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.DoubleArray
            prim.CreateAttribute(f"mjc:{key}", kind).Set(value)

    def make_collider(prim, material, finger=False):
        UsdPhysics.CollisionAPI.Apply(prim)
        if finger:
            author_mujoco(prim, "MjcCollisionAPI", {"condim": 4, "priority": 1, "solref": [0.005, 1.0]})
        UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")

    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path)) if not path.exists() else Usd.Stage.Open(str(path))
    stage.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root_path = "/mybimanual"
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    place(root, (0, 0, 0), np.eye(3))
    stage.SetDefaultPrim(root)
    UsdGeom.Scope.Define(stage, f"{root_path}/Looks")
    rubber, plastic = physics_material("finger_pad", PAD_FRICTION), physics_material("robot_friction", FRICTION)
    looks = {
        "motor": look("dark", (0.12, 0.12, 0.13)),
        "link": look("silver", (0.70, 0.71, 0.73)),
        "finger": look("finger", (0.05, 0.05, 0.05)),
    }

    for name, body in robot.bodies.items():
        prim_path = f"{root_path}/{name}"
        prim = UsdGeom.Xform.Define(stage, prim_path).GetPrim()
        place(prim, robot.pose[name][:3, 3], robot.pose[name][:3, :3])
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        moments, axes = np.linalg.eigh(body["inertia"])
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        mass.CreateMassAttr(body["mass"])
        mass.CreateCenterOfMassAttr(vec(body["center"]))
        mass.CreateDiagonalInertiaAttr(vec(moments))
        mass.CreatePrincipalAxesAttr(quat(axes))
        visual = add_mesh(f"{prim_path}/visual", body["visual"])
        kind = "finger" if "_l_gripper" in name or "_r_gripper" in name else "link"
        UsdShade.MaterialBindingAPI.Apply(visual).Bind(looks[kind])
        for i, hull in enumerate(body["hulls"]):
            shape = add_mesh(f"{prim_path}/collision_{i}", hull)
            make_collider(shape, plastic, finger=kind == "finger")
            UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
            shape.AddAppliedSchema("NewtonMeshCollisionAPI")
            shape.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int).Set(MAX_HULL_VERTICES)
        for i, (center, half) in enumerate(body["pads"]):
            pad = UsdGeom.Cube.Define(stage, f"{prim_path}/pad_{i}")
            pad.CreateSizeAttr(2.0)
            pad.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-1.0), Gf.Vec3f(1.0)]))
            place(pad.GetPrim(), center, np.eye(3))
            UsdGeom.Xformable(pad).AddScaleOp().Set(vec(half))
            make_collider(pad.GetPrim(), rubber, finger=True)

    for link, (body, pose) in robot.link_pose.items():
        if link.endswith("_tcp"):
            site = UsdGeom.Xform.Define(stage, f"{root_path}/{body}/{link}").GetPrim()
            place(site, pose[:3, 3], pose[:3, :3] @ TCP_ROTATION)

    UsdGeom.Scope.Define(stage, f"{root_path}/joints")
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{root_path}/joints/base_mount")
    anchor.CreateBody1Rel().SetTargets([f"{root_path}/{robot.base}"])
    for create in (anchor.CreateLocalPos0Attr, anchor.CreateLocalPos1Attr):
        create(Gf.Vec3f(0.0))
    for create in (anchor.CreateLocalRot0Attr, anchor.CreateLocalRot1Attr):
        create(Gf.Quatf(1.0))
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())

    for name, joint in robot.joints.items():
        slide = joint["type"] == "prismatic"
        schema = UsdPhysics.PrismaticJoint if slide else UsdPhysics.RevoluteJoint
        prim_path = f"{root_path}/joints/{name}"
        usd_joint = schema.Define(stage, prim_path)
        usd_joint.CreateBody0Rel().SetTargets([f"{root_path}/{joint['parent']}"])
        usd_joint.CreateBody1Rel().SetTargets([f"{root_path}/{joint['child']}"])
        # USD joints turn about a positive axis of the joint frame; a negative URDF axis turns the frame around.
        index = int(np.abs(joint["axis"]).argmax())
        if not np.allclose(np.abs(joint["axis"]), np.eye(3)[index]):
            raise ValueError(f"The axis of {name} is not a coordinate axis")
        flip = np.eye(3)
        if joint["axis"][index] < 0:
            other = np.eye(3)[(index + 1) % 3]
            flip = 2 * np.outer(other, other) - np.eye(3)
        usd_joint.CreateAxisAttr("XYZ"[index])
        for pose, position, rotation in (
            (joint["pose0"], usd_joint.CreateLocalPos0Attr, usd_joint.CreateLocalRot0Attr),
            (joint["pose1"], usd_joint.CreateLocalPos1Attr, usd_joint.CreateLocalRot1Attr),
        ):
            position(vec(pose[:3, 3]))
            rotation(quat(pose[:3, :3] @ flip))
        unit = 1.0 if slide else math.degrees(1.0)
        usd_joint.CreateLowerLimitAttr(joint["lower"] * unit)
        usd_joint.CreateUpperLimitAttr(joint["upper"] * unit)
        prim = usd_joint.GetPrim()
        prim.AddAppliedSchema("NewtonJointAPI")
        for attribute, value in {"armature": ARMATURE, "velocityLimit": joint["velocity"] * unit}.items():
            prim.CreateAttribute(f"newton:{attribute}", Sdf.ValueTypeNames.Float).Set(value)
        if slide or "gripper" in name:
            # Contact, coupling and stop response of the gripper on Newton, the same as
            # those of the OpenArm grippers.
            author_mujoco(
                prim, "MjcJointAPI", {"solreflimit": [0.02, 1.0], "solimplimit": [0.9, 0.95, 0.001, 0.5, 2.0]}
            )
        if joint["mimic"]:
            leader, ratio, offset = joint["mimic"]
            prim.AddAppliedSchema("NewtonMimicAPI")
            prim.CreateRelationship("newton:mimicJoint").SetTargets([f"{root_path}/joints/{leader}"])
            prim.CreateAttribute("newton:mimicCoef0", Sdf.ValueTypeNames.Float).Set(offset)
            prim.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(ratio)
            prim.CreateAttribute("newton:mimicEnabled", Sdf.ValueTypeNames.Bool).Set(True)
            author_mujoco(
                prim, "MjcEqualityJointAPI", {"solref": [0.005, 1.0], "solimp": [0.95, 0.99, 0.001, 0.5, 2.0]}
            )
        else:
            # The gains come from the actuators of the articulation configuration.
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear" if slide else "angular")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(0.0)
            drive.CreateMaxForceAttr(joint["effort"])

    for a, b in pairs:
        prim = stage.GetPrimAtPath(f"{root_path}/{a}")
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget(f"{root_path}/{b}")
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--urdf", type=Path, default=ASSET_DIR / "urdf/mybimanual.urdf")
    parser.add_argument("--output", type=Path, default=ASSET_DIR / "usd/mybimanual.usd")
    args = parser.parse_args()
    robot = Robot(args.urdf)
    mass = sum(body["mass"] for body in robot.bodies.values())
    print(f"{len(robot.bodies)} bodies, {mass:.3f} kg, {len(robot.joints)} joints")
    pairs = overlapping_pairs(robot)
    write_usd(robot, pairs, args.output)
    print(f"{len(pairs)} body pairs excluded from collision\nwrote {args.output}")


if __name__ == "__main__":
    main()
