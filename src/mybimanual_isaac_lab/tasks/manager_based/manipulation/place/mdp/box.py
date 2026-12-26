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

"""An open box, spawned as one rigid body."""

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass

__all__ = ["OpenBoxCfg", "spawn_open_box"]


@clone
def spawn_open_box(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the floor of the box as a cuboid and add the four walls to the same body."""
    # These modules load USD, which must not happen before the simulation app starts.
    from isaaclab.sim import schemas
    from isaaclab.sim.spawners.shapes.shapes import spawn_geom_from_prim_type
    from isaaclab.sim.spawners.utils import apply_schema_props
    from isaaclab.sim.utils import bind_visual_material, create_prim

    prim = spawn_geom_from_prim_type(prim_path, cfg, "Cube", {"size": 1.0}, translation, orientation, cfg.size)
    x, y, floor = cfg.size
    thickness, height = cfg.wall_thickness, cfg.wall_height
    offset_x, offset_y, offset_z = (x - thickness) / 2, (y - thickness) / 2, (floor + height) / 2
    walls = {
        "wall_front": ((offset_x, 0.0, offset_z), (thickness, y, height)),
        "wall_back": ((-offset_x, 0.0, offset_z), (thickness, y, height)),
        "wall_left": ((0.0, offset_y, offset_z), (x - 2 * thickness, thickness, height)),
        "wall_right": ((0.0, -offset_y, offset_z), (x - 2 * thickness, thickness, height)),
    }
    for name, (position, scale) in walls.items():
        path = f"{prim_path}/geometry/{name}"
        create_prim(path, "Cube", translation=position, scale=scale, attributes={"size": 1.0})
        apply_schema_props(
            cfg.collision_props, path, schemas.apply_collision_properties, schemas.define_collision_properties, None
        )
        if cfg.visual_material is not None:
            bind_visual_material(path, f"{prim_path}/geometry/{cfg.visual_material_path}")
    return prim


@configclass
class OpenBoxCfg(sim_utils.CuboidCfg):
    """``size`` is the outer footprint and the floor thickness. The origin of the box is the center of its floor."""

    func = spawn_open_box
    size: tuple[float, float, float] = (0.212, 0.212, 0.005)
    wall_thickness: float = 0.006
    wall_height: float = 0.045
    """Height of the walls above the floor."""
