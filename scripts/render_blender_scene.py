from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

VIEW_NAMES = ("top", "oblique_left", "oblique_right")


def _arguments_after_separator(argv: Sequence[str]) -> list[str]:
    values = list(argv)
    return values[values.index("--") + 1 :] if "--" in values else values[1:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render deterministic three-view building observations")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    return parser


def render(config_path: Path, output_dir: Path, resolution: int) -> None:
    import bpy
    from mathutils import Vector

    if config_path.suffix.lower() != ".json":
        raise ValueError("Blender renderer requires the generated config.json file")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    building = config["building"]
    length = float(building["footprint_length"])
    width = float(building["footprint_width"])
    height = float(building["height"])
    orientation = math.radians(float(building["orientation"]))
    wwr = float(building["wwr"])
    roof_type = building["roof_type"]

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def material(name: str, color: tuple[float, float, float, float], metallic: float = 0.0):
        value = bpy.data.materials.new(name)
        value.diffuse_color = color
        value.metallic = metallic
        value.roughness = 0.55
        return value

    wall_material = material("wall", (0.58, 0.64, 0.70, 1.0))
    roof_material = material("roof", (0.22, 0.25, 0.28, 1.0), 0.1)
    glass_material = material("glass", (0.08, 0.28, 0.46, 1.0), 0.35)
    ground_material = material("ground", (0.12, 0.18, 0.12, 1.0))

    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, height / 2.0), rotation=(0.0, 0.0, orientation))
    shell = bpy.context.object
    shell.name = "building_shell"
    shell.dimensions = (length, width, height)
    shell.data.materials.append(wall_material)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    roof_height = max(0.5, min(length, width) * 0.12)
    if roof_type == "flat":
        bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, height + roof_height / 2.0), rotation=(0.0, 0.0, orientation))
        roof = bpy.context.object
        roof.dimensions = (length * 1.03, width * 1.03, roof_height)
    else:
        bpy.ops.mesh.primitive_cone_add(
            vertices=4,
            radius1=max(length, width) * 0.72,
            radius2=0.0 if roof_type == "hip" else min(length, width) * 0.22,
            depth=roof_height * 2.0,
            location=(0.0, 0.0, height + roof_height),
            rotation=(0.0, 0.0, orientation + math.pi / 4.0),
        )
        roof = bpy.context.object
    roof.name = "roof"
    roof.data.materials.append(roof_material)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    window_scale = math.sqrt(wwr)
    window_height = height * window_scale

    def rotate_xy(x: float, y: float) -> tuple[float, float]:
        return (
            x * math.cos(orientation) - y * math.sin(orientation),
            x * math.sin(orientation) + y * math.cos(orientation),
        )

    z = height / 2.0
    for side, span, axis in ((1, length, "x"), (-1, length, "x"), (1, width, "y"), (-1, width, "y")):
        window_span = span * window_scale
        if axis == "x":
            x, y = rotate_xy(0.0, side * (width / 2.0 + 0.015))
            location = (x, y, z)
            dimensions = (window_span, 0.03, window_height)
            rotation = (0.0, 0.0, orientation)
        else:
            x, y = rotate_xy(side * (length / 2.0 + 0.015), 0.0)
            location = (x, y, z)
            dimensions = (0.03, window_span, window_height)
            rotation = (0.0, 0.0, orientation)
        bpy.ops.mesh.primitive_cube_add(location=location, rotation=rotation)
        window = bpy.context.object
        window.dimensions = dimensions
        window.data.materials.append(glass_material)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    extent = max(length, width) * 4.0
    bpy.ops.mesh.primitive_plane_add(size=extent, location=(0.0, 0.0, 0.0))
    bpy.context.object.data.materials.append(ground_material)

    bpy.ops.object.light_add(type="SUN", location=(extent, -extent, extent))
    sun = bpy.context.object
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(28.0), math.radians(-18.0), math.radians(35.0))
    bpy.ops.object.light_add(type="AREA", location=(-extent * 0.4, extent * 0.3, extent * 0.6))
    bpy.context.object.data.energy = 900.0
    bpy.context.object.data.shape = "DISK"
    bpy.context.object.data.size = extent * 0.5

    world = bpy.context.scene.world
    world.color = (0.055, 0.075, 0.11)
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    output_dir.mkdir(parents=True, exist_ok=True)

    radius = max(length, width, height) * 2.4
    camera_positions = {
        "top": (0.0, 0.0, radius * 1.35),
        "oblique_left": (-radius, -radius * 0.8, radius * 0.72),
        "oblique_right": (radius, -radius * 0.8, radius * 0.72),
    }
    target = Vector((0.0, 0.0, height * 0.42))
    for name in VIEW_NAMES:
        bpy.ops.object.camera_add(location=camera_positions[name])
        camera = bpy.context.object
        camera.data.lens = 52.0 if name != "top" else 58.0
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.camera = camera
        scene.render.filepath = str((output_dir / f"{name}.png").resolve())
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(camera, do_unlink=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(_arguments_after_separator(argv or sys.argv))
    if args.resolution < 64:
        raise ValueError("resolution must be at least 64")
    render(args.config, args.output_dir, args.resolution)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
