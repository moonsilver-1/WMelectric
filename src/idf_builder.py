"""Build a parameterised EnergyPlus IDF from a SceneConfig.

Geometry: axis-aligned rectangular box before the Building north-axis
rotation is applied (EnergyPlus rotates via the Building object, which keeps
the coordinates identical for the future Blender adapter — orientation is a
single shared field, never baked into vertices).

Windows: distributed evenly across the four exterior walls so the total
glazing area matches the requested WWR exactly.
"""

from __future__ import annotations

import math
from pathlib import Path

from .scene_config import SceneConfig

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "templates" / "base_building.idf"

# Simple defaults for an office-like internal-load level.
PEOPLE_DENSITY_PM2 = 18.6  # m2 per person (office default)
LIGHT_POWER_WPM2 = 10.0
EQUIP_POWER_WPM2 = 12.0


def _rect_vertices(length: float, width: float, z: float, floor: bool = False) -> str:
    """Floor / roof rectangle at height z.  Roofs run counter-clockwise seen
    from above (outward normal +z); floors run clockwise seen from above
    (outward normal -z) so EnergyPlus sees tilt 180 without auto-flipping."""
    pts = [(-length / 2, -width / 2, z), (length / 2, -width / 2, z),
           (length / 2, width / 2, z), (-length / 2, width / 2, z)]
    if floor:
        pts = [pts[1], pts[0], pts[3], pts[2]]
    return ", ".join(f"{x:.4f},{y:.4f},{z:.4f}" for x, y, _ in pts)


def _wall_vertices(length: float, width: float, height: float,
                   wall: str) -> str:
    l, w, h = length / 2, width / 2, height
    if wall == "N":
        pts = [(-l, w, 0), (l, w, 0), (l, w, h), (-l, w, h)]
    elif wall == "S":
        pts = [(l, -w, 0), (-l, -w, 0), (-l, -w, h), (l, -w, h)]
    elif wall == "E":
        pts = [(l, w, 0), (l, -w, 0), (l, -w, h), (l, w, h)]
    else:  # W
        pts = [(-l, -w, 0), (-l, w, 0), (-l, w, h), (-l, -w, h)]
    return ", ".join(f"{x:.4f},{y:.4f},{z:.4f}" for x, y, z in pts)


def _window_dimensions(
    *, wall_width: float, wall_height: float, wwr: float
) -> tuple[float, float]:
    """Return centred window dimensions whose area exactly matches WWR."""
    scale = math.sqrt(wwr)
    return wall_width * scale, wall_height * scale


def _fenestration_block(cfg: SceneConfig) -> str:
    """Create one centred window per wall with the configured area ratio."""
    b = cfg.building
    _, h_band = _window_dimensions(
        wall_width=b.footprint_length, wall_height=b.height, wwr=b.wwr
    )
    z_mid = b.height / 2.0
    z_lo, z_hi = z_mid - h_band / 2, z_mid + h_band / 2
    l, w = b.footprint_length / 2, b.footprint_width / 2
    north_south_width, _ = _window_dimensions(
        wall_width=b.footprint_length, wall_height=b.height, wwr=b.wwr
    )
    east_west_width, _ = _window_dimensions(
        wall_width=b.footprint_width, wall_height=b.height, wwr=b.wwr
    )

    out = []
    # Vertex order per wall mirrors the parent wall (counter-clockwise seen
    # from outside) so the subsurface normal matches the base surface.
    for wall, (cx, cy, half, axis, host) in {
        "N": (0.0, w, north_south_width / 2, "x", "ZONE1_WALL_N"),
        "S": (0.0, -w, north_south_width / 2, "x", "ZONE1_WALL_S"),
        "E": (l, 0.0, east_west_width / 2, "y", "ZONE1_WALL_E"),
        "W": (-l, 0.0, east_west_width / 2, "y", "ZONE1_WALL_W"),
    }.items():
        if wall == "N":   # outward normal +y: order x- -> x+ at z_lo
            p = [(cx - half, cy, z_lo), (cx + half, cy, z_lo),
                 (cx + half, cy, z_hi), (cx - half, cy, z_hi)]
        elif wall == "S": # outward normal -y: order x+ -> x-
            p = [(cx + half, cy, z_lo), (cx - half, cy, z_lo),
                 (cx - half, cy, z_hi), (cx + half, cy, z_hi)]
        elif wall == "E": # outward normal +x: order y+ -> y-
            p = [(cx, cy + half, z_lo), (cx, cy - half, z_lo),
                 (cx, cy - half, z_hi), (cx, cy + half, z_hi)]
        else:             # W, outward normal -x: order y- -> y+
            p = [(cx, cy - half, z_lo), (cx, cy + half, z_lo),
                 (cx, cy + half, z_hi), (cx, cy - half, z_hi)]
        verts = ", ".join(f"{x:.4f},{y:.4f},{z:.4f}" for x, y, z in p)
        out.append(
            f"FenestrationSurface:Detailed,\n"
            f"  ZONE1_WINDOW_{wall},        !- Name\n"
            f"  Window,                     !- Surface Type\n"
            f"  WINDOW_CONSTRUCTION,        !- Construction Name\n"
            f"  {host},                !- Building Surface Name\n"
            f"  ,                           !- Outside Boundary Condition Object\n"
            f"  0.5,                        !- View Factor to Ground\n"
            f"  ,                           !- Frame and Divider Name\n"
            f"  1.0,                        !- Multiplier\n"
            f"  4,                          !- Number of Vertices\n"
            f"  {verts};                    !- vertices\n"
        )
    return "\n".join(out)


def build_idf_text(cfg: SceneConfig) -> str:
    b = cfg.building
    text = TEMPLATE_PATH.read_text(encoding="utf-8")

    replace = {
        "{{FOOTPRINT_LENGTH_M}}": f"{b.footprint_length:.4f}",
        "{{HEIGHT_M}}": f"{b.height:.4f}",
        "{{FLOOR_AREA_M2}}": f"{b.footprint_area:.2f}",
        "{{ROTATION_DEG}}": f"{b.orientation:.2f}",
        "{{COOLING_SETPOINT_C}}": f"{cfg.hvac.cooling_setpoint_c:.2f}",
        "{{HEATING_SETPOINT_C}}": f"{cfg.hvac.heating_setpoint_c:.2f}",
        "{{PEOPLE_DENSITY_PM2}}": f"{PEOPLE_DENSITY_PM2}",
        "{{LIGHT_POWER_WPM2}}": f"{LIGHT_POWER_WPM2}",
        "{{EQUIP_POWER_WPM2}}": f"{EQUIP_POWER_WPM2}",
        "{{FLOOR_VERTICES}}": _rect_vertices(b.footprint_length, b.footprint_width, 0.0, floor=True),
        "{{ROOF_VERTICES}}": _rect_vertices(b.footprint_length, b.footprint_width, b.height),
        "{{WALL_N_VERTICES}}": _wall_vertices(b.footprint_length, b.footprint_width, b.height, "N"),
        "{{WALL_S_VERTICES}}": _wall_vertices(b.footprint_length, b.footprint_width, b.height, "S"),
        "{{WALL_E_VERTICES}}": _wall_vertices(b.footprint_length, b.footprint_width, b.height, "E"),
        "{{WALL_W_VERTICES}}": _wall_vertices(b.footprint_length, b.footprint_width, b.height, "W"),
    }
    for token, value in replace.items():
        if token not in text:
            raise ValueError(f"Template token {token} not found")
        text = text.replace(token, value)

    # Insert fenestration right after the last wall block.
    anchor = "ZONE1_WALL_W"
    idx = text.find(anchor)
    end = text.find("! ====", idx)
    text = text[:end] + _fenestration_block(cfg) + "\n" + text[end:]

    # PV placeholder for Step 2B (explicit zero for now).
    if cfg.pv.capacity_kw > 0:
        raise NotImplementedError("PV arrives in Step 2B; keep capacity_kw=0")

    return text


def write_idf(cfg: SceneConfig, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_idf_text(cfg), encoding="utf-8")
    return out_path
