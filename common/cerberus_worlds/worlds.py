"""World specs: one YAML per world (scene, spawn, sensed assets, candidate routes), loaded and validated.

The pipeline identifies a scene by id and derives everything else from the scene folder. What it cannot derive is
*intent*: where the robot should start, which routes are the candidates, which doors/rooms files belong to this scene,
which camera preset shows it, and what is known to be wrong with it. That is what a world spec records, so a tour or an
eval run names a world instead of repeating six paths and a spawn pose on every command line.

Layout: ``common/cerberus_worlds/configs/worlds/<name>.yaml``. Names are plain (``commercial_shop``,
``obstacle_course``, ``house_s15``), never prefixed with the project or the session.

The spec is deliberately thin: it stores *references* (paths relative to the scene folder unless absolute) and
validates them, so a missing asset is a loud error at load time instead of a silent fallback inside a run.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "worlds"
KINDS = ("house", "commercial", "course")
BANNED_PREFIXES = ("cerberus", "s16", "s15", "scene_")
_NAME_RE = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")
MIN_ROUTE_LENGTH_M = 25.0


@dataclass(frozen=True)
class WorldSpec:
    """One world: its scene, start pose, sensed assets, candidate routes and camera preset."""

    name: str
    kind: str
    scene_id: str
    spawn_xy: tuple[float, float]
    spawn_yaw: float = 0.0
    floor_z: float = 0.0
    doors: str | None = None            # relative to the scene folder unless absolute
    rooms: str | None = None
    occupancy: str | None = None
    scan_proxy: str | None = None
    floor_proxy: str | None = None
    routes: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    camera: dict[str, Any] = field(default_factory=dict)
    course: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {KINDS}, got {self.kind!r}")
        if not _NAME_RE.match(self.name) or self.name.startswith(BANNED_PREFIXES):
            raise ValueError(
                f"{self.name}: world names are plain [a-z0-9_], lower case, no project/session prefixes "
                f"({', '.join(BANNED_PREFIXES)})"
            )
        for key, points in self.routes.items():
            if len(points) < 2:
                raise ValueError(f"{self.name}/{key}: a route needs at least 2 waypoints")
            for x, y in points:
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError(f"{self.name}/{key}: non-finite waypoint ({x}, {y})")

    def route_length_m(self, key: str) -> float:
        points = self.routes[key]
        return sum(math.dist(a, b) for a, b in pairwise(points))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "scene_id": self.scene_id,
            "spawn": {"xy": list(self.spawn_xy), "yaw": self.spawn_yaw, "floor_z": self.floor_z},
            "assets": {"doors": self.doors, "rooms": self.rooms, "occupancy": self.occupancy,
                       "scan_proxy": self.scan_proxy, "floor_proxy": self.floor_proxy},
            "routes": {k: [list(p) for p in v] for k, v in self.routes.items()},
            "camera": dict(self.camera),
            "course": self.course,
            "notes": list(self.notes),
        }


def world_path(name: str, config_dir: Path | None = None) -> Path:
    return (config_dir or CONFIG_DIR) / f"{name}.yaml"


def list_worlds(config_dir: Path | None = None) -> list[str]:
    base = config_dir or CONFIG_DIR
    return sorted(p.stem for p in base.glob("*.yaml"))


def _asset(value: Any, where: str) -> str | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError(f"{where}: asset paths are strings, got {type(value).__name__}")
    return value


def load_world(name: str, config_dir: Path | None = None) -> WorldSpec:
    """Load and validate one world spec. Raises FileNotFoundError / ValueError with the offending field."""
    import yaml

    path = world_path(name, config_dir)
    if not path.is_file():
        raise FileNotFoundError(f"no world spec {name!r} at {path} (have {list_worlds(config_dir)})")
    data = yaml.safe_load(path.read_text()) or {}
    spawn = data.get("spawn") or {}
    xy = spawn.get("xy") or (0.0, 0.0)
    if len(xy) != 2:
        raise ValueError(f"{name}: spawn.xy must be [x, y]")
    assets = data.get("assets") or {}
    routes: dict[str, list[tuple[float, float]]] = {}
    for key, points in (data.get("routes") or {}).items():
        routes[key] = [(float(p[0]), float(p[1])) for p in points]
    return WorldSpec(
        name=data.get("name", name),
        kind=data.get("kind", ""),
        scene_id=data.get("scene_id", ""),
        spawn_xy=(float(xy[0]), float(xy[1])),
        spawn_yaw=float(spawn.get("yaw", 0.0)),
        floor_z=float(spawn.get("floor_z", 0.0)),
        doors=_asset(assets.get("doors"), f"{name}.assets.doors"),
        rooms=_asset(assets.get("rooms"), f"{name}.assets.rooms"),
        occupancy=_asset(assets.get("occupancy"), f"{name}.assets.occupancy"),
        scan_proxy=_asset(assets.get("scan_proxy"), f"{name}.assets.scan_proxy"),
        floor_proxy=_asset(assets.get("floor_proxy"), f"{name}.assets.floor_proxy"),
        routes=routes,
        camera=dict(data.get("camera") or {}),
        course=data.get("course"),
        notes=list(data.get("notes") or []),
    )


def resolve_assets(spec: WorldSpec, scene_folder: Path) -> dict[str, Path | None]:
    """Absolute paths of the spec's assets, relative ones taken from the scene folder (None stays None)."""
    out: dict[str, Path | None] = {}
    for key in ("doors", "rooms", "occupancy", "scan_proxy", "floor_proxy"):
        value = getattr(spec, key)
        if value is None:
            out[key] = None
            continue
        path = Path(value)
        out[key] = path if path.is_absolute() else scene_folder / path
    return out


def missing_assets(spec: WorldSpec, scene_folder: Path) -> list[str]:
    """The declared assets that are not on disk (empty list = the world is ready)."""
    return [f"{k}: {p}" for k, p in resolve_assets(spec, scene_folder).items() if p is not None and not p.is_file()]


def route_clearance_issues(points: list[tuple[float, float]], grid: Any, *, step_m: float = 0.1,
                           radius_m: float = 0.0) -> list[str]:
    """Waypoints (and the straight segments between them) that land on non-free cells of an occupancy grid.

    This is a *waypoint* check, not a planner: it answers "are these candidate routes even in walkable space" before a
    run spends GPU time on them, and it says which waypoint or segment failed.
    """
    import numpy as np

    arr = np.asarray(grid.grid)
    res = float(grid.resolution_m)
    origin = tuple(getattr(grid, "origin_xy", (0.0, 0.0)))
    free = arr == 0
    issues: list[str] = []

    def cell(x: float, y: float) -> tuple[int, int] | None:
        ix = math.floor((x - origin[0]) / res)
        iy = math.floor((y - origin[1]) / res)
        if 0 <= iy < free.shape[0] and 0 <= ix < free.shape[1]:
            return iy, ix
        return None

    def blocked(x: float, y: float) -> bool:
        c = cell(x, y)
        if c is None:
            return True
        iy, ix = c
        if radius_m > 0.0:  # the whole inflated disc must be free
            r = math.ceil(radius_m / res)
            window = free[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1]
            return not bool(window.all())
        return not bool(free[iy, ix])

    for index, (x, y) in enumerate(points):
        if blocked(x, y):
            issues.append(f"waypoint {index} ({x:.2f}, {y:.2f}) is not free")
    for index, (a, b) in enumerate(pairwise(points)):
        distance = math.dist(a, b)
        steps = max(1, int(distance / step_m))
        for step in range(steps + 1):
            t = step / steps
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t
            if blocked(x, y):
                issues.append(f"segment {index}->{index + 1} crosses blocked space at ({x:.2f}, {y:.2f})")
                break
    return issues
