"""SceneGraph plain data for the chain planner: objects, containers (openable drawers), place surfaces."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from planning.task_orchestrator.core.skills import REPO_ROOT

SCENE_SCHEMA = "cerberus.chain.scene_graph/1"


class SceneGraphError(ValueError):
    """Invalid scene graph document or value."""


def _num(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise SceneGraphError(f"{where} must be a finite number, got {value!r}")
    return float(value)


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SceneGraphError(f"{where} must be a non-empty string, got {value!r}")
    return value.strip()


def _pose(raw: Any, where: str) -> Pose:
    if not isinstance(raw, Mapping):
        raise SceneGraphError(f"{where} must be an object with x, y and optional yaw")
    if "x" not in raw or "y" not in raw:
        raise SceneGraphError(f"{where} needs x and y")
    unknown = set(raw) - {"x", "y", "yaw"}
    if unknown:
        raise SceneGraphError(f"{where}: unknown keys {sorted(unknown)}")
    return Pose(_num(raw["x"], f"{where}.x"), _num(raw["y"], f"{where}.y"),
                _num(raw.get("yaw", 0.0), f"{where}.yaw"))


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "yaw": self.yaw}


@dataclass(frozen=True)
class SceneObject:
    id: str
    category: str
    pose: Pose
    location: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"category": self.category, "pose": self.pose.to_dict()}
        if self.location is not None:
            out["location"] = self.location
        return out


@dataclass(frozen=True)
class Container:
    id: str
    category: str
    pose: Pose
    openable: bool = False
    open: bool = False
    contains: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "pose": self.pose.to_dict(),
            "openable": self.openable,
            "open": self.open,
            "contains": list(self.contains),
        }


@dataclass(frozen=True)
class Surface:
    id: str
    category: str
    pose: Pose
    place_surface: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"category": self.category, "pose": self.pose.to_dict(), "place_surface": self.place_surface}


@dataclass(frozen=True)
class SceneGraph:
    scene_id: str
    objects: dict[str, SceneObject]
    containers: dict[str, Container]
    surfaces: dict[str, Surface]

    @classmethod
    def from_dict(cls, data: Any, source: str = "<scene>") -> SceneGraph:
        if not isinstance(data, Mapping):
            raise SceneGraphError(f"{source}: scene graph must be an object")
        unknown = set(data) - {"schema", "scene_id", "objects", "containers", "surfaces"}
        if unknown:
            raise SceneGraphError(f"{source}: unknown top-level keys {sorted(unknown)}")
        if "schema" in data and data["schema"] != SCENE_SCHEMA:
            raise SceneGraphError(f"{source}: schema must be {SCENE_SCHEMA!r}, got {data['schema']!r}")
        scene_id = _text(data.get("scene_id"), f"{source}.scene_id")

        objects_raw = data.get("objects", {})
        containers_raw = data.get("containers", {})
        surfaces_raw = data.get("surfaces", {})
        for label, raw in (("objects", objects_raw), ("containers", containers_raw), ("surfaces", surfaces_raw)):
            if not isinstance(raw, Mapping):
                raise SceneGraphError(f"{source}.{label} must be an object mapping id -> entry")

        surfaces: dict[str, Surface] = {}
        for key, raw in surfaces_raw.items():
            sid = _text(key, f"{source}.surfaces key")
            where = f"{source}.surfaces.{sid}"
            if not isinstance(raw, Mapping):
                raise SceneGraphError(f"{where} must be an object")
            bad = set(raw) - {"category", "pose", "place_surface"}
            if bad:
                raise SceneGraphError(f"{where}: unknown keys {sorted(bad)}")
            place_surface = raw.get("place_surface", True)
            if not isinstance(place_surface, bool):
                raise SceneGraphError(f"{where}.place_surface must be a boolean")
            surfaces[sid] = Surface(sid, _text(raw.get("category"), f"{where}.category"),
                                    _pose(raw.get("pose"), f"{where}.pose"), place_surface)

        objects: dict[str, SceneObject] = {}
        for key, raw in objects_raw.items():
            oid = _text(key, f"{source}.objects key")
            where = f"{source}.objects.{oid}"
            if not isinstance(raw, Mapping):
                raise SceneGraphError(f"{where} must be an object")
            bad = set(raw) - {"category", "pose", "location"}
            if bad:
                raise SceneGraphError(f"{where}: unknown keys {sorted(bad)}")
            location = raw.get("location")
            if location is not None:
                location = _text(location, f"{where}.location")
            objects[oid] = SceneObject(oid, _text(raw.get("category"), f"{where}.category"),
                                       _pose(raw.get("pose"), f"{where}.pose"), location)

        containers: dict[str, Container] = {}
        inferred: dict[str, str] = {}
        for key, raw in containers_raw.items():
            cid = _text(key, f"{source}.containers key")
            where = f"{source}.containers.{cid}"
            if not isinstance(raw, Mapping):
                raise SceneGraphError(f"{where} must be an object")
            bad = set(raw) - {"category", "pose", "openable", "open", "contains"}
            if bad:
                raise SceneGraphError(f"{where}: unknown keys {sorted(bad)}")
            openable = raw.get("openable", False)
            opened = raw.get("open", False)
            if not isinstance(openable, bool) or not isinstance(opened, bool):
                raise SceneGraphError(f"{where}.openable and .open must be booleans")
            contains_raw = raw.get("contains", [])
            if not isinstance(contains_raw, list) or any(not isinstance(x, str) for x in contains_raw):
                raise SceneGraphError(f"{where}.contains must be a list of object ids")
            contains = tuple(_text(x, f"{where}.contains") for x in contains_raw)
            for oid in contains:
                if oid in inferred:
                    raise SceneGraphError(f"{source}: object {oid!r} listed in two containers")
                inferred[oid] = cid
            containers[cid] = Container(cid, _text(raw.get("category"), f"{where}.category"),
                                        _pose(raw.get("pose"), f"{where}.pose"), openable, opened, contains)

        known_places = set(surfaces) | set(containers)
        for oid, obj in list(objects.items()):
            if obj.location is None and oid in inferred:
                obj = SceneObject(oid, obj.category, obj.pose, inferred[oid])
                objects[oid] = obj
            if obj.location is not None and obj.location not in known_places:
                raise SceneGraphError(f"{source}.objects.{oid}.location {obj.location!r} is not a surface or container")
        for cid, container in containers.items():
            for oid in container.contains:
                if oid not in objects:
                    raise SceneGraphError(f"{source}.containers.{cid}.contains {oid!r} is not an object")
        return cls(scene_id, objects, containers, surfaces)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCENE_SCHEMA,
            "scene_id": self.scene_id,
            "objects": {oid: obj.to_dict() for oid, obj in self.objects.items()},
            "containers": {cid: c.to_dict() for cid, c in self.containers.items()},
            "surfaces": {sid: s.to_dict() for sid, s in self.surfaces.items()},
        }

    def place_ids(self) -> tuple[str, ...]:
        return tuple(sorted(sid for sid, s in self.surfaces.items() if s.place_surface))

    def known_place_ids(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.surfaces) | set(self.containers)))


def load_scene_graph(path: str | Path, *, base_dir: str | Path | None = None) -> SceneGraph:
    """Load and validate a scene graph JSON file; relative paths resolve against ``base_dir`` (repo root)."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(base_dir if base_dir is not None else REPO_ROOT) / p
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SceneGraphError(f"{p}: cannot read scene graph JSON: {exc}") from exc
    return SceneGraph.from_dict(data, source=str(p))
