"""Plain-Python value types of the scene compiler: scene reference, profile, stage result, manifest, package handle.

Importable everywhere (no ``pxr``, no ``numpy``, no Isaac): the world backend, the CLI and the tests all read these.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCENES_DIR_ENV = "CERBERUS_SCENES_DIR"
DEFAULT_SOURCE = "grscenes"

#: File names inside a compiled package (``data/scenes_compiled/<source>/<scene_id>/<profile_hash>/``).
RENDER_LAYER = "render_layer.usd"
COLLISION_PROXY = "collision_proxy.usd"
LIDAR_PROXY = "lidar_proxy.usd"
FLOOR_PROXY = "floor_proxy.usd"
BAND_MESH = "band_mesh.usd"
OCCUPANCY_NPZ = "occupancy.npz"
# THE definition of a complete package: exactly the files the loader opens, in one place, so the compiler's status, the
# CLI's exit code, the catalogue and ``scene_env.loco_scene_paths`` can never disagree again. Session 17 round D's check
# exposed the gap: a package whose stages all stopped at ``fetch_check`` reported ``report ok`` and the queue accepted it,
# because nothing checked the files the loader needs.
REQUIRED_FILES = (
    "render_layer.usd",
    "collision_proxy.usd",
    "lidar_proxy.usd",
    "floor_proxy.usd",
    "occupancy.npz",
    "doors.yaml",
    "rooms.yaml",
)
OCCUPANCY_META = "occupancy.meta.yaml"
DOORS = "doors.yaml"
ROOMS = "rooms.yaml"
LIGHTING = "lighting.yaml"
MANIFEST = "manifest.json"
REPORT_JSON = "report.json"
REPORT_MD = "report.md"
TOUR_CANDIDATES = "tour_candidates.yaml"
STILLS_DIR = "stills"


def canonical_json(data: Any) -> str:
    """Deterministic JSON for hashing (sorted keys, no whitespace)."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------------------
# scene reference
# ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SceneRef:
    """One scene of a source dataset: ``grscenes:<folder>`` plus the dataset category it lives in.

    ``category`` (``home`` / ``commercial``) is part of the path on disk (``<root>/<source>/<category>/scenes/<id>``),
    not part of the id, because every tool in the repo addresses scenes as ``<source>:<folder>``.
    """

    scene_id: str  # folder name, e.g. "MV7J6NIKTKJZ2AABAAAAADQ8_usd"
    source: str = DEFAULT_SOURCE
    category: str = ""

    @property
    def label(self) -> str:
        return f"{self.source}:{self.scene_id}"

    @classmethod
    def parse(cls, text: str, *, category: str = "", source: str = DEFAULT_SOURCE) -> SceneRef:
        """``grscenes:<folder>``, ``<source>/<folder>`` or a bare folder name."""
        if ":" in text:
            src, _, ident = text.partition(":")
        elif text.count("/") == 1:
            src, ident = text.split("/", 1)
        else:
            src, ident = source, text
        if not ident:
            raise ValueError(f"empty scene id in {text!r}")
        return cls(scene_id=ident, source=src, category=category)

    def folder(self, root: Path | str | None = None) -> Path:
        """Where the dataset stores this scene (whether or not it is present)."""
        base = Path(root) if root is not None else scenes_root()
        parts = [base, self.source]
        if self.category:
            parts.append(self.category)
        return Path(*parts) / "scenes" / self.scene_id

    def to_dict(self) -> dict[str, str]:
        return {"scene_id": self.scene_id, "source": self.source, "category": self.category, "label": self.label}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneRef:
        return cls(scene_id=str(data["scene_id"]), source=str(data.get("source", DEFAULT_SOURCE)),
                   category=str(data.get("category", "")))


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def scenes_root() -> Path:
    """The raw scene datasets' root: ``$CERBERUS_SCENES_DIR`` else ``<repo>/data/scenes`` (same rule as the backend)."""
    import os

    override = os.environ.get(SCENES_DIR_ENV)
    return Path(override).expanduser() if override else repo_root() / "data" / "scenes"


def compiled_root() -> Path:
    """Where compiled packages live: ``$CERBERUS_COMPILED_DIR`` else ``<repo>/data/scenes_compiled`` (gitignored)."""
    import os

    override = os.environ.get("CERBERUS_COMPILED_DIR")
    return Path(override).expanduser() if override else repo_root() / "data" / "scenes_compiled"


# ---------------------------------------------------------------------------------------------------------
# profile
# ---------------------------------------------------------------------------------------------------------
DEFAULT_PROFILE = repo_root() / "configs" / "scene_profiles" / "go2_arx5_jeplo.yaml"


@dataclass(frozen=True)
class Profile:
    """A consumer profile: the robot/policy-specific half of a compile cache key. See the YAML for every number."""

    name: str
    data: dict[str, Any]
    path: Path

    @classmethod
    def load(cls, path: str | Path | None = None) -> Profile:
        import yaml

        p = Path(path) if path is not None else DEFAULT_PROFILE
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if "name" not in data:
            raise ValueError(f"{p} has no `name`")
        return cls(name=str(data["name"]), data=data, path=p)

    @property
    def hash(self) -> str:
        """Stable short hash of the profile's content (what a package directory is named by)."""
        return sha256_text(canonical_json(self.data))[:16]

    # -- typed accessors (one place each, so a stage never guesses a key name) -----------------------------
    def section(self, name: str) -> dict[str, Any]:
        value = self.data.get(name)
        if not isinstance(value, dict):
            raise KeyError(f"profile {self.name!r} has no `{name}` section")
        return value

    @property
    def footprint_source(self) -> Path:
        """The planning config the footprint is read from (never copied into this profile)."""
        rel = self.section("footprint")["from"]
        return Path(rel) if Path(rel).is_absolute() else repo_root() / rel

    @property
    def footprint_margin_m(self) -> float:
        return float(self.section("footprint").get("margin_m", 0.10))

    def footprint(self) -> tuple[float, float, float]:
        """``(length_m, width_m, radius_m)`` read from the planning config, with the profile's margin.

        Raises with the reason when the planning config has no footprint: the compiler must not invent one.
        """
        import yaml

        path = self.footprint_source
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        f = cfg.get("footprint") or {}
        if "length_m" not in f or "width_m" not in f:
            raise ValueError(f"{path} has no footprint.length_m/width_m; the compiler will not invent a footprint")
        length, width = float(f["length_m"]), float(f["width_m"])
        radius = 0.5 * (length**2 + width**2) ** 0.5 + self.footprint_margin_m
        return length, width, radius

    @property
    def height_band(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.section("height_band").items()}

    @property
    def depth_camera(self) -> dict[str, Any]:
        return self.section("depth_camera")

    @property
    def occupancy(self) -> dict[str, Any]:
        return self.section("occupancy")

    @property
    def budgets(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.section("budgets").items()}

    @property
    def tier2_stages(self) -> tuple[str, ...]:
        return tuple(self.data.get("tier2_stages") or ())

    @property
    def articulation_audit(self) -> dict[str, Any]:
        """Opt-in articulation-audit filter config (default disabled: ``{"enabled": False}``)."""
        value = self.data.get("articulation_audit")
        if isinstance(value, dict):
            return dict(value)
        return {"enabled": False}

    def occupancy_config(self):
        """A ``planning.occupancy.OccupancyConfig`` built from this profile (numpy-free import)."""
        from planning.occupancy import OccupancyConfig

        return OccupancyConfig(**{k: v for k, v in self.occupancy.items()
                                  if k in OccupancyConfig.__dataclass_fields__})


# ---------------------------------------------------------------------------------------------------------
# stage result + manifest
# ---------------------------------------------------------------------------------------------------------
#: Stages a tier-1 package must have run cleanly to be called complete. A manifest without them is partial, so an
#: interrupted compile can never masquerade as a finished one.
REQUIRED_TIER1: tuple[str, ...] = ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy",
                                   "doors_rooms", "validate")

STATUS_OK = "ok"
STATUS_CACHED = "cached"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"
STATUS_BUDGET = "budget-exceeded"


@dataclass
class StageResult:
    """Outcome of one stage: what a reader needs to decide whether to trust the package."""

    name: str
    status: str = STATUS_OK
    seconds: float = 0.0
    peak_mib: float = 0.0
    key: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    process_peak_mib: float = 0.0  # process high-water RSS at the end of the stage (context, not the stage's own)

    @property
    def ok(self) -> bool:
        return self.status in (STATUS_OK, STATUS_CACHED, STATUS_SKIPPED)

    def to_dict(self) -> dict[str, Any]:
        out = {"status": self.status, "seconds": round(float(self.seconds), 2),
               "peak_mib": round(float(self.peak_mib), 1),
               "process_peak_mib": round(float(self.process_peak_mib), 1), "key": self.key, "detail": self.detail}
        if self.error:
            out["error"] = self.error
        return out

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> StageResult:
        return cls(name=name, status=str(data.get("status", STATUS_OK)), seconds=float(data.get("seconds", 0.0)),
                   peak_mib=float(data.get("peak_mib", 0.0)), key=str(data.get("key", "")),
                   process_peak_mib=float(data.get("process_peak_mib", 0.0)),
                   detail=dict(data.get("detail") or {}), error=str(data.get("error", "")))


def utc_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Manifest:
    """``manifest.json``: the package's provenance and every stage's time, peak memory, status and reason."""

    scene: SceneRef
    profile_name: str
    profile_hash: str
    compiler_version: str
    source_hash: str = ""
    source_usd: str = ""
    started_utc: str = field(default_factory=utc_now)
    finished_utc: str = ""
    tier: int = 1
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    # Two separate questions, never one: did the compile run (pipeline), and is the package loadable (files).
    compile_ran: bool | None = None
    package_complete: bool | None = None

    # -- stage bookkeeping ---------------------------------------------------------------------------------
    def record(self, result: StageResult) -> None:
        self.stages[result.name] = result.to_dict()

    def stage_status(self, name: str) -> str:
        return str((self.stages.get(name) or {}).get("status", ""))

    def result(self, name: str) -> StageResult | None:
        data = self.stages.get(name)
        return StageResult.from_dict(name, data) if data else None

    def detail(self, name: str, key: str, default: Any = None) -> Any:
        return ((self.stages.get(name) or {}).get("detail") or {}).get(key, default)

    #: Skip reasons that mean "not applicable here", not "something is missing".
    EXPECTED_SKIPS = ("tier ", "--skip", "opt-in: ")

    def degraded(self) -> bool:
        """True when a stage did not run cleanly for a reason that matters.

        A tier-1 run skips ``lighting``/``smoke`` on purpose and a ``--skip`` is the caller's own choice, so neither makes
        a package partial. A stage skipped because the assets are missing, or one that failed / blew a budget, does.
        """
        for data in self.stages.values():
            status = str(data.get("status"))
            if status in (STATUS_OK, STATUS_CACHED):
                continue
            if status == STATUS_SKIPPED:
                reason = str((data.get("detail") or {}).get("reason") or "")
                if reason.startswith(self.EXPECTED_SKIPS):
                    continue
            return True
        return False

    def missing_required(self) -> list[str]:
        """Required stages that did not run cleanly (absent, failed or skipped)."""
        return [name for name in REQUIRED_TIER1
                if str((self.stages.get(name) or {}).get("status")) not in (STATUS_OK, STATUS_CACHED)]

    def blocking_failure(self) -> str:
        """The first REQUIRED stage that failed outright (empty when the package is usable).

        Only a tier-1 stage can block. A Tier-2 failure (``lighting``/``smoke`` on a host with no GPU, or a Kit launch
        that ran out of time) says nothing about the grid, the proxies or the plan, so it makes a package *partial* with
        the reason recorded -- not failed (measured: two validated homes were flipped to "failed" by a smoke run whose
        floor-proxy name was wrong).
        """
        for name in REQUIRED_TIER1:
            data = self.stages.get(name)
            if data and str(data.get("status")) in (STATUS_FAILED, STATUS_BUDGET):
                return f"{name}: {data.get('error') or data.get('status')}"
        return ""

    def first_note(self) -> str:
        """One line a reader needs: the blocking failure, else the first non-ok stage with a reason.

        Used by the catalogue's ``reason`` column and by ``report.md``: a package whose Tier-2 smoke failed is *partial*
        (the grid, proxies and plan are fine) and this is where the failure is still visible.
        """
        blocking = self.blocking_failure()
        if blocking:
            return blocking
        # The most useful single line for a scene that never compiled: WHY its assets are missing, with the counts
        # fetch_check measured (an unresolved-path count and the first few paths).
        if self.detail("fetch_check", "assets_present") is False:
            problems = self.detail("fetch_check", "problems") or []
            if problems:
                more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
                return f"assets missing: {problems[0]}{more}"
            return "assets missing (fetch_check reported no detail)"
        for name, data in self.stages.items():
            status = str(data.get("status"))
            note = data.get("error") or (data.get("detail") or {}).get("reason") or ""
            if status not in (STATUS_OK, STATUS_CACHED) and note:
                return f"{name} {status}: {note}"
        return ""

    @property
    def status(self) -> str:
        if self.blocking_failure():
            return "failed"
        if self.degraded() or self.missing_required():
            return "partial"
        return "complete"

    # -- io ------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "scene": self.scene.to_dict(),
            "profile": {"name": self.profile_name, "hash": self.profile_hash},
            "compiler_version": self.compiler_version,
            "source_hash": self.source_hash,
            "source_usd": self.source_usd,
            "tier": self.tier,
            "status": self.status,
            "compile_ran": self.compile_ran,
            "package_complete": self.package_complete,
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "stages": self.stages,
            "environment": self.environment,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Manifest:
        prof = data.get("profile") or {}
        return cls(
            scene=SceneRef.from_dict(data["scene"]),
            profile_name=str(prof.get("name", "")),
            profile_hash=str(prof.get("hash", "")),
            compiler_version=str(data.get("compiler_version", "")),
            source_hash=str(data.get("source_hash", "")),
            source_usd=str(data.get("source_usd", "")),
            started_utc=str(data.get("started_utc", "")),
            finished_utc=str(data.get("finished_utc", "")),
            tier=int(data.get("tier", 1)),
            stages=dict(data.get("stages") or {}),
            environment=dict(data.get("environment") or {}),
            compile_ran=data.get("compile_ran"),
            package_complete=data.get("package_complete"),
        )


# ---------------------------------------------------------------------------------------------------------
# compiled package (what the world backend loads)
# ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CompiledScene:
    """A compiled package on disk: resolved paths plus its manifest.

    This is the only thing ``plain_usd_backend`` needs to load a compiled scene, and it deliberately holds paths
    rather than open stages so it can be passed around (and logged) freely.
    """

    root: Path
    manifest: dict[str, Any]

    # -- identity ------------------------------------------------------------------------------------------
    @property
    def scene(self) -> SceneRef:
        return SceneRef.from_dict(self.manifest["scene"])

    @property
    def scene_id(self) -> str:
        return self.scene.label

    @property
    def profile_name(self) -> str:
        return str((self.manifest.get("profile") or {}).get("name", ""))

    def first_note(self) -> str:
        """One line a reader needs: the blocking failure, else the first non-ok stage with a reason.

        Used by the catalogue's ``reason`` column and by ``report.md``: a package whose Tier-2 smoke failed is *partial*
        (the grid, proxies and plan are fine) and this is where the failure is still visible.
        """
        blocking = self.blocking_failure()
        if blocking:
            return blocking
        # The most useful single line for a scene that never compiled: WHY its assets are missing, with the counts
        # fetch_check measured (an unresolved-path count and the first few paths).
        if self.detail("fetch_check", "assets_present") is False:
            problems = self.detail("fetch_check", "problems") or []
            if problems:
                more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
                return f"assets missing: {problems[0]}{more}"
            return "assets missing (fetch_check reported no detail)"
        for name, data in self.stages.items():
            status = str(data.get("status"))
            note = data.get("error") or (data.get("detail") or {}).get("reason") or ""
            if status not in (STATUS_OK, STATUS_CACHED) and note:
                return f"{name} {status}: {note}"
        return ""

    @property
    def status(self) -> str:
        """The manifest's stage-derived status, downgraded to ``incomplete`` when loader files are missing.

        This is the ONE status the CLI, the catalogue and the loader should read: a package whose stages stopped early
        still writes a manifest and a report, and calling that "complete" is what let an artefact-less package reach a GPU
        session (session 17, round D's check).
        """
        base = str(self.manifest.get("status", ""))
        return "incomplete" if self.missing_files else base

    @property
    def missing_files(self) -> list[str]:
        """The REQUIRED_FILES this package lacks or holds empty. Empty list means the package is complete."""
        out: list[str] = []
        for name in REQUIRED_FILES:
            path = self.path(name)
            try:
                if not path.is_file() or path.stat().st_size == 0:
                    out.append(name)
            except OSError:
                out.append(name)
        return out

    @property
    def complete(self) -> bool:
        """True only when every file the loader opens exists and is non-empty.

        This is deliberately a FILE check and not a status string: a package whose stages stopped early still gets a
        manifest and a report, and that is how a "compiling ok" package with no collision proxy reached a GPU session.
        """
        return not self.missing_files

    @property
    def usable(self) -> bool:
        """False when a blocking stage failed OR the package is missing loader files."""
        return self.status in ("complete", "partial") and self.complete

    # -- files ---------------------------------------------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.root / name

    @property
    def render_layer(self) -> Path:
        return self.path(RENDER_LAYER)

    @property
    def collision_proxy(self) -> Path:
        return self.path(COLLISION_PROXY)

    @property
    def lidar_proxy(self) -> Path:
        return self.path(LIDAR_PROXY)

    @property
    def floor_proxy(self) -> Path:
        return self.path(FLOOR_PROXY)

    @property
    def band_mesh(self) -> Path:
        return self.path(BAND_MESH)

    @property
    def occupancy_npz(self) -> Path:
        return self.path(OCCUPANCY_NPZ)

    @property
    def occupancy_meta(self) -> Path:
        return self.path(OCCUPANCY_META)

    @property
    def doors(self) -> Path:
        return self.path(DOORS)

    @property
    def rooms(self) -> Path:
        return self.path(ROOMS)

    @property
    def lighting(self) -> Path:
        return self.path(LIGHTING)

    @property
    def stills(self) -> Path:
        return self.path(STILLS_DIR)

    @property
    def tour_candidates(self) -> Path:
        return self.path(TOUR_CANDIDATES)

    @property
    def report_json(self) -> Path:
        return self.path(REPORT_JSON)

    # -- helpers -------------------------------------------------------------------------------------------
    def stage_detail(self, stage: str, key: str, default: Any = None) -> Any:
        return ((self.manifest.get("stages", {}).get(stage) or {}).get("detail") or {}).get(key, default)

    def read_yaml(self, name: str) -> dict[str, Any]:
        import yaml

        p = self.path(name)
        if not p.is_file():
            return {}
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    @classmethod
    def open(cls, root: str | Path) -> CompiledScene:
        """Read ``manifest.json`` from a package directory."""
        root = Path(root)
        manifest_path = root / MANIFEST
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{root} is not a compiled scene package (no {MANIFEST})")
        return cls(root=root, manifest=json.loads(manifest_path.read_text(encoding="utf-8")))
