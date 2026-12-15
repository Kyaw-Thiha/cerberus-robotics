"""The pipeline: stage order, the per-scene context, and the runner that caches, times and budgets each stage.

One scene = one package directory ``<compiled_root>/<source>/<scene_id>/<profile_hash>/``. Every stage writes its
products there and a ``.done`` marker under ``stages/``; the manifest is rewritten after each stage, so a run that dies
halfway (a killed pod, a budget abort) still says exactly how far it got and why.
"""

from __future__ import annotations

import importlib
import json
import sys
import traceback
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.cerberus_worlds.compiler import COMPILER_VERSION
from common.cerberus_worlds.compiler.budget import Budget, BudgetExceeded, StageGuard
from common.cerberus_worlds.compiler.cache import (
    StageCache,
    source_fingerprint,
    stage_key,
)
from common.cerberus_worlds.compiler.types import (
    MANIFEST,
    STATUS_BUDGET,
    STATUS_CACHED,
    STATUS_FAILED,
    STATUS_SKIPPED,
    CompiledScene,
    Manifest,
    Profile,
    SceneRef,
    StageResult,
    compiled_root,
    utc_now,
)

#: Stage order. `report` is last and always runs, even after a failure, because it IS the evidence.
STAGE_ORDER: tuple[str, ...] = (
    "fetch_check",
    "inspect",
    "materials",
    "band_geometry",
    "proxies",
    "occupancy",
    "doors_rooms",
    "articulation_audit",
    "lighting",
    "validate",
    "smoke",
    "tour_candidates",
    "report",
)

#: Which stages need the Isaac app (GPU). Overridden by the profile's own ``tier2_stages``.
DEFAULT_TIER2 = frozenset({"lighting", "smoke"})

_MODULE_PREFIX = "common.cerberus_worlds.compiler.stages."


def load_stage(name: str):
    """Import a stage module by its short name (``"inspect"`` -> ``stages/inspect.py``)."""
    if name not in STAGE_ORDER:
        raise KeyError(f"unknown stage {name!r}; stages are {', '.join(STAGE_ORDER)}")
    return importlib.import_module(_MODULE_PREFIX + name)


# ---------------------------------------------------------------------------------------------------------
# per-scene context
# ---------------------------------------------------------------------------------------------------------
@dataclass
class StageContext:
    """Everything a stage may use: the scene, the profile, the package paths, the manifest and the guard."""

    scene: SceneRef
    profile: Profile
    package_dir: Path
    source: Any                       # sources.SourceResolution
    manifest: Manifest
    cache: StageCache
    budget: Budget
    tier: int = 1
    force: frozenset[str] = frozenset()
    only: tuple[str, ...] = ()
    scenes_root_dir: Path | None = None
    adapter: Any = None
    log_lines: list[str] = field(default_factory=list)
    _guard: StageGuard | None = None

    # -- paths ---------------------------------------------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.package_dir / name

    @property
    def work_dir(self) -> Path:
        """Where stage intermediates go (gitignored with the package, but not part of its contract)."""
        d = self.package_dir / "work"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stage_work_dir(self, stage: str) -> Path:
        d = self.work_dir / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    # -- logging -------------------------------------------------------------------------------------------
    def log(self, message: str) -> None:
        line = f"[{self.scene.scene_id}] {message}"
        self.log_lines.append(line)
        print(line, flush=True)

    # -- budgets -------------------------------------------------------------------------------------------
    def faces_budget(self, kind: str) -> int:
        return self.budget.face_limit(kind)

    @property
    def guard(self) -> StageGuard:
        if self._guard is None:
            raise RuntimeError("no stage is running; guard is only valid inside a stage")
        return self._guard

    # -- source adapter ------------------------------------------------------------------------------------
    def source_required_trees(self) -> dict[str, Path]:
        """The shared trees this scene's references resolve into (measured by ``fetch_check``)."""
        return self.adapter.required_trees(self.scene, root=self.scenes_root_dir)

    def source_preprocess(self) -> dict[str, Any]:
        """Dataset-specific preprocessing, in place; empty dict when the dataset needs none."""
        return self.adapter.preprocess(self.scene, root=self.scenes_root_dir)

    # -- upstream evidence ---------------------------------------------------------------------------------
    def upstream_keys(self, names: Iterable[str]) -> dict[str, str]:
        return {n: str((self.manifest.stages.get(n) or {}).get("key", "")) for n in names}

    def detail(self, stage: str, key: str, default: Any = None) -> Any:
        return self.manifest.detail(stage, key, default)

    @property
    def floor_z(self) -> float:
        """The floor level ``inspect`` decided (metres). Stages must not re-guess it."""
        value = self.detail("inspect", "floor_z")
        if value is None:
            raise RuntimeError("stage needs `inspect`'s floor_z but inspect did not run")
        return float(value)

    # -- package access ------------------------------------------------------------------------------------
    def open_package(self) -> CompiledScene:
        return CompiledScene.open(self.package_dir)


# ---------------------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------------------
def package_dir_for(scene: SceneRef, profile: Profile, root: Path | None = None) -> Path:
    base = Path(root) if root is not None else compiled_root()
    return base / scene.source / scene.scene_id / profile.hash


def _environment() -> dict[str, Any]:
    import os

    env: dict[str, Any] = {"python": sys.version.split()[0], "cwd": str(Path.cwd())}
    try:
        import pxr

        env["pxr"] = getattr(pxr, "__version__", "present")
    except ImportError:
        env["pxr"] = None
    try:
        import numpy

        env["numpy"] = numpy.__version__
    except ImportError:  # pragma: no cover
        env["numpy"] = None
    env["CERBERUS_ON_POD"] = os.environ.get("CERBERUS_ON_POD")
    env["CERBERUS_SCENES_DIR"] = os.environ.get("CERBERUS_SCENES_DIR")
    return env


def run_scene(
    scene: SceneRef,
    profile: Profile,
    *,
    tier: int = 1,
    root: Path | None = None,
    compiled: Path | None = None,
    force: Sequence[str] = (),
    only: Sequence[str] = (),
    skip: Sequence[str] = (),
    rebuild: bool = False,
    allow_unresolved_assets: bool = False,
) -> Manifest:
    """Compile one scene. Returns the manifest (also written to the package).

    ``force`` rebuilds named stages; ``rebuild`` clears every stage marker. ``only`` restricts the run to the named
    stages (plus their upstream stages, which are read from the cache: a stage is never asked for without its inputs).
    ``skip`` drops stages entirely (used to skip the GPU stages on a CPU box beyond the tier rule).
    """
    from common.cerberus_worlds.compiler.sources import get_source

    adapter = get_source(scene.source)
    source = adapter.resolve(scene, root=root)
    pkg = package_dir_for(scene, profile, compiled)
    pkg.mkdir(parents=True, exist_ok=True)
    cache = StageCache(pkg)

    source_hash, records = source_fingerprint(source.folder) if source.folder.is_dir() else ("missing", [])
    (pkg / "source_files.json").write_text(json.dumps({"hash": source_hash, "files": records}, indent=2) + "\n",
                                          encoding="utf-8")
    # An incremental run (`--only`) must not erase what an earlier run recorded: the manifest is the package's evidence,
    # and a Tier-2 run for one stage has to leave the Tier-1 stage records in place. The stage markers stay either way;
    # this keeps the REPORT honest.
    manifest = Manifest(
        scene=scene,
        profile_name=profile.name,
        profile_hash=profile.hash,
        compiler_version=COMPILER_VERSION,
        source_hash=source_hash,
        source_usd=str(source.usd_path) if source.usd_path else "",
        tier=int(tier),
        environment=_environment(),
    )
    previous_path = pkg / MANIFEST
    if previous_path.is_file():
        try:
            previous = Manifest.from_dict(json.loads(previous_path.read_text(encoding="utf-8")))
            if previous.profile_hash == manifest.profile_hash and previous.scene == manifest.scene:
                manifest.stages = dict(previous.stages)
                manifest.started_utc = previous.started_utc or manifest.started_utc
        except (OSError, ValueError, KeyError):
            pass  # a corrupt previous manifest is not a reason to refuse to compile
    budget = Budget.from_profile(profile)
    tier2 = frozenset(profile.tier2_stages) or DEFAULT_TIER2

    forced = set(force or ())
    rebuilt = bool(rebuild)
    if rebuilt:
        cache.clear_all()
    for name in forced:
        cache.clear(name)

    ctx = StageContext(scene=scene, profile=profile, package_dir=pkg, source=source, manifest=manifest, cache=cache,
                       budget=budget, tier=int(tier), force=frozenset(forced), only=tuple(only),
                       scenes_root_dir=Path(root) if root is not None else None, adapter=adapter)

    wanted = set(only) if only else set(STAGE_ORDER)
    skipped_names = set(skip)

    stop_reason = ""
    for name in STAGE_ORDER:
        if name == "report":
            continue  # always runs last, even after a failure
        if stop_reason:
            manifest.record(StageResult(name=name, status=STATUS_SKIPPED, detail={"reason": stop_reason}))
            continue
        if name not in wanted:
            continue
        if name in skipped_names:
            manifest.record(StageResult(name=name, status=STATUS_SKIPPED, detail={"reason": "--skip"}))
            cache.write(name, "skipped", {"result": manifest.stages[name]})
            continue
        module = load_stage(name)
        needs = tuple(getattr(module, "NEEDS", ()))
        key = stage_key(compiler_version=COMPILER_VERSION, profile_hash=profile.hash, source_hash=source_hash,
                        stage=name, upstream_keys=ctx.upstream_keys(needs))
        manifest.stages.setdefault(name, {"key": key})
        manifest.stages[name]["key"] = key
        if name in tier2 and int(tier) < 2:
            manifest.record(StageResult(name=name, status=STATUS_SKIPPED, key=key,
                                        detail={"reason": f"tier {tier}: needs the Isaac app (tier 2)"}))
            _write_manifest(pkg, manifest)
            continue
        if cache.is_fresh(name, key) and name not in forced:
            marker = cache.read(name) or {}
            cached = StageResult.from_dict(name, {**(marker.get("result") or {}), "status": STATUS_CACHED, "key": key})
            manifest.record(cached)
            ctx.log(f"{name}: cached ({cached.seconds:.1f} s, {cached.peak_mib:.0f} MiB, key {key[:8]})")
            _write_manifest(pkg, manifest)
            continue

        ctx.log(f"{name}: running")
        guard = StageGuard(name, budget)
        ctx._guard = guard
        result: StageResult
        try:
            detail = module.run(ctx) or {}
            status = str(detail.pop("status", "ok"))
            reported_error = str(detail.pop("error", "") or "")
            result = StageResult(name=name, status=status, seconds=guard.elapsed_s,
                                 peak_mib=guard.peak_mib, process_peak_mib=guard.process_peak_mib, key=key,
                                 detail=detail, error=reported_error)
        except BudgetExceeded as exc:
            result = StageResult(name=name, status=STATUS_BUDGET, seconds=guard.elapsed_s, peak_mib=guard.peak_mib,
                                 key=key, error=str(exc), detail=guard.where and {"where": guard.where} or {})
            ctx.log(f"{name}: BUDGET EXCEEDED: {exc}")
        except Exception as exc:  # noqa: BLE001 - a stage failure is data, not a crash
            tb = traceback.format_exc(limit=6)
            result = StageResult(name=name, status=STATUS_FAILED, seconds=guard.elapsed_s, peak_mib=guard.peak_mib,
                                 key=key, error=f"{type(exc).__name__}: {exc}", detail={"traceback": tb})
            ctx.log(f"{name}: FAILED: {type(exc).__name__}: {exc}")
        finally:
            ctx._guard = None
        manifest.record(result)
        if result.ok:
            cache.write(name, key, {"result": manifest.stages[name]})
        ctx.log(f"{name}: {result.status} in {result.seconds:.1f} s, peak {result.peak_mib:.0f} MiB")
        _write_manifest(pkg, manifest)
        if not result.ok:
            stop_reason = f"not run: upstream stage {name} ended {result.status}"
            continue  # a later stage on a broken input only produces noise
        if name == "fetch_check" and not result.detail.get("assets_present", True):
            if allow_unresolved_assets:
                # Geometry can be complete while MATERIAL modules are missing (GRScenes ships per-instance .mdl files
                # that an archive extraction does not deliver). A geometry/physics/proxy stress test does not need the
                # materials, so the caller may say so explicitly; the manifest keeps the unresolved count as a note.
                ctx.log("fetch_check: proceeding with unresolved assets at the caller's request "
                        f"({(result.detail.get('closure') or [{}])[0].get('unresolved_count', '?')} paths)")
                manifest.stages[name].setdefault("detail", {})["override"] = "allow-unresolved-assets"
            else:
                stop_reason = "assets missing (see the fetch_check stage for the measured counts)"

    # report: always, with whatever the run has
    report_module = load_stage("report")
    report_key = stage_key(compiler_version=COMPILER_VERSION, profile_hash=profile.hash, source_hash=source_hash,
                           stage="report", upstream_keys={n: str((manifest.stages.get(n) or {}).get("key", ""))
                                                          for n in STAGE_ORDER if n != "report"})
    guard = StageGuard("report", budget)
    ctx._guard = guard
    try:
        detail = report_module.run(ctx) or {}
        result = StageResult(name="report", status=str(detail.pop("status", "ok")), seconds=guard.elapsed_s,
                             peak_mib=guard.peak_mib, key=report_key, detail=detail)
    except Exception as exc:  # noqa: BLE001
        result = StageResult(name="report", status=STATUS_FAILED, seconds=guard.elapsed_s, peak_mib=guard.peak_mib,
                             key=report_key, error=f"{type(exc).__name__}: {exc}")
    finally:
        ctx._guard = None
    manifest.record(result)

    # THE COMPLETENESS GATE. A stage table can look fine while the package holds none of the files the loader opens: that
    # is exactly what happened when ``fetch_check`` stopped the pipeline and the report still wrote a package that a queue
    # accepted (session 17, D's GPU check). So the status is decided from the FILES, not from the stage table, and a
    # missing file is logged as an error a reader cannot miss.
    from common.cerberus_worlds.compiler.types import CompiledScene

    package = CompiledScene(root=pkg, manifest=manifest.to_dict())
    missing = package.missing_files
    # TWO different questions, kept apart in the manifest: did the compile run to the end (stage table), and is the
    # package on disk something the loader will accept (files). Session 17 conflated them and shipped 15 packages that
    # were "complete" by the stage table and unusable by the loader.
    manifest.compile_ran = not any(
        str((manifest.stages.get(n) or {}).get("status")) in ("skipped", "failed")
        for n in ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy", "doors_rooms",
                  "validate"))
    manifest.package_complete = not missing
    if missing:
        manifest.stages.setdefault("report", {}).setdefault("detail", {})["package_incomplete"] = missing
        ctx.log(f"package {pkg} -> {manifest.status}; INCOMPLETE: missing {', '.join(missing)} "
                f"(the loader will refuse this package)")
    manifest.finished_utc = utc_now()
    _write_manifest(pkg, manifest)
    ctx.log(f"package {pkg} -> {manifest.status}")
    return manifest


def _write_manifest(pkg: Path, manifest: Manifest) -> None:
    manifest.save(pkg / MANIFEST)


def run_many(
    scenes: Iterable[SceneRef],
    profile: Profile,
    *,
    tier: int = 1,
    root: Path | None = None,
    compiled: Path | None = None,
    force: Sequence[str] = (),
    skip: Sequence[str] = (),
    rebuild: bool = False,
) -> dict[str, Manifest]:
    """Compile several scenes in one process, isolation-style: one scene's failure never stops the next.

    (``run_scene`` already turns stage failures into manifest data; this only guards against a crash outside a stage.)
    """
    out: dict[str, Manifest] = {}
    for scene in scenes:
        try:
            out[scene.label] = run_scene(scene, profile, tier=tier, root=root, compiled=compiled, force=force,
                                         skip=skip, rebuild=rebuild)
        except Exception as exc:  # noqa: BLE001 - keep going: the catalogue lists what happened
            broken = Manifest(scene=scene, profile_name=profile.name, profile_hash=profile.hash,
                              compiler_version=COMPILER_VERSION)
            broken.record(StageResult(name="pipeline", status=STATUS_FAILED, error=f"{type(exc).__name__}: {exc}"))
            out[scene.label] = broken
            print(f"[{scene.label}] PIPELINE FAILED: {type(exc).__name__}: {exc}", flush=True)
    return out


def summarise(manifest: Manifest) -> dict[str, Any]:
    """One flat row of a manifest: what the catalogue and the CLI's status output need."""
    return {
        "scene_id": manifest.scene.scene_id,
        "source": manifest.scene.source,
        "category": manifest.scene.category,
        "profile": manifest.profile_name,
        "profile_hash": manifest.profile_hash,
        "tier": manifest.tier,
        "status": manifest.status,
        "reason": manifest.blocking_failure(),
        "source_hash": manifest.source_hash,
        "stages": {name: data.get("status") for name, data in manifest.stages.items()},
    }
