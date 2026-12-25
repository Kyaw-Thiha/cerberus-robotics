"""Dataset/env contract assertions for closed-loop eval (pure Python, no sim imports)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from policy.manipulation.datasets.obs_spec import (
    all_dataset_features,
    load_observation_spec,
    resolve_variant,
    validate_feature_compatibility,
)


class EvalContractError(ValueError):
    """Raised when the eval env does not match the dataset metadata; aborts before any episode."""


def load_dataset_contract(
    dataset_root: str | Path, obs_variant: str | None = None, *, skill: str | None = None
) -> dict[str, Any]:
    """Read and validate a converted dataset's env contract against its observation spec."""
    root = Path(dataset_root)
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise EvalContractError(f"{info_path} not found; not a LeRobot dataset root")
    info = json.loads(info_path.read_text())
    contract_path = root / "meta" / "cerberus_contract.json"
    if not contract_path.is_file():
        raise EvalContractError(f"{contract_path} not found; dataset has no env contract metadata")
    contract = json.loads(contract_path.read_text())
    contract_skill = str(skill or contract.get("skill", "pick_place"))
    # Old datasets stay loadable at their recorded image size; runtime mismatch raises later.
    recorded = contract.get("image_resolution")
    spec = load_observation_spec(
        skill=contract_skill,
        image_resolution=recorded if isinstance(recorded, (list, tuple)) and len(recorded) == 2 else None,
    )
    variant = obs_variant or contract.get("obs_variant")
    if variant not in spec["variants"]:
        raise EvalContractError(
            f"unknown obs_variant {variant!r} in dataset contract for skill {contract_skill!r}"
        )
    sensors = contract.get("camera_sensors")
    if isinstance(sensors, Mapping) and (set(sensors) != {"wrist"} or any("global" in str(v).lower() for v in sensors.values())):
        raise EvalContractError(
            f"legacy dataset uses a global/front camera (camera_sensors={dict(sensors)!r}); policy cameras are "
            "ARM-mounted only now: re-record with the selected arm camera (wrist_cam only)"
        )
    if contract.get("camera_mode") != "arm":
        raise EvalContractError(
            f"legacy dataset camera_mode {contract.get('camera_mode')!r} != 'arm'; policy cameras are ARM-mounted "
            "only now: re-record with the selected arm camera"
        )
    problems = validate_feature_compatibility(info.get("features", {}), spec, variant)
    if problems:
        raise EvalContractError("dataset features mismatch obs spec: " + "; ".join(problems))
    if float(info.get("fps")) != float(contract.get("fps")):
        raise EvalContractError(f"info.json fps {info.get('fps')} != contract fps {contract.get('fps')}")
    for key in ("env_id", "scene", "camera_mode", "camera_sensors", "image_resolution",
                "control_rate_hz", "control_dt_s", "obs_variant", "action_dim", "state_dim"):
        if key not in contract:
            raise EvalContractError(f"dataset contract lacks {key!r}")
    spec_rate = float(spec["env"]["control_rate_hz"])
    spec_dt = float(spec["env"]["control_dt_s"])
    contract_rate = float(contract["control_rate_hz"])
    contract_dt = float(contract["control_dt_s"])
    if abs(contract_rate - spec_rate) > 1e-6 or abs(contract_dt - spec_dt) > 1e-6:
        raise EvalContractError(
            f"dataset control rate {contract_rate} Hz (dt {contract_dt}) != skill {contract_skill!r} "
            f"spec {spec_rate} Hz (dt {spec_dt})"
        )
    if abs(float(info.get("fps")) - spec_rate) > 1e-6:
        raise EvalContractError(
            f"dataset fps {info.get('fps')} != skill {contract_skill!r} spec control_rate_hz {spec_rate}"
        )
    contract = dict(contract)
    contract["skill"] = contract_skill
    contract["obs_variant"] = variant
    contract["fps"] = float(info.get("fps"))
    contract["features"] = info.get("features", {})
    contract["dataset_root"] = str(root)
    return contract


def normalize_scene_ref(ref: Any) -> str:
    """Canonicalize a scene ref through the existing Arena backend normalizer (pure, lazy import).

    Dataset metadata may record a CLI-style ref (``lightwheel:1:1``) while the simulator reports the
    resolved Arena scene id (``lightwheel_kitchen_one_wall_coastal``); both normalize to the latter.
    Non-Arena scene labels (e.g. the drawer's ``lab_cabinet_drawer``) are already canonical and are
    returned unchanged when the Arena normalizer does not recognize them.
    """
    text = str(ref)
    try:
        from common.cerberus_worlds import registry

        return str(registry.get_backend("arena").normalize_scene_ref(text))
    except (ImportError, ValueError):
        return text


def assert_runtime_contract(contract: Mapping[str, Any], runtime: Mapping[str, Any]) -> None:
    """Assert env id, scene, camera config, image resolution and control rate equal dataset metadata."""
    mismatches: list[str] = []
    for label, obj in (("dataset contract", contract), ("eval runtime", runtime)):
        sensors = obj.get("camera_sensors") if isinstance(obj, Mapping) else None
        if isinstance(sensors, Mapping) and (set(sensors) != {"wrist"} or any("global" in str(v).lower() for v in sensors.values())):
            raise EvalContractError(
                f"{label} names a global/front camera (camera_sensors={dict(sensors)!r}); policy cameras are "
                "ARM-mounted only now (wrist/wrist_cam only)"
            )
    for key in ("env_id", "scene", "camera_mode", "camera_sensors", "image_resolution",
                "control_rate_hz", "control_dt_s"):
        if key not in runtime:
            mismatches.append(f"runtime lacks {key!r}")
            continue
        want = contract.get(key)
        got = runtime[key]
        if key == "image_resolution":
            try:
                if [int(v) for v in got] != [int(v) for v in want]:
                    mismatches.append(f"image_resolution {list(got)!r} != {list(want)!r}")
            except TypeError:
                mismatches.append(f"image_resolution {got!r} unreadable")
        elif key in ("control_rate_hz", "control_dt_s"):
            if abs(float(got) - float(want)) > 1e-6:
                mismatches.append(f"{key} {got!r} != {want!r}")
        elif key == "scene":
            if normalize_scene_ref(got) != normalize_scene_ref(want):
                mismatches.append(
                    f"scene {normalize_scene_ref(got)!r} != {normalize_scene_ref(want)!r} "
                    f"(raw contract={want!r}, runtime={got!r})"
                )
        elif key == "camera_sensors":
            if isinstance(got, Mapping) and isinstance(want, Mapping):
                if dict(got) != dict(want):
                    mismatches.append(f"camera_sensors {dict(got)!r} != {dict(want)!r}")
            elif got != want:
                mismatches.append(f"camera_sensors {got!r} != {want!r}")
        elif got != want:
            mismatches.append(f"{key} {got!r} != {want!r}")
    if mismatches:
        raise EvalContractError("eval env does not match dataset contract: " + "; ".join(mismatches))


def dataset_metadata_summary(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Compact metadata used in results.csv rows."""
    spec = load_observation_spec(skill=str(contract.get("skill", "pick_place")))
    return {
        "env_id": contract.get("env_id"),
        "scene": contract.get("scene"),
        "dataset_id": contract.get("dataset_id", contract.get("repo_id")),
        "predicate_version": contract.get("predicate_version"),
        "obs_variant": contract.get("obs_variant"),
        "control_rate_hz": contract.get("control_rate_hz"),
        "image_resolution": contract.get("image_resolution"),
        "feature_keys": list(resolve_variant(spec, contract.get("obs_variant"))["features"]),
        "expected_features": all_dataset_features(spec, contract.get("obs_variant")),
    }
