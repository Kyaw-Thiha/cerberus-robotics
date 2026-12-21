"""Plan validator: unknown skills/ids, param schemas, ordered preconditions, step limit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from planning.task_orchestrator.core.skills import (
    ParamValidationError,
    SkillRegistry,
    validate_params,
)
from planning.task_orchestrator.executor.executor import (
    SkillStep,
    resolve_precondition_params,
)
from planning.task_orchestrator.planner.core.scene import SceneGraph


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    reasons: tuple[str, ...]

    def __bool__(self) -> bool:
        return self.valid


class StepListValidator:
    """Validate a step list against the scene graph and the shared skill registry."""

    def __init__(self, skills: SkillRegistry, max_steps: int):
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.skills = skills
        self.max_steps = int(max_steps)

    def validate(self, steps: Sequence[SkillStep], scene: SceneGraph) -> ValidationResult:
        reasons: list[str] = []
        steps = tuple(steps)
        if not steps:
            reasons.append("step list is empty")
        if len(steps) > self.max_steps:
            reasons.append(f"step list has {len(steps)} steps, exceeds max_steps {self.max_steps}")

        held: str | None = None
        open_state = {cid: c.open for cid, c in scene.containers.items()}
        locations = {oid: o.location for oid, o in scene.objects.items()}

        for idx, step in enumerate(steps, 1):
            before = len(reasons)
            skill = step.skill
            if skill not in self.skills:
                reasons.append(f"step {idx}: unknown skill {skill!r}")
                continue
            spec = self.skills[skill]
            if not isinstance(step.params, Mapping):
                reasons.append(f"step {idx} ({skill}): params must be an object")
                params: Mapping[str, object] = {}
            else:
                params = step.params
                try:
                    validate_params(spec.params, dict(params), where=f"step {idx} ({skill}) params")
                except ParamValidationError as exc:
                    reasons.append(f"step {idx} ({skill}): {exc}")

            obj = params.get("object_id") if isinstance(params.get("object_id"), str) else None
            target = params.get("target_id") if isinstance(params.get("target_id"), str) else None
            object_known = obj in scene.objects if obj is not None else False
            if skill in ("pick", "place") and obj is not None and not object_known:
                reasons.append(f"step {idx}: unknown object id {obj!r}")
            if skill == "articulated_open" and obj is not None:
                if obj not in scene.containers:
                    if obj in scene.objects:
                        reasons.append(f"step {idx}: object {obj!r} is not a container")
                    else:
                        reasons.append(f"step {idx}: unknown object id {obj!r}")
                elif not scene.containers[obj].openable:
                    reasons.append(f"step {idx}: container {obj!r} is not openable")

            known_places = set(scene.surfaces) | set(scene.containers)
            if skill in ("navigate", "pick") and target is not None and target not in known_places:
                reasons.append(f"step {idx}: unknown place id {target!r}")
            if skill == "articulated_open" and target is not None and target not in known_places and target not in scene.objects:
                reasons.append(f"step {idx}: unknown place id {target!r}")
            if skill == "place" and target is not None:
                if target not in known_places:
                    reasons.append(f"step {idx}: unknown place id {target!r}")
                elif target not in set(scene.place_ids()):
                    reasons.append(f"step {idx}: place target {target!r} is not a place surface")

            if skill == "pick" and object_known and obj is not None:
                location = locations.get(obj)
                if location in scene.containers and not open_state.get(location, False):
                    reasons.append(
                        f"step {idx}: cannot pick {obj!r} while its container {location!r} is closed (open it first)"
                    )

            for pre in spec.preconditions:
                resolved = resolve_precondition_params(pre.params, step)
                if pre.name == "robot_upright":
                    ok = True
                elif pre.name == "gripper_empty":
                    ok = held is None
                    if not ok:
                        reasons.append(f"step {idx}: precondition gripper_empty failed: already holding {held!r}")
                elif pre.name == "holding_object":
                    wanted = resolved.get("object_id")
                    ok = held == wanted and held is not None
                    if not ok:
                        if held is None:
                            reasons.append(
                                f"step {idx}: precondition holding_object failed (place before pick): "
                                f"not holding {wanted!r}"
                            )
                        else:
                            reasons.append(
                                f"step {idx}: precondition holding_object failed: holding {held!r}, not {wanted!r}"
                            )
                elif pre.name == "object_present":
                    present_id = resolved.get("object_id")
                    ok = present_id in scene.objects or present_id in scene.containers
                    if not ok:
                        reasons.append(f"step {idx}: precondition object_present failed: unknown id {present_id!r}")
                else:
                    ok = False
                    reasons.append(f"step {idx}: unsupported precondition {pre.name!r}")
                _ = ok

            if len(reasons) != before:
                continue
            if skill == "pick" and obj is not None:
                held = obj
                locations[obj] = None
            elif skill == "place" and obj is not None:
                held = None
                locations[obj] = target
            elif skill == "articulated_open" and obj is not None:
                action = params.get("action") or "open"
                open_state[obj] = action == "open"

        return ValidationResult(not reasons, tuple(reasons))


def validate_steps(steps: Sequence[SkillStep], scene: SceneGraph, skills: SkillRegistry, *,
                   max_steps: int) -> ValidationResult:
    return StepListValidator(skills, max_steps).validate(steps, scene)
