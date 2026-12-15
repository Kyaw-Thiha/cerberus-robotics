# How to add a skill

A skill is a small package under `policy/manipulation/skills/<name>/` containing a strictly
validated `skill.yaml`, a pure-numpy success predicate (`success.py`), a `randomization.yaml`, an
`env_cfg.py` builder stub, and an `experts/__init__.py` slot list. The registry is pure Python (no
torch/isaaclab) and requires explicit registration by name — there is no silent default.

Copy the template and fill it in:

```bash
cp -r policy/manipulation/skills/_template policy/manipulation/skills/push_block
```

## 1. Fill in `skill.yaml`

Every field below is required (except `tasks`, optional sub-entries):

```yaml
name: push_block
family: manipulation
description: Push a block to a target point; success = block rests at the target.
success_predicate_ref: policy.manipulation.skills.push_block.success:push_block_success
strict_success:
  predicate: >-
    Block within 0.03 m xy of the target and speed <= 0.05 m/s for 1.0 s with no gripper contact.
  target_xy_tol_m: 0.03       # fixed BEFORE collecting data; cite its source
  max_speed_m_s: 0.05         # INFERRED planner choice if no measured source exists
  rest_time_s: 1.0
randomization_profile_ref: randomization.yaml
experts: [scripted, rl_teacher, mimic, external]
env_task_id: push_block
observation_modes: [proprio, wrist_rgbd, global_rgbd]
version: "0.1.0"
tasks: {}                     # optional sub-tasks, e.g. {close_drawer: {env_task_id: ..., mode: close}}
```

Rules for `strict_success`:

- Write the predicate **in words** and its **numeric parameters** before collecting any data.
- Reuse existing thresholds where they exist and cite `file:line` in comments; label any new
  number INFERRED planner choice. Put values in YAML, not in Python code.
- `success_predicate_ref` must be `module:function` and importable at that path.

`randomization.yaml` only references the shared profiles by name
(`common/cerberus_worlds/randomization/{off,light,full}.yaml`) and lists which parameters the
skill randomizes. If ranges are unknown (for example from an audit not yet done), write
`ranges: TODO_FROM_AUDIT`; never invent numbers.

## 2. Pre-register the predicate in `success.py`

Before any demonstration or training data exists, implement the predicate as pure numpy:

```python
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any
import numpy as np


@dataclass(frozen=True)
class PushBlockResult:
    at_target: bool
    rests: bool
    strict_success: bool


def push_block_success(traj: Mapping[str, Any], params: Mapping[str, Any] | None = None) -> PushBlockResult:
    # num = params or load_strict_success() from the sibling skill.yaml
    # validate shapes/finiteness, compute each sub-criterion with the YAML numbers, return dataclass
    ...
```

Keep heavy imports lazy; tests on CPU must run without torch/isaaclab. The result dataclass should
expose one field per sub-criterion plus `strict_success` (see
`policy/manipulation/skills/pick_place/success.py` and `articulated_open/success.py`).

## 3. Keep `env_cfg.py` a lazy stub until the env exists

`env_cfg.py` raises `NotImplementedError` with instructions until a builder is implemented. Never
import isaaclab at module scope; put imports inside the builder and reuse the existing Go2+ARX5
configs instead of copying robot setup.

## 4. Add tests beside the other skill tests

Add `policy/manipulation/skills/tests/test_push_block_success.py` with synthetic trajectories that
cover the pre-registered pass and each failure mode (slip, missing release, short rest, wrong side
of a threshold). Also check malformed YAML is rejected by `load_skill`. Run:

```bash
python -m pytest policy/manipulation/skills/tests/test_push_block_success.py -q
ruff check policy/manipulation/skills
```

## 5. Register the skill

Registration is explicit:

```python
from policy.manipulation.skills import registry

registry.register_skill_path("policy/manipulation/skills/push_block")  # or register_discovered_skills(root)
spec = registry.get_skill("push_block")
```

`get_skill` raises `ValueError` listing available skills for an unknown or empty name.
`discover_skills("policy/manipulation/skills")` skips `_template`, `tests` and hidden dirs.

## 6. Support-matrix cell stays NOT RUN until a MEASURED reference run

Adding the skill (and passing its CPU contract/predicate tests) is **not** support. The skill is
listed in the support matrix only as a row; its cell stays **NOT RUN** until all three exist:

1. the contract test passes on CPU,
2. a pinned config hash for the cell,
3. one **MEASURED** reference run recorded in a results JSON.

Until then, docs/status must say NOT RUN and must not call the skill validated. Record random
sampling/randomization decisions in the skill's `randomization.yaml`; do not edit other skills'
files.
