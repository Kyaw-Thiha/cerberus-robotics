# Task 1 report — NVIDIA Isaac Sim knowledge MCP server

Date: 2026-12-14. All values below are MEASURED unless marked READ/INFERRED.
No secret value appears in this report.

## 1. Key helper (Task A)

- Key name found in MAIN/.env by name only: `NVIDIA_API_KEY` (line present, MEASURED).
- Added to worktree `/tmp/r2/mcp` (branch `s17-mcp`):
  - `scripts/host/nvidia_key_env.sh` — reads only the matching `NVIDIA_API_KEY=` line
    (optional `export `, optional quotes, CRLF tolerated) with `grep`/`sed`-free bash
    parameter expansion; never sources `.env`; prints only `NVIDIA_API_KEY: set` or
    `NVIDIA_API_KEY: unset`; unsets the variable when absent; no `set -x`.
  - `scripts/host/tests/test_nvidia_key_env.py` — pytest fixture with a fake key and
    decoy keys (`AWS_SECRET_ACCESS_KEY`, `NGC_API_KEY`, `NVIDIA_API_KEY_BACKUP`,
    `DECOY_NVIDIA_API_KEY`, `OTHER_SECRET`); asserts stdout/stderr never contain the
    fake value or decoys, decoys are not exported, quotes/export/CRLF handled, and
    missing key/file prints `unset`.
- Checks after last edit: `pytest scripts/host/tests/test_nvidia_key_env.py` → **4 passed**;
  `ruff check` → clean; real-file source with override → `NVIDIA_API_KEY: set`.
- Commit on `s17-mcp`: `872dcf2b0b1e2bc9d9686a449a05465ba5011c66`
  (`872dcf2 host: add NVIDIA_API_KEY env loader with unit tests`).

## 2. Disk and image budget (MEASURED)

- Pre-build: `df -h /` → size 452G, used 349G, **avail 80G (82%)**.
- Pre-build: `docker system df` → images 4.371GB (4 images), build cache 236.9MB,
  containers 0, volumes 0.
- `/tmp` is a **7.6G tmpfs**. First LFS pull into `/tmp/r2/t1` exhausted it
  (`no space left on device`). Relocated heavy scratch to `/home/kevin/r2-t1` on the
  452G root filesystem; `/tmp/r2/t1` keeps only small scripts/outputs.
- Clone (build-from-source route, `NVIDIA-Omniverse/kit-usd-agents` @
  `4ce780d659078e7e7c12448778d3b05c842e6ffb`):
  - shallow clone without LFS smudge: **56M**;
  - Git LFS pointer total measured from pointer files: **4,589,199,314 bytes (4.27 GiB)**;
  - after `git lfs pull`: **8.2G** (`du -sh`, including `.git`).
- Wheels built with a Python 3.12.14 build venv + Poetry 2.5.3 (`build-wheels.sh isaac`):
  `isaacsim_fns-2.2.3-py3-none-any.whl` **183,135,287 bytes (175 MiB)**,
  `isaacsim_mcp-2.2.3-py3-none-any.whl` **11,750 bytes**,
  `ovgenai_retrieval-0.2.0-py3-none-any.whl` **73,405 bytes**.
- `docker manifest inspect python:3.13-alpine3.23` ran before build (manifest present).
  README estimate (READ): ~1.35 GB image.
- Built image `isaacsim-mcp:latest`:
  `sha256:7d56d40ed669af671db4180b3066677d33b029dbea70c1bc2eb9f67cc27b264f`,
  **1,973,084,615 bytes (1.84 GiB)**.
- Post-build: `df -h /` → **69G avail (85% used)**; `docker system df` → images 5 total
  6.344GB (active 1), build cache 2.348GB, container 1. Remaining free space is well
  above the 25 GB stop threshold.

## 3. Server status

- Image: `isaacsim-mcp:latest` (built from upstream `source/mcp/isaacsim_mcp`, version
  2.2.3). Container `isaacsim-mcp` is **running and healthy**, bound to loopback only:
  `127.0.0.1:9904->9904/tcp`.
- Start command used (key passed by inherited env-var name only, after sourcing helper):

```bash
export NVIDIA_KEY_ENV_FILE=/home/kevin/Documents/Projects/cerberus-robotics/.env
. /tmp/r2/mcp/scripts/host/nvidia_key_env.sh
docker run -d --name isaacsim-mcp -p 127.0.0.1:9904:9904 \
  -e NVIDIA_API_KEY -e OVAI_FUSION=lexical_only isaacsim-mcp:latest
```

- MCP endpoint `http://localhost:9904/mcp`: initialize returns HTTP 200,
  protocol `2025-11-25`, server `NeMo Agent Toolkit MCP 1.30.0`,
  **5 tools**: `get_isaac_sim_instructions`, `search_isaac_sim_extensions`,
  `get_isaac_sim_extension_details`, `search_isaac_sim_code_examples`,
  `search_isaac_sim_settings`.

### Key and embedding-backend finding

- The key was **not rejected**. Direct NVIDIA API checks with it succeeded:
  `GET https://integrate.api.nvidia.com/v1/models` returned 200, and an embeddings
  request to `nvidia/nemotron-3.5-embed-1b` returned 200 with **2048** dimensions.
- However, the server's default RAG model is retired upstream. First tool call returned
  this exact error text (contains no key token):

```text
ERROR: Error searching code examples: Embedding backend request failed
(model: nvidia/nemotron-3-embed-1b): [410] Gone The model
'nvidia/nemotron-3-embed-1b' has reached its end of life on
2026-11-23T09:00:00Z and is no longer available.
```

- Trying `KIT_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b` is blocked by the server's
  model-mismatch guard (bundled index was built with `nvidia/nemotron-3-embed-1b`;
  message says "Reindex this bundle").
- Workaround used: `OVAI_FUSION=lexical_only` makes the hybrid retriever use BM25
  lexical retrieval only, avoiding the dead embedding endpoint. Code-example and
  instruction tools now return results; `search_isaac_sim_settings` is noisy under
  lexical-only. The server does not generate prose answers itself; it exposes search
  tools, so the 5 answers below are synthesized from its tool outputs (raw outputs saved
  under `/tmp/r2/t1/q_raw/`).

## 4. omp registration

- Backed up `~/.omp/agent/mcp.json` to `~/.omp/agent/mcp.json.bak-t1` (551 bytes).
- Added without removing existing entries (verified server names only):
  `alpharxiv` and `isaacsim-knowledge`.
- New entry (no key in file):

```json
{"type": "http", "url": "http://localhost:9904/mcp", "enabled": true}
```

## 5. Five-question test

Questions were taken from `docs/ref/isaacsim_mcp_test.md` (found by grep). Queried
directly over MCP JSON-RPC (`initialize`, `tools/list`, `tools/call`).

| # | Question | Answer from MCP tool results | Quality / check |
|---|---|---|---|
| 1 | How do contact offset and rest offset interact with thin fingers closing on a small cube, and when is CCD needed? | Contact offset is the distance outside the collision geometry where the engine starts generating contact constraints; rest offset sets the distance at which two shapes come to rest and can inflate/shrink the collision geometry to match visuals. Contact offset must be positive and greater than rest offset. Too small an offset causes late contacts, jitter, missed contacts, or tunneling; too large generates many contact constraints and costs performance. For thin fingers/small cube, keep offsets scaled to the gap/cube (example in docs: contact 0.005, rest 0.001) and use CCD when fast relative motion can tunnel through a thin collider in one timestep: enable CCD on the PhysicsScene and on the moving rigid body (`PhysxSceneAPI.enableCCD` / `PhysxRigidBodyAPI.enableCCD`; `SimulationManager.enable_ccd` is the deprecated wrapper). CCD sweeps the body from one pose to the next; it does not replace sensible contact offsets. | Core offset/CCD mechanics **checked** against MCP `physics` instruction (`get_isaac_sim_instructions`), code docs (`GeomPrim.set_offsets`, `SimulationManager.enable_ccd`), and `apply_rigid_body`; thin-finger tuning values are **INFERRED** practical guidance. |
| 2 | What collision options does the URDF importer have in Isaac Sim 6.2 (convex hull, convex decomposition, collision from visuals), and where is collision data written? | Options: `Collision From Visuals`/`collision_from_visuals` (default `False`; if true, generate collision from visual meshes when a link has no collision object, otherwise no collision is created); `Collider Type`/`collision_type` with `Convex Hull` (default, one hull) and `Convex Decomposition` (multiple hulls); official 6.2 Python config also lists `Bounding Sphere` and `Bounding Cube`. Also `Allow self-collision` and GUI `Replace Cylinders with Capsules`. Collision data is written into the output USD stage at `usd_path`, on collision prims under each robot link: `UsdPhysics.CollisionAPI` (+ `PhysxSchema.PhysxCollisionAPI`) and, for meshes, `UsdPhysics.MeshCollisionAPI` with `physics:approximation` token (`convexHull` / `convexDecomposition`, etc.). | **Checked** against MCP `importers_and_exporters` instruction, code examples (`apply_collider`, `set_collision_approximations`), and official Isaac Sim `release/6.2` `urdf/.../config.py` (fetched and read). |
| 3 | How are articulation solver position and velocity iteration counts set in Isaac Sim 6.2, and what are the defaults? | Set on the articulation prim (`PhysxArticulationAPI` / articulation root) via `physxArticulation:solverPositionIterationCount` and `physxArticulation:solverVelocityIterationCount`, e.g. `isaacsim.core.experimental.prims.Articulation.set_solver_iteration_counts(position_counts, velocity_counts)` or `CreateSolverPositionIterationCountAttr()` / `CreateSolverVelocityIterationCountAttr()`. There are also per-body `physxRigidBody:solver*` attributes. Official PhysX schema docs list articulation defaults **position = 32** (range 1–255) and **velocity = 1** (range 0–255); rigid-body defaults are 16 / 1. Guidance from MCP instructions: for TGS prefer position iterations and zero/few velocity iterations. | Attribute names **checked** in MCP code examples; defaults **checked** in official PhysX USD schema docs (latest and 107.0 pages agree: 32 / 1). Not exercised on live Kit. |
| 4 | How are mimic joints and coupled finger joints represented in USD and imported from URDF? | URDF expresses coupling with `<mimic joint="leader" multiplier="m" offset="c"/>`; the URDF importer has `Ignore Mimic` (if unchecked, importer configures mimic; a mimic joint's target type cannot be changed in the importer UI). In USD, mimic followers are `UsdPhysics.Joint` prims carrying either (a) legacy PhysX `PhysxSchema.PhysxMimicJointAPI` (multi-apply; relationship `physxMimicJoint:<inst>:referenceJoint`, attributes `gearing` and `offset`, relation `jointPos + gearing * refJointPos + offset = 0`; revolute-with-limit, prismatic, or generic joint with linear DOFs locked), or (b) `NewtonMimicAPI` (single-apply; relationship `newton:mimicJoint`, attributes `newton:mimicCoef1` multiplier and `newton:mimicCoef0` offset). MCP code comments say current Isaac Sim 5.0+ URDF importer authors `NewtonMimicAPI`; the older importer instruction text says PhysX Mimic API — treat the exact authored schema as version-dependent. PhysX treats mimic followers as auxiliary coordinates, not independent actuated DOFs. | **Checked with caveat**: checked against MCP importer instruction, `find_mimic_joint_names`, exporter `_read_mimic`, and official `PhysxMimicJointAPI` docs (equation/supported joints). Which schema the 6.2 importer writes by default is **INFERRED** from source comments (not run in live Kit). |
| 5 | Which drive modes exist for articulation joints (force vs acceleration, stiffness and damping), and which one does a position-controlled gripper need? | Joint drive has a drive type (`force` or `acceleration`) separate from target type (`none`, `position`, `velocity`), plus stiffness/damping/max force. `force` applies effort directly (spring-damper; stiffness Nm/rad or N/m, damping Nm·s/rad or N·s/m). `acceleration` normalizes inertia before applying effort (mass/inertia-invariant, ideal damped actuator). A position-controlled gripper needs target type **position** with nonzero stiffness and damping (e.g. `joint_drive_type="force"`, `joint_target_type="position"`, stiffness/damping; manipulation preset in vendored skill: force drive, position target, stiffness 100, damping 1). Force is the standard drive type for PhysX articulation grippers; acceleration is the alternative when mass-invariant response is desired. | **Checked** against MCP importer instruction (Joints and Drives), `apply_joint_drives` code example, vendored `urdf-mjcf-to-usd-conversion` skill drive presets. |

## 6. Repo/state summary

- Worktree: `/tmp/r2/mcp`, branch `s17-mcp`, clean after commit.
- Commit: `872dcf2b0b1e2bc9d9686a449a05465ba5011c66`.
- `s17-mcp` contains only the helper + unit test; `main` untouched.
- Container `isaacsim-mcp` remains running on `127.0.0.1:9904`.
- Scratch artifacts: `/tmp/r2/t1/` (scripts, raw MCP outputs, small fetched docs);
  heavy build scratch `/home/kevin/r2-t1/` (clone, wheels, build venv).
