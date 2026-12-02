# Vendored: GRScenes `preprocess.py`

* Upstream: https://github.com/OpenRobotLab/GRUtopia
* File: `toolkits/grscenes_scripts/preprocess.py`
* Commit: `b0a9520c586317c2743023c153cbf7c4f04f4732` (same file in `internrobotics/InternUtopia`)
* License: MIT (upstream repository; copy in `GRUtopia_LICENSE`). The scene data it targets is CC BY-NC-SA 4.0 and is
  never committed here.
* Status: **vendored unmodified, not run.** The module imports `isaacsim.SimulationApp`,
  `omni.isaac.core.utils.semantics` and `PhysxSchema` at import time, so it needs Isaac Sim (the dataset pins its tools
  to 4.2; our stack is 6.2) — it cannot run on usd-core. It is kept because it is the dataset authors' own method and
  because the shipped `interaction` variant carries exactly the APIs it authors (see `docs/physics_binder.md` §3).
* If it is ever run: it copies `start_result_raw.usd` to the destination and edits the copy; it never edits the source.

The library in `common/cerberus_worlds/physics/` is the fallback that runs on usd-core; `batch.py` writes overlays
rather than new scene files, so the source stays untouched.
