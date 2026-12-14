# Independent review — integration vs pre-s17-merge (s17 Q4 shared-code changes)

Reviewer: IndepReview (read-only, CPU, no network). Repo: `/home/kevin/Documents/Projects/cerberus-robotics`, branch
`integration`, baseline tag `pre-s17-merge`. No repo file was modified; no `.env`/key material was read.
Labels used per claim: **MEASURED** (command/artefact in this review), **READ** (code inspection),
**INFERRED** (reasoning without execution), **NOT RUN** (needs Isaac Sim / a box).

Scope: `docs/arena_spike/q4/REPORT.md` §7 (commit `e5a3385`) and everything that section names —
`common/cerberus_compat/physics.py::assert_physx`, `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py`,
the Q3 arena scripts (`q3_arena_run.py`, `q3_readback.py`, `q3_contacts.py`, `make_pad_box_asset.py`), the Q3 xyzw
recorder fix, `q4_ladder_driver.py` gate retry, `--no-stills` / `Q4_DRIVER_EXTRA` / `Q4_SKIP_VIDEO`, and the explicit
question about `common/cerberus_compat/contact_geometry.py` ~line 38.

---

## Verdict on the two questions asked

### 1. `contact_geometry.py` ~line 38 — "assumes wxyz but receives xyzw": it is **fixed**, not wrong.

MEASURED by reading `integration` and running its tests (`common/cerberus_compat/tests/test_contact_geometry.py`,
6 passed). The file is **new since the tag** (`git diff pre-s17-merge..integration` shows it as an added file; the
defective wxyz version was never committed to this branch).

* `contact_geometry.py:30` — `x, y, z, w = q`, i.e. **xyzw** (correct for the repo's stated Lab 3.0 order).
* `contact_geometry.py:32-43` — rotation by the conjugate (`t = 2·cross(−q.xyz, v)`), which is `R(q)ᵀ·v`
  (world → eef frame). Verified by hand against `R_y(+90°)`: `(0, 0.7071, 0, 0.7071)` maps the eef +X axis to world
  −Z, so a cube 4 mm above the pad midpoint is `along_finger_axis_m = −0.004` — exactly the test at
  `test_contact_geometry.py:28-34` (MEASURED passing).
* `contact_geometry.py:83` — emits `"quat_order": "xyzw"`, so the value is self-describing in every trace row.
* `pad_quat_w` (line 82) is echoed, never used, so a wrong pad order cannot corrupt the arithmetic.
* Callers (READ): the only production caller is `scripts/arena_mimic_go2_arx5.py:1337` (the recorder), which passes
  raw Lab tensors from `body_quat_w` / `env.obs_buf["policy"]["eef_quat"]` — the same sources the trace writer labels
  `*_xyzw` at `arena_mimic_go2_arx5.py:1120-1121`. `docs/arena_spike/q3/recompute_geometry.py:81` reads the already
  labelled `pad_q_xyzw`. Tests: `test_contact_geometry.py`, `test_recorder_trace_row.py`, `test_trace_geometry_row.py`.

**BUT** — the production caller's result is thrown away one statement later; see **H1**. The fix is correct and the
value never reaches a trace. That is the only reason the reported "0-byte / unavailable" contact picture was never
corrected by this module.

### 2. `assert_physx` — functionally correct on the intended paths; three small defects.

MEASURED with a stub-cfg harness (7 cases, `common/cerberus_compat/physics.py` imported from the repo):

| case | result |
|---|---|
| Lab-3 preset container defaulting to Newton | raises `RuntimeError: physics backend is 'NewtonCfg', not PhysX` ✔ |
| Lab-3 preset container pinned to PhysX | resolves and returns `backend='PhysxCfg'`, `ok=True` ✔ |
| second call on the resolved cfg | idempotent, `resolved=False`, `ok=True` ✔ |
| pre-GA cfg (no `physics`, no Newton flag) | `backend='implicit-physx'`, `ok=True` ✔ |
| no `physics`, `use_newton_actuators=True` | raises ✔ |
| unrelated backend class | raises ✔ |
| no `physics`, `use_newton_actuators=1` (truthy, not `True`) | **passes as implicit PhysX** ✘ (L1) |

No unit test exercises `assert_physx` at all (`test_physics.py` covers `pin_physx` only).

---

## Findings

### H1 — HIGH — the recorder computes the pad/cube geometry (and the contact force matrix) and then deletes it
`scripts/arena_mimic_go2_arx5.py:1361` (the whole duplicated region is `1308-1374`).

`_close_extra` is filled at 1312-1356 (`finger_vel_m_s`, effort, `pad_cube_geometry` at 1337, `pad_cube_force_matrix_n`
at 1349, `pad_cube_net_force_n` at 1352, `contact` at 1356), then **reset to `{}` at line 1361** and refilled with only
the two effort/velocity entries (1362-1374). Every subsequent Q4 key is then added to the *empty* dict, so
`pad_cube_geometry`, `pad_cube_force_matrix_n`, `pad_cube_net_force_n` and `contact` are silently discarded on every
row. The block was duplicated when the geometry log was added (`git blame` → `2f8f5a4`, 2026-12-02) and has never
produced a single row.

Why it matters (MEASURED):
* `grep -c` over `docs/arena_spike/q3/evidence/box_1204088/E4/trace.jsonl` (783 rows): `finger_vel_m_s` = 783,
  `pad_cube_geometry` = 0, `pad_cube_force_matrix_n` = 0, `pad_cube_net_force_n` = 0, `"contact"` = 0.
* `docs/arena_spike/q4/TRACE_SCHEMA.md:47` documents `pad_cube_geometry` as a trace field; `q3/report.md` §147/§238-239
  and Q4 `REPORT.md` §7 present the geometry log as working. None of that is true.
* The Q3 xyzw fix is therefore inert in production (see question 1), and "contact is NOT MEASURED" in REPORT §4 was
  partly self-inflicted, not only a probe failure.
* The Q4 acceptance numbers do **not** depend on it: `q4_trace.py:80` / `q4_verdicts.py:37` compute the pad midpoint
  from `pad_w`, which is present. So the 10/10 HELD verdict stands; the *evidence claim* does not.

Suggested fix (not applied): delete the second `_close_extra: dict = {}` and the duplicated `_eef_q`/`finger_vel`/
effort block (keep one copy; the first one also holds the geometry and force matrix), i.e. remove 1357-1374 or
1308-1325. Add a test that drives the real per-step `extra` assembly rather than injecting a ready-made `extra`
(see L9). Regenerate any cited trace before quoting geometry from it.

### H2 — HIGH — new ContactSensor filter points at a prim that does not exist in the scene
`policy/manipulation/go2_arx5_stack/env_cfg.py:162` — `filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"]`.

The scene defined in the same file has no `Object` prim: the pick objects are `Cube_1` / `Cube_2`
(`_cube_cfg` sets `prim_path=f"{{ENV_REGEX_NS}}/{name}"`, lines 119-123, instantiated at 190-191; observations use
`SceneEntityCfg("cube_2")` at 76/94/242). Consequence (READ/INFERRED — NOT RUN, needs Sim): the filter list resolves to
nothing, so `force_matrix_w` is empty or the sensor build fails, depending on the Lab version; either way the Q3
"contact forces" evidence path cannot work, and a hard failure would break every user of `Go2Arx5StackSceneCfg`, not
just the spike. This change is also **not listed** in REPORT §7 or `SHARED_CHANGES.md`.

Suggested fix: filter `["{ENV_REGEX_NS}/Cube_2"]` (the picked cube), or make the filter a parameter defaulting to the
pick entity; add a cfg test asserting every filter path starts with a scene key that exists.

### M1 — MED — `import os` placed above the module docstring
`policy/manipulation/go2_arx5_stack/env_cfg.py:1-3`. The string at lines 2-5 is no longer the module docstring
(`env_cfg.__doc__ is None`), so `help()`, Sphinx and any doc-based tooling lose the module description; the same file
is now also the first import before `from __future__`-style house ordering. Suggested fix: move `import os` after the
docstring (and before the other imports).

### M2 — MED — the Q4 kinematics/asset URDF path does not exist in a clean checkout
`docs/arena_spike/q4/q4_kin.py:38`, `docs/arena_spike/q4/q4_assets.py:32`, `docs/arena_spike/q3/tip_support.py:27` all
default to `data/assets/go2_arx5/go2_arx5.urdf`. The repo's own builder writes
`data/assets/go2_arx5/urdf/go2_arx5.urdf` (`scripts/build_go2_arx5_urdf.py:53`), which is where the file actually is
(MEASURED: `ls data/assets/go2_arx5/urdf/go2_arx5.urdf` exists; the flat path does not). The box gets it only because
`BOX_HANDOFF_Q4.md:34` tells the operator to copy it flat.

MEASURED effect: `pytest docs/arena_spike/q4/tests` → 16 failed / 2 errors / 248 passed / 19 skipped; 13 of the
failures are `FileNotFoundError: URDF not found: .../data/assets/go2_arx5/go2_arx5.urdf`, and the remaining 3 are the
missing `go2_arx5_padboxes.usd` build (also a gitignored asset). So `REPORT.md` §7's "tests pass (590, then 597)" is
not reproducible on the committed tree, and `q4_run._asset_check` (line 131) will return
`NOT SUPPORTED: URDF missing` for rung 1 unless the copy was done.
Suggested fix: default to `.../urdf/go2_arx5.urdf` with a fallback to the flat path (and to a `Q4_URDF` env var), so
the tests are self-locating; note it in the handoff.

### M3 — MED — the gate retry is unbounded in time, budget-blind, and untested
`docs/arena_spike/q4/q4_ladder_driver.py:442-447`.

* Up to **5** `gate()` calls, each `nvidia-smi` (timeout 180 s) + torch probe (timeout 300 s) → worst case ~40 min
  before a launch that will then fail anyway (`gate()` at 395-435). `check_gate` is invoked from `_gated_runner`
  (464-473) before **every** launch, so a persistently broken nvidia-smi costs that per launch.
* No budget check inside the retry loop (the budget abort only happens later), so the "2.5 h / 2.7 USD" cap can be
  overrun by gate time without the driver noticing until the next check.
* No test: `q4_fake_run.gate_for` (line 174-181) never produces `nvidia_smi_ok: False`, so no scenario exercises the
  loop (READ).

Suggested fix: cap the loop by wall clock (e.g. 90 s) and/or consult `self.budget`; add a fake scenario
`{"@gate": {"nvidia_smi_ok": False}}` with `monkeypatch`ed `time.sleep` to cover retry-then-fail.

### M4 — MED — REPORT §7 is not an accurate changelog of the shared-code delta
`docs/arena_spike/q4/REPORT.md:52-53`.

* It sends the reader to `SHARED_CHANGES.md` for `q3_contacts.py`, but that file has **no line** about
  `q3_contacts.py` (7 lines, none mentions it), and `DECISIONS.md` does not either (MEASURED by grep).
* It omits `policy/manipulation/go2_arx5_stack/env_cfg.py` entirely (contact sensor, friction env knobs, the
  `activate_contact_sensors` flag) — the file with H2/M1 in it.
* "Defaults byte-identical, tested" is true for `waypoints.py` (`test_ctrl_hold.py:105-131` compares against a
  pre-Q4 reference and passes), and I found no byte-identity test for the recorder's capture/flag defaults — the claim
  is broader than the evidence.
* The recorder bullet does not mention that its trace path is currently lossy (H1).

Suggested fix: add the missing `SHARED_CHANGES.md` lines (one per file, as the existing format does), add `env_cfg.py`,
and qualify the "tested" claim with the test name.

### M5 — MED — the float32 read-back tolerance (D3) was applied to 2 fields, not to the class of field
`docs/arena_spike/q3/q3_readback.py:26-33` (`_close`, 1e-6 relative) is used only for `contact_offset` / `rest_offset`
(lines 114-120, MEASURED; `test_driver_offset_tol.py` passes). The same function still compares with `==`:
`pad_friction` (95-99), `cube_friction` (108-112) and the gripper `drive_*` values (123-127).

Current specs happen to use exactly representable values (2.0, 10.0, 1e3, 100, 50), so nothing fails today; but a
future `cube_friction: 0.8` (the layout default) is not representable in float32 and will reproduce the D3 rejection
on a different key. Suggested fix: use `_close` for every requested float that round-trips through USD, and keep exact
comparison only for booleans/enums.

### L1 — LOW — `assert_physx` treats a truthy non-`True` flag as "no Newton"
`common/cerberus_compat/physics.py:94` — `getattr(sim_cfg, "use_newton_actuators", False) is not True`. MEASURED:
`use_newton_actuators=1` with no `physics` container returns `backend='implicit-physx', ok=True`. Use
`if backend is None and not getattr(sim_cfg, "use_newton_actuators", False):`.

### L2 — LOW — `assert_physx` has no tests, and `resolve=False` can report a container as a bad backend
`common/cerberus_compat/physics.py:75-111`; `test_physics.py` imports only `pin_physx`. Also, with `resolve=False` on
an unresolved preset container the "backend" is the container class name (`RoughPhysicsCfg`), so the error text
("physics backend is 'RoughPhysicsCfg', not PhysX") is misleading and the check cannot tell which preset it selects.
The one `resolve=False` call site is `scripts/arena_spike_go2.py:331` (post-build, where the container should already
be collapsed); if Arena ever leaves a container there, the spike dies with that message. Add the stub tests used above
and mention "container, unresolved" in the message.

### L3 — LOW — `pin_physx`'s `lab3` flag is a heuristic
`common/cerberus_compat/physics.py:26-45`: `lab3 = chosen is not None`, i.e. "the cfg happens to expose
`isaacsim_physx`/`physx`". A Lab 2 cfg that exposes `physics.physx` would be reported as `lab3: True` and would have
`physics.default` written to it. INFERRED. Rename the key to `preset_found` or key it off `use_newton_actuators`.

### L4 — LOW — the embodiment offset plumbing is inert but documented as if applied
`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:105-111` and `:549` thread
`TCP_TO_PAD_MID_OFFSET_XYZ_M` into the IK `body_offset` and the ee-frame target. That constant is `(0, 0, 0)`
(`common/cerberus_description/go2_arx5_spec.py:198`, asserted by `tests/test_usd_checks.py:115`), and the test comment
says "(0,0,0) until the frame convention is verified". The code comment ("command the pad mid-point so a grasp aimed
at an object's centre actually puts the pads on the object") reads as though it is active. It is wire-up only, so no
behavioural review is possible and no default changed (READ/MEASURED by constant value).
Note for the reviewer of the future change: `make_ee_frame_cfg` moving the offset also moves the *observed* eef pose
(so a policy trained on the old ee frame sees a shifted observation); that pairing is deliberate here but should be
called out when the measured `(-0.0636, 0, -0.0002)` is enabled (`docs/arena_mimic_check.md:731`,
`outputs/s17_status/q.md:1130`).

### L5 — LOW — the session script hardcodes `--no-stills`, making the driver's no-stills retry dead code
`docs/arena_spike/q4/q4_box_session.sh:190` always passes `--no-stills`. The H6 OOM relaunch
(`q4_ladder_driver.py:523-533`) can therefore never fire through this entry point, and every future session loses
stills even with VRAM to spare (the stills were the only visual evidence and the report notes there are none). Add a
`Q4_STILLS=1` pass-through instead of a hardcoded flag (or default it off via the driver's own flag for this box).

### L6 — LOW — a skipped video step reports `rc=0`
`docs/arena_spike/q4/q4_box_session.sh:245` sets `video_rc=0` when `Q4_SKIP_VIDEO=1`. MEASURED in
`evidence/box_results/session.log:51-52`: `video skipped (Q4_SKIP_VIDEO=1)` followed by `video step rc=0`, which a
reader (or the report) can mistake for a successful video. Use a distinct code (e.g. 200/`skipped`) and keep rc=0 for
"produced".

### L7 — LOW — `--cube_z_override` writes an identity quaternion in wxyz while the repo's convention is xyzw
`scripts/arena_mimic_go2_arx5.py:1226`: `[_pos[0], _pos[1], z, 1.0, 0.0, 0.0, 0.0]`. Under `quat.py` / `QUAT_CONVENTION`
(Lab ≥ 3 ⇒ xyzw) that is a 180° rotation about x, not identity. One of the two is wrong; both cannot be right. The
effect is small (the cube is symmetric and the extracted yaw is unchanged), which is why it survived. Use
`(0, 0, 0, 1)` if xyzw is the rule (or add a comment that the literal is wxyz on purpose).

### L8 — LOW — `BaseException` swallowing and an unclosed MP4 writer on the exceptional path
`scripts/arena_mimic_go2_arx5.py:1040` (`_make_capture_rig`), `1066` (`_AttemptVideo.add`), `1073` (`close`);
`1287` is the per-step render path. `except BaseException` catches `KeyboardInterrupt`/`SystemExit` as well as
rendering errors,
so Ctrl-C during capture is ignored; and if an exception escapes the attempt loop the writer is never closed (no
`finally`), leaving a truncated MP4 with no error recorded. Use `except Exception` for the "never fail an attempt"
paths and close the video in a `finally`.

### L9 — LOW — the trace-row test bypasses the code that had the bug
`common/cerberus_compat/tests/test_recorder_trace_row.py:49-59` builds `extra={"pad_cube_geometry": ...}` itself and
asserts the row contains it. It proves `_trace_row` merges a dict; it cannot catch H1, which happens in the per-step
assembly inside `_run_record`. Extract the per-step `extra` builder into a small function and call it from the test.

### L10 — LOW — `Q4_DRIVER_EXTRA` / `Q4_SKIP_VIDEO` are undocumented
They exist only at `q4_box_session.sh:190` / `:245` and in REPORT §7. Neither the script header (lines 1-17) nor
`BOX_HANDOFF_Q4.md` mentions them, and `${Q4_DRIVER_EXTRA:-}` is expanded unquoted, so embedded quotes break it.
Document both in the handoff and the script header (values, e.g. `Q4_DRIVER_EXTRA='--accept-config default'`).

### L11 — LOW — `pick_kind=arena` accepts any non-empty name
`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:296-297` only checks non-empty, so a typo becomes a scene
build failure after launches start. Consider a warning that the name is unverified, or resolve it through
`asset_registry` during `validate_options` when a registry is available.

---

## What I verified as sound (no action)

* `waypoints.py` Q4 additions (READ + MEASURED): `relative_ik_action` multiplies the limit by `1.0` on the default path
  (bit-identical), `_command_target` returns `wp.target` outside LIFT and when `settle_delay_s == 0`, and
  `test_ctrl_hold.py:115` compares against a pre-Q4 reference — 195 compat/embodiment/waypoint tests pass (4 skipped).
* The Q3 xyzw boundary itself: `arena_mimic_go2_arx5.py:1077-1088` (`QUAT_CONVENTION`, `quat_xyzw`) validates shape and
  finiteness; `_trace_row` labels `pad_q_xyzw` / `eef_quat_xyzw`; `_env_pose` renamed `root_quaternion_wxyz` →
  `root_quaternion_xyzw` (no code consumer of the old name — only archived JSON under `data/reports`).
  `scripts/check_isaac_quat_convention.py` remains the end-to-end probe of the version heuristic in `quat.py:47`.
* `q3_arena_run.py:113` / `:133` re-read `cfg.scene.__dict__` before each actuator rebuild — the "drive ×3 + arm ×3"
  loss is genuinely fixed (READ; the Q4 fake-apply test covers it).
* `make_pad_box_asset.py` geometry: inner face is `face_y` for both signs, `centre_y` grows away from the gripper
  centreline, `inner_face_y` recomputes to `face_y` (READ, algebra checked); the `--thickness-mm` default reproduces
  the 5 mm build. Minor doc note: `SHARED_CHANGES.md:1` says "G2 needs a 10 mm asset", but G2 is defined as 5 mm
  (`q4_specs.py:48`) and the acceptance ran 5 mm (`committed_config.json:16`) — the rationale sentence is wrong, not
  the code.
* `q3_contacts.py`: pairs/filters indexing is sensor-major with one sensor, so `j` → pad name is right; every failure
  is captured (consistent with the `available: false` rows in the evidence traces). Still NOT RUN against a live
  sensor, and it is the module REPORT §7 attributes to a nonexistent log line (M4).
* `q4_box_session.sh` skip path leaves `ladder_rc` as the exit code and still sweeps — small and correct.

## Method / commands run (all read-only)

```
git log --oneline pre-s17-merge..integration ; git diff/stat pre-s17-merge..integration -- <files>
git blame -L 1357,1374 -- scripts/arena_mimic_go2_arx5.py     # duplicate block → 2f8f5a4
grep -c '<key>' docs/arena_spike/q3/evidence/box_1204088/E4/trace.jsonl
python -m pytest -q common/cerberus_compat/tests common/cerberus_worlds/arena_assets/tests \
    policy/manipulation/go2_arx5_stack/tests            → 195 passed, 4 skipped
python -m pytest -q docs/arena_spike/q3/tests           → 92 passed, 5 skipped
python -m pytest -q docs/arena_spike/q4/tests           → 16 failed, 248 passed, 19 skipped, 2 errors
                                                          (13+2 = missing gitignored URDF at the flat path, 3 = missing padboxes.usd)
python - <<'PY' … assert_physx                    # 7 stub cases, table in question 2
```
NOT RUN: anything requiring Isaac Sim — the contact-sensor filter resolution (H2), the recorder under a real env
(H1's runtime effect), the gate retry against NVML (M3), and the `--cube_z_override` orientation (L7).

DONE
