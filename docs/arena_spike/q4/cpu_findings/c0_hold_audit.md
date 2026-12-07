# C0 — Hold audit: what the Arena pick actually commands during close and lift

**Verdict (MEASURED from code + trace): the plan's "during the close the hold is a zero command
(`env.step(hold)`)" is false for the real pipeline.** Between the first step of `close` and the last step of
`lift`, the recorder sends a *closed-loop relative-IK position servo* computed from
`target - eef` **every step**. The literal `hold` (zeros, gripper open) is used only *before* the attempt
loop starts. In E4 the arm therefore receives a **downward** command of up to 12.9 mm per control step
through the whole close, and still rises 21.3–26.0 mm.

Consequence for the ladder: `K0` (`hold="zero_delta"`) is **not** a reproduction of current behaviour; it is a
new, different control (a joint-space hold). `K1` (`closed_loop`, target fixed at the grasp pose) is the
closest to what already runs. See §6.

---

## 1. Which action the Arena recorder sends in each phase

File: `scripts/arena_mimic_go2_arx5.py` (the E4/Q3 entry point — `docs/arena_spike/q3/q3_arena_run.py:396`
imports this module and `:499-514` runs `rec.main(["record", ...])`).

The only two `env.step` call sites in an attempt are:

```python
1181	    hold = torch.zeros(1, emb.ACTION_DIM, device=env.device)
1182	    hold[:, -1] = 1.0  # gripper open
...
1190	    def run_attempt(index: int) -> dict:
1191	        obs = reset_env()
1192	        for _ in range(args.pre_settle_steps):  # let the object settle on the riser before planning
1193	            obs, *_ = env.step(hold)
...
1205	            for _ in range(15):  # let it settle at the new height before planning
1206	                obs, *_ = env.step(hold)
```

and the attempt loop itself:

```python
1239	        for step in range(1, args.max_episode_steps + 1):
1240	            pol = obs["policy"]
1241	            eef = tuple(pol["eef_pos"][0].tolist())
...
1248	            act = machine.step(eef, terminal_rot_error)
...
1252	            action = torch.tensor([act.as_list()], dtype=torch.float32, device=env.device)
1253	            obs, _, terminated, truncated, _ = env.step(action)
```

So:

| phase | env.step argument | where |
|---|---|---|
| pre-settle (before planning, 25 steps by default) | `hold` = zeros, gripper `+1` (open) | `arena_mimic_go2_arx5.py:1192-1193` |
| optional cube_z_override settle (15 steps) | `hold` | `:1205-1206` |
| `above_pick` | `machine.step(...)` → `relative_ik_action(target-eef, ...)` | `:1248-1253` |
| `descend_pick` | same | `:1248-1253` |
| `close` | same, **target = the grasp pose**, position part = `clip(grasp - eef)` | `:1248-1253` |
| `lift` | same, **target = grasp + hover_height** | `:1248-1253` |
| `above_place` … `retreat` | same | `:1248-1253` |

**There is no `env.step(hold)` anywhere between the first `close` step and the last `lift` step.** The only
zeros the machine ever returns are after `DONE`/`FAILED` (`waypoints.py:255-258, 271-274, 284-286`), and the
recorder breaks out of the loop on `machine.failed` (`:1249-1251`), so those are never applied mid-attempt.

MEASURED.

## 2. What `ScriptedPickPlace.step` and `relative_ik_action` send

File `policy/manipulation/go2_arx5_stack/waypoints.py`. The CLOSE waypoint (target = grasp, gripper −1,
advance after `close_pause_steps` regardless of position):

```python
192	            Waypoint(
193	                Phase.CLOSE,
194	                grasp,
195	                GRIPPER_ACTION_CLOSE,
196	                fine,
197	                hold_steps=c.close_pause_steps,
198	            ),
```

```python
260	        wp = self._plan[self._index]
261	        err = _sub(wp.target, eef)
262	        if wp.hold_steps > 0:
263	            arrived = self._phase_steps >= wp.hold_steps
...
288	        self._phase_steps += 1
289	        self.total_steps += 1
290	        pos_action, rot_action = relative_ik_action(err, rot, self.cfg)
291	        return ScriptedAction(pos_action, rot_action, wp.gripper, wp.phase)
```

```python
151	def relative_ik_action(
152	    err_pos: Vec3, err_rot: Vec3, cfg: PickPlaceConfig
153	) -> tuple[Vec3, Vec3]:
154	    """Clipped relative-IK position/rotation action for the given errors (target minus current)."""
155	    pos = clip_norm(_scale(err_pos, cfg.gain_pos), cfg.max_pos_action)
156	    rot = clip_norm(_scale(err_rot, cfg.gain_rot), cfg.max_rot_action)
157	    return pos, rot
```

`gain_pos = 1.0` (`:92`), and the clip is on the **command**, not on the action:

```python
119	    @property
120	    def max_pos_action(self) -> float:
121	        """Largest allowed |position action| (m); commanded step = ik_scale * action <= max_command_step_m."""
122	        return self.max_command_step_m / self.ik_scale
```

with `ik_scale = 0.5` (`:89`), `max_command_step_m = 0.015` (`:90`) → `max_pos_action = 0.030 m`.

**Components in CLOSE:** position action = `grasp - eef` (clipped to 30 mm), rotation action =
`clip(rot_err, 0.04/0.5 = 0.08 rad)`, gripper component = `-1.0` (`GRIPPER_ACTION_CLOSE`, `:27`).

### `ik_scale` really is 0.5 in the Q3 runs

* `policy/manipulation/go2_arx5_stack/layout.py:108`: `IK_ACTION_SCALE = 0.5`.
* `scripts/arena_mimic_go2_arx5.py:271`: `ik_scale=layout.IK_ACTION_SCALE` — the machine's own copy.
* `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:106`: the env's action term is built with
  `"scale": layout.IK_ACTION_SCALE`, and `:112-116` `{"command_type": "pose", "use_relative_mode": True,
  "ik_method": "dls"}`.
* The recorder imports **this** module: `scripts/arena_mimic_go2_arx5.py:76`
  `from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb`. The other file in the tree,
  `docs/arena_spike/go2_arx5_arena_embodiment.py`, defaults to `ik_scale: float = 1.0` (`:153`) and is **not**
  imported by the recorder or by `q3_arena_run.py`; it is not on the E4 path.
  `common/cerberus_worlds/arena_assets/tests/test_go2_arx5_embodiment.py:39` pins `scale == 0.5`.

MEASURED.

### Effective commanded delta

The DiffIK action term multiplies the raw action by the scale before the controller sees it, so the commanded
pose delta per control step is `0.5 * action`:

* 24 mm of position error → action 24 mm (below the 30 mm clip) → **12.0 mm commanded per control step**;
* at the E4 end-of-close error of 25.7 mm → **12.85 mm per step, pointing down**;
* as a continuous rate: `0.5/0.05 s = 10 s⁻¹`, i.e. a first-order position loop with a 0.1 s time constant if
  the arm could track it.

MEASURED (arithmetic on the three quoted lines).

## 3. Lab 3.0's relative mode: each command re-anchors on the current pose

Source tree `/home/kevin/cerberus-q-scratch/lab/source` (tag `v3.0.0`, commit `e3f7d9ff…`, per CONTRACT §4).

`isaaclab/isaaclab/controllers/differential_ik.py` — `set_command`, relative pose mode:

```python
162	            if self.cfg.use_relative_mode:
...
167	                self.ee_pos_des[:], self.ee_quat_des[:] = apply_delta_pose(ee_pos, ee_quat, self._command)
```

and for position-only relative mode:

```python
153	            if self.cfg.use_relative_mode:
...
156	                self.ee_pos_des[:] = ee_pos + self._command
```

(The coordinator's "about line 156" is confirmed; our term uses the `pose_rel` branch at `:167`, which is the
same `current + delta` construction inside `apply_delta_pose`.)

`compute` then solves for the joint delta from `ee_pos_des - ee_pos` and adds it to **the current joint
positions**:

```python
207	        if "position" in self.cfg.command_type:
208	            task_jacobian = jacobian[:, 0:3]
209	            task_error = self.ee_pos_des - ee_pos
...
213	        delta_joint_pos = self._compute_delta_joint_pos(delta_pose=task_error, jacobian=task_jacobian)
...
217	        return joint_pos + delta_joint_pos
```

The action term feeds it the **current** pose and **current** joint positions every step
(`isaaclab/isaaclab/envs/mdp/actions/task_space_actions.py`):

```python
195	    def process_actions(self, actions: torch.Tensor):
...
198	        self._processed_actions[:] = self.raw_actions * self._scale + self._offset
...
204	        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()
205	        # set command into controller
206	        self._ik_controller.set_command(self._processed_actions, ee_pos_curr, ee_quat_curr)
208	    def apply_actions(self):
209	        # obtain quantities from simulation
210	        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()
211	        joint_pos = self._asset.data.joint_pos.torch[:, self._joint_ids]
...
220	        joint_pos_des = self._ik_controller.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos)
...
223	        self._asset.set_joint_position_target_index(target=joint_pos_des, joint_ids=self._joint_ids)
```

MEASURED.

What that means operationally:

* **Zero command** → `ee_pos_des = ee_pos` → task error 0 → `delta_joint_pos = 0` → the joint position
  targets are **the current joint positions**. That is a *joint-space hold*, with the arm's PD stiffness
  resisting any push. It is not "no command" and it is not a pose hold.
* **Constant command c** → every step the desired pose is `current + 0.5*c`, so the pose error decays
  geometrically at 0.5 per step *while the arm tracks*; the loop is a proportional position servo whose gain
  is the action scale (0.5/step), not a feed-forward offset.

## 4. E4's close: servo or zero-hold?

Artefacts: `~/cerberus-results/q3_e/E4/trace.jsonl` (783 rows, 3 attempts), `…/summary.json`,
`…/launch cmd` inside `summary.json["summary"]["launch"]["cmd"]`.

Grasp target z: `pick_pos = [pick[0], pick[1], pick[2] + args.pick_center_dz]`
(`arena_mimic_go2_arx5.py:1212`), then `grasp = _up(pick_pos, c.grasp_z_offset)` (`waypoints.py:184`). Defaults
are `0.0` for both (`arena_mimic_go2_arx5.py:147-148`), and the E4 launch command carries **neither**
`--grasp_z_offset` nor `--pick_center_dz` (`q3_arena_run.py:506-507` appends the first only if given; it never
passes the second). The logged `pick_z` is 0.324 in every row, so **target z = 0.3240 m**.

From the trace (`phase == "close"`, 40 rows = 2.0 s at 20 Hz; `eef_z` is the TCP z in metres):

| attempt | eef_z at close start | eef_z at close end | rise during close | `target − eef_z` at end | commanded Δz at end |
|---|---|---|---|---|---|
| 0 | 0.3260 | 0.3497 | **+23.7 mm** | −25.7 mm | **−12.85 mm/step (down)** |
| 1 | 0.3264 | 0.3524 | **+26.0 mm** | −28.4 mm | **−14.20 mm/step (down)** |
| 2 | 0.3263 | 0.3476 | **+21.3 mm** | −23.6 mm | **−11.80 mm/step (down)** |

(`eef_z` and `pick_z` are trace fields; the rises agree with `summary.json` `eef_rise_mm` = [23.7, 26.0, 21.3].)

The sign is the point: **the planned target is below the hand for the whole close, the command is downward by up
to 14 mm per step, and the hand rises.** E4's close was therefore a **closed-loop servo against
`target − eef`, pushing down**, not a zero-command hold. The x/y components are not recoverable from the trace
(`eef_x/eef_y` are not logged; only `pick_xy`), so the quoted deltas are the z components.

MEASURED.

## 5. Conclusion

**MEASURED:** the as-run behaviour of the Arena pick in `close` and `lift` is a relative-IK **position servo**
with commanded gain `ik_scale = 0.5` per control step at 20 Hz (0.05 s), re-anchored on the current pose every
step, with the position action clipped to a 15 mm commanded step. Zero commands (the `hold` tensor) are applied
only to the pre-settle steps before planning. The plan's "the arm uses a zero command during the close" is wrong
for this pipeline.

**INFERRED (control reasoning, no new measurement):** a zero command in this action space is a joint-space
hold, so it would *still* be stiff — the difference from as-run is *which* quantity is servoed (joint angles
vs. the planned Cartesian grasp pose), not "servo vs. no servo". For a perfectly tracking arm the as-run loop
closes a 26 mm pose error in ≈3 steps; the fact that the error instead *grows* to 26 mm while the command is
downward means the contact force is holding the arm off its commanded pose. In quasi-static terms the residual
error is the arm's Cartesian compliance, `e_ss = F / K_c` (derivation: the outer loop drives the *commanded*
pose to the target, so at equilibrium the commanded pose equals the target and the measured TCP hangs below it
by the deflection caused by the contact force; the outer gain sets the approach rate — 0.5/step = 10 s⁻¹ — not
the steady-state error of a constant-force load). Sanity check with the logged
`arm_joint_tracking_err_rad` (max 0.0378–0.0408 rad over the close) and the joint stiffness 50–80 N·m/rad
(`common/cerberus_description/go2_arx5_spec.py:153-159`): each joint carries of order
`50 N·m/rad × 0.04 rad ≈ 2 N·m`; at a 0.2–0.3 m lever that is a Cartesian push of order 7–10 N, i.e.
`K_c ≈ 10 N / 0.026 m ≈ 380 N/m`. Order-of-magnitude only — `K_c` was not measured and the per-joint load
sharing is not known.

**What this means for K0/K1/K2/K3 (PLAN §4, Rung 2):**

| variant | PLAN's intent | what it actually is, given this audit |
|---|---|---|
| `K0` zero-delta hold | "the current behaviour, the control" | **Not** the current behaviour. It is a joint-space hold (targets = current joint angles) — a *stiffer* arm in the face of a push, and a different servo target. If K0 differs from E4 it does not mean "the hold was the bug"; it means a joint hold behaves differently from a pose servo. |
| `K1` closed-loop hold | "the fix" | This **is** what already runs (target = a fixed pose, `target − eef`, gain from the action scale). Expect K1 ≈ K0-as-run, i.e. it will **not** fix the rise. If PLAN's branch "K1 rise under 5 mm" is read literally, K1 should be treated as a **reproduction of E4**, not a candidate fix. |
| `K2` closed-loop + arm gains ×3 | new | Genuinely different (stiffer pose servo). Worth running. |
| `K3` zero-delta + arm gains ×3 | "what E3 was meant to be" | Different twice over (joint hold instead of pose servo). Only interpretable as an A/B against K1, not against E4. |

No edit to PLAN.md (per brief).

---

### Reproduce

```bash
# labels: which lines are quoted above
sed -n '1181,1182p;1190,1206p;1236,1253p' scripts/arena_mimic_go2_arx5.py
sed -n '89,92p;119,126p;151,157p;184p;192,198p;260,291p' policy/manipulation/go2_arx5_stack/waypoints.py
sed -n '153,167p;207,217p' /home/kevin/cerberus-q-scratch/lab/source/isaaclab/isaaclab/controllers/differential_ik.py
sed -n '195,223p' /home/kevin/cerberus-q-scratch/lab/source/isaaclab/isaaclab/envs/mdp/actions/task_space_actions.py
python3 docs/arena_spike/q4/analysis/e4_close_rise.py    # the table in §4
```
