# Quaternion audit (Track Q3 review item 2)

Scope: hand-written quaternion reads/writes and any code that *indexes* quaternion components, across `common/`,
`scripts/`, `planning/`, `policy/`, `perception/`, `slam/`, `safety_filter/`, `plugins/`, the ROS2 nodes, the
dataset/HDF5 path, LeRobot conversion, the planner follower, Mimic annotation and `docs/arena_spike/`.

**Only one site was edited this session: `common/cerberus_compat/contact_geometry.py` (BUG -> OK, review item 1).
Everything else is listed for review and untouched.** The convention hub is `common/cerberus_compat/quat.py`:
internal **wxyz**, Lab-native order detected from the installed `isaaclab` version (>=3 -> **xyzw**). On this stack
(Isaac Lab 3.0 line) Lab data is xyzw.

Status key: **OK** = the assumed order matches the source data (or the code is order-agnostic); **BUG** = it does
not; **UNKNOWN** = the source format was not verified in this session.

## A. Sites that read or write components (the ones that can be wrong)

| # | site | what it does | assumes | source of its data | status |
|---|---|---|---|---|---|
| 1 | `common/cerberus_compat/contact_geometry.py:38-71` | `pad_cube_geometry`: decomposes `cube - pad_mid` in the eef frame | **xyzw** (fixed this session; was wxyz) | recorder's `eef_quat_xyzw` / `pad_q_xyzw` (Lab 3.0) | **OK (was BUG)** |
| 2 | `common/cerberus_compat/quat.py:41-87` | `from_isaac` / `to_isaac`, version-aware wxyz<->xyzw | explicit | any | OK |
| 3 | `scripts/arena_mimic_go2_arx5.py:1062-1101` | trace writer: `quat_xyzw()` validation, `pad_q_xyzw` / `eef_quat_xyzw` | xyzw | Lab tensors | OK (fixed 2026-12-05; validated + labelled) |
| 4 | `scripts/arena_mimic_go2_arx5.py:815-821` | env pose record `root_quaternion_xyzw` | xyzw | Lab `root_quat_w` | OK (`quat_xyzw` validates) |
| 5 | `scripts/arena_mimic_go2_arx5.py:431-440` | `_yaw_from_quaternion`, `_compose_grasp_orientation` | order-agnostic (Lab math API) | Lab tensors | OK |
| 6 | `scripts/arena_mimic_go2_arx5.py:1099-1100,1179-1242` | recorder close/lift trace + grasp orientation | xyzw via Lab API | Lab tensors | OK |
| 7 | `docs/arena_spike/q3/q3_arena_driver.py` `_rot_axis_xyzw` | world direction of eef axes from a trace quat | xyzw | recorder trace | OK (renamed from `_wxyz` this session; recompute proves the values) |
| 8 | `docs/arena_spike/q3/tip_support.py` | lowest world point of the pad colliders | xyzw (accepts both trace key names) | recorder trace | OK |
| 9 | `scripts/record_scripted_demos_go2_arx5.py:438-470` | scripted grasp orientation | Lab XYZW via `isaaclab.utils.math` only | Lab tensors | OK (no field renaming) |
| 10 | `policy/manipulation/go2_arx5_stack/mimic_env.py:11-141` | Mimic pose/rotation transforms | Lab XYZW, `PoseUtils` only | Lab obs buffer | OK (documented at line 11) |
| 11 | `common/cerberus_description/sensors/sensor_configs.py:32-33` | static sensor mounts wxyz -> `to_isaac` | wxyz in, Lab out | config | OK |
| 12 | `common/cerberus_description/identity.py:151,188,287` | URDF/contract quaternions | wxyz | URDF/contract | OK |
| 13 | `planning/interfaces/conversions.py:34-54` | route rows <-> `Pose2D` yaw: `2*atan2(qz, qw)` | ROS xyzw | ROS messages/routes | OK |
| 14 | `slam/slam/ground_truth/ground_truth_node.py:28,39` | fills `Quaternion(**zip("xyzw", ...))` | field is named xyzw | upstream `orientation_xyzw` field | **UNKNOWN** — the producer was not traced; if it is an old-stack wxyz stream this is wrong |
| 15 | `scripts/host/streams_to_rosbag.py:102,118,207-209` | ground-truth stream -> ROS `Quaternion(x,y,z,w)` | **wxyz** in, ROS xyzw out | old-stack npz streams (format documented wxyz) | **UNKNOWN for new data** — correct for the recorded old-stack streams; any Lab 3.0 stream fed here would be wrong (add a format tag) |
| 16 | `scripts/host/icp_odometry_npz.py:65,184`, `kiss_icp_npz.py:47,80`, `lidar_validity.py:156` | read gt wxyz | wxyz | old-stack streams | **UNKNOWN for new data** — same caveat as #15 |
| 17 | `scripts/host/clip_qa.py:669-690,773` | wxyz helpers on `quat_wxyz` clip fields | wxyz | mcap/clip source | **UNKNOWN** — verify the clip source order before trusting the angle checks |
| 18 | `common/cerberus_eval/camera_rig.py:85-100` | `quat_multiply`, `quat_to_matrix`, `yaw_of` | wxyz, internally consistent | its own `quat_from_matrix` | OK (no Lab quaternion reaches it; it authors camera xforms) |
| 19 | `scripts/host/penetration_audit.py:34,59,101` | `yaw_from_quat_xyzw` | xyzw | sim poses | OK (matches Lab 3.0; no known-rotation test) |
| 20 | `scripts/host/link_penetration_audit.py:37,44` | xyzw | xyzw | sim poses | OK |
| 21 | `scripts/render_data_panel.py:34,287` | xyzw | xyzw | sim poses | OK |
| 22 | `planning/eval/planner_vs_sim.py:21,57` | `_yaw_from_quat_xyzw(pose[:,3:7])` | xyzw | sim poses | OK |
| 23 | `common/cerberus_compat/quat.py` consumers (`from_isaac`/`to_isaac`) | the only place order changes | explicit | — | OK |

## B. Areas named in the brief

* **ROS2 pose publishing** — the ROS messages are xyzw and the publishers build them from xyzw sources (#13, #15).
  `ground_truth_node.py` (#14) is the one place whose upstream field name is taken at face value: **UNKNOWN**.
* **Planner follower's yaw** — `planning/local_planner/core/follower.py` never touches a quaternion; it consumes
  `Pose2D.yaw` (`wrap_angle`/`atan2` on headings). **OK, and there is nothing to change.**
* **LeRobot and dataset conversion** — no hand-written quaternion indexing was found. `docs/arena_spike/lerobot_check.py`
  is a checker and does not reorder quaternions; the HDF5 writers (`scripts/record_scripted_demos_go2_arx5.py`,
  Lab's recorder manager) store Lab tensors verbatim. **OK / no site to edit.** The actual LeRobot packaging step is
  not in this tree (see C).
* **Mimic annotation** — `scripts/arena_mimic_go2_arx5.py annotate` and
  `policy/manipulation/go2_arx5_stack/mimic_env.py` go through `PoseUtils`/`isaaclab.utils.math` only (#10). **OK.**

## C. Was the audit exhaustive?

**No.** It is exhaustive over the directories listed above *for the patterns searched*, but three classes of code
were not searched or not verified:

1. **Not in this tree**: the LeRobot packaging/conversion pipeline (only a checker is here), the Isaac Lab installed
   packages themselves, `third_party/` (vendored, gitignored, includes the Arena and SLAM sources), and anything
   generated at runtime by the image.
2. **Not traced to their producer**: the ground-truth stream writers (#14, #15, #16) and the clip/mcap fields (#17).
   Their *current* order is a property of whatever wrote the file, and both an old wxyz stream and a Lab 3.0 xyzw
   stream exist in this project's history.
3. **Not covered by a known-rotation test**: #19-#22 assume xyzw and are consistent with the sources, but no unit
   test pins a 90-degree rotation for them (the audit is by inspection + source, like the contract they serve).

The one site with a proven wrong order was #1, and it is fixed with a known-rotation unit test
(`common/cerberus_compat/tests/test_contact_geometry.py::test_known_rotation_90_deg_about_z_reads_xyzw`: (0, 0, 0.7071,
0.7071) is +90 deg about z, so world +X is the eef -Y). The recomputed offsets are in `recompute.md` and
`evidence/recomputed_geometry.json`.

## D. Method

`grep` for `wxyz|xyzw`, `euler_xyz_from_quat|yaw_from_quat|quat_from_angle_axis|axis_angle_from_quat|quat_mul|quat_inv`,
`atan2` near yaw/quaternion terms, `Quaternion(`/`orientation=`, and `[..., 3:7]`/`[3:7]` indexing across the listed
directories; every hit is in table A. Sites are classified by *where their input comes from*, not by the name of the
field (the `*_wxyz` names in old traces were wrong).
