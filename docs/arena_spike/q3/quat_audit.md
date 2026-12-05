# Quaternion audit (Track Q3 review item 2)

Scope: every hand-written quaternion read/write found in `common/`, `scripts/`, `planning/`, `policy/`,
`perception/`, `slam/`, `safety_filter/`, `plugins/`, the ROS2 nodes, the dataset/HDF5 path and LeRobot conversion,
the planner follower, `docs/arena_spike`. **Only the recorder was edited** (item 1). Everything else is listed for
review and untouched.

The repo's convention hub is `common/cerberus_compat/quat.py`: Cerberus-internal **wxyz**, Lab-native order detected
from the installed `isaaclab` version (>=3 → **xyzw**), with `from_isaac`/`to_isaac` conversions. On this stack
(isaaclab 17, Lab 3.0 line) Lab data is **xyzw**.

## Edited (recorder boundary only)

| file:line | what | before | after |
|---|---|---|---|
| `scripts/arena_mimic_go2_arx5.py:1099-1100` | trace fields for pad and eef quaternions | `pad_q_wxyz` / `eef_quat_wxyz` carrying xyzw values | `pad_q_xyzw` / `eef_quat_xyzw`, values passed through `quat_xyzw()` (validates 4 finite components) |
| `scripts/arena_mimic_go2_arx5.py:820` | env pose record | `root_quaternion_wxyz` | `root_quaternion_xyzw` |
| `scripts/arena_mimic_go2_arx5.py:591` | startup | silent | prints `[INFO] quaternion convention: xyzw (Isaac Lab 3.0 storage; …)` once |
| `scripts/tests/test_quat_convention.py` | new test | — | 90° about +z reads `(0, 0, 0.707, 0.707)` in xyzw; trace row emits no `*_wxyz` key; invalid quats raise |

## Correct by construction — no change

| file:line | convention | receives Lab-sourced data | why it is safe |
|---|---|---|---|
| `common/cerberus_compat/quat.py:41-87` | explicit, version-aware | central hub | conversions are the only place order changes |
| `common/cerberus_description/sensors/sensor_configs.py:32-33` | ROS wxyz → `to_isaac` | no (static sensor mounts) | conversion before use |
| `common/cerberus_description/identity.py:151,188,287` | wxyz | no (URDF/contract domain) | asset contract, not runtime math |
| `policy/manipulation/go2_arx5_stack/mimic_env.py:11,51-138` | Lab XYZW | yes | Lab `PoseUtils` only; documented at line 11 |
| `scripts/record_scripted_demos_go2_arx5.py:438-470` | Lab XYZW | yes | `isaaclab.utils.math` only; no field renaming |
| `planning/interfaces/conversions.py:54` + all ROS2 nodes | ROS xyzw | no (ROS messages) | `2*atan2(qz, qw)` and `Quaternion(x,y,z,w)` are ROS-correct |
| `docs/arena_spike/q3/q3_arena_driver.py`, `tip_support.py` | xyzw | yes (trace) | fixed today; accepts both old/new trace keys |

## For review — listed, NOT changed

| `common/cerberus_compat/contact_geometry.py:38-48` | **wxyz** (`Quat = w,x,y,z`; `_quat_rotate` unpacks w first) | **YES** — the recorder passes Lab 3.0 xyzw (`_eef_q`, `_pad_q`) | **real bug**: the axis decomposition (`along_finger_axis_m`, `across_m`, `vertical_m`) is mis-rotated on this stack; `pad_mid_w`/`cube_minus_pad_mid_m` are body-origin values and are unaffected. Q2's per-axis geometry numbers inherit the error. Not edited per instruction. |

| file:line | what it assumes | receives Lab-sourced data? | note |
|---|---|---|---|
| `scripts/host/penetration_audit.py:34,59` | `pose[3:7]` is xyzw | yes (sim poses) | consistent with Lab 3.0; no known-rotation test |
| `scripts/host/link_penetration_audit.py:37,44` | xyzw | yes | same |
| `scripts/render_data_panel.py:34,287` | xyzw | yes | same |
| `planning/eval/planner_vs_sim.py:21,57` | xyzw | yes | same |
| `scripts/host/clip_qa.py:669-690,773` | **wxyz** helpers on `quat_wxyz` fields | unknown (mcap/clip source) | verify the source's order before trusting angle checks |
| `scripts/host/streams_to_rosbag.py:102,118,207-209` | gt is **wxyz**, converts to ROS xyzw | simulator ground truth | the stream format is documented wxyz (`lidar_validity.py:156`) and was recorded on the old stack; if a stream is ever written on Lab 3.0 this conversion is wrong — add a format tag to the npz |
| `scripts/host/icp_odometry_npz.py:65,184`, `kiss_icp_npz.py:47,80`, `lidar_validity.py:156` | gt wxyz | old-stack streams | same caveat as above |
| `common/cerberus_eval/camera_rig.py:85-100` | **wxyz** `quat_multiply`/`quat_to_matrix` | camera rig configs, not Lab runtime | confirm no Lab quaternion reaches it |

## Searches that found nothing

No hand-written quaternion indexing in the LeRobot conversion (`docs/arena_spike/lerobot_check.py` is a checker and
does not reorder quaternions), the HDF5 writers (they store Lab tensors verbatim), or the planner follower
(`planning/local_planner/core/follower.py` uses yaw only, from `Pose2D`).

## Method

`grep` for `wxyz|xyzw`, `euler_xyz_from_quat|yaw_from_quat|quat_from_angle_axis|axis_angle_from_quat|quat_mul|
quat_inv`, `atan2` near yaw/quaternion terms, `Quaternion(`/`orientation=`, and `[..., 3:7]`/`[3:7]` indexing across
the directories above; every hit is in the tables. Sites are classified by *where their input comes from*, not by the
name of the field.
