"""Arm LiDAR blocking analysis (INFERRED, CPU geometry only; never run in a simulator).

Pure-numpy ray-capsule estimate of how much of the 60x25 JEPLO Mid-360 spherical-slice depth image the
ARX5 arm can block across the reachable arm-pose set. Reuses the pure-numpy FK in
``policy/locomotion/tasks/arm_aware_v2/arm_kinematics.py`` and the pose sampler in
``policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py`` by loading them from file paths (so no
Isaac/Isaac Lab import is needed).

Not derived from JEPLO code (GPL-3.0): only the published ray-pattern angles are used.
"""
