"""Job Q3 (2): can the ARX5 TCP reach the commanded grasp height with the gripper pointing straight down?

Pure numpy forward kinematics from the X5 URDF joint origins and axes, with the soft limits the sim reports
(`soft_limits_rad` in the attempt diagnostics) and the arm base at Go2 hip height + the 0.07 m mount.
No simulator. Prints the minimum reachable TCP z at a given horizontal distance from the arm base, for the
unconstrained tool and for the tool pointing straight down (-90 deg tool pitch), and compares it with the
commanded grasp height.

Earlier run, 2026-12-02: at r = 0.38 m (the cube at the pick), tool down, min reachable world z = -0.116 m;
the commanded height was 0.255 m. Margin 0.37 m, so a kinematic limit is NOT what stops the descent.
"""
import math

import numpy as np

ARM_BASE_Z = 0.3333 + 0.07  # go2_standing_height(0.8) + GO2_ARX5_MOUNT_XYZ[2]
# per-joint: offset in the arm's x/z plane, and the sign of the joint axis about +Y
CHAIN = [((0.02, 0.04), +1), ((-0.264, 0.0), -1), ((0.245, 0.056), -1)]
WRIST_XY = (0.06775 + 0.02895, 0.0)  # joint5 + joint6 translations (their z components cancel)
EEF_X = 0.145
LIMITS = ((0.157, 2.983), (0.157, 2.983), (-1.4137, 1.4137))  # sim soft limits, joint2..4


def _add(px, pz, dx, dz, th):
    return px + np.cos(th) * dx - np.sin(th) * dz, pz + np.sin(th) * dx + np.cos(th) * dz


def sweep(r: float, tool_pitch_rad: float | None, tol: float = 0.02) -> float:
    """Lowest reachable TCP z (arm-base frame) at horizontal distance `r`, tool pitch constrained if given."""
    q3 = np.linspace(*LIMITS[1], 700)[None, :, None]
    q4 = np.linspace(*LIMITS[2], 400)[None, None, :]
    best = math.inf
    for q2v in np.linspace(*LIMITS[0], 200):
        q2 = np.full((700, 400), q2v)
        px = np.zeros((700, 400))
        pz = np.full((700, 400), 0.0605)
        th = q2.copy()
        px, pz = _add(px, pz, *CHAIN[0][0], th)
        px, pz = _add(px, pz, *CHAIN[1][0], th)
        th = th - q3[0]
        px, pz = _add(px, pz, *CHAIN[2][0], th)
        th = th - q4[0]
        px, pz = _add(px, pz, *WRIST_XY, th)
        px, pz = _add(px, pz, EEF_X, 0.0, th)
        mask = np.abs(px - r) < tol
        if tool_pitch_rad is not None:
            mask = mask & (np.abs(th - tool_pitch_rad) < math.radians(5.0))
        if mask.any():
            best = min(best, float(np.min(np.where(mask, pz, np.inf))))
    return best


if __name__ == "__main__":
    for r in (0.25, 0.38, 0.42):
        free = ARM_BASE_Z + sweep(r, None)
        down = ARM_BASE_Z + sweep(r, -math.pi / 2)
        print(f"r={r:.2f} m  free tool min z {free:+.4f} m   tool down min z {down:+.4f} m")
    print(f"commanded grasp height for dz=-0.069: {0.324 - 0.069:.3f} m")
