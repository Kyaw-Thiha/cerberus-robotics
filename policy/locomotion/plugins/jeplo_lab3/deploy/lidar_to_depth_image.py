"""JEPLO's 25 x 60 spherical depth image in pure numpy (port of ``SphericalDepthGenerator``).

Sources (third_party/jeplo/training/go2_parkour/go2_parkour/sensor/spherical_depth_generator.py, GPL-3.0, local
checkout; grid parameters read from the training cfg ``go2_loco_env_cfg.py:231-251``):

* projection into spherical bins: lines 195-233 (r = norm + 1e-6, valid r > 0.1 and finite, theta = asin(z/r),
  phi = atan2(y,x), bin = round((angle - low) / res), scatter-min with initial value ``max_distance`` = 2.0 m);
* per-frame processing: lines 291-316 (Gaussian noise std 0.005 m, clamp(0, 2.0) / 2.0, bottom-row exponential
  dropout: last 5 % of rows, row 23 drops with 0.5 and row 24 with 1.0, dropped pixels = 1.0);
* temporal accumulation: lines 47-60, 126-137 (ring buffer of 10 processed frames, min over the buffer published
  every 5 env steps).

Handling of no-hit / multiple hits is the generator's: unfilled bins stay at ``max_distance`` and therefore
normalise to 1.0; several hits in one bin keep the minimum range. Training-only shape/Perlin occlusions
(``spherical_depth_generator.py:139-177``) are NOT applied: the released deployment node has none.

The Lab side helper expects Isaac Lab 3.0 conventions: quaternions are XYZW and ``ray_hits_w`` are world-frame
points. The Lab functions are **UNTESTED IN SIMULATOR** on this laptop (no Isaac Lab installed); the numpy
projection/accumulation functions are CPU-tested.
"""

from __future__ import annotations

import math

import numpy as np

from .quat import quat_rotate_inverse_xyzw

V, H = 25, 60
VERTICAL_FOV_DEG = (-4.5, 45.5)
HORIZONTAL_FOV_DEG = (-60.0, 60.0)
MAX_DISTANCE_M = 2.0
MIN_RANGE_M = 0.1
RANGE_EPS_M = 1e-6
NOISE_STD_M = 0.005
BOTTOM_DROPOUT_FRACTION = 0.05
NUM_STACKED = 10
UPDATE_FREQ = 5


def _angle_grid(vertical_fov_deg, horizontal_fov_deg, vertical_num_rays, horizontal_num_rays):
    """(low, res) for theta and phi, written as the generator does (lines 80-85): res = (rad(hi)-rad(lo))/N."""
    theta_low = math.radians(float(vertical_fov_deg[0]))
    theta_high = math.radians(float(vertical_fov_deg[1]))
    phi_low = math.radians(float(horizontal_fov_deg[0]))
    phi_high = math.radians(float(horizontal_fov_deg[1]))
    theta_res = (theta_high - theta_low) / int(vertical_num_rays)
    phi_res = (phi_high - phi_low) / int(horizontal_num_rays)
    return theta_low, theta_res, phi_low, phi_res


def project_to_spherical_grid(
    points_sensor,
    *,
    vertical_fov_deg=VERTICAL_FOV_DEG,
    horizontal_fov_deg=HORIZONTAL_FOV_DEG,
    vertical_num_rays: int = V,
    horizontal_num_rays: int = H,
    max_distance_m: float = MAX_DISTANCE_M,
    min_range_m: float = MIN_RANGE_M,
) -> np.ndarray:
    """Project sensor-frame hit points (..., 3) into the generator's (V, H) range grid, in metres.

    Copies ``SphericalDepthGenerator._project_to_spherical_grid`` (lines 195-233): ``r = norm + 1e-6``, valid is
    finite and ``r > min_range_m``, ``theta = asin(clip(z/r, -1, 1))``, ``phi = atan2(y, x)``, bin index
    ``rint((angle - low)/res)`` (round-half-to-even, same as ``torch.round``), out-of-FOV bins are discarded, and
    the minimum range wins per bin against an initial grid value of ``max_distance_m``. Unfilled bins stay at
    ``max_distance_m``.
    """
    pts = np.asarray(points_sensor, dtype=np.float64).reshape(-1, 3)
    vn, hn = int(vertical_num_rays), int(horizontal_num_rays)
    grid = np.full((vn, hn), float(max_distance_m), dtype=np.float64)
    if pts.size == 0:
        return grid
    theta_low, theta_res, phi_low, phi_res = _angle_grid(
        vertical_fov_deg, horizontal_fov_deg, vn, hn
    )
    r = np.linalg.norm(pts, axis=1) + RANGE_EPS_M
    valid = np.isfinite(r) & (r > float(min_range_m))
    if not valid.any():
        return grid
    p = pts[valid]
    rr = r[valid]
    theta = np.arcsin(np.clip(p[:, 2] / rr, -1.0, 1.0))
    phi = np.arctan2(p[:, 1], p[:, 0])
    ti = np.rint((theta - theta_low) / theta_res).astype(np.int64)
    pi = np.rint((phi - phi_low) / phi_res).astype(np.int64)
    ok = (ti >= 0) & (ti < vn) & (pi >= 0) & (pi < hn)
    if ok.any():
        np.minimum.at(grid, (ti[ok], pi[ok]), rr[ok])
    return grid


def process_scan(
    scan_metres,
    *,
    rng: np.random.Generator | None = None,
    noise_std_m: float = NOISE_STD_M,
    max_distance_m: float = MAX_DISTANCE_M,
    bottom_dropout_fraction: float = BOTTOM_DROPOUT_FRACTION,
) -> np.ndarray:
    """Generator ``_process_scan`` (lines 291-316): noise, clamp + normalise, bottom-row dropout.

    Input ``(V, H)`` range grid in metres; returns ``float32`` normalised to [0, 1]. Order matters: Gaussian noise
    is added BEFORE the clamp/divide, then bottom rows are overwritten with 1.0 according to an exponential
    per-row dropout probability, exactly as the training code does.
    """
    rng = np.random.default_rng() if rng is None else rng
    scan = np.asarray(scan_metres, dtype=np.float64)
    if scan.ndim < 2:
        raise ValueError(f"scan must be at least 2-D (V, H), got shape {scan.shape}")
    scan = scan + rng.normal(0.0, float(noise_std_m), size=scan.shape)
    scan = np.clip(scan, 0.0, float(max_distance_m)) / float(max_distance_m)

    v_rows = scan.shape[-2]
    dropout_start_row = int(v_rows * (1.0 - float(bottom_dropout_fraction)))
    num_dropout_rows = v_rows - dropout_start_row
    if num_dropout_rows > 0:
        t = np.arange(num_dropout_rows, dtype=np.float64) / max(num_dropout_rows - 1, 1)
        dropout_prob = 0.5 * np.exp(math.log(2.0) * t)
        full_prob = np.zeros(v_rows, dtype=np.float64)
        full_prob[dropout_start_row:] = dropout_prob
        dropout_mask = rng.random(scan.shape) < full_prob.reshape(
            (-1, 1) if scan.ndim == 2 else (1, -1, 1)
        )
        scan = np.where(dropout_mask, 1.0, scan)
    return scan.astype(np.float32)


def points_in_sensor_frame_xyzw(hit_pos_w, sensor_pos_w, sensor_quat_xyzw) -> np.ndarray:
    """World hits -> sensor frame using Isaac Lab 3.0 XYZW quaternions (``quat_apply_inverse``).

    **UNTESTED IN SIMULATOR** (pure arithmetic; the convention is Lab 3.0's, ``ray_caster_cfg.py``).
    """
    hits = np.asarray(hit_pos_w, dtype=np.float64)
    origin = np.asarray(sensor_pos_w, dtype=np.float64).reshape(3)
    q = np.asarray(sensor_quat_xyzw, dtype=np.float64).reshape(4)
    return quat_rotate_inverse_xyzw(q, hits - origin)


def ranges_from_raycaster_hits(hit_pos_w, sensor_pos_w, sensor_quat_xyzw) -> np.ndarray:
    """Ranges (metres) from Lab 3.0 raycaster world hit points to the sensor origin.

    ``sensor_quat_xyzw`` is Isaac Lab 3.0 XYZW. The range is rotation-invariant, so the quaternion is used (and
    validated to have 4 components) but the order only matters for the spherical binning in
    :func:`project_hits_to_depth_image` / :func:`points_in_sensor_frame_xyzw`. Non-finite hits (a raycaster miss)
    are preserved as non-finite and become ``max_distance`` in the depth image. **UNTESTED IN SIMULATOR**.
    """
    q = np.asarray(sensor_quat_xyzw, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError(f"sensor_quat_xyzw must have 4 components, got {q.size}")
    local = points_in_sensor_frame_xyzw(hit_pos_w, sensor_pos_w, q)
    return np.linalg.norm(local, axis=-1)


def points_from_ranges_and_directions(ranges_sensor, directions_sensor) -> np.ndarray:
    """Sensor-frame points ``range * unit(direction)`` from ranges and ray directions in the sensor frame.

    Non-finite / zero-length directions give non-finite points, which the projection drops as no-hit.
    """
    r = np.asarray(ranges_sensor, dtype=np.float64)
    d = np.asarray(directions_sensor, dtype=np.float64)
    norms = np.linalg.norm(d, axis=-1, keepdims=True)
    safe = np.divide(d, norms, out=np.full_like(d, np.nan), where=norms > 0.0)
    return safe * r[..., None]


def project_hits_to_depth_image(
    hit_pos_w,
    sensor_pos_w,
    sensor_quat_xyzw,
    *,
    rng: np.random.Generator | None = None,
    apply_noise: bool = True,
    vertical_fov_deg=VERTICAL_FOV_DEG,
    horizontal_fov_deg=HORIZONTAL_FOV_DEG,
) -> np.ndarray:
    """One complete frame: world hits + Lab 3.0 sensor pose -> normalised (V, H) depth image (float32).

    **UNTESTED IN SIMULATOR** (the pose conversion is Lab 3.0's; the arithmetic is CPU-tested).
    """
    local = points_in_sensor_frame_xyzw(hit_pos_w, sensor_pos_w, sensor_quat_xyzw)
    grid = project_to_spherical_grid(
        local, vertical_fov_deg=vertical_fov_deg, horizontal_fov_deg=horizontal_fov_deg
    )
    return process_scan(grid, rng=rng, noise_std_m=NOISE_STD_M if apply_noise else 0.0)


class SphericalDepthAccumulator:
    """Training-faithful temporal accumulator (``SphericalDepthGenerator.update`` / ``get_depth_image``).

    Each call to :meth:`update` projects and processes ONE sensor frame (``step_counter`` is the env/control step
    index, passed exactly as the training generator receives ``self.common_step_counter``), pushes it into a
    ``num_stacked``(=10)-frame ring buffer, and when ``step_counter % update_freq == 0`` publishes the per-bin
    minimum over the ring (10 Hz at 50 Hz control). Training-only random occlusions are not added.
    """

    def __init__(
        self,
        *,
        vertical_fov_deg=VERTICAL_FOV_DEG,
        horizontal_fov_deg=HORIZONTAL_FOV_DEG,
        vertical_num_rays: int = V,
        horizontal_num_rays: int = H,
        max_distance_m: float = MAX_DISTANCE_M,
        noise_std_m: float = NOISE_STD_M,
        bottom_dropout_fraction: float = BOTTOM_DROPOUT_FRACTION,
        num_stacked: int = NUM_STACKED,
        update_freq: int = UPDATE_FREQ,
        seed: int | None = None,
    ) -> None:
        self.vertical_fov_deg = vertical_fov_deg
        self.horizontal_fov_deg = horizontal_fov_deg
        self.vertical_num_rays = int(vertical_num_rays)
        self.horizontal_num_rays = int(horizontal_num_rays)
        self.max_distance_m = float(max_distance_m)
        self.noise_std_m = float(noise_std_m)
        self.bottom_dropout_fraction = float(bottom_dropout_fraction)
        self.num_stacked = int(num_stacked)
        self.update_freq = int(update_freq)
        self._rng = np.random.default_rng(seed)
        self.hist_scans = np.ones(
            (self.num_stacked, self.vertical_num_rays, self.horizontal_num_rays), dtype=np.float64
        )
        self._aggregated = np.ones(
            (self.vertical_num_rays, self.horizontal_num_rays), dtype=np.float32
        )

    def reset(self) -> None:
        self.hist_scans = np.ones_like(self.hist_scans)
        self._aggregated = np.ones_like(self._aggregated)

    @property
    def depth_image(self) -> np.ndarray:
        """Latest published normalised image, (V, H) float32 in [0, 1]."""
        return self._aggregated.copy()

    def update_grid(self, grid_metres, step_counter: int) -> np.ndarray | None:
        """Push one already-shaped ``(V, H)`` range grid in metres (e.g. ray-order ranges)."""
        grid = np.asarray(grid_metres, dtype=np.float64)
        if grid.shape != (self.vertical_num_rays, self.horizontal_num_rays):
            raise ValueError(
                f"range grid must be ({self.vertical_num_rays}, {self.horizontal_num_rays}), "
                f"got {grid.shape}"
            )
        scan = process_scan(
            grid,
            rng=self._rng,
            noise_std_m=self.noise_std_m,
            max_distance_m=self.max_distance_m,
            bottom_dropout_fraction=self.bottom_dropout_fraction,
        )
        self.hist_scans = np.concatenate([self.hist_scans[1:], scan[None].astype(np.float64)], axis=0)
        if int(step_counter) % self.update_freq == 0:
            self._aggregated = np.min(self.hist_scans, axis=0).astype(np.float32)
            return self.depth_image
        return None

    def update(self, points_sensor, step_counter: int) -> np.ndarray | None:
        """Push one sensor-frame point set; publish (return the image) on ``step_counter % update_freq == 0``."""
        grid = project_to_spherical_grid(
            points_sensor,
            vertical_fov_deg=self.vertical_fov_deg,
            horizontal_fov_deg=self.horizontal_fov_deg,
            vertical_num_rays=self.vertical_num_rays,
            horizontal_num_rays=self.horizontal_num_rays,
            max_distance_m=self.max_distance_m,
        )
        return self.update_grid(grid, step_counter)

    def update_hits(
        self, hit_pos_w, sensor_pos_w, sensor_quat_xyzw, step_counter: int
    ) -> np.ndarray | None:
        """Lab 3.0 raycaster hits version of :meth:`update` (XYZW pose). **UNTESTED IN SIMULATOR**."""
        local = points_in_sensor_frame_xyzw(hit_pos_w, sensor_pos_w, sensor_quat_xyzw)
        return self.update(local, step_counter)


__all__ = [
    "BOTTOM_DROPOUT_FRACTION",
    "HORIZONTAL_FOV_DEG",
    "MAX_DISTANCE_M",
    "MIN_RANGE_M",
    "NOISE_STD_M",
    "NUM_STACKED",
    "RANGE_EPS_M",
    "UPDATE_FREQ",
    "VERTICAL_FOV_DEG",
    "H",
    "SphericalDepthAccumulator",
    "V",
    "points_from_ranges_and_directions",
    "points_in_sensor_frame_xyzw",
    "process_scan",
    "project_hits_to_depth_image",
    "project_to_spherical_grid",
    "ranges_from_raycaster_hits",
]
