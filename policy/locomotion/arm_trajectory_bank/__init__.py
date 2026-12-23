"""Arm trajectory bank: deterministic NPZ + manifest builder and loader."""

from .bank import (
    BANK_FILE,
    FORMAT_VERSION,
    JOINT_NAMES,
    MANIFEST_FILE,
    BankError,
    Trajectory,
    load_bank,
    load_manifest,
    speed_stats,
    trajectory_split,
)

__all__ = [
    "BANK_FILE",
    "FORMAT_VERSION",
    "JOINT_NAMES",
    "MANIFEST_FILE",
    "BankError",
    "Trajectory",
    "load_bank",
    "load_manifest",
    "speed_stats",
    "trajectory_split",
]
