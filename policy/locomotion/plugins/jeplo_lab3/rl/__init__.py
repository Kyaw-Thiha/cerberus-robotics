"""JEPLO concurrent teacher-student CTS training port for rsl-rl-lib 5.5.1 / Isaac Lab 3.0.

GPL-3.0 derived from JEPLO (third_party/jeplo/training/rsl_rl/rsl_rl, GPL-3.0 repository). Optional
plugin; the repository core never imports this package. Everything torch-facing is UNTESTED IN
SIMULATOR / UNTESTED WITHOUT TORCH on the CPU-only laptop.

This ``__init__`` imports no torch/rsl_rl modules so pure modules (e.g. ``checkpoint_io``) can be
imported and tested on CPU.
"""

__all__ = []
