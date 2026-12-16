"""Non-GPL observation-layout helpers for the JEPLO Lab 3.0 port (pure numpy).

This package is NOT derived from JEPLO (GPL-3.0): it only describes observation offsets,
column layouts and first-layer weight expansion. The GPL-derived plugin lives under
``policy/locomotion/plugins/jeplo_lab3/`` and may import this package; this package never
imports the plugin.
"""

from .layout_spec import (
    ARM_EXTRA_TERMS,
    BASE_PROPRIO_TERMS,
    PRIV_TERMS,
    ColumnLayout,
    ObservationLayout,
    arm_aware_layout,
    jeplo_v1_layout,
)
from .weight_expansion import (
    arm_aware_expansion_specs,
    expand_first_layer,
    first_layer_column_map,
    remap_state_dict_arrays,
)

__all__ = [
    "ARM_EXTRA_TERMS",
    "BASE_PROPRIO_TERMS",
    "PRIV_TERMS",
    "ColumnLayout",
    "ObservationLayout",
    "arm_aware_expansion_specs",
    "arm_aware_layout",
    "expand_first_layer",
    "first_layer_column_map",
    "jeplo_v1_layout",
    "remap_state_dict_arrays",
]
