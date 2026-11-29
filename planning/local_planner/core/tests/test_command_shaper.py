"""Command shaper: property tests (seeded random streams) and explicit cases for every capability config."""

import itertools

import numpy as np
import pytest

from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.types import Cmd
from planning.local_planner.core.command_shaper import CommandShaper

NAMES = ["jeplo", "jeplo_adapted", "jeplo_slow", "ppo"]
DT = 0.02


def run(shaper, raws, t0=0.0):
    return [shaper.shape(r, t0 + i * DT) for i, r in enumerate(raws)]


def random_stream(rng, caps, n=4000):
    out = []
    vx = vy = wz = 0.0
    for _ in range(n):
        if rng.random() < 0.05:
            vx = float(rng.choice([0.0, rng.uniform(-1.4, 1.4), rng.uniform(-0.3, 0.3)]))
            vy = float(rng.choice([0.0, rng.uniform(-0.6, 0.6)]))
            wz = float(rng.uniform(-3.5, 3.5))
        out.append(Cmd(vx + rng.normal(0, 0.02), vy, wz))
    return out


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", range(5))
def test_never_outputs_a_value_in_the_gap_and_respects_limits(name, seed):
    caps = load_capabilities(name)
    sh = CommandShaper(caps, dwell_s=0.3)
    rng = np.random.default_rng(seed)
    for t, c in enumerate(run(sh, random_stream(rng, caps))):
        for v in (c.vx, c.vy):
            assert v == 0.0 or abs(v) >= caps.min_nonzero_speed - 1e-12
        assert abs(c.vx) <= caps.max_vx + 1e-12 and abs(c.vy) <= caps.max_vy + 1e-12
        if c.vx < 0:
            assert caps.backward_allowed and caps.backward_range[0] - 1e-12 <= c.vx <= caps.backward_range[1] + 1e-12
        lim = caps.yaw_rate_drive_max if (c.vx or c.vy) else (caps.yaw_rate_inplace_max if caps.inplace_rotation_allowed else 0.0)
        assert abs(c.wz) <= lim + 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_hard_zero_passes_immediately_from_any_state(name):
    caps = load_capabilities(name)
    sh = CommandShaper(caps, dwell_s=0.3)
    sh.shape(Cmd(caps.max_vx, 0, 0), 0.0)
    assert sh.shape(Cmd(0, 0, 0), 0.02).is_zero()


def test_no_ramp_through_the_gap():
    caps = load_capabilities("jeplo")
    sh = CommandShaper(caps, dwell_s=0.3)
    ramp = [Cmd(v, 0, 0) for v in np.linspace(0.0, 0.9, 200)] + [Cmd(v, 0, 0) for v in np.linspace(0.9, 0.0, 200)]
    outs = [c.vx for c in run(sh, ramp)]
    assert all(v == 0.0 or v >= 0.5 for v in outs)
    assert max(outs) == pytest.approx(0.9)
    assert 0.0 in outs and 0.5 in outs  # jumps 0 -> >=0.5 and back without intermediate values


def test_gap_command_hysteresis_and_dwell():
    caps = load_capabilities("jeplo")
    sh = CommandShaper(caps, dwell_s=0.3)
    # stationary + raw in the upper half of the gap: stays zero until the dwell passes, then the minimum
    outs = [c.vx for c in run(sh, [Cmd(0.4, 0, 0)] * 40)]
    assert outs[0] == 0.0 and outs[10] == 0.0 and outs[-1] == 0.5
    # moving + raw dips into the lower half: holds the minimum until the dwell passes, then zero
    outs = [c.vx for c in run(CommandShaper(caps, 0.3), [Cmd(0.7, 0, 0)] * 5 + [Cmd(0.1, 0, 0)] * 40)]
    assert outs[6] >= 0.5 and outs[-1] == 0.0  # holds a legal value while waiting, then drops to a hard zero


def test_no_chatter_for_a_raw_value_wobbling_around_the_gap_midpoint():
    caps = load_capabilities("jeplo")
    sh = CommandShaper(caps, dwell_s=0.3)
    rng = np.random.default_rng(3)
    raws = [Cmd(0.25 + rng.normal(0, 0.03), 0, 0) for _ in range(2000)]  # around the midpoint
    outs = [c.vx for c in run(sh, raws)]
    flips = sum(1 for a, b in itertools.pairwise(outs) if (a == 0.0) != (b == 0.0))
    assert flips <= 2000 * DT / 0.3  # at most one flip per dwell period


def test_reverse_goes_through_zero_and_backward_clipped():
    caps = load_capabilities("jeplo")
    sh = CommandShaper(caps, dwell_s=0.3)
    assert sh.shape(Cmd(0.8, 0, 0), 0.0).vx == 0.8
    assert sh.shape(Cmd(-0.8, 0, 0), 0.02).vx == -0.8
    assert sh.shape(Cmd(-2.0, 0, 0), 0.04).vx == -1.0
    ppo = CommandShaper(load_capabilities("ppo"), 0.3)
    assert ppo.shape(Cmd(-0.8, 0, 0), 0.0).vx == 0.0  # backward not allowed


def test_yaw_limits_depend_on_translation():
    caps = load_capabilities("jeplo")
    sh = CommandShaper(caps, dwell_s=0.3)
    assert sh.shape(Cmd(0.0, 0, 5.0), 0.0).wz == 2.0       # in place
    assert sh.shape(Cmd(0.8, 0, 5.0), 0.02).wz == 1.0      # driving
    assert sh.shape(Cmd(0.8, 0, -5.0), 0.04).wz == -1.0


def test_lateral_zero_when_policy_has_no_lateral_range_and_nonfinite_is_zeroed():
    caps = load_capabilities("jeplo")
    sh = CommandShaper(caps, dwell_s=0.3)
    assert sh.shape(Cmd(0.8, 0.7, 0), 0.0).vy == 0.0
    assert sh.shape(Cmd(float("nan"), 0, 0), 0.02).is_zero()


def test_idempotent_on_steady_state():
    caps = load_capabilities("jeplo")
    sh = CommandShaper(caps, 0.3)
    first = run(sh, [Cmd(0.7, 0, 0.4)] * 3)[-1]
    again = CommandShaper(caps, 0.3).shape(first, 0.0)
    assert again == first
