"""The reset-safe factory shim (post/q4_reset_env.py) and the reset_to id shim (post/q4_post_run.py), against fakes.

No torch and no Isaac: ``reset_all`` and ``arange`` are injected. The behaviour under test is exactly the one the
box needs: a bare ``env.reset()`` / ``env.reset_to(state, None)`` must reach the env with explicit env ids instead of
the ``slice(None)`` that Arena's ``ResetBackgroundPhysics`` rejects.
"""

from __future__ import annotations

import sys
from pathlib import Path

Q4 = Path(__file__).resolve().parents[1]
for _p in (Q4, Q4 / "post", Q4.parent / "q3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import q4_post_run as P
import q4_reset_env as R


class FakeIds(list):
    pass


def fake_arange(n, device=None):
    return FakeIds(range(n))


class BaseMimic:
    """Stands in for ArenaCompatibleGo2Arx5StackMimicEnv: records the env_ids each reset receives."""

    def __init__(self):
        self.calls = []

    def reset(self, *args, **kwargs):
        self.calls.append(("super", args, kwargs))
        return "super"


def test_bare_reset_goes_through_reset_all_and_explicit_ids_are_forwarded():
    seen = []
    ResetSafe = R.make_reset_safe_class(BaseMimic, reset_all_fn=lambda env, **kw: seen.append(kw) or "fixed")
    env = ResetSafe()
    assert env.reset() == "fixed"
    assert seen == [{}]
    assert env.reset(env_ids=[0, 1]) == "super"  # positional/keyword ids are NOT rewritten
    assert env.calls and env.calls[0][0] == "super"
    assert ResetSafe.q4_reset_safe is True


class FakeEmbodiment:
    def __init__(self):
        self.mimic_env = BaseMimic

    def get_mimic_env(self):
        return self.mimic_env


class FakeArenaEnv:
    def __init__(self):
        self.embodiment = FakeEmbodiment()


class FakeFactory:
    def __init__(self):
        self.env = FakeArenaEnv()

    def get_env(self, args_cli):
        return self.env


def test_factory_swaps_the_mimic_env_once_and_keeps_everything_else():
    Factory = R.make_factory(FakeFactory, reset_all_fn=lambda env, **kw: "fixed")
    factory = Factory()
    arena_env = factory.get_env(None)
    mimic = arena_env.embodiment.mimic_env
    assert mimic is not BaseMimic and issubclass(mimic, BaseMimic)
    assert mimic.__name__ == "BaseMimicQ4ResetSafe"
    assert mimic().reset() == "fixed"
    # a second get_env on the same factory does not wrap the already-safe class again
    again = factory.get_env(None)
    assert again is arena_env
    assert again.embodiment.mimic_env is mimic


def test_factory_without_an_embodiment_is_a_no_op():
    class NoEmb:
        embodiment = None

    class Factory(FakeFactory):
        def get_env(self, args_cli):
            return NoEmb()

    made = R.make_factory(Factory)()
    assert made.get_env(None).embodiment is None  # does not raise and changes nothing


class EnvWithResetTo:
    num_envs = 3
    device = "cpu"

    def __init__(self):
        self.ids = None

    def reset_to(self, state, env_ids=None, *args, **kwargs):
        self.ids = env_ids
        return env_ids


def test_reset_to_shim_converts_none_and_slice_to_explicit_ids():
    env = EnvWithResetTo()
    original = env.reset_to
    assert P.install_reset_to_shim(env, fake_arange) is True
    assert env.reset_to({"x": 1}) == [0, 1, 2]
    assert env.reset_to({"x": 1}, slice(1, None)) == [1, 2]
    assert env.reset_to({"x": 1}, [2]) == [2]
    assert P.install_reset_to_shim(env, fake_arange) is False, "the shim must not stack"
    # the original method is what actually runs
    assert original.__self__ is env


def test_env_ids_for_passes_tensors_through_and_wraps_the_rest():
    class E:
        num_envs = 2
        device = "cpu"

    marker = object()
    assert P.env_ids_for(E(), marker, fake_arange) is marker
    assert P.env_ids_for(E(), None, fake_arange) == [0, 1]
    assert P.env_ids_for(E(), slice(0, 1), fake_arange) == [0]
