import pytest

from planning.task_orchestrator.core.state_machine import TaskStateMachine

STEPS = [{"type": "navigate", "goal": [1, 1]}, {"type": "pick", "object": "cube"}, {"type": "navigate", "goal": [2, 2]}]


def test_all_succeed():
    r = TaskStateMachine(2, "skip").run(STEPS, lambda s: True, {"pick": lambda s: True})
    assert r["success"] and [x["attempts"] for x in r["steps"]] == [1, 1, 1]


def test_retry_then_succeed_calls_between_tries():
    calls, seen = {"n": 0}, []
    def flaky(step):
        calls["n"] += 1
        return calls["n"] >= 3
    sm = TaskStateMachine(2, "skip", between_tries=lambda step, k: seen.append(k))
    r = sm.run(STEPS[:1], flaky)
    assert r["success"] and r["steps"][0]["attempts"] == 3 and seen == [0, 1]


def test_skip_continues_and_reports_failure():
    r = TaskStateMachine(1, "skip").run(STEPS, lambda s: s["goal"] != [1, 1], {"pick": lambda s: True})
    assert not r["success"] and r["failed_steps"] == [0] and r["steps"][2]["status"] == "succeeded"
    assert r["steps"][0]["attempts"] == 2


def test_stop_halts_remaining_steps():
    r = TaskStateMachine(0, "stop").run(STEPS, lambda s: False, {"pick": lambda s: True})
    assert [x["status"] for x in r["steps"]] == ["failed", "not_run", "not_run"]


def test_unknown_step_type_and_bad_config():
    with pytest.raises(KeyError):
        TaskStateMachine().run([{"type": "wave"}], lambda s: True)
    with pytest.raises(ValueError):
        TaskStateMachine(on_failure="explode")
