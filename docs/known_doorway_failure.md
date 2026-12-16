# Known pre-existing failure: `test_policy_holds_the_camera_at_a_doorway_throat`

Test: `common/cerberus_eval/tests/test_robot_visibility.py::test_policy_holds_the_camera_at_a_doorway_throat`
Status: **pre-existing failure, documented only, NOT fixed** (test and code unchanged).

## Observation (MEASURED)

```
$ py -m pytest common/cerberus_eval/tests/test_robot_visibility.py::test_policy_holds_the_camera_at_a_doorway_throat -q
> assert "doorway_hold" in events
E AssertionError: assert 'doorway_hold' in ['camera_switch']
1 failed in 0.30s
```

## Root cause

**Test defect (stale test), not a code regression.** The test (written in `c6d2a4b`/`9ff6049`, session 14) builds a
*uniform 0.5 m corridor along the full x extent* (`grid.grid[y0:y1, :] = 0`) and expects the doorway hold to
trigger. Session 15 (`a7a58a9`, "s15: doorway-watch camera on the door axis...") added
`ChasePolicy._throat_is_short` (`common/cerberus_eval/camera_rig.py:503-515`) and made `_doorway_step`
(`camera_rig.py:558`) require `self._throat_is_short(pos, yaw)` in addition to the clearance trigger. That function
returns True only when free space opens up (`clearance_at >= 0.8 m`) within 1.0 or 1.5 m ahead, i.e. it deliberately
excludes a long corridor ("a corridor is not a door", docstring line 504). A uniform corridor has
`clearance_at = 0.275 m` at y=0 (so clearance < the test's 0.35 m threshold) but `_throat_is_short` is False at every
robot position, so no `doorway_hold` event is logged. Session 15 added its own new test
`test_a_long_corridor_is_not_a_doorway` (`common/cerberus_eval/tests/test_camera_rig.py:254`) that asserts the
opposite behaviour, and did not update the session-14 test. The session-15 commit stat does not touch
`test_robot_visibility.py`.

## Hypotheses tested

- **H1 (test stale, behaviour intended).** Probe with the test's own grid: `clearance_at(x,0) = 0.275 m` (below 0.35)
  but `_throat_is_short` is `False` at all 30 sampled positions (x = -1.0 .. -0.42), so the code never enters the
  doorway branch. On a doorway-shaped grid (0.5 m gap in a wall, open rooms either side) the same policy does
  produce `info["doorway"] is True` inside the throat and logs `doorway_hold` via `test_camera_rig.py`'s
  `_doorway_grid` test. Finally, checking out the parent commit `a7a58a9^` (pre-s15) in a temporary directory makes
  the failing test pass (`1 passed in 0.11s`, MEASURED); at HEAD it fails. The only relevant code change is the s15
  addition of `_throat_is_short`.
- **H2 (code bug: doorway hold broken / never triggers).** Rejected: `test_camera_rig.py`'s session-15 doorway
  tests pass on the same code path, and the probe on a short doorway grid logs `doorway_hold` and returns
  `doorway: True` with a fixed eye inside the throat. The hold logic works; it is only its intentionally added
  corridor filter that rejects the old test's scene.

## Conclusion

Test or code: **test** is wrong/stale relative to the intended s15 requirement ("a long corridor is not a doorway").
The test builds a corridor, not a doorway, and asserts the pre-s15 behaviour. Left unfixed per task; updating the
test (or giving it a short doorway geometry like `_doorway_grid`) is the likely future fix, not changing the code.
