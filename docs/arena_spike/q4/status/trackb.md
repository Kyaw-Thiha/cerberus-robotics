# q4trackb — status

Updated 2026-12-07T22:35Z. Branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`.

## Done

- **Item 1** — why Q2's W2a-pinned attempt never reached a pick. First fatal error: our embodiment's
  `ImportError: cannot import name 'IsaacLabArenaManagerBasedRLMimicEnv'` (`go2.log:62`, quoted at
  `outputs/s17_status/q.md:730-735`); the W2a Arena `311d0f0f` has only `IsaacLabArenaManagerBasedRLEnv` (verified
  locally). Kit then exited 139 via the crash reporter (first read as a startup crash, corrected at
  `q.md:689-700`). The q11 box got further: Kit smoke passed, three compat gaps fixed, stopped at Lab's
  `lift_cube_sm.py` building `AppLauncher` at import. Verdict: operator/our-code plus one unrecoverable pin, not a
  broken image.
- **Item 2** — pins today: Lab `bb0c8e1b9` **YES** (GitHub API 200 + codeload 200 + local clone); Arena `311d0f0f`
  **YES** (API 200 + codeload 200 + local clone is at it); Sim `6.1.0-rc.26` **NO** (NGC manifest 404, tag list has
  no rc; NVIDIA PyPI index has finals only). Oct 25 image `v6-ga`: public, digest `sha256:da1dc4cf…`, pushed
  2026-10-25T18:31:19Z, built with Sim **6.2.0** / Lab **e3f7d9ff** / Arena **276d973** / lightwheel-sdk 1.0.3
  (from its config blob's layer history).
- **Item 3** — artefacts: no W2a seed/annotated/generated HDF5, video or W2a-era bytecode on this laptop (2 HDF5
  hits are upstream Arena test fixtures); no HDF5 was ever committed; `data/reports/overnight/` absent; scripts in
  the repo are successors first committed 2026-11-06+. `artifacts.json` written. R2 listing blocked (see below).

Deliverables: `docs/arena_spike/q4/trackb/report.md`, `docs/arena_spike/q4/trackb/artifacts.json`,
`docs/arena_spike/q4/DECISIONS.md` (one appended line, not committed by me).

## Blocked

- **R2 live listing.** `rclone lsf r2remote:cerberus-robotics` (and `.../s17/q`) → `403 AccessDenied`; the laptop
  credential no longer lists the bucket. Nothing read or copied; no config read. Worked around with the recorded
  2026-11-21 inventory (`docs/storage_audit.md`). To unblock: Kevin lists the bucket from his terminal.

## Needs from others

- A working R2 listing if the coordinator wants item 3 closed against the store rather than its last inventory.

## How to verify

```
python3 -m json.tool docs/arena_spike/q4/trackb/artifacts.json >/dev/null && echo json ok
fd -t f -H '\.(hdf5|h5)$' /home/kevin /tmp /mnt            # expect the 2 Arena fixtures only
git log --all --diff-filter=A -- '*.hdf5' '*.h5'            # expect no commits
curl -sS https://api.github.com/repos/isaac-sim/IsaacLab/commits/bb0c8e1b9af381bf13064ec3303e17db79e4b6ef | jq -r .sha
curl -sS https://api.github.com/repos/isaac-sim/IsaacLab-Arena/commits/311d0f0fc6724eb953313f04765f76d947982c40 | jq -r .sha
# Sim pin gone: NGC manifest 404 (token from nvcr.io/proxy_auth), and grep -c rc26 on pypi.nvidia.com/isaacsim/ = 0
rclone lsf r2remote:cerberus-robotics                        # expect 403 (blocked, recorded)
```
