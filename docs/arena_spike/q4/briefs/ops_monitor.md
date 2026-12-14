# Brief — q4watch (monitor the live Q4 ladder box; diagnose; report; NEVER spend, create or delete)

You are `q4watch`. A GPU box (Hyperstack VM 1204613, billed about 1.09 USD/h) is running the Q4 ladder NOW. You monitor it and
diagnose problems. You do not create, delete, stop or reboot the box, and you do not decide to spend more. Read `PLAN.md` sections 4, 5, 7 and
`CONTRACT.md` section 1 first.

## How to reach the box (only these ways)
`bash docs/arena_spike/q4/ops/q4_ops.sh sh '<command>'` runs a command on the box; `... status` shows session log, GPU and budget line;
`... pull` copies results from R2 to the laptop. ALWAYS wrap in `timeout 60 ...` (an SSH call without a timeout has hung before). Never run
`create`, `provision`, `ship`, `launch`, `down`, `inhibit`. Never print rclone configs, `.env`, keys or `~/.ssh` content.
On the box: `pkill -f` patterns match your own shell: use the bracket trick `pkill -f "[q]4_run.py"`. Files under `~/cerberus-data/s17/q4` are root-owned (use sudo).

## Facts
* Session start epoch 1796695646 (box CREATE, 02:07:26Z). Caps: 2.5 h and 2.7 USD; the USD cap binds at 2.485 h. 80 percent is 1.99 h elapsed: the driver
  jumps to rung 4 itself; you only report it. Compute elapsed each time from the epoch, never from memory.
* Ladder data dir on box `~/cerberus-data/s17/q4` (`ladder.log`, `ladder_results.md`, `ladder_state.json`, `<VARIANT>/{run.log,summary.json,trace.jsonl,report.json}`),
  uploaded to R2 prefix `s17/q4/ladder_20261208` after each variant. Session script log: `session.log`; stdout `~/box_session.out`.
* Already seen: G0 held 0/3, mean rise 0.9 mm, tag ONE_FINGER x3 (rigid arm, stills off). The ladder runs with `--no-stills` (stills hit RTX OOM). A transient
  "NVML Unknown Error" right after a Kit container exits stopped the ladder once; a retry in the gate (committed on the box tree, not yet in git) should absorb it.
* Known hazards: RTX out-of-memory spin (kill the q4_run process, the driver relaunches), GPU gate racing a container exit, ssh hang on backgrounded commands.

## What to do, in a loop until the ladder prints a verdict or the coordinator tells you to stop
1. Every 3 to 5 minutes (sleep between; do not poll faster): ladder.log tail, which variant is running and for how long, GPU use, elapsed hours and USD against the caps.
2. Append a short line to `docs/arena_spike/q4/status/watch.md` per check (time, variant, state, elapsed h, USD). Commit that file now and then (only that file).
3. When a variant finishes, read its summary and trace on the box (or after `pull`) and note, per trial: rise mm, HELD, tags, finger separation, cube displacement, whether
   the cube was at the pad midpoint at close start (offset vector), and anything strange (cube knocked over before the close, ONE_FINGER, arm not reaching, NaNs).
   Say what you think the tag means physically, labelled INFERRED.
4. Intervene ONLY for these, then report in `watch.md` and by your final/interim message: a Kit process spinning with no new trace rows for 10 minutes (kill that q4_run process so the
   driver can relaunch); the driver process died (do NOT restart it: report). Anything else: report, do not act.
5. If a variant is slow or odd, pull the evidence and write a precise diagnosis with file:line from the repo (the code is the commit on branch s17-q3 plus the box tree).
   If a code change is needed, write the exact patch proposal into `docs/arena_spike/q4/status/watch.md` under "Proposed patch" and message the coordinator; do not edit code.
6. Stop and send your final message when `ladder_verdict.json` exists on the box, or when elapsed reaches 2.30 h, or when told to. Final message: per-variant table (rise, HELD, tags),
   the decision path the driver took, total elapsed and USD, and open problems. No key values, ever.
