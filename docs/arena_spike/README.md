# `docs/arena_spike/` — Arena + Mimic spike artifacts (Session 17, Track Q)

Nothing in this folder has been run on a GPU. The findings and the recommendation are in
`docs/arena_mimic_check.md`; these files are the drafts that document asks for.

| file | what it is | status |
|---|---|---|
| `go2_arx5_arena_embodiment.py` | Draft Arena embodiment: fixed-base Go2 + ARX5, legs parked by actuator target, joints resolved by name. Written against Arena `release/0.4.0` (`880f5c1`) and Lab `v3.0.0` (`e3f7d9ff`). | NOT RUN. Its `--self-check` is verified locally (joint-name mapping against the fused body's real runtime order). |
| `kitchen_go2_arx5_pick_place.yaml` | Draft Arena environment-graph YAML: our embodiment, the `one_wall_coastal` kitchen, a `dex_cube` pick into a bowl. | NOT RUN, NOT schema-validated (Arena validates `registry_name` against a live registry that needs the Isaac app). Parses as YAML. |
| `spike_w2_commands.sh` | The W2 spike, step by step with a success criterion per step: stack check, Arena pin, kitchen fetch, control env, draft env, 10 seed demos, annotation, 200 generated demos, LeRobot conversion, teardown. | NOT RUN. `bash -n` clean. |
| `smoke_gpu_not_run.py` | The optional short GPU smoke test: does the draft import, build, step, render one frame, and does a Mimic annotation step start — with the committed embodiment as a control. | NOT RUN (the shared ledger had no Track Q line, so renting was not authorised). Byte-compiles; never executed. |

Order to run them in, once a GPU session is authorised:

```
bash docs/arena_spike/spike_w2_commands.sh env arena kitchen
python docs/arena_spike/smoke_gpu_not_run.py --report data/reports/s17q/draft_smoke.json
bash docs/arena_spike/spike_w2_commands.sh control record annotate generate lerobot teardown
```

The first two steps are the go/no-go for the draft embodiment; the rest is the Mimic pipeline and is
already known to work end to end on a table scene (W2a: 10 scripted demos, 7/10 annotated,
20 generated in 155 attempts, 12.9%). The kitchen is the part that has never produced a successful
scripted pick (W2b: 0 in ~55 attempts on a sweet potato).
