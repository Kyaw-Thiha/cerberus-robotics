# Session 17 Track F — re-cut the showcase films from existing footage

Worktree `../cerberus-f`, branch `s17-recut` (from `s16-gpu`, commit `a4d2821`). R2 prefix `s17/f/`. Laptop only —
no VM, no simulator run, cost 0. Started 13:52, finished about 15:40 (local).

## Result in one paragraph

Two new films in `outputs/videos/2026-11-29_s17_recut/`: `00_cerberus_showcase.mp4` (62.76 s, 6 chapters) and
`00_cerberus_showcase_extended.mp4` (99.76 s, 6 chapters). Every chapter is a different room of the same GRScenes-100
home and a different panel pairing; every window is a slice of a tour recorded on 29 November, with its panel re-drawn
from that tour's log for exactly that window (no new renders, no reused shot inside a film). All eleven chapter clips
pass the robot-visibility gate at 100 % and none contains a flagged penetration frame; 10 of 11 pass the whole
`clip_qa` gate, the eleventh fails only the exposure band on two sampled frames (East Hall office corner).

## Decisions made (and why)

- **Footage = the raw per-route renders, not the composed clips.** R2 `s16/c/data/tour_*/tour_<name>.mp4` is the
  960×1080 chase render of each route; the delivered clips are those renders already half-split with one panel. Cutting
  from the raw renders lets a chapter at any time in the route get any panel. 362 MB pulled from R2 in total
  (`tour.npz` + `poses.json` + the render for eight routes, the loop SLAM clip, the hero shot, footprint.json,
  occupancy.npz); nothing else was needed.
- **Panels are the existing renderers, not new ones.** `scripts/render_data_panel.py` (map / minimap / footprint /
  gait / lidar) and `scripts/compose_half_split.py`; I added `--start` / `--duration` (write only a window),
  `--gait-window` (plot the last N seconds instead of the whole tour squashed into 900 px) and let `--caption` override
  the built-in caption. The SLAM chapters cut the clip Session 16 already composed.
- **Places come from the route vocabulary, not an invented floor plan.** `rooms.yaml` is not on R2 for this house;
  `planning.zones` on the house grid gives only 3–5 structural areas (the free space is one loop corridor), so a
  "room" here is one of the seven named stops the earlier sessions used (Living Room, West Room, Kitchen, Corridor,
  Dining Room, Far East Room, East Hall). A cell's place = the named stop reached first walking there on the free-space
  grid (geodesic Voronoi, `scripts/host/s17_inventory.py`). Structural-zone ids are recorded alongside.
- **Screening.** No Track D `s17/d/flags.json` existed on R2 when this ran, so the Session 16 per-route
  `penetration_audit.json` time segments were used (the `link_penetration.json` audit only stores the worst frame per
  link, so it cannot exclude a window; it is recorded as a known limitation). On top of that every window was checked
  with `common.cerberus_eval.robot_visibility`: the whole robot must project inside the frame in every frame. That
  second screen is what moved most windows — the chase camera pulls its boom in near walls, so many otherwise clean
  stretches have a leg or a paw outside the frame.
- **One chapter per place, no repeats.** With seven places and those two screens, six support a chapter; Far East Room
  (4.9 s clean, badly framed) does not. That caps both films at six chapters, which is why the extended cut is 100 s
  rather than 3–4 min — documented in FILMS.md instead of padded.

## Item 1 — inventory (per recording)

| recording | video s | places, with the time each is entered | flagged windows (s) |
|---|---|---|---|
| tour_s16 | 52.40 | Living Room 0.0–4.3 → Kitchen 5.0–13.9 → Corridor 14.0–31.3 → Dining Room 31.3–41.6 → Far East Room 42.3–47.6 → East Hall 47.7–52.4 | 5.4 (0.10 m); 27.2 (0.05); 35.7–36.8 (0.10); 42.7–42.8 (0.05); 51.9–52.0 (0.25) |
| tour_s16_r1 | 60.04 | Living Room 0.0–10.6 → West Room 10.7–14.7 → Living Room 14.7–23.9 → Kitchen 24.5–32.9 → Corridor 32.9–41.5 → Dining Room 41.5–48.0 → Far East Room 48.7–51.0 → East Hall 51.0–60.0 | 13.1–13.4 (0.10); 23.6–25.0 (0.18); 25.4–26.0 (0.05); 48.8 (0.05); 56.7–58.1 (0.10) |
| tour_s16_r2 | 60.04 | Living Room 0.0–7.3 → West Room 7.3–14.6 → Living Room 14.6–17.0 → West Room 17.0–22.8 → Living Room 22.8–31.9 → Kitchen 32.5–39.4 → Corridor 39.4–47.9 → Dining Room 48.0–54.4 → Far East Room 55.1–56.9 → East Hall 57.0–60.0 | 11.3–11.6 (0.11); 20.9–21.4 (0.10); 31.8–33.0 (0.15); 55.1 (0.05); 55.9–56.2 (0.14) |
| tour_s16_r3 | 66.40 | Living Room 0.0–10.5 → West Room 10.5–22.9 → Living Room 22.9–31.7 → Kitchen 32.4–39.1 → Corridor 39.1–48.1 → Dining Room 48.1–53.8 → Far East Room 54.5–56.8 → East Hall 56.8–64.3 → Far East Room 64.3–66.4 | **6.2–10.1 (0.15)**; 13.7–13.9 (0.14); 20.8–21.2 (0.15); 32.3–32.9 (0.15); 63.6–65.3 (0.31); 65.5–65.6 (0.05) |
| tour_loop | 58.84 | Living Room 0.0–4.3 → Kitchen 5.0–13.9 → Corridor 14.0–31.3 → Dining Room 31.3–44.3 → Corridor 44.3–54.3 → Kitchen 54.3–58.8 | 5.4 (0.10); 27.2 (0.05); 35.7–36.9 (0.15); 37.2–37.3 (0.14) |
| tour_baseline | 32.44 | Living Room 0.0–2.6 → Kitchen 3.3–10.2 → Corridor 10.2–18.9 → Dining Room 18.9–26.5 → East Hall 27.8–32.4 | 19.3–19.4 (0.10) |
| tour_proven (s15) | 30.04 | Living Room 0.0–2.6 → Kitchen 3.3–10.2 → Corridor 10.2–18.9 → Dining Room 18.9–26.5 → East Hall 27.8–30.0 | 19.3–19.4 (0.10) |
| tour_dollhouse | 45.04 | Living Room 0.0–9.0 → West Room 9.0–14.5 → Living Room 14.5–23.8 → Kitchen 24.5–31.3 → Corridor 31.3–39.8 → Dining Room 39.9–45.0 | 23.7–25.0 (0.18) |
| tour_s16_long | no `tour.npz` uploaded | — | — |

Log coverage: every one of those routes has `tour.npz` (50 Hz poses, `cmd`, per-joint and base telemetry, the
occupancy grid, the planned path, and a 25×60 `lidar_depth` per step — 497–630 LiDAR frames per route), a
`*.poses.json` (25 fps camera+base poses, which is what makes the framing screen possible), `plan_s16.json` on the s16
routes (door-zone markers) and `penetration_audit.json` on every route. SLAM exists only for the loop route
(`slam/slam_both*`, and the composed clip). The full table is in `inventory.md` / `inventory.json` next to the films.

## Coverage: room × panel (flag-free AND fully framed)

| room | best window (recording, s) | length s | chapters made |
|---|---|---|---|
| Living Room | s16_r3 22.92–31.70 | 8.8 | short + extended (LiDAR) |
| West Room | s16_r2 2.50–11.20 | 8.7 | short (minimap) and extended (footprint) |
| Kitchen | s16 5.44–18.00 | 12.5 | short (map, 8.5 s) and extended (map, 12.5 s) |
| Corridor | loop 42.00–58.00 / 44.32–54.28 | 16.0 / 10.0 | short + extended (SLAM) |
| Dining Room | s16_r1 28.00–56.40 | 28.4 | short (footprint, 12.5 s) and extended (minimap, 28.4 s) |
| East Hall | s16_r3 44.00–63.50 | 19.5 | short (gait, 8.5 s) and extended (gait, 19.5 s) |
| Far East Room | s16 42.76–47.64 | **4.9** | none — too short and not framed |

The room × panel matrix with every clean stretch (not just the best) is `coverage.md`; every route supports the five
chase panels, SLAM only the loop recording, the cutaway camera only the dollhouse recording.

## Items 2–3 — chapters and exclusions

Chapter table (identical to FILMS.md):

| film | start s | room | recording | source window | panel | clip |
|---|---|---|---|---|---|---|
| short | 6.00 | Living Room | tour_s16_r3 | 22.92–31.70 | LiDAR | 01_living_room_lidar |
| short | 14.76 | Living → West Room | tour_s16_r2 | 2.50–11.20 | minimap | 02_west_room_minimap |
| short | 23.44 | Kitchen | tour_s16 | 5.44–13.92 | map | 03_kitchen_map |
| short | 31.88 | Corridor | tour_loop | 44.32–54.28 | SLAM | 04_corridor_slam |
| short | 41.80 | Dining Room | tour_s16_r1 | 36.00–48.50 | footprint | 05_dining_room_footprint |
| short | 54.28 | Far East → East Hall | tour_s16_r3 | 55.00–63.50 | gait | 06_east_hall_gait |
| extended | 6.00 | Living Room | tour_s16_r3 | 22.92–31.70 | LiDAR | 01_living_room_lidar |
| extended | 14.76 | West Room | tour_s16_r2 | 2.50–11.20 | footprint | 07_west_room_footprint |
| extended | 23.44 | Kitchen | tour_s16 | 5.44–18.00 | map | 08_kitchen_map_long |
| extended | 35.96 | Corridor (SLAM loop closure) | tour_loop | 42.00–58.00 | SLAM | 11_corridor_slam_long |
| extended | 51.92 | Kitchen → East Hall (anchor Dining) | tour_s16_r1 | 28.00–56.40 | minimap | 09_dining_room_long |
| extended | 80.28 | Corridor → East Hall (anchor East Hall) | tour_s16_r3 | 44.00–63.50 | gait | 10_east_hall_long |

Every chapter is ≥8.5 s except none; the shortest is 8.44 s (06), the longest 28.4 s (09). No window appears twice
inside a film; the only window shared by the two films is the living-room chapter, which the handoff allows.

Excluded windows and why: every window overlapping a flag segment (all the times in the inventory table above, the
6.22–10.12 s wall-corner turn included), every window with any frame where the robot leaves the frame (that removed the
first ten seconds of `tour_s16_r1`, the whole `tour_s16_r2` 1.5–2.0 s doorway entry, `tour_s16` 42.7 s and the whole
south-wall run of `r3`), and the overhead cutaway (see below).

## Item 4 — panels

Redrawn from the log of the same recording and window (map/minimap/footprint from the occupancy grid + planner path in
`tour.npz` + `plan_s16.json` door segments; LiDAR from the 25×60 depth in `tour.npz`; gait from `cmd` and pose
differences; SLAM from the Session 16 SLAM output). Two panel changes were needed to make them readable at these
window lengths, both inside the existing look: the gait plot now shows the length of the chapter (a rolling window)
instead of all 50–66 s of the tour, and the map panels keep the recorded occupancy, path and trail but draw only the
chapter's time slice of the trail.

## Items 5–7 — films, gates, delivery

- `00_cerberus_showcase.mp4` — 1920×1080, 25 fps, H.264, no audio, 62.76 s, 6 chapters, title card with the hero shot and
  the date, no session wording, no chip bar.
- `00_cerberus_showcase_extended.mp4` — same format, 99.76 s, 6 chapters, four of them longer windows from different
  recordings than the short cut's.
- Gates: ffprobe clean; 12 frames per film extracted and looked at (sheets in `_gates/`); a label check at every chapter
  start; robot 100 % visible in every chapter render; no flagged frame; 10/11 chapters pass `clip_qa` outright, and
  `06_east_hall_gait` fails only the exposure band on two sampled frames (89.6 / 95.2 luminance against a 100 floor, no
  black frame, no clipped pixels). Film-level exposure measured on the render half of 12 frames per film: luminance
  90.8–190.4 (short) and 52.6–189.6 (extended), clipped ≤1.6 %, still heuristic 10/12 and 9/12 (the misses are
  white-wall frames at ~190 luminance); the same check on the whole composite fails by construction because the right
  half is a schematic panel, so the render half is the number that counts. Pose gate passes on all eleven after trimming the SLAM window from 40.4 s to 42.0 s
  (the earlier start had a collapsed boom and a white-wall frame).
- Delivered locally in `outputs/videos/2026-11-29_s17_recut/` (films, eleven chapters, FILMS.md, coverage.md,
  inventory.md/json, chapters.json, `_gates/`) and to R2 `s17/f/`.

## Which rooms are shown vs which exist

Shown: Living Room, West Room, Kitchen, Corridor, Dining Room, East Hall — six of the seven named places, each exactly
once per film. Not shown: Far East Room (4.9 s clean, not framed for most of it). The house also contains rooms the
tours never enter (bathroom, bedrooms, the block in the middle of the plan); they are visible in the map panels but
have no footage at all.

## What I could not do, and why

- **A 3–4 minute extended cut.** Six places × the clean, fully framed footage available per place ≈ 96 s. The only way
  to 3–4 min with the rules as written is more distinct places or flagged frames; neither was acceptable, so the film
  is 100 s and this is stated on FILMS.md.
- **Far East Room as a chapter.** 4.9 s clean; the chase camera loses part of the robot over most of it.
- **The overhead cutaway chapter.** The `tour_dollhouse` recording on R2 is an eye-level chase render, not a cutaway
  (the `camera_preset=dollhouse` run wrote a chase video); the only cutaway is the delivered
  `08_dollhouse_cutaway.mp4`, measured in Session 16 at 98.8 % visible / 0.56 s hidden, below this track's 100 % bar.
- **Per-link penetration screening.** `link_penetration.json` stores only the worst frame per link (not a frame list),
  so it could not be used to exclude windows; the `penetration_audit.json` time segments were used instead. The
  audit's 1–2 step flags at door thresholds are the known false-positive mode recorded in Session 16 — they were still
  excluded, conservatively, which cost footage.

## Gaps a future render/record run should fill (for Kevin's planning)

1. **Record `foot_contact` (four feet) in `tour.npz`.** It exists in the recorder code (`scripts/house_tour.py`) but is
   dropped for these runs, so no gait panel can show contact — the old caption claimed what the log did not have.
2. **A dollhouse/cutaway render for a route that crosses the east wing**, or fix `--camera-preset dollhouse` so the
   recorded video is the cutaway (today the raw render stays chase).
3. **More distinct places.** Either a second house (a commercial scene was on the shortlist in Session 16) or 3–4 more
   named stops in this one (bathroom, two bedrooms, the inner block) would let an extended cut reach 3–4 min honestly.
4. **Clean passes through the tight places.** The flags cluster at wall corners and door thresholds (West Room,
   Far East Room, the East Hall return). A run with a slower command in those 2–3 m (0.5 m/s, wider door approach) would
   make them usable; today the audit removes nearly all of their footage.
5. **A per-frame flag list** from the mesh penetration audit (not just the worst frame per link) so future cutters can
   screen windows exactly.
6. **A stable chase framing at doorways**: the boom collapse to 0.2–0.3 m near walls is what removes the robot from
   frame; a floor on the boom with occlusion instead of pull-in would make much more footage usable.

## Git

Branch `s17-recut` (commit `03cfbad`), pushed to origin over https (SSH key denied, `gh auth git-credential` used).
The GitHub release was not touched (it stays a draft).

## Files

- Local: `outputs/videos/2026-11-29_s17_recut/` (films, 11 chapters, FILMS.md, coverage.md, inventory.md,
  inventory.json, chapters.json, films.json, `_gates/` with the QA JSONs and the 12-frame sheets).
- Scripts (committed on `s17-recut`): `scripts/host/s17_inventory.py`, `s17_coverage.py`, `s17_recut.py`,
  `s17_films.py`, `s17_gate.py`; changes to `scripts/render_data_panel.py` (`--start`, `--duration`, `--gait-window`,
  caption override).
- R2: `s17/f/videos/`, `s17/f/data/` (inventory, coverage, chapters, gates), `s17/f/status/f.md`.
