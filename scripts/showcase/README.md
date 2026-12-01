# showcase: the film pipeline as a package

Builds the Cerberus showcase films from recordings. Two layers, and the split is enforced by a test:

- **`engine/`**: the film engine. It knows cards, beats, strips, ffmpeg assembly and the QA checks, and **nothing about
  Cerberus, Isaac, tours or `tour.npz`**. Its whole input is a recording bundle (a plain dataclass).
- **`cerberus/`**: the adapter. `readers.py` reads the footage plan, the recorded renders, the tour logs (for the robot
  dot on the floor plan) and the place grid, and returns one bundle. The copy (`film_copy.yaml`), style
  (`film_style.yaml`) and the claims table (`claims.yaml`) live here.

```
scripts/showcase/
  cli.py            showcase build | check | sheet
  engine/
    bundle.py       Chapter / Comparison / Bundle dataclasses + YAML loading
    style.py        config access, fonts, colours, easing, primitives
    cards.py        room card, stack overview, end card, comparison labels
    beats.py        beat layout (measured boxes), beat drawing, icons
    strip.py        chapter strip and the panel/beat -> phase mapping
    compose.py      ffmpeg primitives, chapter assembly, segments, dissolves
    qa/overlap.py   box overlap test (fails the build on a collision)
    qa/residue.py   beat-residue check (text coming back after a fade)
    qa/dashes.py    dash scan and forbidden phrases
    qa/contact_sheet.py  frame sheets for the review
  cerberus/
    readers.py      logs -> bundle
    film_copy.yaml  every on-screen string
    film_style.yaml every size, colour, position, timing
    claims.yaml     every claim, its source, its status
  demo/             synthetic bundle, runs without any logs
  tests/            unit tests (overlap, residue, dashes, engine isolation)
```

## Build the films

```bash
PYTHONPATH=scripts python3 -m showcase.cli build \
    --plan configs/films/film_plan_s17b.yaml \
    --data outputs/scratch/s17f2/r2data \
    --out outputs/videos/<date>_s17_recutN
```

`--film short|extended` builds one film, `--only stem1,stem2` a subset, `--force` rebuilds chapters that exist.

## Checks

```bash
PYTHONPATH=scripts python3 -m showcase.cli check --out outputs/videos/<date>_s17_recutN
```

Runs the copy scan (no em dash, no en dash, no forbidden phrase), the beat overlap test on every beat the plan uses, and
the beat-residue check against the chapter's own panel video. Exit code 1 on any problem.

## Add an explainer beat

1. Add the text under `beats:` in `cerberus/film_copy.yaml` (title, subtitle, rows with `keyword`, `text`, `icon`).
2. Icons available: `lidar`, `grid`, `weight`, `steps`, `route`, `footprint`, `chips`, `speed`, `shield`, `map`,
   `ruler`. A new icon is one branch in `engine/beats.py`.
3. Point a chapter at it in the plan (`beat: <key>`). Keep the chapter 15 s or longer so 8 s of live panel remains after
   the ~6 s beat.
4. `cli.py check` fails the build if any two element boxes come within 6 px; the row pitch and text width are in
   `film_style.yaml` (`beat.row_pitch`, `beat.width_limit`, `beat.phrase_size`).

## Add a panel

Panels are rendered by `scripts/render_data_panel.py` (map, lidar, footprint, gait, minimap) or cut from a composed
clip (SLAM). A new panel is: a `--panel` choice in that script, a `panel_captions` entry in `film_copy.yaml`, a
`PANEL_PHASES` entry in `engine/strip.py` (which stack blocks light up), and a chapter in the plan with that panel name.

## Add a room card

1. `rooms:` entry in `film_copy.yaml`: `line1`, `line2` and `plan_name` (the place name the floor-plan grid uses).
2. `room: <key>` on the chapter in the plan.
3. Style (size, position, fade, thumbnail size) is `room_card:` in `film_style.yaml`.

## Demo

```bash
PYTHONPATH=scripts python3 -m showcase.demo.make_bundle --out /tmp/showcase_demo
```

Generates two synthetic recordings and a synthetic panel, builds a ~28 s film with a beat, a comparison chapter and the
stack overview, and prints the duration. It reads no simulator data, which is how the engine/cerberus split stays honest.

## Tests

```bash
pixi run -e default pytest scripts/showcase/tests -q
```

Covers the overlap test (including a case that must fail), the beat-residue check (including text left behind), the dash
and forbidden-phrase scans (including must-fail cases), and a test that fails if `engine/` ever imports `cerberus/`.

## Relation to the older scripts

`scripts/host/s17b_*.py` are the session-17 build scripts this package was extracted from. They are kept for the record
of how recut2-recut5 were made; new work goes through `scripts/showcase`.
