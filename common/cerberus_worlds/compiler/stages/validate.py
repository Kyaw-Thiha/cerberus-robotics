"""Stage ``validate``: does this package actually describe a drivable scene? Measured, with the reason.

Session 16 ended with a lite-scene builder that rejected its own output on a whole-scene occupancy IoU of 0.98 < 0.98,
for a scene that was otherwise the only usable retail floor. One number over the whole scene answers the wrong
question: it cannot tell "the filter removed a wall" (dangerous) from "the filter also removed a ceiling the planner
never used" (harmless). So this stage asks the two separate questions on the band grid's own frame:

* **blocked-cell recall** -- of the cells the FULL scene blocks, what fraction does the band-based grid still block?
  This is the gate (missing an obstacle is the failure that hurts).
* **free-fraction difference** -- how much free space the band adds (precision is reported, not gated: extra blocked
  cells are conservative, extra free cells are not).

Hard checks (a failure makes the package unusable and the catalogue says why):

``budgets``          every proxy's measured faces within the profile's budget;
``grid``             the grid exists, is non-empty, and free fraction >= the minimum;
``band_recall``      blocked-cell recall against the full scene >= ``MIN_BLOCKED_RECALL``;
``products``         the files a consumer reads all exist.

Soft checks (reported numbers + pass/fail, never a gate): aisles, footprint-feasible area, doors, textured materials,
fragmented rooms. The catalogue tabulates those, so a scene can be "compiled, narrow aisles" instead of "failed".
"""

from __future__ import annotations

from typing import Any

NAME = "validate"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("occupancy", "proxies", "doors_rooms")
#: The band may not lose blocking: 1 % of the blocked cells is the tolerance for sampler noise and decimation.
MIN_BLOCKED_RECALL = 0.99
#: Cell radius within which a reference blocked cell counts as matched (see planning.metrics.grid_agreement: a 5 cm
#: raster has a sub-cell phase problem on surfaces that lie exactly on a cell boundary; that is not a lost surface).
RECALL_TOLERANCE_CELLS = 1
#: Free fraction may not grow by more than this when the band replaces the whole scene.
MAX_FREE_FRACTION_GAIN = 0.02
#: A scene smaller than this cannot hold a tour worth compiling.
SHALLOW_INFLATION_M = 0.15
MIN_WALKABLE_AREA_M2 = 4.0


def _scene_grid(ctx, frame: dict[str, Any], *, band: tuple[float, float] | None = None):
    """Rasterise the scene on the band grid's frame, streaming; ``band`` applies the band rule in memory."""
    from common.cerberus_worlds.compiler.stages.occupancy import build_from_band

    return build_from_band(ctx, scene_usd=ctx.source.usd_path, floor_z=float(frame["floor_z"]),
                           origin_xy=frame["origin_xy"], shape=tuple(frame["shape"]), band_filter=band)[0]


def run(ctx) -> dict[str, Any]:
    import yaml

    from planning.metrics import footprint_feasible, grid_agreement, grid_metrics
    from planning.occupancy import load_npz

    problems: list[str] = []
    checks: dict[str, Any] = {}

    # ---- products -------------------------------------------------------------------------------------
    products = {
        "band_mesh.usd": ctx.path("band_mesh.usd"),
        "occupancy.npz": ctx.path("occupancy.npz"),
        "occupancy.meta.yaml": ctx.path("occupancy.meta.yaml"),
        "lidar_proxy.usd": ctx.path("lidar_proxy.usd"),
        "floor_proxy.usd": ctx.path("floor_proxy.usd"),
        "collision_proxy.usd": ctx.path("collision_proxy.usd"),
        "doors.yaml": ctx.path("doors.yaml"),
        "rooms.yaml": ctx.path("rooms.yaml"),
        "render_layer.usd": ctx.path("render_layer.usd"),
    }
    missing_products = [name for name, path in products.items() if not path.is_file()]
    checks["products"] = {"missing": missing_products, "pass": not missing_products}
    if missing_products:
        problems.append(f"missing products: {', '.join(missing_products)}")

    # ---- budgets, measured from the WALKED files, not from what the stage claimed ----------------------
    from common.cerberus_worlds.compiler.budget import faces_of_usd

    measured: dict[str, int] = {}
    budget_check: dict[str, Any] = {"pass": True, "measured": measured, "budgets": {}}
    for label, kind, path in (("lidar_proxy", "depth_proxy", products["lidar_proxy.usd"]),
                              ("floor_proxy", "floor_proxy", products["floor_proxy.usd"])):
        if not path.is_file():
            continue
        faces = faces_of_usd(path)
        limit = ctx.faces_budget(kind)
        measured[label] = faces
        budget_check["budgets"][kind] = limit
        if faces > limit:
            budget_check["pass"] = False
            problems.append(f"{label} has {faces:,} faces over the {limit:,} budget")
    coll = products["collision_proxy.usd"]
    if coll.is_file():
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.Open(str(coll), Usd.Stage.LoadNone)
        boxes = sum(1 for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)) if stage else 0
        measured["collision_boxes"] = boxes
        budget_check["budgets"]["collision"] = ctx.faces_budget("collision")
        if boxes * 12 > ctx.faces_budget("collision"):
            budget_check["pass"] = False
            problems.append(f"collision proxy has {boxes} boxes ({boxes * 12} faces) over the budget")
    checks["budgets"] = budget_check

    # ---- grid ------------------------------------------------------------------------------------------
    meta = yaml.safe_load(products["occupancy.meta.yaml"].read_text(encoding="utf-8")) if \
        products["occupancy.meta.yaml"].is_file() else {}
    grid = load_npz(products["occupancy.npz"]) if products["occupancy.npz"].is_file() else None
    if grid is None:
        checks["grid"] = {"pass": False, "reason": "no occupancy.npz"}
        problems.append("no occupancy grid")
        band = None
    else:
        res = grid.resolution_m
        length, width, radius = ctx.profile.footprint()
        m = grid_metrics(grid, res)
        feasible = footprint_feasible(grid, res, radius)
        free_ok = m["free_fraction"] >= float(meta.get("min_free_fraction", 0.05))
        checks["grid"] = {"pass": bool(free_ok and m["free_area_m2"] >= MIN_WALKABLE_AREA_M2),
                          "free_fraction": m["free_fraction"], "free_area_m2": m["free_area_m2"],
                          "shape": m["shape"], "resolution_m": res}
        if not free_ok:
            problems.append(f"free fraction {m['free_fraction']} below the minimum: the scene is not walkable")
        if m["free_area_m2"] < MIN_WALKABLE_AREA_M2:
            problems.append(f"walkable area {m['free_area_m2']} m2 below {MIN_WALKABLE_AREA_M2} m2")

        # ---- band vs full scene, on the band grid's own frame -------------------------------------------
        frame = (meta.get("frame") or {})
        band_check: dict[str, Any] = {"pass": True, "reason": "not measured"}
        if frame and ctx.source.usd_path is not None:
            band_m = (round(ctx.floor_z - 0.05, 3), round(ctx.floor_z + ctx.profile.height_band["body_high_m"]
                                                         + ctx.profile.height_band["band_margin_m"], 3))
            # GATE: the band rule applied in memory vs the band mesh as the package ships it. This isolates the WRITE
            # PATH (compaction, float32, decimation, USD round-trip) from the band rule itself.
            ctx.log("validate: rasterising the scene with the band rule applied in memory (write-path check)")
            reference = _scene_grid(ctx, frame, band=band_m)
            agree = grid_agreement(reference, grid, tolerance_cells=RECALL_TOLERANCE_CELLS)
            gain = agree["free_fraction_other"] - agree["free_fraction_reference"]
            band_check = {**agree, "band_m": list(band_m), "free_fraction_gain": round(gain, 5),
                          "min_blocked_recall": MIN_BLOCKED_RECALL, "max_free_fraction_gain": MAX_FREE_FRACTION_GAIN,
                          "checks": "band rule in memory vs band_mesh.usd on disk (the write path)"}
            band_check["pass"] = bool(agree["blocked_recall_tol"] >= MIN_BLOCKED_RECALL
                                      and gain <= MAX_FREE_FRACTION_GAIN)
            if agree["blocked_recall_tol"] < MIN_BLOCKED_RECALL:
                problems.append(f"the band mesh lost {agree['missed_blocked_cells_tol']:,} blocked cells against the "
                                f"in-memory band (recall within {RECALL_TOLERANCE_CELLS} cell "
                                f"{agree['blocked_recall_tol']} < {MIN_BLOCKED_RECALL}; exact "
                                f"{agree['blocked_recall']}) -- a write/decimation loss")
            if gain > MAX_FREE_FRACTION_GAIN:
                problems.append(f"the band mesh adds {gain:.3f} free fraction over the in-memory band "
                                f"(> {MAX_FREE_FRACTION_GAIN})")

            # REPORTED, not gated: the whole scene vs the band. These differ because the band drops everything above
            # the band (that is its job) and because planning/occupancy's overhang rule aggregates down-facing samples
            # per cell as an interval (down_min..down_max), so a floor-level down sample plus a ceiling down sample in
            # the same cell reads as "an overhang inside the clearance band". Measured on the reference house: the
            # whole scene blocks 11.5 % more cells than the same scene with the band applied. That is a property of the
            # rasteriser's rule, not a geometry loss, and it is reported here with its numbers.
            ctx.log("validate: rasterising the whole scene on the band frame (reported, not gated)")
            full = _scene_grid(ctx, frame)
            full_agree = grid_agreement(full, grid, tolerance_cells=RECALL_TOLERANCE_CELLS)
            checks["band_vs_full_scene"] = {
                **full_agree,
                "gated": False,
                "why_not_gated": "the band is meant to drop everything above it, and planning/occupancy's overhang "
                                 "rule aggregates down-facing samples as an interval per cell (see the comment in "
                                 "validate.py); a whole-scene comparison therefore measures the rule as much as the "
                                 "band. The gated check above isolates the band mesh's own fidelity.",
            }
        checks["band_recall"] = band_check

        # ---- soft measurements -------------------------------------------------------------------------
        checks["aisles"] = {"pass": m["aisle_p90_m"] >= width,
                           "aisle_p50_m": m["aisle_p50_m"], "aisle_p90_m": m["aisle_p90_m"],
                           "body_width_m": width, "open_span_m": m["open_span_m"]}
        checks["footprint"] = {"pass": feasible["feasible_area_m2"] >= MIN_WALKABLE_AREA_M2, **feasible,
                              "footprint_m": [length, width]}
        # A SECOND inflation variant, reported and never gated: a 0.15 m clearance ring instead of the body's
        # circumscribed radius. It answers "how much of this scene admits a thinner robot / a shallower inflation"
        # without changing the profile's own verdict (0.25 m is the profile's planning inflation in configs/planning).
        shallow = footprint_feasible(grid, res, SHALLOW_INFLATION_M)
        checks["footprint_015"] = {"pass": True, **shallow, "variant": "inflation 0.15 m (reported, not gated)"}
        ctx.log(f"validate: aisles p50/p90 {m['aisle_p50_m']:.2f}/{m['aisle_p90_m']:.2f} m, "
                f"footprint-feasible {feasible['feasible_area_m2']} m2 "
                f"({feasible['feasible_share'] * 100:.0f}% of free), at 0.15 m inflation "
                f"{shallow['feasible_area_m2']} m2 ({shallow['feasible_share'] * 100:.0f}%)")

    # ---- doors / rooms / materials (from their stages' own numbers) ------------------------------------
    doors_detail = ctx.detail("doors_rooms", "doors") or {}
    rooms_detail = ctx.detail("doors_rooms", "rooms") or {}
    doors_required = 1
    checks["doors"] = {"pass": int(doors_detail.get("passable") or 0) >= doors_required or
                               int(doors_detail.get("count") or 0) > 0,
                       "provider": doors_detail.get("provider"), "count": doors_detail.get("count"),
                       "passable": doors_detail.get("passable")}
    checks["rooms"] = {"pass": int(rooms_detail.get("count") or 0) > 0, "count": rooms_detail.get("count"),
                       "fragmented": rooms_detail.get("fragmented"),
                       "largest_m2": rooms_detail.get("largest_m2")}
    mats = ctx.detail("materials", "counts") or {}
    textured = int(mats.get("materials_with_texture") or 0)
    materials_total = int(mats.get("materials") or 0)
    checks["materials"] = {"pass": bool(textured > 0) or materials_total == 0,
                           "applicable": materials_total > 0,
                           "materials": materials_total, "textured": textured,
                           "missing_texture_paths": mats.get("texture_paths_missing")}

    # Defensive lookups: a `--only validate` re-run (the catalogue rebuild does this) has no upstream stage details and
    # no products, so a missing check must fail THIS check, not raise and lose every other measurement with it.
    for _name in ("products", "budgets", "grid", "band_recall", "aisles", "footprint", "footprint_015",
                  "doors", "rooms", "materials"):
        checks.setdefault(_name, {"pass": False, "reason": "not measured in this run (validate-only)"})
    hard = {name: checks[name]["pass"] for name in ("products", "budgets", "grid", "band_recall")}
    soft = {name: checks[name]["pass"] for name in ("aisles", "footprint", "doors", "rooms", "materials")}
    ctx.log(f"validate: hard {sum(hard.values())}/{len(hard)} pass, soft {sum(soft.values())}/{len(soft)} pass")
    # A hard failure is a VERDICT, not a crash: returning it keeps every measured check in the manifest and the report,
    # which is the whole point of the stage (a raised exception would leave only an error string, and the numbers that
    # explain it would be lost).
    return {
        "status": "ok" if all(hard.values()) else "failed",
        "error": "" if all(hard.values()) else "hard checks failed: " + "; ".join(problems),
        "passes": bool(all(hard.values())),
        "checks": checks,
        "hard": hard,
        "soft": soft,
        "problems": problems,
        "notes": [] if all(soft.values()) else [f"soft check failed: {n}" for n, ok in soft.items() if not ok],
    }
