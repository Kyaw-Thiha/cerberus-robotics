"""The results card must read each clip's own verdict and never invent a number.

Session 10 added tiers; the card is where a reviewer checks which clip is PASS and which is SOFT and why. These
fixtures are synthetic gate jsons with a known verdict, so a regression in what the card claims is caught here.
"""

from __future__ import annotations

import json

import render_gate_card as card


def qa(*, tier: str, clip: str, still: float, stationary: float, fallen: bool, arm_dev: float,
       soft: list[str] | None = None, problems: list[str] | None = None) -> dict:
    return {
        "clip": clip, "tier": tier, "media": {"fps": 24.0, "width": 960, "height": 1080},
        "still_share_passed": still,
        "gate_v3": {
            "motion": {"stationary_fraction": stationary},
            "fall": {"fallen": fallen, "passed": not fallen},
            "arm_stowed": {"max_deviation_rad": [arm_dev] * 6, "peak_to_peak_rad": [arm_dev] * 6,
                           "passed": arm_dev <= 0.10},
        },
        "soft_problems": soft or [], "problems": problems or [],
    }


def write(dirpath, name: str, payload: dict) -> None:
    (dirpath / f"{name}.qa.json").write_text(json.dumps(payload), encoding="utf-8")


def test_rows_carry_the_tier_and_the_numbers(tmp_path):
    clip = tmp_path / "02_house_tour_jeplo.mp4"
    clip.write_bytes(b"")
    write(tmp_path, "02_house_tour_jeplo",
          qa(tier="SOFT", clip=str(clip), still=0.83, stationary=0.57, fallen=False, arm_dev=0.071,
             soft=["still share 83%"]))
    (tmp_path / "02_house_tour_jeplo.penetration_audit.json").write_text(
        json.dumps({"penetrating_steps": 14, "steps": 2533, "max_depth_m": 0.05}), encoding="utf-8")
    rows = card.collect(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["tier"] == "SOFT"
    assert row["clip"] == "02_house_tour_jeplo"
    assert row["still share"] == "83%"
    assert row["standing"] == "57%"
    assert row["fall"] == "none"
    assert row["penetration"] == "0.55% of steps, 0.05 m"
    assert row["arm stowed"] == "0.071 / 0.071 rad"
    assert row["soft_notes"] == 1 and row["hard_problems"] == 0


def test_a_fall_and_a_missing_audit_are_reported_honestly(tmp_path):
    clip = tmp_path / "01_house_tour_ppo.mp4"
    clip.write_bytes(b"")
    write(tmp_path, "01_house_tour_ppo",
          qa(tier="FAIL", clip=str(clip), still=0.5, stationary=0.9, fallen=True, arm_dev=0.4,
             problems=["gate v3 fall: the run logged a fall (3 steps)"]))
    row = card.collect(tmp_path)[0]
    assert row["tier"] == "FAIL"
    assert row["fall"] == "yes"
    assert row["penetration"] == "--", "no audit file means no penetration claim"
    assert row["hard_problems"] == 1


def test_the_card_renders_to_a_png(tmp_path):
    clip = tmp_path / "02_house_tour_jeplo.mp4"
    clip.write_bytes(b"")
    write(tmp_path, "02_house_tour_jeplo",
          qa(tier="SOFT", clip=str(clip), still=0.83, stationary=0.57, fallen=False, arm_dev=0.071))
    rows = card.collect(tmp_path)
    out = card.render(rows, tmp_path / "results.png",
                      ab={"line": "limiter off: 1 falls in 10 runs; limiter on: 0 falls in 10 runs"})
    assert out.is_file() and out.stat().st_size > 5000
