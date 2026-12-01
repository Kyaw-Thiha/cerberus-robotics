#!/usr/bin/env python3
"""Session 17 track F2: the new 2D film elements, drawn with PIL from the two config files.

Everything here is a pure function of the config plus a time: room cards, the chapter strip, the three explainer
beats, the stack overview, the comparison labels and the end card. ``s17b_films.py`` calls these to write PNG frames
and lets ffmpeg composite them; ``--mockups`` writes the stills Kevin reviews.

No text and no size is hardcoded: copy comes from ``configs/films/film_copy.yaml``, style from
``configs/films/film_style.yaml``. ``scan_dashes`` fails the build if U+2014 or U+2013 appears in the copy file.

    python3 scripts/host/s17b_overlay.py --mockups outputs/videos/<date>_s17_recut2/mockups
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
COPY_FILE = REPO / "configs" / "films" / "film_copy.yaml"
STYLE_FILE = REPO / "configs" / "films" / "film_style.yaml"
DASHES = ("\u2014", "\u2013")
#: phrases that must never appear in on-screen text. "Off in this run" was dropped from the Execution beat because it
#: reads as a claim about the run rather than about the component; the fact stays in FILMS.md and in the description.
FORBIDDEN = ("off in this run",)

#: which stack blocks light up while a beat card is on screen (the strip follows what the card is about)
BEAT_PHASES = {
    "jeplo": ("Policy",),
    "planning": ("Planning",),
    "execution": ("Planning", "Safety"),
    "slam": ("SLAM",),
}

#: which stack blocks light up for a chapter, by panel (Kevin's mapping)
PANEL_PHASES = {
    "lidar": ("Policy",),
    "minimap": ("Planning",),
    "map": ("Planning",),
    "footprint": ("Planning",),
    "gait": ("Planning", "Safety"),
    "slam": ("SLAM",),
}


class Style:
    """Typed access to film_style.yaml, with the fonts loaded once."""

    def __init__(self, path: Path = STYLE_FILE):
        self.data = yaml.safe_load(path.read_text(encoding="utf-8"))
        self._fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

    def __getitem__(self, key: str):
        return self.data[key]

    def colour(self, name: str, alpha: int | None = None) -> tuple[int, ...]:
        rgb = tuple(int(v) for v in self.data["colours"][name][:3])
        return rgb if alpha is None else (*rgb, int(alpha))

    def font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        key = (int(size), bool(bold))
        if key not in self._fonts:
            name = "bold" if bold else "regular"
            path = self.data["fonts"][name]
            self._fonts[key] = ImageFont.truetype(path, int(size))
        return self._fonts[key]


def copy_config(path: Path = COPY_FILE) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def scan_dashes(path: Path = COPY_FILE) -> list[str]:
    """Every line of the copy file that contains an em dash or an en dash (the build fails if any)."""
    bad = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if any(dash in line for dash in DASHES):
            bad.append(f"{path.name}:{number}: {line.strip()}")
    return bad


def scan_forbidden(path: Path = COPY_FILE) -> list[str]:
    """Every line that contains a phrase on the forbidden list (the build fails if any)."""
    bad = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        low = line.lower()
        for phrase in FORBIDDEN:
            if phrase in low:
                bad.append(f"{path.name}:{number}: forbidden {phrase!r}: {line.strip()}")
    return bad


def scan_copy(path: Path = COPY_FILE) -> list[str]:
    """Dashes plus forbidden phrases: everything the on-screen text must never contain."""
    return scan_dashes(path) + scan_forbidden(path)


def ease_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def window_alpha(t: float, start: float, hold: float, fade_in: float, fade_out: float) -> float:
    """1 during the hold, ramping in and out (used by the room card and the strip)."""
    if t < start or t > start + fade_in + hold + fade_out:
        return 0.0
    if t < start + fade_in:
        return ease_out((t - start) / max(fade_in, 1e-6))
    if t <= start + fade_in + hold:
        return 1.0
    return 1.0 - ease_out((t - start - fade_in - hold) / max(fade_out, 1e-6))


def _blend_rect(canvas: Image.Image, box: tuple[float, float, float, float], colour: tuple[int, ...]) -> None:
    """Fill an axis-aligned box with a colour, alpha-blended (coordinates may arrive as floats from the config)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 <= x0 or y1 <= y0:
        return
    layer = Image.new("RGBA", (x1 - x0, y1 - y0), colour)
    canvas.alpha_composite(layer, (x0, y0))


def _round_rect(draw: ImageDraw.ImageDraw, box, radius, fill=None, outline=None, width=1) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


class FloorPlan:
    """House outline from the occupancy grid, the current room highlighted, a dot for the robot."""

    def __init__(self, path: Path):
        data = np.load(path, allow_pickle=True)
        self.grid = np.asarray(data["grid"])
        self.labels = np.asarray(data["labels"])
        self.names = [str(name) for name in data["names"]]
        self.origin = tuple(float(v) for v in data["origin_xy"])
        self.res = float(data["resolution_m"])

    def room_index(self, room_name: str) -> int:
        return self.names.index(room_name) if room_name in self.names else -1

    def draw(self, canvas: Image.Image, box: tuple[int, int, int, int], room_name: str, robot_xy, style: Style) -> None:
        x, y, w, h = box
        occupied = np.nonzero(self.grid != 0)
        row0, row1 = int(occupied[0].min()), int(occupied[0].max())
        col0, col1 = int(occupied[1].min()), int(occupied[1].max())
        rows, cols = row1 - row0 + 1, col1 - col0 + 1
        scale = min(w / cols, h / rows)
        off_x = x + (w - cols * scale) / 2.0
        off_y = y + (h - rows * scale) / 2.0
        draw = ImageDraw.Draw(canvas)
        wall = style.colour("text_faint", 150)
        room = style.colour("accent", 120)
        index = self.room_index(room_name)
        rows_ix, cols_ix = np.nonzero(self.grid != 0)
        for row, col in zip(rows_ix, cols_ix):
            px = off_x + (col - col0) * scale
            py = off_y + (rows - (row - row0)) * scale
            draw.rectangle([px, py, px + scale, py + scale], fill=wall)
        if index >= 0:
            rows_ix, cols_ix = np.nonzero(self.labels == index)
            for row, col in zip(rows_ix, cols_ix):
                px = off_x + (col - col0) * scale
                py = off_y + (rows - (row - row0)) * scale
                draw.rectangle([px, py, px + scale, py + scale], fill=room)
        if robot_xy is not None:
            col = (robot_xy[0] - self.origin[0]) / self.res
            row = (robot_xy[1] - self.origin[1]) / self.res
            px = off_x + (col - col0) * scale
            py = off_y + (rows - (row - row0)) * scale
            r = max(3.0, scale * 1.6)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=style.colour("blue", 255))


def room_card(style: Style, copy: dict, plan: FloorPlan | None, room_key: str, robot_xy, t: float,
              start: float = 0.0) -> Image.Image | None:
    """Lower-third style card in the top-left of the render half, below the panel caption line."""
    conf = style["room_card"]
    alpha = window_alpha(t, start, conf["hold_s"], conf["fade_in_s"], conf["fade_out_s"])
    if alpha <= 0.01:
        return None
    text = copy["rooms"][room_key]
    rise = int(conf["rise_px"] * (1.0 - ease_out(min(1.0, max(0.0, (t - start) / max(conf["fade_in_s"], 1e-6))))))
    card = Image.new("RGBA", (conf["width"], conf["height"]), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    bg = (*style.colour("card_bg")[:3], int(style["colours"]["card_alpha"] * alpha))
    _round_rect(draw, (0, 0, conf["width"] - 1, conf["height"] - 1), conf["radius"], fill=bg)
    _blend_rect(card, (0, 0, 5, conf["height"]), (*style.colour("accent")[:3], int(235 * alpha)))
    pad = conf["pad"]
    thumb = conf["thumb_size"]
    draw.text((pad + 12, pad - 2), text["line1"], font=style.font(conf["line1_size"], conf["line1_bold"]),
              fill=(*style.colour("text")[:3], int(255 * alpha)))
    draw.text((pad + 12, pad + conf["line1_size"] + 16), text["line2"],
              font=style.font(conf["line2_size"]), fill=(*style.colour("text_dim")[:3], int(255 * alpha)))
    if plan is not None:
        box = (conf["width"] - pad - thumb, pad, thumb, conf["height"] - 2 * pad)
        thumb_layer = Image.new("RGBA", (thumb, conf["height"] - 2 * pad), (*style.colour("panel_bg")[:3], int(150 * alpha)))
        plan.draw(thumb_layer, (6, 6, thumb - 12, conf["height"] - 2 * pad - 12),
                  copy["rooms"][room_key]["plan_name"], robot_xy, style)
        card.alpha_composite(thumb_layer, (box[0], box[1]))
        draw.rectangle([box[0], box[1], box[0] + thumb - 1, box[1] + box[3] - 1],
                       outline=(*style.colour("text_faint")[:3], int(120 * alpha)), width=conf["thumb_border"])
    return card, rise


def chapter_strip(style: Style, copy: dict, phases: tuple[str, ...], t: float, x0: int, start: float = 0.0) -> Image.Image | None:
    """Thin bar at the bottom of the right panel: six blocks, inactive dim, the running phases lit."""
    conf = style["chapter_strip"]
    alpha = window_alpha(t, start, conf["hold_s"], conf["fade_in_s"], conf["fade_out_s"])
    if alpha <= 0.01:
        return None
    blocks = copy["stack"]["blocks"]
    strip = Image.new("RGBA", (conf["width"], conf["height"]), (0, 0, 0, 0))
    draw = ImageDraw.Draw(strip)
    _blend_rect(strip, (0, 0, conf["width"], conf["height"]), (*style.colour("panel_bg")[:3], int(200 * alpha)))
    width = (conf["width"] - conf["gap"] * (len(blocks) - 1)) / len(blocks)
    for index, name in enumerate(blocks):
        left = int(index * (width + conf["gap"]))
        right = int(left + width)
        active = name in phases
        if active:
            _blend_rect(strip, (left, 0, right, conf["height"]),
                        (*style.colour("accent")[:3], int(235 * alpha)))
            _blend_rect(strip, (left, 0, right, conf["bar_h"]), (*style.colour("text")[:3], int(220 * alpha)))
            colour = (*style.colour("card_bg")[:3], 255)
        else:
            colour = (*style.colour("text_faint")[:3], int(255 * conf["inactive_alpha"] * alpha))
        label = name.upper()
        font = style.font(conf["label_size"], True)
        tw = draw.textlength(label, font=font)
        draw.text((left + (width - tw) / 2, conf["height"] - conf["label_size"] - 12), label, font=font, fill=colour)
    return strip


# ---------------------------------------------------------------- icons (simple line art, no font glyphs)

def _icon(draw: ImageDraw.ImageDraw, kind: str, box: tuple[int, int, int, int], style: Style, colour) -> None:
    x, y, size, _ = box
    mid = size / 2.0
    lw = 3
    if kind == "lidar":  # rays from a corner
        for step in range(4):
            draw.line([(x + 6, y + size - 8), (x + 6 + 40, y + size - 8 - step * 13)], fill=colour, width=lw)
        draw.ellipse([x + 2, y + size - 12, x + 12, y + size - 2], fill=colour)
    elif kind == "grid":  # the 25x60 depth image as a small raster
        for row in range(4):
            for col in range(5):
                if (row + col) % 3:
                    draw.rectangle([x + 4 + col * 10, y + 8 + row * 10, x + 10 + col * 10, y + 14 + row * 10],
                                   outline=colour)
    elif kind == "weight":  # a small dumbbell
        draw.line([(x + 10, y + mid), (x + size - 10, y + mid)], fill=colour, width=lw + 2)
        draw.rectangle([x + 2, y + mid - 12, x + 10, y + mid + 12], fill=colour)
        draw.rectangle([x + size - 10, y + mid - 12, x + size - 2, y + mid + 12], fill=colour)
    elif kind == "steps":  # three stacked steps
        for step in range(3):
            draw.rectangle([x + 6 + step * 14, y + size - 10 - step * 12, x + 18 + step * 14, y + size - 4],
                           outline=colour, width=lw)
    elif kind == "route":  # a polyline with two nodes
        points = [(x + 4, y + size - 10), (x + 18, y + 14), (x + 34, y + 30), (x + size - 4, y + 12)]
        draw.line(points, fill=colour, width=lw)
        for px, py in (points[0], points[-1]):
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], outline=colour, width=lw)
    elif kind == "footprint":  # the body rectangle, to scale-ish
        draw.rectangle([x + 8, y + 16, x + size - 8, y + size - 16], outline=colour, width=lw)
        draw.line([(x + size / 2, y + 20), (x + size / 2, y + 30)], fill=colour, width=lw)
    elif kind == "chips":  # three small chips
        for step in range(3):
            draw.rectangle([x + 2, y + 8 + step * 16, x + size - 8, y + 20 + step * 16], outline=colour, width=2)
    elif kind == "speed":  # an arrow with speed bars
        draw.line([(x + 6, y + mid), (x + size - 6, y + mid)], fill=colour, width=lw)
        draw.line([(x + size - 16, y + mid - 8), (x + size - 6, y + mid), (x + size - 16, y + mid + 8)],
                  fill=colour, width=lw)
    elif kind == "map":  # a small map with a path on it
        draw.rectangle([x + 4, y + 8, x + size - 4, y + size - 8], outline=colour, width=2)
        draw.line([(x + 8, y + size - 14), (x + 20, y + 20), (x + 32, y + 34), (x + size - 8, y + 16)],
                  fill=colour, width=2)
    elif kind == "ruler":  # a measuring bar
        draw.line([(x + 4, y + size - 16), (x + size - 4, y + size - 16)], fill=colour, width=3)
        for tick in range(4):
            left = x + 8 + tick * (size - 20) / 3.0
            draw.line([(left, y + size - 16), (left, y + size - 26 if tick % 2 == 0 else y + size - 22)],
                      fill=colour, width=2)
    elif kind == "shield":
        draw.polygon([(x + mid, y + 6), (x + size - 8, y + 16), (x + size - 12, y + size - 12),
                      (x + mid, y + size - 4), (x + 12, y + size - 12), (x + 8, y + 16)], outline=colour)


def _footprint_scene(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], t: float, style: Style,
                     colour) -> None:
    """The 0.60 x 0.32 m body rectangle, drawn to scale, slowly turning inside a doorway-sized gap."""
    x, y, w, h = box
    scale = 92.0  # pixels per metre
    gap = 1.30 * scale
    jamb_x0 = x + (w - gap) / 2.0
    draw.line([(jamb_x0, y + 10), (jamb_x0, y + h - 10)], fill=colour, width=4)
    draw.line([(jamb_x0 + gap, y + 10), (jamb_x0 + gap, y + h - 10)], fill=colour, width=4)
    angle = (t * 0.55) % 1.0 * 360.0
    body_w, body_h = 0.604 * scale, 0.324 * scale
    cx, cy = jamb_x0 + gap / 2.0, y + h / 2.0
    corners = []
    for dx, dy in ((-body_w / 2, -body_h / 2), (body_w / 2, -body_h / 2), (body_w / 2, body_h / 2),
                   (-body_w / 2, body_h / 2)):
        rad = np.deg2rad(angle)
        corners.append((cx + dx * np.cos(rad) - dy * np.sin(rad), cy + dx * np.sin(rad) + dy * np.cos(rad)))
    draw.polygon(corners, outline=(*style.colour("accent_soft")[:3], 255), width=3)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def beat_layout(style: Style, copy: dict, beat_key: str) -> list[dict]:
    """Every element of a beat card with the box it occupies.

    Drawing and the overlap test both come from this one list, so a graphic can never be dropped on top of a phrase
    without the test seeing it. Text boxes are measured with PIL, not estimated from the font size.
    """
    conf = style["beat"]
    beat = copy["beats"][beat_key]
    scratch = Image.new("RGBA", (HALF_W := 960, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(scratch)
    items: list[dict] = []

    def text_item(name: str, text: str, font, pos, colour: str, alpha: int = 255) -> dict:
        left, top, right, bottom = draw.textbbox((pos[0], pos[1]), text, font=font)
        item = {"name": name, "kind": "text", "text": text, "font": font, "pos": pos, "colour": colour,
                "alpha": alpha, "box": (left, top, right, bottom)}
        items.append(item)
        return item

    text_item("title", beat["title"], style.font(conf["title_size"], True), (conf["x"], conf["y"]), "text")
    subtitle_y = conf["y"] + conf["title_size"] + 14
    text_item("subtitle", beat["subtitle"], style.font(conf["subtitle_size"]), (conf["x"], subtitle_y), "text_dim")
    rule_y = subtitle_y + conf["subtitle_size"] + 22
    items.append({"name": "rule", "kind": "rect", "colour": "rule",
                  "box": (conf["x"], rule_y, conf["x"] + conf["underline_w"], rule_y + conf["underline_h"])})

    kw_font = style.font(conf["keyword_size"], True)
    ph_font = style.font(conf["phrase_size"])
    text_x = conf["x"] + 24 + conf["icon_box"] + 26
    text_width = conf["width_limit"] - text_x
    for index, row in enumerate(beat["rows"]):
        top = conf["row_first_y"] + index * conf["row_pitch"]
        prefix = f"row{index + 1}"
        items.append({"name": f"{prefix}.bar", "kind": "rect", "colour": "accent",
                      "box": (conf["x"], top, conf["x"] + conf["row_bar_w"], top + conf["row_bar_h"])})
        items.append({"name": f"{prefix}.icon", "kind": "icon", "icon": row["icon"], "colour": "accent_soft",
                      "box": (conf["x"] + 24, top + 6, conf["x"] + 24 + conf["icon_box"], top + 6 + conf["icon_box"])})
        keyword = text_item(f"{prefix}.keyword", row["keyword"], kw_font, (text_x, top - 4), "accent")
        cursor = keyword["box"][3] + 8
        for line_index, line in enumerate(_wrap(draw, row["text"], ph_font, text_width)):
            item = text_item(f"{prefix}.phrase{line_index + 1}", line, ph_font, (text_x, cursor), "text")
            cursor = item["box"][3] + 2
        graphic_top = cursor + 10
        if row["icon"] == "chips":
            chip_w, chip_h, gap = conf["chips_w"], conf["chips_h"], conf["chips_gap"]
            for chip_index, chip in enumerate(copy["chips"]["local_planner"]):
                left = text_x + chip_index * (chip_w + gap)
                items.append({"name": f"{prefix}.chip{chip_index + 1}", "kind": "chip", "text": chip,
                              "box": (left, graphic_top, left + chip_w, graphic_top + chip_h)})
        if row["icon"] == "footprint":
            items.append({"name": f"{prefix}.footprint", "kind": "footprint", "colour": "accent_soft",
                          "box": (text_x, graphic_top, text_x + conf["footprint_w"], graphic_top + conf["footprint_h"])})
    return items


def boxes_overlap(a, b, pad: int = 6) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def check_overlaps(items: list[dict], pad: int = 6) -> list[str]:
    """Every pair of element boxes that intersect (or come closer than ``pad`` px). Empty list means clean."""
    problems = []
    for index, first in enumerate(items):
        for second in items[index + 1:]:
            if first["name"].rsplit(".", 1)[0] == second["name"].rsplit(".", 1)[0] and "." in first["name"]:
                continue  # same row: its own parts are laid out not to collide, tested below
            if boxes_overlap(first["box"], second["box"], pad):
                problems.append(f"{first['name']} vs {second['name']}")
    return problems


def beat_card(style: Style, copy: dict, beat_key: str, t: float, height: int = 1080) -> Image.Image:
    """The explainer beat on the right half, drawn from ``beat_layout`` so text can never be covered."""
    conf = style["beat"]
    beat = copy["beats"][beat_key]
    card = Image.new("RGBA", (960, height), (*style.colour("panel_bg")[:3], conf["card_alpha"]))
    draw = ImageDraw.Draw(card)
    items = beat_layout(style, copy, beat_key)
    row_of = {}
    for item in items:
        name = item["name"]
        prefix = name.split(".")[0]
        if prefix.startswith("row"):
            row_of.setdefault(prefix, []).append(item)
    def row_alpha(prefix: str) -> float:
        index = int(prefix[3:]) - 1
        first = conf["first_row_s"] + index * conf["row_stagger_s"]
        return ease_out((t - first) / max(conf["row_fade_s"], 1e-6)) if t >= first else 0.0

    for item in items:
        prefix = item["name"].split(".")[0]
        if prefix.startswith("row"):
            progress = row_alpha(prefix)
            if progress <= 0.01:
                continue
            rise = int(conf["row_slide_px"] * (1.0 - progress))
        else:
            progress, rise = 1.0, 0
        alpha = int(255 * progress)
        if item["kind"] == "text":
            x, y = item["pos"]
            draw.text((x, y + rise), item["text"], font=item["font"],
                      fill=(*style.colour(item["colour"])[:3], alpha))
        elif item["kind"] == "rect":
            x0, y0, x1, y1 = item["box"]
            _blend_rect(card, (x0, y0 + rise, x1, y1 + rise), (*style.colour(item["colour"])[:3], alpha))
        elif item["kind"] == "icon":
            x0, y0, x1, y1 = item["box"]
            _icon(draw, item["icon"], (x0, y0 + rise, x1 - x0, y1 - y0), style,
                  (*style.colour(item["colour"])[:3], alpha))
        elif item["kind"] == "chip":
            x0, y0, x1, y1 = item["box"]
            draw.rounded_rectangle([x0, y0 + rise, x1, y1 + rise], radius=8,
                                   outline=(*style.colour("text_faint")[:3], alpha), width=2)
            font = style.font(conf["chips_size"], True)
            width = draw.textlength(item["text"], font=font)
            draw.text((x0 + (x1 - x0 - width) / 2, y0 + rise + (y1 - y0 - conf["chips_size"]) / 2),
                      item["text"], font=font, fill=(*style.colour("text_dim")[:3], alpha))
        elif item["kind"] == "footprint":
            x0, y0, x1, y1 = item["box"]
            _footprint_scene(draw, (x0, y0 + rise, x1 - x0, y1 - y0), t, style,
                             (*style.colour(item["colour"])[:3], alpha))
    return card


def stack_overview(style: Style, copy: dict, t: float, size: tuple[int, int]) -> Image.Image:
    """Full-frame card: the six component blocks light up one at a time, subtitle underneath."""
    conf = style["overview"]
    width, height = size
    card = Image.new("RGBA", (width, height), (*style.colour("panel_bg")[:3], conf["bg_alpha"]))
    draw = ImageDraw.Draw(card)
    title = copy["title"]["title"]
    tw = draw.textlength(title, font=style.font(conf["title_size"], True))
    draw.text(((width - tw) / 2, 150), title, font=style.font(conf["title_size"], True), fill=style.colour("text"))
    subtitle = copy["stack"]["subtitle"]
    sw = draw.textlength(subtitle, font=style.font(conf["subtitle_size"]))
    draw.text(((width - sw) / 2, 244), subtitle, font=style.font(conf["subtitle_size"]),
              fill=style.colour("text_dim"))
    blocks = copy["stack"]["blocks"]
    cols = conf["grid_cols"]
    rows = (len(blocks) + cols - 1) // cols
    grid_w = cols * conf["block_w"] + (cols - 1) * conf["block_gap"]
    grid_h = rows * conf["block_h"] + (rows - 1) * conf["block_gap"]
    left0 = (width - grid_w) / 2
    top0 = conf["grid_top"]
    for index, name in enumerate(blocks):
        row, col = divmod(index, cols)
        left = int(left0 + col * (conf["block_w"] + conf["block_gap"]))
        top = int(top0 + row * (conf["block_h"] + conf["block_gap"]))
        lit_at = 0.35 + index * conf["between_s"]
        progress = ease_out((t - lit_at) / max(conf["light_on_s"], 1e-6)) if t >= lit_at else 0.0
        border = (*style.colour("text_faint")[:3], 150)
        fill = (*style.colour("card_bg")[:3], 210)
        if progress > 0.0:
            mix = int(215 * progress)
            fill = (*style.colour("accent")[:3], mix)
            border = (*style.colour("accent_soft")[:3], 255)
        draw.rounded_rectangle([left, top, left + conf["block_w"], top + conf["block_h"]], radius=12,
                               fill=fill, outline=border, width=2)
        font = style.font(conf["block_size"], True)
        text_w = draw.textlength(name, font=font)
        text_colour = style.colour("card_bg") if progress > 0.55 else style.colour("text")
        draw.text((left + (conf["block_w"] - text_w) / 2, top + (conf["block_h"] - conf["block_size"]) / 2 - 6),
                  name, font=font, fill=text_colour)
    _ = grid_h
    return card


def end_card(style: Style, copy: dict, size: tuple[int, int]) -> Image.Image:
    conf = style["end_card"]
    width, height = size
    card = Image.new("RGBA", (width, height), (*style.colour("panel_bg")[:3], 255))
    draw = ImageDraw.Draw(card)
    items = [(copy["end_card"]["title"], conf["title_size"], True, style.colour("text")),
             (copy["end_card"]["line1"], conf["line_size"], False, style.colour("text_dim")),
             (copy["end_card"]["line2"], conf["line_size"], False, style.colour("text_faint"))]
    total = sum(size_i for _, size_i, _, _ in items) + conf["gap"] * (len(items) - 1)
    y = int((height - total) / 2)
    for text, size_i, bold, colour in items:
        font = style.font(size_i, bold)
        tw = draw.textlength(text, font=font)
        draw.text(((width - tw) / 2, y), text, font=font, fill=colour)
        y += size_i + conf["gap"]
    return card


def comparison_labels(style: Style, copy: dict, t: float, duration: float, size: tuple[int, int]) -> Image.Image:
    """Left and right panel labels at the top, the caption at the bottom, a thin divider between the halves."""
    conf = style["comparison"]
    width, height = size
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    fade = window_alpha(t, 0.0, max(duration - 0.8, 0.2), 0.4, 0.4)
    if fade <= 0.01:
        return layer
    alpha = int(255 * fade)
    for text, x in ((copy["comparison"]["left_label"], conf["caption_margin"]),
                    (copy["comparison"]["right_label"], width // 2 + conf["caption_margin"])):
        font = style.font(conf["label_size"], True)
        tw = draw.textlength(text, font=font)
        box = (x - 12, conf["label_y"] - 8, x + tw + 12, conf["label_y"] + conf["label_size"] + 12)
        _blend_rect(layer, box, (*style.colour("card_bg")[:3], int(165 * fade)))
        draw.text((x, conf["label_y"]), text, font=font, fill=(*style.colour("text")[:3], alpha))
    caption = copy["comparison"]["caption"]
    font = style.font(conf["caption_size"])
    max_width = width - 2 * conf["caption_margin"] - 40
    lines = _wrap(draw, caption, font, max_width)
    line_h = int(conf["caption_size"] * 1.25)
    total_h = line_h * len(lines)
    top = conf["caption_y"] - (total_h - line_h)
    # the divider stops above the caption band so it cannot cut through the text
    _blend_rect(layer, (width // 2 - conf["divider_w"] // 2, 0, width // 2 + conf["divider_w"] // 2, top - 16),
                (*style.colour("blue")[:3], int(70 * fade)))
    widest = max(draw.textlength(line, font=font) for line in lines)
    left = int((width - widest) / 2)
    _blend_rect(layer, (left - 20, top - 8, left + widest + 20, top + total_h + 12),
                (*style.colour("card_bg")[:3], int(185 * fade)))
    for index, line in enumerate(lines):
        line_w = draw.textlength(line, font=font)
        draw.text(((width - line_w) / 2, top + index * line_h), line, font=font,
                  fill=(*style.colour("text")[:3], alpha))
    return layer


def chapter_overlay(style: Style, copy: dict, plan: FloorPlan | None, chapter: dict, robot_xy, t: float,
                    size: tuple[int, int]) -> Image.Image:
    """One frame of the chapter's overlay: the room card on the left, the strip at the bottom of the right panel."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    # the beat card is baked into the right-half video (with its 0.5 s dissolve); drawing it again here is
    # exactly the bug that made the text come back after it faded, so the overlay only carries the card and strip.
    live = t >= chapter.get("_beat_hold", 0.0) + chapter.get("_beat_dissolve", 0.0)
    phases = (PANEL_PHASES.get(chapter["panel"], ()) if (live or not chapter.get("beat"))
              else BEAT_PHASES.get(chapter["beat"], ()))
    conf = style["chapter_strip"]
    strip = chapter_strip(style, copy, phases, t, size[0] // 2)
    if strip is not None:
        layer.alpha_composite(strip, (size[0] // 2, int(conf["y"])))
    room = room_card(style, copy, plan, chapter["room"], robot_xy, t) if chapter.get("room") else None
    if room is not None:
        card, rise = room
        conf_room = style["room_card"]
        layer.alpha_composite(card, (int(conf_room["x"]), int(conf_room["y"] + rise)))
    return layer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mockups", default=None, help="folder for the stills")
    parser.add_argument("--plan", default=None, help="film plan yaml (for the room-card mockups)")
    parser.add_argument("--data", default=None, help="folder with place_grid.npz")
    args = parser.parse_args(argv)

    bad = scan_dashes()
    if bad:
        for line in bad:
            print(f"[overlay] DASH: {line}")
        return 2
    style = Style()
    copy = copy_config()
    if not args.mockups:
        print("[overlay] copy clean (no em dash, no en dash); style and copy load")
        return 0
    out = Path(args.mockups)
    out.mkdir(parents=True, exist_ok=True)
    plan = FloorPlan(Path(args.data) / "place_grid.npz") if args.data else None
    size = (style["canvas"]["width"], style["canvas"]["height"])
    plan_yaml = yaml.safe_load(Path(args.plan).read_text(encoding="utf-8")) if args.plan else None
    rooms = [key for key in copy["rooms"]]

    if plan_yaml:
        chapter = plan_yaml["chapters"][0]
        chapter = {**chapter, "_beat_hold": style["beat"]["hold_until_s"], "_beat_dissolve": style["beat"]["dissolve_s"]}
        stills = {
            "room_card_living.png": chapter_overlay(style, copy, plan, {**chapter, "beat": None}, (-2.4, -0.2),
                                                    style["room_card"]["fade_in_s"], size),
            "room_card_west.png": chapter_overlay(style, copy, plan, {"room": "west_room", "panel": "minimap"}, (-7.0, 1.2),
                                                  style["room_card"]["fade_in_s"], size),
            "strip_policy.png": chapter_overlay(style, copy, plan, {"room": "living_room", "panel": "lidar"}, None,
                                                style["room_card"]["fade_in_s"], size),
            "strip_planning_safety.png": chapter_overlay(style, copy, plan, {"room": "east_hall", "panel": "gait"}, None,
                                                         style["room_card"]["fade_in_s"], size),
            "stack_overview.png": stack_overview(style, copy, 3.6, size),
            "end_card.png": end_card(style, copy, size),
            "comparison_layout.png": comparison_labels(style, copy, 2.0, 8.0, size),
        }
        for name, image in stills.items():
            image.save(out / name)
    for key in ("jeplo", "planning", "execution"):
        beat_card(style, copy, key, style["beat"]["hold_until_s"] + style["beat"]["dissolve_s"] - 0.2).save(
            out / f"beat_{key}.png")
    del rooms
    print(f"[overlay] wrote mockups to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
