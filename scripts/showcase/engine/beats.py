"""Explainer beats: layout with measured boxes, drawing, and the small line-art icons."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ..engine.style import Style, _blend_rect, ease_out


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
