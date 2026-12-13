"""Agentic computer-use planners driving the ephemeral VirtualComputer."""

import math
import re

from .tools import ToolResult


def _arc(cx, cy, rx, ry, start_deg, end_deg, steps=16):
    pts = []
    for i in range(steps + 1):
        deg = start_deg + (end_deg - start_deg) * (i / steps)
        rad = math.radians(deg)
        pts.append((cx + rx * math.cos(rad), cy + ry * math.sin(rad)))
    return pts


def _draw_anime_girl(vm):
    """Draw a stylized anime girl portrait by moving the virtual cursor stroke-by-stroke."""
    vm.paint.clear()

    # 1. Hair crown & flowing twin-tails
    vm.draw_stroke(_arc(29, 10, 15, 8, 195, 345, 22), color="#ff00a0", glyph="▓", label="hair_crown")
    vm.draw_stroke([(14, 9), (10, 14), (9, 20), (11, 24)], color="#ff00a0", glyph="▓", label="left_twintail")
    vm.draw_stroke([(44, 9), (48, 14), (49, 20), (47, 24)], color="#ff00a0", glyph="▓", label="right_twintail")
    vm.draw_stroke([(16, 10), (15, 16), (16, 21)], color="#ff00a0", glyph="▒", label="left_side_hair")
    vm.draw_stroke([(42, 10), (43, 16), (42, 21)], color="#ff00a0", glyph="▒", label="right_side_hair")

    # 2. Forehead bangs (spiky anime fringe)
    vm.draw_stroke([(17, 8), (20, 11), (23, 8), (26, 11), (29, 8), (32, 11), (35, 8), (38, 11), (41, 8)],
                   color="#ff00a0", glyph="▒", label="anime_bangs")

    # 3. Face jawline & chin
    vm.draw_stroke([(18, 11), (19, 16), (23, 19), (29, 21), (35, 19), (39, 16), (40, 11)],
                   color="#fcee0a", glyph="•", label="face_jawline")

    # 4. Big expressive anime eyes (upper lashes + glowing irises)
    vm.draw_stroke([(21, 13), (23, 12), (26, 13)], color="#00f0ff", glyph="▀", label="left_eyelash")
    vm.draw_stroke([(32, 13), (35, 12), (37, 13)], color="#00f0ff", glyph="▀", label="right_eyelash")
    vm.draw_stroke([(23, 14), (24, 14)], color="#00f0ff", glyph="◉", label="left_iris")
    vm.draw_stroke([(34, 14), (35, 14)], color="#00f0ff", glyph="◉", label="right_iris")

    # 5. Blush & smile
    vm.draw_stroke([(21, 16), (22, 16)], color="#ff00a0", glyph="=", label="left_blush")
    vm.draw_stroke([(36, 16), (37, 16)], color="#ff00a0", glyph="=", label="right_blush")
    vm.draw_stroke([(27, 18), (29, 19), (31, 18)], color="#fcee0a", glyph="~", label="smile")

    # 6. Neck & cyber-collar shoulders
    vm.draw_stroke([(27, 21), (27, 23)], color="#fcee0a", glyph="|", label="neck_left")
    vm.draw_stroke([(31, 21), (31, 23)], color="#fcee0a", glyph="|", label="neck_right")
    vm.draw_stroke([(17, 25), (23, 23), (29, 24), (35, 23), (41, 25)],
                   color="#00f0ff", glyph="═", label="cyber_collar")


def _draw_cat(vm):
    vm.paint.clear()
    vm.draw_stroke(_arc(29, 14, 12, 8, 0, 360, 28), color="#fcee0a", glyph="•", label="cat_head")
    vm.draw_stroke([(19, 9), (18, 3), (25, 7)], color="#ff00a0", glyph="▲", label="left_ear")
    vm.draw_stroke([(33, 7), (40, 3), (39, 9)], color="#ff00a0", glyph="▲", label="right_ear")
    vm.draw_stroke([(24, 12), (24, 13)], color="#00f0ff", glyph="◉", label="left_eye")
    vm.draw_stroke([(34, 12), (34, 13)], color="#00f0ff", glyph="◉", label="right_eye")
    vm.draw_stroke([(29, 15)], color="#ff00a0", glyph="▼", label="nose")
    vm.draw_stroke([(26, 17), (29, 16), (32, 17)], color="#fcee0a", glyph="~", label="mouth")
    vm.draw_stroke([(12, 14), (20, 15)], color="#00f0ff", glyph="-", label="whiskers_left")
    vm.draw_stroke([(38, 15), (46, 14)], color="#00f0ff", glyph="-", label="whiskers_right")


def _draw_cyberpunk_city(vm):
    vm.paint.clear()
    # Neon moon
    vm.draw_stroke(_arc(48, 5, 4, 2, 0, 360, 16), color="#fcee0a", glyph="○", label="neon_moon")
    # Skyscrapers
    buildings = [
        (4, 12, 12, 24, "#00f0ff"),
        (14, 6, 23, 24, "#ff00a0"),
        (25, 10, 34, 24, "#fcee0a"),
        (36, 4, 45, 24, "#00f0ff"),
        (47, 13, 55, 24, "#ff00a0"),
    ]
    for x0, y0, x1, y1, col in buildings:
        vm.draw_stroke([(x0, y1), (x0, y0), (x1, y0), (x1, y1)], color=col, glyph="█", label=f"tower_{x0}")
        for wy in range(y0 + 2, y1 - 1, 3):
            vm.draw_stroke([(x0 + 2, wy), (x1 - 2, wy)], color="#fcee0a", glyph="▪", label="windows")
    # Rain horizon
    vm.draw_stroke([(2, 24), (56, 24)], color="#00f0ff", glyph="═", label="wet_street")


def _draw_heart(vm):
    vm.paint.clear()
    pts = []
    for i in range(41):
        t = (i / 40) * 2 * math.pi
        x = 16 * (math.sin(t) ** 3)
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((29 + x * 0.9, 13 + y * 0.6))
    vm.draw_stroke(pts, color="#ff00a0", glyph="♥", label="heart_curve")


def _draw_star(vm):
    vm.paint.clear()
    pts = []
    for i in range(11):
        r_x = 16 if i % 2 == 0 else 7
        r_y = 10 if i % 2 == 0 else 4.5
        ang = math.radians(-90 + i * 36)
        pts.append((29 + r_x * math.cos(ang), 13 + r_y * math.sin(ang)))
    vm.draw_stroke(pts, color="#fcee0a", glyph="★", label="five_point_star")


def _draw_house(vm):
    vm.paint.clear()
    vm.draw_stroke([(14, 12), (29, 4), (44, 12)], color="#ff00a0", glyph="▓", label="roof")
    vm.draw_stroke([(16, 12), (16, 23), (42, 23), (42, 12)], color="#00f0ff", glyph="█", label="walls")
    vm.draw_stroke([(26, 23), (26, 17), (32, 17), (32, 23)], color="#fcee0a", glyph="▒", label="door")
    vm.draw_stroke([(19, 15), (23, 15), (23, 18), (19, 18), (19, 15)], color="#fcee0a", glyph="□", label="window")


def run_paint_agent(vm, subject):
    """Drive the virtual Paint app with cursor movements to draw the requested subject."""
    start_idx = len(vm.action_log)
    low = subject.lower()

    vm.open_app("paint")
    vm.click(90, 60, label="brush_tool")

    if "anime" in low or "girl" in low or "waifu" in low or "portrait" in low:
        label = "anime_girl"
        _draw_anime_girl(vm)
    elif "cat" in low or "kitty" in low or "neko" in low:
        label = "cat"
        _draw_cat(vm)
    elif "city" in low or "cyberpunk" in low or "skyline" in low:
        label = "cyberpunk_city"
        _draw_cyberpunk_city(vm)
    elif "heart" in low:
        label = "heart"
        _draw_heart(vm)
    elif "house" in low or "home" in low:
        label = "house"
        _draw_house(vm)
    else:
        label = re.sub(r"[^a-z0-9_]+", "_", low).strip("_") or "neon_star"
        _draw_star(vm)

    svg_path = f"/home/sai/art/{label}.svg"
    vm.write_file(svg_path, vm.paint.to_svg(title=label))

    ascii_art = vm.paint.render_ascii()
    steps = vm.action_log[start_idx:]
    return ToolResult(
        name="computer_use",
        ok=True,
        output=f"Drew '{subject}' in CyberPaint ({len(vm.paint.strokes)} cursor strokes) and saved {svg_path}",
        meta={
            "app": "paint",
            "subject": subject,
            "svg_path": svg_path,
            "strokes": len(vm.paint.strokes),
            "ascii_art": ascii_art,
            "steps": [(s.action, s.detail) for s in steps],
        },
    )


def run_browser_agent(vm, query):
    """Drive the virtual sandboxed browser to search or navigate the live web."""
    start_idx = len(vm.action_log)
    vm.open_app("browser")
    vm.click(420, 48, label="address_bar")
    vm.type_text(query)
    vm.press_key("Enter")

    is_url = bool(re.match(r"^(?:https?://)?[a-z0-9.-]+\.[a-z]{2,}(?:/\S*)?$", query.strip(), re.I))
    if is_url:
        ok, text = vm.browser.navigate(query.strip())
        vm.scroll(120)
        summary = vm.browser.viewport_text(500)
        results = [{"title": vm.browser.page_title, "url": vm.browser.current_url, "snippet": summary}] if ok else []
    else:
        ok, results = vm.browser.search(query.strip())
        vm.scroll(180)
        if ok and results:
            top = results[:3]
            lines = []
            for r in top:
                snip = r["snippet"][:180] + ("..." if len(r["snippet"]) > 180 else "")
                lines.append(f"{r['title']}: {snip}" if snip else r["title"])
            summary = " | ".join(lines)
        else:
            summary = vm.browser.page_text

    vm._log("read_viewport", f"Captured {len(summary)} chars from [{vm.browser.page_title}]")
    steps = vm.action_log[start_idx:]

    return ToolResult(
        name="computer_use",
        ok=ok,
        output=summary,
        error="" if ok else summary,
        meta={
            "app": "browser",
            "query": query,
            "url": vm.browser.current_url,
            "results": results,
            "steps": [(s.action, s.detail) for s in steps],
        },
    )


def run_notes_agent(vm, mode, content=""):
    """Drive the virtual Notes app & ephemeral VFS."""
    start_idx = len(vm.action_log)
    vm.open_app("notes")

    if mode == "write":
        vm.click(320, 220, label="notes_editor")
        vm.type_text(content)
        vm.write_file("/home/sai/notes.txt", vm.notes_buffer)
        out = f"Saved note to /home/sai/notes.txt ({len(vm.notes_buffer)} chars)"
    elif mode == "read":
        existing = vm.read_file("/home/sai/notes.txt")
        out = existing if existing else "(no notes saved in this ephemeral run yet)"
    elif mode == "list":
        files = vm.list_files()
        out = ", ".join(files)
    else:
        vm.reset()
        out = "Virtual sandboxed computer wiped and rebooted cleanly."

    steps = vm.action_log[start_idx:]
    return ToolResult(
        name="computer_use",
        ok=True,
        output=out,
        meta={
            "app": "notes",
            "mode": mode,
            "steps": [(s.action, s.detail) for s in steps],
        },
    )
