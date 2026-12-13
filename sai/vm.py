"""Ephemeral per-run virtual sandboxed computer (Paint, Browser, Notes, DeckTerm).

All state (screen buffer, cursor, open windows, virtual filesystem, browser
history) lives strictly in memory for a single SAI run and resets cleanly on
every new instance or explicit `reset()`.
"""

from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request


@dataclass
class VMActionLog:
    """Single low-level GUI action executed on the virtual computer."""

    action: str
    detail: str


# ── HTML text & search-result extractors (stdlib only) ──────────────
class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip = False
        self._chunks = []
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip = True
        elif t == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip = False
        elif t == "title":
            self._in_title = False
        elif t in ("p", "div", "li", "br", "h1", "h2", "h3", "tr"):
            self._chunks.append("\n")

    def handle_data(self, data):
        if self._skip:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_title:
            self.title += (" " if self.title else "") + cleaned
        self._chunks.append(cleaned + " ")

    def get_text(self):
        raw = "".join(self._chunks)
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return "\n".join(lines)


class _DDGLiteParser(HTMLParser):
    """Parse DuckDuckGo HTML / Lite search results into (title, url, snippet)."""

    def __init__(self):
        super().__init__()
        self.results = []
        self._in_link = False
        self._in_snippet = False
        self._cur_title = ""
        self._cur_url = ""
        self._cur_snippet = ""

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        cls = attr_map.get("class", "")
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            self._in_link = True
            self._cur_title = ""
            self._cur_url = attr_map.get("href", "")
        elif tag in ("a", "td", "div", "span") and (
            "result__snippet" in cls or "result-snippet" in cls
        ):
            self._in_snippet = True
            self._cur_snippet = ""

    def handle_endtag(self, tag):
        if tag == "a" and self._in_link:
            self._in_link = False
            if self._cur_title:
                self.results.append({
                    "title": self._cur_title.strip(),
                    "url": self._cur_url.strip(),
                    "snippet": "",
                })
        elif self._in_snippet and tag in ("a", "td", "div", "span"):
            self._in_snippet = False
            if self.results and self._cur_snippet.strip():
                self.results[-1]["snippet"] = self._cur_snippet.strip()

    def handle_data(self, data):
        if self._in_link:
            self._cur_title += data
        elif self._in_snippet:
            self._cur_snippet += data


# ── Virtual Paint App (2D Raster + SVG Stroke Canvas) ───────────────
class CyberPaintApp:
    """Virtual drawing app driven by cursor movement and brush strokes."""

    def __init__(self, width=64, height=32):
        self.width = width
        self.height = height
        self.color = "#fcee0a"
        self.glyph = "█"
        self.grid = [[None for _ in range(width)] for _ in range(height)]
        self.strokes = []  # list of (color, [(x, y), ...])
        self._active_stroke = None

    def clear(self):
        self.grid = [[None for _ in range(self.width)] for _ in range(self.height)]
        self.strokes = []
        self._active_stroke = None

    def set_color(self, hex_color, glyph="█"):
        self.color = hex_color
        self.glyph = glyph

    def _plot(self, x, y):
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < self.width and 0 <= iy < self.height:
            self.grid[iy][ix] = (self.color, self.glyph)

    def _draw_line(self, x0, y0, x1, y1):
        steps = max(int(math.hypot(x1 - x0, y1 - y0) * 2), 1)
        for i in range(steps + 1):
            t = i / steps
            self._plot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)

    def begin_stroke(self, x, y):
        self._active_stroke = (self.color, [(x, y)])
        self._plot(x, y)

    def continue_stroke(self, x, y):
        if self._active_stroke is None:
            return
        pts = self._active_stroke[1]
        px, py = pts[-1]
        self._draw_line(px, py, x, y)
        pts.append((x, y))

    def end_stroke(self):
        if self._active_stroke is not None:
            self.strokes.append(self._active_stroke)
            self._active_stroke = None

    def render_ascii(self):
        """Render the 2D virtual canvas as clean monospace art for the terminal."""
        border = "+" + "-" * self.width + "+"
        rows = [border]
        for row in self.grid:
            chars = []
            for cell in row:
                chars.append(cell[1] if cell else " ")
            rows.append("|" + "".join(chars) + "|")
        rows.append(border)
        return "\n".join(rows)

    def to_svg(self, title="CyberPaint Canvas"):
        """Export all cursor strokes as a clean standalone SVG."""
        scale = 10
        w, h = self.width * scale, self.height * scale
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
            f'  <title>{title}</title>',
            f'  <rect width="100%" height="100%" fill="#0a0a0f" />',
        ]
        for color, pts in self.strokes:
            if len(pts) == 1:
                x, y = pts[0]
                lines.append(
                    f'  <circle cx="{x * scale:.1f}" cy="{y * scale:.1f}" r="4" fill="{color}" />'
                )
            else:
                path_d = "M " + " L ".join(f"{x * scale:.1f} {y * scale:.1f}" for x, y in pts)
                lines.append(
                    f'  <path d="{path_d}" fill="none" stroke="{color}" '
                    f'stroke-width="4" stroke-linecap="round" stroke-linejoin="round" />'
                )
        lines.append("</svg>")
        return "\n".join(lines)


# ── Virtual Sandboxed Web Browser ───────────────────────────────────
class NetRunnerBrowser:
    """Sandboxed virtual browser performing live read-only HTTP GET & web search."""

    USER_AGENT = "Mozilla/5.0 (compatible; SAI-NetRunner/0.7; Sandboxed-VM)"

    def __init__(self):
        self.current_url = "about:blank"
        self.page_title = "New Tab"
        self.page_text = ""
        self.search_results = []
        self.scroll_y = 0
        self.history = []

    def _http_get(self, url, timeout=8):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.USER_AGENT,
                "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(200_000)
            charset = resp.headers.get_content_charset() or "utf-8"
            return raw.decode(charset, errors="replace")

    def search(self, query):
        """Run a live web search (DuckDuckGo Lite -> Wikipedia API fallback)."""
        self.scroll_y = 0
        self.search_results = []
        encoded = urllib.parse.quote_plus(query)

        # 1. Try DuckDuckGo HTML / Lite search
        ddg_urls = [
            f"https://lite.duckduckgo.com/lite/?q={encoded}",
            f"https://html.duckduckgo.com/html/?q={encoded}",
        ]
        for url in ddg_urls:
            try:
                html = self._http_get(url, timeout=8)
                parser = _DDGLiteParser()
                parser.feed(html)
                if parser.results:
                    self.current_url = url
                    self.page_title = f"Search: {query}"
                    self.search_results = parser.results[:5]
                    self.page_text = "\n".join(
                        f"[{i + 1}] {r['title']} — {r['snippet']} ({r['url']})"
                        for i, r in enumerate(self.search_results)
                    )
                    self.history.append(url)
                    return True, self.search_results
            except (urllib.error.URLError, TimeoutError, OSError):
                continue

        # 2. Fallback: Wikipedia Opensearch + Summary API
        try:
            wiki_search = (
                f"https://en.wikipedia.org/w/api.php?action=query&list=search"
                f"&srsearch={encoded}&format=json&srlimit=3"
            )
            data = json.loads(self._http_get(wiki_search, timeout=8))
            hits = data.get("query", {}).get("search", [])
            if hits:
                self.current_url = wiki_search
                self.page_title = f"Wiki Search: {query}"
                for hit in hits:
                    title = hit.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", hit.get("snippet", ""))
                    page_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                    self.search_results.append({
                        "title": title,
                        "url": page_url,
                        "snippet": snippet,
                    })
                self.page_text = "\n".join(
                    f"[{i + 1}] {r['title']} — {r['snippet']} ({r['url']})"
                    for i, r in enumerate(self.search_results)
                )
                self.history.append(wiki_search)
                return True, self.search_results
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        self.page_title = "Network Unreachable"
        self.page_text = "Unable to reach external search relays from sandboxed browser."
        return False, []

    def navigate(self, url):
        """Fetch and render a specific URL into the virtual viewport."""
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        self.scroll_y = 0
        try:
            html = self._http_get(url, timeout=8)
            extractor = _HTMLTextExtractor()
            extractor.feed(html)
            self.current_url = url
            self.page_title = extractor.title or url
            self.page_text = extractor.get_text()[:4000]
            self.history.append(url)
            return True, self.page_text
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.current_url = url
            self.page_title = "Load Error"
            self.page_text = f"Failed to load {url}: {exc}"
            return False, self.page_text

    def viewport_text(self, max_chars=700):
        start = min(self.scroll_y, max(0, len(self.page_text) - 1))
        return self.page_text[start:start + max_chars]


# ── Ephemeral Virtual Sandboxed Computer ────────────────────────────
class VirtualComputer:
    """In-memory sandboxed desktop VM with cursor, apps, and ephemeral VFS."""

    SUPPORTED_APPS = ("desktop", "paint", "browser", "notes", "terminal")

    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.reset()

    def reset(self):
        """Wipe all virtual state back to a clean boot."""
        self.cursor_x = self.width // 2
        self.cursor_y = self.height // 2
        self.mouse_down_state = False
        self.active_app = "desktop"
        self.open_apps = ["desktop"]
        self.paint = CyberPaintApp(width=58, height=26)
        self.browser = NetRunnerBrowser()
        self.vfs = {
            "/home/sai/README.txt": "SAI Ephemeral Cyberdeck Sandbox — resets every run.",
        }
        self.notes_buffer = ""
        self.action_log = []

    def _log(self, action, detail):
        entry = VMActionLog(action=action, detail=detail)
        self.action_log.append(entry)
        return entry

    def open_app(self, app_name):
        app = app_name.lower().strip()
        if app not in self.SUPPORTED_APPS:
            raise ValueError(f"Unsupported virtual app: {app}")
        self.active_app = app
        if app not in self.open_apps:
            self.open_apps.append(app)
        return self._log("open_app", f"Launched & focused [{app}]")

    def move_cursor(self, x, y):
        self.cursor_x = max(0, min(self.width, int(round(x))))
        self.cursor_y = max(0, min(self.height, int(round(y))))
        if self.active_app == "paint" and self.mouse_down_state:
            cx, cy = self._screen_to_canvas(self.cursor_x, self.cursor_y)
            self.paint.continue_stroke(cx, cy)
        return self._log("move_cursor", f"({self.cursor_x}, {self.cursor_y})")

    def click(self, x=None, y=None, label=""):
        if x is not None and y is not None:
            self.move_cursor(x, y)
        tag = f" [{label}]" if label else ""
        return self._log("click", f"left-click @ ({self.cursor_x}, {self.cursor_y}){tag}")

    def mouse_down(self):
        self.mouse_down_state = True
        if self.active_app == "paint":
            cx, cy = self._screen_to_canvas(self.cursor_x, self.cursor_y)
            self.paint.begin_stroke(cx, cy)
        return self._log("mouse_down", f"@ ({self.cursor_x}, {self.cursor_y})")

    def mouse_up(self):
        self.mouse_down_state = False
        if self.active_app == "paint":
            self.paint.end_stroke()
        return self._log("mouse_up", f"@ ({self.cursor_x}, {self.cursor_y})")

    def draw_stroke(self, canvas_points, color="#fcee0a", glyph="█", label=""):
        """Move the virtual cursor through a list of (cx, cy) canvas points with mouse down."""
        if not canvas_points:
            return
        self.paint.set_color(color, glyph)
        sx0, sy0 = self._canvas_to_screen(*canvas_points[0])
        self.move_cursor(sx0, sy0)
        self.mouse_down()
        for cx, cy in canvas_points[1:]:
            sx, sy = self._canvas_to_screen(cx, cy)
            self.cursor_x, self.cursor_y = sx, sy
            self.paint.continue_stroke(cx, cy)
        self.mouse_up()
        tag = f" ({label})" if label else ""
        self._log(
            "drag_stroke",
            f"{len(canvas_points)} pts [{color}]{tag} -> end ({self.cursor_x}, {self.cursor_y})",
        )

    def type_text(self, text):
        if self.active_app == "notes":
            self.notes_buffer += ("\n" if self.notes_buffer else "") + text
        return self._log("type_text", f'"{text}"')

    def press_key(self, key):
        return self._log("press_key", f"<{key}>")

    def scroll(self, dy):
        if self.active_app == "browser":
            self.browser.scroll_y = max(0, self.browser.scroll_y + dy)
        return self._log("scroll", f"dy={dy:+d}")

    def write_file(self, path, content):
        self.vfs[path] = content
        return self._log("vfs_write", f"{path} ({len(content)} bytes)")

    def read_file(self, path):
        return self.vfs.get(path)

    def list_files(self):
        return sorted(self.vfs.keys())

    def _canvas_to_screen(self, cx, cy):
        # Map canvas coordinates (0..W, 0..H) to the Paint window region on the 1280x720 desktop
        sx = int(round(160 + (cx / max(1, self.paint.width)) * 960))
        sy = int(round(100 + (cy / max(1, self.paint.height)) * 520))
        return sx, sy

    def _screen_to_canvas(self, sx, sy):
        cx = ((sx - 160) / 960) * self.paint.width
        cy = ((sy - 100) / 520) * self.paint.height
        return cx, cy
