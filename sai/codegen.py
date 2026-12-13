"""Compositional symbolic code generator for HTML, Python, JS, CSS, SQL, and Bash."""

import re

_COLORS = {
    "black": "#000000",
    "white": "#ffffff",
    "dark": "#0d0d12",
    "gray": "#6b7280",
    "grey": "#6b7280",
    "red": "#e63946",
    "blue": "#2563eb",
    "green": "#16a34a",
    "yellow": "#fcee0a",
    "cyan": "#00f0ff",
    "magenta": "#ff00a0",
    "pink": "#ec4899",
    "purple": "#7c3aed",
    "orange": "#f97316",
    "navy": "#0f172a",
    "teal": "#0d9488",
    "lime": "#84cc16",
    "gold": "#eab308",
    "silver": "#cbd5e1",
}

_COLOR_PATTERN = "|".join(sorted(_COLORS.keys(), key=len, reverse=True)) + r"|#[0-9a-fA-F]{3,6}"


def _resolve_color(token, default):
    if not token:
        return default
    t = token.strip().lower()
    if t.startswith("#"):
        return t
    return _COLORS.get(t, default)


def _detect_language(raw_text):
    low = raw_text.lower()
    if any(k in low for k in ("html", "webpage", "web page", "website", "landing page", "button", "login form", "navbar")):
        return "html"
    if any(k in low for k in ("python", "py ", ".py", "flask", "fastapi", "def ")):
        return "python"
    if any(k in low for k in ("javascript", "js ", ".js", "node", "express", "fetch(", "dom")):
        return "javascript"
    if any(k in low for k in ("css", "stylesheet", "flexbox", "grid layout")):
        return "css"
    if any(k in low for k in ("sql", "select ", "database table", "create table")):
        return "sql"
    if any(k in low for k in ("bash", "shell script", ".sh", "terminal script")):
        return "bash"
    return "html" if "page" in low else "python"


# ── Compositional HTML Builder ──────────────────────────────────────
def _extract_html_spec(raw_text):
    low = raw_text.lower()
    cyber = "cyberpunk" in low or "neon" in low

    # Background color
    bg = "#0a0a0f" if cyber else "#111111"
    m_bg = (
        re.search(rf"({_COLOR_PATTERN})\s+(?:bg|background)", low)
        or re.search(rf"(?:bg|background)\s+(?:color\s+)?(?:of\s+|is\s+)?({_COLOR_PATTERN})", low)
    )
    if m_bg:
        bg = _resolve_color(m_bg.group(1), bg)

    # Text color
    fg = "#fcee0a" if cyber else "#f5f5f5"
    m_fg = (
        re.search(rf"({_COLOR_PATTERN})\s+(?:text|font|foreground)", low)
        or re.search(rf"(?:text|font)\s+(?:color\s+)?(?:of\s+|is\s+)?({_COLOR_PATTERN})", low)
    )
    if m_fg:
        fg = _resolve_color(m_fg.group(1), fg)
    elif bg in ("#ffffff", "#f5f5f5"):
        fg = "#111111"

    # Page title / heading
    title = "SAI Construct"
    m_title = re.search(
        r"(?:title|titled|heading|header)\s+(?:that\s+says\s+|is\s+|of\s+)?['\"]([^'\"]+)['\"]",
        raw_text,
        re.IGNORECASE,
    )
    if m_title:
        title = m_title.group(1)

    # Extract buttons: e.g. "a red button that says 'click me'"
    buttons = []
    btn_re = re.compile(
        rf"(?:(?P<color>{_COLOR_PATTERN})\s+)?button"
        rf"(?:\s+(?:that\s+says|saying|labeled|labelled|with\s+text|text))?"
        rf"(?:\s+['\"](?P<label>[^'\"]+)['\"])?",
        re.IGNORECASE,
    )
    for m in btn_re.finditer(raw_text):
        b_color = _resolve_color(m.group("color"), "#ff00a0" if cyber else "#2563eb")
        b_label = m.group("label") or "Click Me"
        b_text = "#000000" if b_color in ("#fcee0a", "#00f0ff", "#ffffff", "#84cc16", "#eab308") else "#ffffff"
        buttons.append({"color": b_color, "text_color": b_text, "label": b_label})

    return {
        "bg": bg,
        "fg": fg,
        "title": title,
        "buttons": buttons,
        "cyber": cyber,
        "has_calc": "calculator" in low or "calc" in low,
        "has_counter": "counter" in low,
        "has_clock": "clock" in low,
        "has_todo": "todo" in low or "to-do" in low,
        "has_login": "login" in low or "sign in" in low,
        "has_input": "input" in low or "search" in low or "form" in low,
        "has_navbar": "navbar" in low or "nav bar" in low or "navigation" in low,
    }


def _build_html_calculator(spec):
    return f"""```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{spec["title"]} — Calculator</title>
  <style>
    body {{
      margin: 0; min-height: 100vh; display: grid; place-items: center;
      background: {spec["bg"]}; color: {spec["fg"]}; font-family: system-ui, monospace;
    }}
    .calc {{
      width: 280px; padding: 1.25rem; border-radius: 12px;
      background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.15);
    }}
    #display {{
      width: 100%; box-sizing: border-box; padding: 0.75rem; margin-bottom: 0.75rem;
      font-size: 1.4rem; text-align: right; border-radius: 8px; border: none;
      background: rgba(0, 0, 0, 0.45); color: {spec["fg"]};
    }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; }}
    button {{
      padding: 0.85rem; font-size: 1.1rem; border: none; border-radius: 8px;
      cursor: pointer; background: #262633; color: #ffffff;
    }}
    button.op {{ background: #e63946; }}
    button.eq {{ grid-column: span 2; background: #00f0ff; color: #000000; font-weight: 700; }}
  </style>
</head>
<body>
  <div class="calc">
    <input id="display" type="text" placeholder="0" readonly />
    <div class="grid">
      <button onclick="clr()">C</button><button onclick="add('(')">(</button><button onclick="add(')')">)</button><button class="op" onclick="add('/')">/</button>
      <button onclick="add('7')">7</button><button onclick="add('8')">8</button><button onclick="add('9')">9</button><button class="op" onclick="add('*')">*</button>
      <button onclick="add('4')">4</button><button onclick="add('5')">5</button><button onclick="add('6')">6</button><button class="op" onclick="add('-')">-</button>
      <button onclick="add('1')">1</button><button onclick="add('2')">2</button><button onclick="add('3')">3</button><button class="op" onclick="add('+')">+</button>
      <button onclick="add('0')">0</button><button onclick="add('.')">.</button><button class="eq" onclick="solve()">=</button>
    </div>
  </div>
  <script>
    const d = document.getElementById("display");
    const add = (v) => (d.value += v);
    const clr = () => (d.value = "");
    const solve = () => {{
      try {{ d.value = Function('"use strict"; return (' + d.value + ')')(); }}
      catch {{ d.value = "Error"; }}
    }};
  </script>
</body>
</html>
```"""


def _build_html_page(raw_text):
    spec = _extract_html_spec(raw_text)
    if spec["has_calc"]:
        return _build_html_calculator(spec)

    body_parts = []
    script_parts = []

    if spec["has_navbar"]:
        body_parts.append(
            '  <nav style="display:flex;gap:1.5rem;padding:1rem 2rem;border-bottom:1px solid rgba(255,255,255,0.15);">\n'
            f'    <strong>{spec["title"]}</strong>\n'
            '    <a href="#" style="color:inherit;text-decoration:none;">Home</a>\n'
            '    <a href="#" style="color:inherit;text-decoration:none;">About</a>\n'
            '    <a href="#" style="color:inherit;text-decoration:none;">Contact</a>\n'
            '  </nav>'
        )

    inner = [f'    <h1>{spec["title"]}</h1>']

    if spec["has_clock"]:
        inner.append('    <div id="clock" style="font-size:2.5rem;font-family:monospace;margin:1rem 0;"></div>')
        script_parts.append(
            '    const tick = () => document.getElementById("clock").textContent = new Date().toLocaleTimeString();\n'
            '    tick(); setInterval(tick, 1000);'
        )

    if spec["has_counter"]:
        inner.append(
            '    <p style="font-size:2rem;">Count: <span id="count">0</span></p>\n'
            '    <div style="display:flex;gap:0.5rem;justify-content:center;">\n'
            '      <button class="btn" onclick="step(-1)">-1</button>\n'
            '      <button class="btn" onclick="step(1)">+1</button>\n'
            '      <button class="btn" onclick="resetCount()">Reset</button>\n'
            '    </div>'
        )
        script_parts.append(
            '    let n = 0;\n'
            '    const step = (d) => document.getElementById("count").textContent = (n += d);\n'
            '    const resetCount = () => document.getElementById("count").textContent = (n = 0);'
        )

    if spec["has_todo"]:
        inner.append(
            '    <div style="display:flex;gap:0.5rem;margin:1rem 0;">\n'
            '      <input id="todo-in" placeholder="New task..." style="padding:0.6rem;border-radius:6px;border:none;" />\n'
            '      <button class="btn" onclick="addTodo()">Add</button>\n'
            '    </div>\n'
            '    <ul id="todo-list" style="list-style:none;padding:0;text-align:left;"></ul>'
        )
        script_parts.append(
            '    function addTodo() {\n'
            '      const inp = document.getElementById("todo-in");\n'
            '      if (!inp.value.trim()) return;\n'
            '      const li = document.createElement("li");\n'
            '      li.textContent = "• " + inp.value.trim();\n'
            '      li.style.cursor = "pointer";\n'
            '      li.onclick = () => li.remove();\n'
            '      document.getElementById("todo-list").appendChild(li);\n'
            '      inp.value = "";\n'
            '    }'
        )

    if spec["has_login"]:
        inner.append(
            '    <form onsubmit="event.preventDefault(); alert(\'Authenticated!\');" style="display:grid;gap:0.75rem;width:260px;margin:1rem auto;">\n'
            '      <input type="text" placeholder="Username" required style="padding:0.65rem;border-radius:6px;border:none;" />\n'
            '      <input type="password" placeholder="Password" required style="padding:0.65rem;border-radius:6px;border:none;" />\n'
            '      <button type="submit" class="btn">Sign In</button>\n'
            '    </form>'
        )
    elif spec["has_input"] and not spec["has_todo"]:
        inner.append(
            '    <input type="text" placeholder="Type here..." style="padding:0.65rem 1rem;border-radius:6px;border:none;margin:0.75rem 0;" />'
        )

    for idx, btn in enumerate(spec["buttons"]):
        inner.append(
            f'    <button id="btn-{idx}" style="background:{btn["color"]};color:{btn["text_color"]};'
            f'border:none;padding:0.75rem 1.5rem;font-size:1rem;border-radius:8px;cursor:pointer;margin:0.5rem;" '
            f'onclick="alert(\'{btn["label"]} clicked!\')">{btn["label"]}</button>'
        )

    if len(inner) == 1:
        inner.append('    <p>Welcome to your custom page, built clean by SAI.</p>')

    body_parts.append('  <main style="text-align:center;padding:2rem;">\n' + "\n".join(inner) + '\n  </main>')
    body_html = "\n".join(body_parts)
    script_block = ("\n  <script>\n" + "\n".join(script_parts) + "\n  </script>") if script_parts else ""

    return f"""```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{spec["title"]}</title>
  <style>
    body {{
      margin: 0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background-color: {spec["bg"]};
      color: {spec["fg"]};
      font-family: system-ui, -apple-system, sans-serif;
    }}
    .btn {{
      background: #2563eb;
      color: #ffffff;
      border: none;
      padding: 0.7rem 1.25rem;
      border-radius: 8px;
      cursor: pointer;
    }}
  </style>
</head>
<body>
{body_html}{script_block}
</body>
</html>
```"""


# ── Python / JS / CSS / SQL / Bash Generators ───────────────────────
def _build_python(raw_text):
    low = raw_text.lower()
    if "fibonacci" in low or "fib" in low:
        return """```python
def fibonacci(n: int) -> list[int]:
    seq = [0, 1]
    while len(seq) < n:
        seq.append(seq[-1] + seq[-2])
    return seq[:n]

if __name__ == "__main__":
    print(fibonacci(10))
```"""
    if "prime" in low:
        return """```python
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % i != 0 for i in range(2, int(n ** 0.5) + 1))

if __name__ == "__main__":
    print([x for x in range(2, 50) if is_prime(x)])
```"""
    if "fizzbuzz" in low:
        return """```python
for i in range(1, 101):
    out = ("Fizz" if i % 3 == 0 else "") + ("Buzz" if i % 5 == 0 else "")
    print(out or i)
```"""
    if "palindrome" in low:
        return """```python
def is_palindrome(text: str) -> bool:
    cleaned = "".join(ch.lower() for ch in text if ch.isalnum())
    return cleaned == cleaned[::-1]

print(is_palindrome("racecar"))
```"""
    if "factorial" in low:
        return """```python
def factorial(n: int) -> int:
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

print(factorial(5))
```"""
    if "calculator" in low or "calc" in low:
        return """```python
import ast, operator

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

def calc(expr: str) -> float:
    def _eval(node):
        if isinstance(node, ast.Constant): return node.value
        if isinstance(node, ast.BinOp): return OPS[type(node.op)](_eval(node.left), _eval(node.right))
        raise ValueError("Unsupported operation")
    return _eval(ast.parse(expr, mode="eval").body)

print(calc(input("Expression: ")))
```"""
    if "server" in low or "flask" in low or "api" in low:
        return """```python
from http.server import BaseHTTPRequestHandler, HTTPServer
import json

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "online", "engine": "SAI"}).encode())

HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
```"""
    return """```python
def main():
    print("Hello from Night City!")

if __name__ == "__main__":
    main()
```"""


def _build_javascript(raw_text):
    low = raw_text.lower()
    if "fetch" in low or "api" in low:
        return """```javascript
async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

fetchJson("https://api.example.com/data").then(console.log).catch(console.error);
```"""
    if "fizzbuzz" in low:
        return """```javascript
for (let i = 1; i <= 100; i++) {
  console.log((i % 3 === 0 ? "Fizz" : "") + (i % 5 === 0 ? "Buzz" : "") || i);
}
```"""
    return """```javascript
const greet = (name = "Choom") => `Signal locked, ${name}.`;
console.log(greet());
```"""


def _build_css(raw_text):
    low = raw_text.lower()
    if "center" in low or "flex" in low or "grid" in low:
        return """```css
.center-container {
  display: grid;
  place-items: center;
  min-height: 100vh;
}
```"""
    return """```css
.cyber-btn {
  background: #0a0a0f;
  color: #fcee0a;
  border: 2px solid #00f0ff;
  padding: 0.75rem 1.5rem;
  font-family: monospace;
  cursor: pointer;
  box-shadow: 0 0 12px rgba(0, 240, 255, 0.45);
}
.cyber-btn:hover {
  background: #ff00a0;
  color: #ffffff;
}
```"""


def _build_sql(raw_text):
    return """```sql
CREATE TABLE users (
  id INTEGER PRIMARY KEY,
  handle TEXT NOT NULL UNIQUE,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

SELECT id, handle FROM users ORDER BY created_at DESC;
```"""


def _build_bash(raw_text):
    return """```bash
#!/usr/bin/env bash
set -euo pipefail

echo "[SAI] Running local diagnostic..."
date +"%Y-%m-%d %H:%M:%S"
```"""


def generate_code(raw_text):
    """Parse a natural-language code request and return (language, fenced_code_block)."""
    lang = _detect_language(raw_text)
    if lang == "html":
        return lang, _build_html_page(raw_text)
    if lang == "python":
        return lang, _build_python(raw_text)
    if lang == "javascript":
        return lang, _build_javascript(raw_text)
    if lang == "css":
        return lang, _build_css(raw_text)
    if lang == "sql":
        return lang, _build_sql(raw_text)
    if lang == "bash":
        return lang, _build_bash(raw_text)
    return "python", _build_python(raw_text)
