"""Scalable tool registry and cyberdeck utilities for SAI."""

import ast
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import operator
import random
import re


@dataclass(frozen=True)
class ToolCall:
    """Structured invocation request emitted by a rule."""

    name: str
    payload: str = ""
    prelude: str = ""
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    """Structured response returned by a tool execution."""

    name: str
    ok: bool
    output: str
    error: str = ""
    meta: dict = field(default_factory=dict)

    def to_tag(self):
        """Render as a special tool-response tag for the channel stream."""
        status = "ok" if self.ok else "err"
        body = self.output if self.ok else self.error
        # Keep single-line preview tidy for multiline payloads (like code)
        if "\n" in body:
            line_count = len(body.splitlines())
            body = f"[{line_count} lines generated]"
        return f"<|tool_response:{self.name}:{status}|>{body}<|end_tool_response|>"


# ── Safe AST arithmetic evaluator ───────────────────────────────────
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("Exponent too large for local deck.")
            if isinstance(left, int) and isinstance(right, int) and right > 0:
                if left.bit_length() * right > 16000:
                    raise ValueError("Power result too large for local deck.")
        value = _BIN_OPS[type(node.op)](left, right)
        if isinstance(value, int) and value.bit_length() > 16000:
            raise ValueError("Number too large for local deck.")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported syntax in arithmetic expression.")


def _format_number(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def tool_evaluate(expression, meta=None):
    """Safely evaluate a math expression without raw eval()."""
    cleaned = expression.strip().replace("^", "**")
    if not cleaned:
        return ToolResult("evaluate", False, "", "Empty expression.")
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_node(tree)
        formatted = _format_number(value)
        return ToolResult("evaluate", True, formatted, meta={"numeric": value})
    except ZeroDivisionError:
        return ToolResult("evaluate", False, "", "Division by zero.")
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        return ToolResult("evaluate", False, "", str(exc))


# ── Time & Date tools (with offset + facet support) ─────────────────
_OFFSET_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d|weeks?|wks?|w)",
    re.IGNORECASE,
)


def _apply_offset(base_dt, payload):
    """Apply a signed duration string like '+5 hours' or '-30 minutes' to a datetime."""
    delta = timedelta()
    matched = False
    for num_str, unit in _OFFSET_RE.findall(payload):
        matched = True
        amount = float(num_str)
        u = unit.lower()
        if u.startswith("s"):
            delta += timedelta(seconds=amount)
        elif u.startswith("m"):
            delta += timedelta(minutes=amount)
        elif u.startswith("h"):
            delta += timedelta(hours=amount)
        elif u.startswith("d"):
            delta += timedelta(days=amount)
        elif u.startswith("w"):
            delta += timedelta(weeks=amount)
    return (base_dt + delta), matched


def tool_get_current_time(payload="", meta=None):
    """Return current local time, optionally shifted by an offset payload."""
    meta = meta or {}
    base_iso = meta.get("base_iso")
    base_dt = datetime.fromisoformat(base_iso) if base_iso else datetime.now()

    if payload.strip():
        shifted, matched = _apply_offset(base_dt, payload)
        if not matched:
            return ToolResult("get_current_time", False, "", f"Unrecognized time offset '{payload}'.")
        target = shifted
    else:
        target = base_dt

    return ToolResult(
        "get_current_time",
        True,
        target.strftime("%H:%M:%S"),
        meta={"iso": target.isoformat(), "label": payload.strip()},
    )


def tool_get_current_date(payload="", meta=None):
    """Return current local date, weekday, month, year, or offset date."""
    meta = meta or {}
    base_iso = meta.get("base_iso")
    base_dt = datetime.fromisoformat(base_iso) if base_iso else datetime.now()
    facet = meta.get("facet", "full")

    if payload.strip():
        shifted, matched = _apply_offset(base_dt, payload)
        if not matched:
            return ToolResult("get_current_date", False, "", f"Unrecognized date offset '{payload}'.")
        target = shifted
    else:
        target = base_dt

    if facet == "weekday":
        out = target.strftime("%A")
    elif facet == "month":
        out = target.strftime("%B")
    elif facet == "year":
        out = target.strftime("%Y")
    else:
        out = target.strftime("%A, %Y-%m-%d")

    return ToolResult(
        "get_current_date",
        True,
        out,
        meta={"iso": target.isoformat(), "facet": facet, "label": payload.strip()},
    )


# ── Utility randomness tool (dice / coin / number) ──────────────────
def tool_rng(payload="", meta=None):
    """Roll dice (e.g. 'd20', '2d6'), flip a coin ('coin'), or pick a number ('1-100')."""
    p = payload.strip().lower()
    if p == "coin":
        return ToolResult("rng", True, random.choice(["Heads", "Tails"]), meta={"kind": "coin"})
    dice_match = re.fullmatch(r"(\d*)d(\d+)", p)
    if dice_match:
        count = int(dice_match.group(1) or "1")
        sides = int(dice_match.group(2))
        count = max(1, min(count, 20))
        sides = max(2, min(sides, 1000))
        rolls = [random.randint(1, sides) for _ in range(count)]
        out = f"{rolls[0]}" if count == 1 else f"{rolls} (total {sum(rolls)})"
        return ToolResult("rng", True, out, meta={"kind": "dice", "spec": p})
    range_match = re.fullmatch(r"(\d+)\s*[-to]+\s*(\d+)", p)
    if range_match:
        lo, hi = int(range_match.group(1)), int(range_match.group(2))
        if lo > hi:
            lo, hi = hi, lo
        return ToolResult("rng", True, str(random.randint(lo, hi)), meta={"kind": "range"})
    return ToolResult("rng", True, str(random.randint(1, 100)), meta={"kind": "range"})


# ── Tool Registry ───────────────────────────────────────────────────
class ToolRegistry:
    """Registry mapping tool names to callables returning ToolResult."""

    def __init__(self):
        self._tools = {}

    def register(self, name, fn):
        self._tools[name] = fn
        return fn

    def has(self, name):
        return name in self._tools

    def list_tools(self):
        return sorted(self._tools.keys())

    def execute(self, call):
        fn = self._tools.get(call.name)
        if fn is None:
            return ToolResult(call.name, False, "", f"Unknown tool '{call.name}'.")
        try:
            return fn(call.payload, call.meta)
        except TypeError:
            return fn(call.payload)


from .codegen import generate_code


def tool_generate_code(payload="", meta=None):
    """Generate a fenced code block from a natural-language specification."""
    lang, block = generate_code(payload)
    return ToolResult(
        "generate_code",
        True,
        block,
        meta={"language": lang},
    )


DEFAULT_TOOLS = ToolRegistry()
DEFAULT_TOOLS.register("evaluate", tool_evaluate)
DEFAULT_TOOLS.register("get_current_time", tool_get_current_time)
DEFAULT_TOOLS.register("get_current_date", tool_get_current_date)
DEFAULT_TOOLS.register("rng", tool_rng)
DEFAULT_TOOLS.register("generate_code", tool_generate_code)
