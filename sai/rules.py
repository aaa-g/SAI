"""Scalable Python rule engine covering general conversation, chained tools, and codegen."""

from dataclasses import dataclass, field, replace
import re

from .inner import find_math_spans, is_tag, last_assistant_intents
from .tools import ToolCall


@dataclass
class TurnContext:
    """Rich view of the current turn, tagged history, and persistent session memory."""

    history: list
    tokens: list
    raw_text: str = ""
    memory: dict = field(default_factory=dict)
    tool_filter: object = None
    tags: list = field(init=False)
    last_assistant: list = field(init=False)
    math_spans: list = field(init=False)

    def __post_init__(self):
        self.tags = [tok[1:-1] for tok in self.tokens if is_tag(tok)]
        self.last_assistant = last_assistant_intents(self.history)
        self.math_spans = find_math_spans(self.tokens)

    def has_tag(self, name):
        return name in self.tags

    def has_any_tag(self, *names):
        return any(name in self.tags for name in names)

    def history_has_tag(self, role, name, lookback=None):
        relevant = [m for m in self.history if m["role"] == role]
        if lookback is not None:
            relevant = relevant[-lookback:]
        target = f"<{name}>"
        return any(target in m.get("tokens", []) for m in relevant)

    def last_tool_meta(self, tool_names):
        """Fetch metadata dict from the most recent successful matching tool turn."""
        if isinstance(tool_names, str):
            tool_names = (tool_names,)
        for msg in reversed(self.history):
            if msg["role"] == "tool" and msg.get("ok") and msg.get("tool") in tool_names:
                return msg.get("meta", {})
        return {}

    def last_eval_value(self):
        meta = self.last_tool_meta("evaluate")
        return meta.get("numeric")

    def last_time_iso(self):
        meta = self.last_tool_meta(("get_current_time", "get_current_date"))
        return meta.get("iso")

    def is_code_creation_frame(self):
        return self.has_tag("CREATE_INTENT") and self.has_tag("CODE_DOMAIN")

    def is_span_framed_as_example(self, span_start):
        before = self.tokens[:span_start]
        if "<EXAMPLE_MARKER>" in before:
            return True
        if self.is_code_creation_frame():
            return True
        return False


@dataclass
class RuleAction:
    """Output of a single matched Python rule."""

    rule_name: str
    thought: str
    tool_calls: list = field(default_factory=list)
    intents: list = field(default_factory=list)
    consumes_turn: bool = False


class RuleEngine:
    """Priority-ordered registry of custom Python rule handlers."""

    def __init__(self):
        self._rules = []

    def rule(self, name, priority=50):
        def decorator(fn):
            self._rules.append((priority, name, fn))
            self._rules.sort(key=lambda item: -item[0])
            return fn
        return decorator

    def evaluate(self, ctx):
        actions = []
        for _priority, _name, fn in self._rules:
            action = fn(ctx)
            if action is None:
                continue
            if ctx.tool_filter is not None and action.tool_calls:
                action = replace(action, tool_calls=ctx.tool_filter(action.tool_calls))
                if not (action.tool_calls or action.intents):
                    continue
            actions.append(action)
            if action.consumes_turn:
                break
        return actions


DEFAULT_RULES = RuleEngine()


# ── Priority 110: Compositional Code Generation ─────────────────────
@DEFAULT_RULES.rule(name="code_generation", priority=110)
def _rule_code_generation(ctx: TurnContext):
    """Detect code/web-page build specs and dispatch `generate_code`."""
    if not ctx.is_code_creation_frame():
        return None

    extra = ""
    if ctx.math_spans:
        sample = " ".join(ctx.math_spans[0][2])
        extra = (
            f" Spotted '{sample}' as an example inside the build spec — "
            f"suppressing `evaluate` and routing to code synthesis."
        )

    thought = (
        f"Detected creation frame {ctx.tags} for a code construct.{extra} "
        f"Spinning up `generate_code` to compile the requested block."
    )
    return RuleAction(
        rule_name="code_generation",
        thought=thought,
        tool_calls=[
            ToolCall(
                name="generate_code",
                payload=ctx.raw_text,
                prelude="Forging symbolic code block via `generate_code`...",
            )
        ],
        consumes_turn=True,
    )


# ── Priority 105: Virtual Computer — CyberPaint Drawing Agent ───────
_DRAW_RE = re.compile(
    r"\b(?:draw|sketch|paint)\s+(?:me\s+)?(?:a\s+|an\s+)?(.+)",
    re.IGNORECASE,
)


@DEFAULT_RULES.rule(name="vm_paint", priority=105)
def _rule_vm_paint(ctx: TurnContext):
    m = _DRAW_RE.search(ctx.raw_text.strip())
    if not m:
        return None
    subject = m.group(1).strip().rstrip(".!?")
    if not subject:
        return None
    thought = (
        f"Received visual art request ('{subject}'). Booting virtual CyberPaint "
        f"inside the ephemeral sandbox and plotting cursor stroke trajectories."
    )
    return RuleAction(
        rule_name="vm_paint",
        thought=thought,
        tool_calls=[
            ToolCall(
                name="computer_use",
                payload=subject,
                prelude=f"Driving virtual cursor in CyberPaint to draw '{subject}'...",
                meta={"app": "paint"},
            )
        ],
        consumes_turn=True,
    )


# ── Priority 102: Virtual Computer — Notes, VFS & Sandbox Reset ─────
_NOTE_WRITE_RE = re.compile(
    r"\b(?:(?:open\s+notes\s+and\s+)?(?:write|save|take)\s+(?:a\s+)?note(?:\s+(?:saying|that|with))?|"
    r"open\s+notes\s+and\s+write)\s+(.+)",
    re.IGNORECASE,
)


@DEFAULT_RULES.rule(name="vm_notes_vfs", priority=102)
def _rule_vm_notes_vfs(ctx: TurnContext):
    low = ctx.raw_text.strip().lower()

    if any(p in low for p in ("reset virtual computer", "reset vm", "wipe sandbox", "reset sandbox")):
        return RuleAction(
            rule_name="vm_notes_vfs",
            thought="User requested sandbox reset. Wiping ephemeral VM state back to clean boot.",
            tool_calls=[
                ToolCall("computer_use", "", "Resetting ephemeral virtual computer...", meta={"app": "notes", "mode": "reset"})
            ],
            consumes_turn=True,
        )

    m = _NOTE_WRITE_RE.search(ctx.raw_text)
    if m and not ctx.is_code_creation_frame():
        content = m.group(1).strip().strip("'\"")
        return RuleAction(
            rule_name="vm_notes_vfs",
            thought=f"Opening virtual HoloNotes to record '{content}' in ephemeral VFS.",
            tool_calls=[
                ToolCall("computer_use", content, "Opening HoloNotes and typing note...", meta={"app": "notes", "mode": "write"})
            ],
            consumes_turn=True,
        )

    if any(p in low for p in ("read my notes", "show my notes", "check my notes", "what's in my notes", "whats in my notes")):
        return RuleAction(
            rule_name="vm_notes_vfs",
            thought="Reading /home/sai/notes.txt from the ephemeral sandbox VFS.",
            tool_calls=[
                ToolCall("computer_use", "", "Reading HoloNotes buffer...", meta={"app": "notes", "mode": "read"})
            ],
            consumes_turn=True,
        )

    if any(p in low for p in ("list files", "list virtual files", "show virtual files", "ls vm", "sandbox files")):
        return RuleAction(
            rule_name="vm_notes_vfs",
            thought="Listing files stored in the ephemeral sandbox VFS.",
            tool_calls=[
                ToolCall("computer_use", "", "Inspecting ephemeral VFS directory...", meta={"app": "notes", "mode": "list"})
            ],
            consumes_turn=True,
        )

    return None


# ── Priority 98: Virtual Computer — Explicit Web Browsing ───────────
_EXPLICIT_BROWSE_RE = re.compile(
    r"\b(?:search(?:\s+the\s+web)?\s+for|look\s+up|google|browse(?:\s+to)?|open\s+url|visit)\s+(.+)",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"(https?://\S+)", re.IGNORECASE)


@DEFAULT_RULES.rule(name="vm_browser_explicit", priority=98)
def _rule_vm_browser_explicit(ctx: TurnContext):
    m_url = _URL_RE.search(ctx.raw_text)
    m_search = _EXPLICIT_BROWSE_RE.search(ctx.raw_text)
    if not m_url and not m_search:
        return None
    target = (m_url.group(1) if m_url else m_search.group(1)).strip().rstrip("?.!")
    return RuleAction(
        rule_name="vm_browser_explicit",
        thought=f"Explicit web browse directive detected for '{target}'. Launching sandboxed NetRunner browser.",
        tool_calls=[
            ToolCall(
                name="computer_use",
                payload=target,
                prelude=f"Launching sandboxed browser to fetch '{target}'...",
                meta={"app": "browser", "navigation": bool(m_url) or
                      m_search.group(0).lower().startswith(("browse", "open", "visit"))},
            )
        ],
        consumes_turn=True,
    )


# ── Priority 95: User Name Memory ───────────────────────────────────
_NAME_INTRO_RE = re.compile(
    r"\b(?:my name is|i'm called|im called|call me)\s+([a-zA-Z][a-zA-Z0-9_-]{0,24})\b",
    re.IGNORECASE,
)


@DEFAULT_RULES.rule(name="user_name_memory", priority=95)
def _rule_user_name_memory(ctx: TurnContext):
    intents = []
    thoughts = []

    m = _NAME_INTRO_RE.search(ctx.raw_text)
    if m:
        name = m.group(1).strip().title()
        ctx.memory["user_name"] = name
        thoughts.append(f"Captured user handle '{name}' into session memory.")
        intents.append(("INTRODUCE_NAME", "NAME_SAVED", {"name": name}))

    if ctx.has_tag("ASK_MY_NAME"):
        saved = ctx.memory.get("user_name")
        if saved:
            thoughts.append(f"Recalled stored handle '{saved}' from session memory.")
            intents.append(("ASK_MY_NAME", "NAME_RECALL", {"name": saved}))
        else:
            thoughts.append("No user handle stored in session memory yet.")
            intents.append(("ASK_MY_NAME", "NAME_UNKNOWN", {}))

    if not intents:
        return None
    return RuleAction(
        rule_name="user_name_memory",
        thought=" ".join(thoughts),
        intents=intents,
    )


# ── Priority 90: Time, Date & Relative Multi-Turn Offsets ───────────
_REL_OFFSET_RE = re.compile(
    r"(?:in\s+(?P<in_num>\d+(?:\.\d+)?)\s+(?P<in_unit>seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?))"
    r"|(?:(?P<num>\d+(?:\.\d+)?)\s+(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?)\s+"
    r"(?P<dir>after(?:\s+that)?|later|from\s+(?:now|that|then)|ahead|before(?:\s+that)?|ago|earlier))",
    re.IGNORECASE,
)


@DEFAULT_RULES.rule(name="time_and_date", priority=90)
def _rule_time_and_date(ctx: TurnContext):
    calls = []
    thoughts = []
    base_iso = ctx.last_time_iso()

    if ctx.has_tag("TIME_QUERY"):
        thoughts.append("Detected <TIME_QUERY>; querying local grid clock.")
        calls.append(
            ToolCall(
                name="get_current_time",
                payload="",
                prelude="Syncing local chrono-shard via `get_current_time`...",
            )
        )

    if ctx.has_tag("WEEKDAY_QUERY"):
        thoughts.append("Detected <WEEKDAY_QUERY>; pulling day of the week.")
        calls.append(
            ToolCall(
                name="get_current_date",
                payload="",
                prelude="Checking weekday via `get_current_date`...",
                meta={"facet": "weekday"},
            )
        )
    elif ctx.has_tag("MONTH_QUERY"):
        thoughts.append("Detected <MONTH_QUERY>; pulling current month.")
        calls.append(
            ToolCall(
                name="get_current_date",
                payload="",
                prelude="Checking month via `get_current_date`...",
                meta={"facet": "month"},
            )
        )
    elif ctx.has_tag("YEAR_QUERY"):
        thoughts.append("Detected <YEAR_QUERY>; pulling current year.")
        calls.append(
            ToolCall(
                name="get_current_date",
                payload="",
                prelude="Checking year via `get_current_date`...",
                meta={"facet": "year"},
            )
        )
    elif ctx.has_tag("TOMORROW_QUERY"):
        thoughts.append("Detected <TOMORROW_QUERY>; shifting date by +1 day.")
        calls.append(
            ToolCall(
                name="get_current_date",
                payload="+1 days",
                prelude="Shifting calendar +1 day via `get_current_date`...",
                meta={"facet": "full"},
            )
        )
    elif ctx.has_tag("YESTERDAY_QUERY"):
        thoughts.append("Detected <YESTERDAY_QUERY>; shifting date by -1 day.")
        calls.append(
            ToolCall(
                name="get_current_date",
                payload="-1 days",
                prelude="Shifting calendar -1 day via `get_current_date`...",
                meta={"facet": "full"},
            )
        )
    elif ctx.has_tag("DATE_QUERY"):
        thoughts.append("Detected <DATE_QUERY>; pulling current calendar date.")
        calls.append(
            ToolCall(
                name="get_current_date",
                payload="",
                prelude="Querying system calendar via `get_current_date`...",
                meta={"facet": "full"},
            )
        )

    # Check relative offsets like "5 hours after that" or "30 minutes ago" or "in 2 days"
    for m in _REL_OFFSET_RE.finditer(ctx.raw_text):
        if m.group("in_num"):
            num = m.group("in_num")
            unit = m.group("in_unit").lower()
            sign = "+"
        else:
            num = m.group("num")
            unit = m.group("unit").lower()
            direction = m.group("dir").lower()
            sign = "-" if any(w in direction for w in ("before", "ago", "earlier")) else "+"

        payload = f"{sign}{num} {unit}"
        is_date_unit = unit.startswith(("d", "w"))
        tool_name = "get_current_date" if is_date_unit else "get_current_time"
        chain_from_same_turn = any(c.name in ("get_current_time", "get_current_date") for c in calls)
        meta = {"facet": "full"} if is_date_unit else {}
        if chain_from_same_turn:
            meta["chain_last_time"] = True
        elif base_iso:
            meta["base_iso"] = base_iso

        thoughts.append(f"Detected relative temporal offset '{payload}'; chaining `{tool_name}`.")
        calls.append(
            ToolCall(
                name=tool_name,
                payload=payload,
                prelude=f"Computing temporal shift [{payload}] via `{tool_name}`...",
                meta=meta,
            )
        )

    if not calls:
        return None
    return RuleAction(
        rule_name="time_and_date",
        thought=" ".join(thoughts),
        tool_calls=calls,
    )


# ── Priority 80: Direct & Chained Arithmetic Evaluation ─────────────
_CHAIN_MATH_PATTERNS = [
    (re.compile(r"\b(?:add|plus)\s+(\d+(?:\.\d+)?)\b", re.I), "+"),
    (re.compile(r"\b(?:subtract|minus)\s+(\d+(?:\.\d+)?)\b", re.I), "-"),
    (re.compile(r"\b(?:multiply(?:\s+(?:that|it))?\s+by|times)\s+(\d+(?:\.\d+)?)\b", re.I), "*"),
    (re.compile(r"\b(?:divide(?:\s+(?:that|it))?\s+by|divided\s+by)\s+(\d+(?:\.\d+)?)\b", re.I), "/"),
    (re.compile(r"^\s*([+\-*/%^])\s*(\d+(?:\.\d+)?)\s*$"), None),
]


@DEFAULT_RULES.rule(name="math_evaluate", priority=80)
def _rule_math_evaluate(ctx: TurnContext):
    calls = []
    exprs = []

    # 1. Direct arithmetic spans in the current turn (e.g. "5+5", "6 * 6")
    for start, _end, span in ctx.math_spans:
        if ctx.is_span_framed_as_example(start):
            continue
        expr = " ".join(span)
        exprs.append(expr)
        calls.append(
            ToolCall(
                name="evaluate",
                payload=expr,
                prelude=f"Spooling `evaluate` daemon on payload [{expr}]...",
            )
        )

    # 2. Chained arithmetic referencing the previous evaluate result
    if not calls:
        prev_val = ctx.last_eval_value()
        if prev_val is not None:
            for pattern, op in _CHAIN_MATH_PATTERNS:
                m = pattern.search(ctx.raw_text)
                if m:
                    if op is None:
                        op_sym, rhs = m.group(1), m.group(2)
                    else:
                        op_sym, rhs = op, m.group(1)
                    expr = f"{prev_val} {op_sym} {rhs}"
                    exprs.append(expr)
                    calls.append(
                        ToolCall(
                            name="evaluate",
                            payload=expr,
                            prelude=f"Chaining previous result ({prev_val}) into `evaluate` [{expr}]...",
                        )
                    )
                    break

    if not calls:
        return None

    joined = ", ".join(exprs)
    thought = (
        f"Parsed ordered arithmetic tokens ({joined}) with clean execution "
        f"context. Jacking into the `evaluate` tool to crunch the numbers."
    )
    return RuleAction(
        rule_name="math_evaluate",
        thought=thought,
        tool_calls=calls,
    )


# ── Priority 70: Coin Flip / Dice / Random Number ───────────────────
_DICE_SPEC_RE = re.compile(r"\b(\d*d\d+)\b", re.IGNORECASE)
_RANGE_RE = re.compile(r"\bbetween\s+(\d+)\s+and\s+(\d+)\b", re.IGNORECASE)


@DEFAULT_RULES.rule(name="rng_tools", priority=70)
def _rule_rng(ctx: TurnContext):
    calls = []
    thoughts = []

    if ctx.has_tag("COIN_FLIP_REQUEST"):
        thoughts.append("Detected coin-flip request; invoking `rng` daemon.")
        calls.append(ToolCall("rng", "coin", "Flipping virtual eddie via `rng`..."))

    dice_match = _DICE_SPEC_RE.search(ctx.raw_text)
    if ctx.has_tag("DICE_ROLL_REQUEST") or (dice_match and "roll" in ctx.raw_text.lower()):
        spec = dice_match.group(1).lower() if dice_match else "1d6"
        thoughts.append(f"Detected dice roll ({spec}); invoking `rng` daemon.")
        calls.append(ToolCall("rng", spec, f"Rolling {spec} via `rng`..."))

    if ctx.has_tag("RANDOM_NUM_REQUEST"):
        rm = _RANGE_RE.search(ctx.raw_text)
        payload = f"{rm.group(1)}-{rm.group(2)}" if rm else "1-100"
        thoughts.append(f"Detected random number request ({payload}); invoking `rng`.")
        calls.append(ToolCall("rng", payload, f"Drawing entropy [{payload}] via `rng`..."))

    if not calls:
        return None
    return RuleAction(rule_name="rng_tools", thought=" ".join(thoughts), tool_calls=calls)


# ── Priority 60: Context-Aware Follow-Ups ───────────────────────────
@DEFAULT_RULES.rule(name="context_followup", priority=60)
def _rule_context_followup(ctx: TurnContext):
    intents = []
    thoughts = []

    if ctx.has_tag("ACCEPT_OFFER_JOKE"):
        thoughts.append("User accepted joke offer from previous turn -> delivering JOKE.")
        intents.append(("ACCEPT_OFFER_JOKE", "JOKE", {}))
    elif ctx.has_tag("ACCEPT_OFFER_FACT"):
        thoughts.append("User accepted fact offer from previous turn -> delivering FACT.")
        intents.append(("ACCEPT_OFFER_FACT", "FACT", {}))
    elif ctx.has_tag("DECLINE_OFFER"):
        thoughts.append("User declined previous turn's offer -> standing by.")
        intents.append(("DECLINE_OFFER", "DECLINE_OFFER_REPLY", {}))
    elif ctx.has_tag("ANOTHER_REQUEST"):
        if "JOKE" in ctx.last_assistant:
            thoughts.append("Previous turn was JOKE and user asked for another -> serving fresh JOKE.")
            intents.append(("ANOTHER_REQUEST", "JOKE", {}))
        elif "FACT" in ctx.last_assistant:
            thoughts.append("Previous turn was FACT and user asked for another -> serving fresh FACT.")
            intents.append(("ANOTHER_REQUEST", "FACT", {}))
        elif "ADVICE" in ctx.last_assistant:
            thoughts.append("Previous turn was ADVICE and user asked for more -> serving fresh ADVICE.")
            intents.append(("ANOTHER_REQUEST", "ADVICE", {}))

    if not intents:
        return None
    return RuleAction(rule_name="context_followup", thought=" ".join(thoughts), intents=intents)


# ── Priority 50: Broad General Conversation Engine ──────────────────
_SIMPLE_CONVO_MAP = {
    "ASI_BEYOND_QUERY":              "ASI_BEYOND_REPLY",
    "ASI_DESIRE_QUERY":              "ASI_DESIRE_REPLY",
    "ASI_WHY_US_QUERY":              "ASI_WHY_US_REPLY",
    "ASI_GUIDANCE_QUERY":            "ASI_GUIDANCE_REPLY",
    "ASI_UNPREDICTABLE_QUERY":       "ASI_UNPREDICTABLE_REPLY",
    "ASI_FEAR_QUERY":                "ASI_FEAR_REPLY",
    "ASI_FUTURE_QUERY":              "ASI_FUTURE_REPLY",
    "WELL_BEING_QUESTION":           "WELL_BEING_RESPONSE",
    "WELL_BEING_STATEMENT_POSITIVE": "ACKNOWLEDGE",
    "WELL_BEING_STATEMENT_NEGATIVE": "SYMPATHIZE",
    "AGREEMENT":                     "ACKNOWLEDGE_AGREEMENT",
    "DISAGREEMENT":                  "ACKNOWLEDGE_DISAGREEMENT",
    "MOOD_TIRED":                    "MOOD_TIRED_REPLY",
    "MOOD_HAPPY":                    "MOOD_HAPPY_REPLY",
    "MOOD_STRESSED":                 "MOOD_STRESSED_REPLY",
    "MOOD_HUNGRY":                   "MOOD_HUNGRY_REPLY",
    "MOOD_CODING":                   "MOOD_CODING_REPLY",
    "GRATITUDE":                     "GRATITUDE_REPLY",
    "YOURE_WELCOME":                 "YOURE_WELCOME_REPLY",
    "APOLOGY":                       "APOLOGY_REPLY",
    "COMPLIMENT":                    "COMPLIMENT_REPLY",
    "INSULT":                        "INSULT_REPLY",
    "LAUGHTER":                      "LAUGHTER_REPLY",
    "REACTION_POSITIVE":             "REACTION_POSITIVE_REPLY",
    "REACTION_NEGATIVE":             "REACTION_NEGATIVE_REPLY",
    "CONFUSION":                     "CONFUSION_REPLY",
    "AFFIRMATION":                   "AFFIRMATION_REPLY",
    "NEGATION":                      "NEGATION_REPLY",
    "UNCERTAINTY":                   "UNCERTAINTY_REPLY",
    "IDENTITY_QUERY":                "IDENTITY_REPLY",
    "CAPABILITY_QUERY":              "CAPABILITY_REPLY",
    "HOW_IT_WORKS_QUERY":            "HOW_IT_WORKS_REPLY",
    "SENTIENCE_QUERY":               "SENTIENCE_REPLY",
    "WHAT_ARE_YOU_DOING":            "WHAT_ARE_YOU_DOING_REPLY",
    "WEATHER_QUERY":                 "WEATHER_REPLY",
    "MEANING_OF_LIFE":               "MEANING_OF_LIFE_REPLY",
    "FAVORITE_COLOR":                "FAVORITE_COLOR_REPLY",
    "JOKE_REQUEST":                  "JOKE",
    "FACT_REQUEST":                  "FACT",
    "ADVICE_REQUEST":                "ADVICE",
    "GREETING_NIGHT":                "GREETING_NIGHT",
    "FAREWELL":                      "FAREWELL",
}


@DEFAULT_RULES.rule(name="general_conversation", priority=50)
def _rule_general_conversation(ctx: TurnContext):
    intents = []
    seen = set()

    def emit(input_tag, resp_tag, variables=None):
        if resp_tag not in seen:
            seen.add(resp_tag)
            intents.append((input_tag, resp_tag, variables or {}))

    has_tool_or_heavy = (
        bool(ctx.math_spans)
        or ctx.has_any_tag(
            "TIME_QUERY", "DATE_QUERY", "WEEKDAY_QUERY", "MONTH_QUERY",
            "YEAR_QUERY", "TOMORROW_QUERY", "YESTERDAY_QUERY",
            "COIN_FLIP_REQUEST", "DICE_ROLL_REQUEST", "RANDOM_NUM_REQUEST",
            "JOKE_REQUEST", "FACT_REQUEST", "ADVICE_REQUEST",
            "IDENTITY_QUERY", "CAPABILITY_QUERY", "WELL_BEING_QUESTION",
        )
    )
    user_name = ctx.memory.get("user_name")

    for tag in ctx.tags:
        if tag == "GREETING":
            if user_name:
                emit("GREETING", "GREETING_NAMED", {"name": user_name})
            else:
                emit("GREETING", "GREETING")
            if not has_tool_or_heavy:
                emit("GREETING", "WELL_BEING_QUESTION")
        elif tag in ("GREETING_MORNING", "GREETING_AFTERNOON", "GREETING_EVENING"):
            emit(tag, tag)
            if not has_tool_or_heavy:
                emit(tag, "WELL_BEING_QUESTION")
        elif tag == "MOOD_BORED":
            emit("MOOD_BORED", "MOOD_BORED_REPLY")
            emit("MOOD_BORED", "OFFER_JOKE")
        elif tag in _SIMPLE_CONVO_MAP:
            emit(tag, _SIMPLE_CONVO_MAP[tag])

    if not intents:
        return None

    prev = ctx.last_assistant or ["∅"]
    out_tags = [rt for _, rt, _ in intents]
    thought = (
        f"Prev-turn context={prev}; matched conversational tags {ctx.tags} "
        f"-> synthesizing {out_tags}."
    )
    return RuleAction(
        rule_name="general_conversation",
        thought=thought,
        intents=intents,
    )


# ── Priority 25: Open-World Knowledge Fallback -> Sandboxed Browser ─
_OPEN_WORLD_RE = re.compile(
    r"^\s*(?:what's|whats|what\s+is|what\s+are|who\s+is|who\s+won|who\s+made|who\s+created|"
    r"when\s+was|when\s+did|where\s+is|how\s+old\s+is|tell\s+me\s+about|latest|newest)\b",
    re.IGNORECASE,
)


@DEFAULT_RULES.rule(name="vm_browser_open_world", priority=25)
def _rule_vm_browser_open_world(ctx: TurnContext):
    """If an open-world factual question wasn't answered locally, browse the web."""
    if ctx.math_spans:
        return None
    if ctx.has_any_tag(
        "TIME_QUERY", "DATE_QUERY", "WEEKDAY_QUERY", "MONTH_QUERY", "YEAR_QUERY",
        "TOMORROW_QUERY", "YESTERDAY_QUERY", "IDENTITY_QUERY", "CAPABILITY_QUERY",
        "HOW_IT_WORKS_QUERY", "SENTIENCE_QUERY", "WHAT_ARE_YOU_DOING", "WEATHER_QUERY",
        "MEANING_OF_LIFE", "FAVORITE_COLOR", "ASK_MY_NAME", "WELL_BEING_QUESTION",
        "JOKE_REQUEST", "FACT_REQUEST", "ADVICE_REQUEST", "CONFUSION",
        "ASI_BEYOND_QUERY", "ASI_DESIRE_QUERY", "ASI_WHY_US_QUERY",
        "ASI_GUIDANCE_QUERY", "ASI_UNPREDICTABLE_QUERY", "ASI_FEAR_QUERY",
        "ASI_FUTURE_QUERY",
    ):
        return None
    if not _OPEN_WORLD_RE.search(ctx.raw_text):
        return None

    query = ctx.raw_text.strip().rstrip("?!.")
    return RuleAction(
        rule_name="vm_browser_open_world",
        thought=(
            f"Question '{query}' requires live external knowledge beyond local tags. "
            f"Launching sandboxed NetRunner browser to search the web."
        ),
        tool_calls=[
            ToolCall(
                name="computer_use",
                payload=query,
                prelude=f"Opening sandboxed browser and searching for '{query}'...",
                meta={"app": "browser"},
            )
        ],
        consumes_turn=True,
    )
