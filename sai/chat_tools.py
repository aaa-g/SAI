"""Tool selection for chat turns that explicitly enable the limited tool set."""

import re

from .rules import _rule_math_evaluate, _rule_time_and_date, _rule_vm_browser_explicit
from .tools import ToolCall, ToolResult
from .vm import NetRunnerBrowser


CHAT_TOOLS = frozenset(("evaluate", "get_current_date", "get_current_time", "web_search"))
COMMANDS = frozenset(("/neural", "/algo", "/tools_on", "/tools_off"))
_DIRECT_TOOLS = {
    "calc": "evaluate",
    "date": "get_current_date",
    "time": "get_current_time",
    "search": "web_search",
}


def parse_direct_call(text):
    """Parse a standalone @ command and preserve parentheses in its argument."""
    match = re.match(r"^@(calc|date|time|search)\b(.*)$",
                     text.strip(), re.IGNORECASE | re.DOTALL)
    if match is None:
        return None
    command, tail = match[1].lower(), match[2].strip()
    if command in ("date", "time"):
        if tail:
            raise ValueError(f"Send @{command} by itself.")
        return ToolCall(_DIRECT_TOOLS[command])
    if not (tail.startswith("(") and tail.endswith(")") and tail[1:-1].strip()):
        argument = "expression" if command == "calc" else "query"
        raise ValueError(f"Use @{command}({argument}).")
    return ToolCall(_DIRECT_TOOLS[command], tail[1:-1].strip())


def parse_turn(text):
    route = tool_mode = None
    remaining = text.lstrip()
    while remaining:
        parts = remaining.split(None, 1)
        flag = parts[0].lower()
        if flag not in COMMANDS:
            break
        if flag in ("/neural", "/algo"):
            if route and route != flag:
                raise ValueError("Choose either /neural or /algo for this message.")
            route = flag
        else:
            enabled = flag == "/tools_on"
            if tool_mode is not None and tool_mode != enabled:
                raise ValueError("Choose either /tools_on or /tools_off for this message.")
            tool_mode = enabled
        remaining = parts[1] if len(parts) == 2 else ""
    if (route or tool_mode is not None) and not remaining.strip():
        raise ValueError("Add a message after the chat flags.")
    return remaining if route or tool_mode is not None else text, route, tool_mode


def allowed_calls(calls, tool_mode):
    if tool_mode is False:
        return []
    if tool_mode is None:
        return calls
    selected = []
    for call in calls:
        if call.name in CHAT_TOOLS:
            selected.append(call)
        elif (call.name == "computer_use" and call.meta.get("app") == "browser"
              and not call.meta.get("navigation")):
            selected.append(ToolCall("web_search", call.payload, "Searching the web..."))
    return selected


def web_search(query, meta=None):
    query = query.strip()
    if not query or len(query) > 400:
        return ToolResult("web_search", False, "", "Search needs a query of 1 to 400 characters.")
    ok, results = NetRunnerBrowser().search(query)
    if not ok:
        return ToolResult("web_search", False, "", "Web search returned no results.")
    output = "\n".join(
        f"{item['title'][:120]} — {item['snippet'][:250]} ({item['url'][:240]})"
        for item in results[:3]
    )
    return ToolResult("web_search", True, output)


def clear_tool_calls(ctx):
    if ctx.is_code_creation_frame():
        return []
    explicit = re.match(r"^\s*(?:please\s+)?(?:(?:web search:?|search the web:?|search for)\s+|"
                        r"find\s+(?:me\s+)?(?=the latest\b|recent\b))(.+)",
                        ctx.raw_text, flags=re.IGNORECASE)
    if explicit:
        return [ToolCall("web_search", explicit[1].strip())]
    short_request = ctx.raw_text.strip().lower().rstrip("?.!")
    if short_request in ("get date", "get time", "date", "time"):
        return [ToolCall("get_current_" + short_request.split()[-1])]
    calls = []
    for recognize in (_rule_time_and_date, _rule_math_evaluate, _rule_vm_browser_explicit):
        action = recognize(ctx)
        if action:
            calls.extend(allowed_calls(action.tool_calls, True))
    return calls[:4]


_PLAN_PROMPT = """Choose a tool for the user's request. Reply with a single line.
Options: evaluate: <arithmetic expression>, get_current_date:, get_current_time:,
web_search: <search keywords>, or none. Choose none for normal conversation.
Use web_search for requests that need a live lookup. Never answer the question here."""
_PLAN_EXAMPLES = [
    ("user", "Hello there"),
    ("assistant", "none"),
    ("user", "How much is twelve times five?"),
    ("assistant", "evaluate: 12 * 5"),
    ("user", "Find the latest headlines about Ottawa."),
    ("assistant", "web_search: latest Ottawa headlines"),
    ("user", "Read the clock."),
    ("assistant", "get_current_time:"),
]


def model_tool_calls(neural, text, mode):
    messages = [("system", _PLAN_PROMPT), *_PLAN_EXAMPLES, ("user", text)]
    plan = neural.reply(messages, 32, mode)
    first_line = plan.strip().partition("\n")[0].strip()
    match = re.fullmatch(r"(evaluate|get_current_date|get_current_time|web_search):([^\r\n]*)",
                         first_line)
    if not match:
        return []
    name, payload = match[1], match[2].strip()
    if name == "evaluate" and not re.fullmatch(r"[0-9 .+*/%^()\-]{1,120}", payload):
        return []
    if name in ("get_current_date", "get_current_time") and payload:
        return []
    if name == "web_search" and not 1 <= len(payload) <= 400:
        return []
    return [ToolCall(name, payload)]
