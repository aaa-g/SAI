"""Symbolic rule planner and response synthesizer for SAI."""

from .config import choice
from .lexicon import RESPONSE_CLASSES
from .rules import DEFAULT_RULES


class Synth:
    """Plans rule actions/tool calls and synthesizes final phrases from results."""

    def __init__(self, rule_engine=None):
        self.name = "synthetizer"
        self.rule_engine = rule_engine or DEFAULT_RULES

    def plan(self, ctx):
        """Evaluate Python rules against TurnContext.

        Returns (thoughts, tool_calls, direct_intents).
        """
        actions = self.rule_engine.evaluate(ctx)
        thoughts = [a.thought for a in actions if a.thought]
        tool_calls = [call for a in actions for call in a.tool_calls]
        direct_intents = [intent for a in actions for intent in a.intents]

        if not tool_calls and not direct_intents:
            thoughts.append(
                f"Scanned tokens {ctx.tokens} against prev={ctx.last_assistant or ['∅']}; "
                f"no active rule matched -> routing to FALLBACK."
            )

        return thoughts, tool_calls, direct_intents

    def _tool_exchange_to_intents(self, call, result):
        """Map a (ToolCall, ToolResult) pair to one or more response intents."""
        if call.name == "web_search":
            text = result.output if result.ok else result.error
            return [("WEB_SEARCH", "CODE_BLOCK", {"raw_code": text})]

        if call.name == "evaluate":
            if result.ok:
                return [(
                    "TOOL_EVALUATE",
                    "TOOL_EVAL_RESULT",
                    {"expr": call.payload, "value": result.output},
                )]
            return [(
                "TOOL_EVALUATE",
                "TOOL_EVAL_ERROR",
                {"expr": call.payload, "error": result.error},
            )]

        if call.name == "get_current_time":
            label = result.meta.get("label", "")
            if label:
                return [(
                    "TOOL_TIME_OFFSET",
                    "TOOL_TIME_OFFSET_RESULT",
                    {"label": label, "value": result.output},
                )]
            return [("TOOL_TIME", "TOOL_TIME_RESULT", {"value": result.output})]

        if call.name == "get_current_date":
            facet = result.meta.get("facet", "full")
            label = result.meta.get("label", "")
            if label:
                return [(
                    "TOOL_DATE_OFFSET",
                    "TOOL_DATE_OFFSET_RESULT",
                    {"label": label, "value": result.output},
                )]
            if facet == "weekday":
                return [("TOOL_WEEKDAY", "TOOL_WEEKDAY_RESULT", {"value": result.output})]
            if facet == "month":
                return [("TOOL_MONTH", "TOOL_MONTH_RESULT", {"value": result.output})]
            if facet == "year":
                return [("TOOL_YEAR", "TOOL_YEAR_RESULT", {"value": result.output})]
            return [("TOOL_DATE", "TOOL_DATE_RESULT", {"value": result.output})]

        if call.name == "rng":
            kind = result.meta.get("kind", "range")
            if kind == "coin":
                return [("TOOL_RNG", "TOOL_RNG_COIN", {"value": result.output})]
            if kind == "dice":
                return [(
                    "TOOL_RNG",
                    "TOOL_RNG_DICE",
                    {"spec": result.meta.get("spec", "dice"), "value": result.output},
                )]
            return [("TOOL_RNG", "TOOL_RNG_RANGE", {"value": result.output})]

        if call.name == "generate_code":
            lang = result.meta.get("language", "code").upper()
            return [
                ("TOOL_CODE", "TOOL_CODE_INTRO", {"language": lang}),
                ("TOOL_CODE", "CODE_BLOCK", {"raw_code": result.output}),
            ]

        if call.name == "computer_use":
            app = result.meta.get("app", "")
            if app == "paint":
                art_block = "```text\n" + result.meta.get("ascii_art", "") + "\n```"
                return [
                    (
                        "TOOL_VM_PAINT",
                        "TOOL_VM_PAINT_INTRO",
                        {
                            "subject": result.meta.get("subject", "artwork"),
                            "strokes": result.meta.get("strokes", 0),
                            "svg_path": result.meta.get("svg_path", "/home/sai/art/canvas.svg"),
                        },
                    ),
                    ("TOOL_VM_PAINT", "CODE_BLOCK", {"raw_code": art_block}),
                ]
            if app == "browser":
                if result.ok:
                    return [(
                        "TOOL_VM_BROWSER",
                        "TOOL_VM_BROWSER_RESULT",
                        {"query": result.meta.get("query", call.payload), "summary": result.output},
                    )]
                return [(
                    "TOOL_VM_BROWSER",
                    "TOOL_VM_BROWSER_ERROR",
                    {"query": result.meta.get("query", call.payload), "error": result.error},
                )]
            if app == "notes":
                return [(
                    "TOOL_VM_NOTES",
                    "TOOL_VM_NOTES_RESULT",
                    {"output": result.output},
                )]

        return [("TOOL_UNKNOWN", "FALLBACK", {})]

    def synthesize(self, direct_intents, tool_exchanges):
        """Combine direct intents and tool results into rendered response tuples."""
        ordered = []

        greetings = [
            item for item in direct_intents
            if item[1] in ("GREETING", "GREETING_NAMED", "GREETING_MORNING", "GREETING_AFTERNOON", "GREETING_EVENING")
        ]
        others = [item for item in direct_intents if item not in greetings]

        ordered.extend(greetings)
        for call, result in tool_exchanges:
            ordered.extend(self._tool_exchange_to_intents(call, result))
        ordered.extend(others)

        if not ordered:
            return [("UNKNOWN", "FALLBACK", choice(RESPONSE_CLASSES["FALLBACK"]))]

        responses = []
        for input_tag, resp_tag, variables in ordered:
            if resp_tag == "CODE_BLOCK":
                responses.append((input_tag, resp_tag, variables["raw_code"]))
                continue
            template = choice(RESPONSE_CLASSES[resp_tag])
            phrase = template.format(**variables) if variables else template
            responses.append((input_tag, resp_tag, phrase))
        return responses
