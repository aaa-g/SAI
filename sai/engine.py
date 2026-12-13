"""Core SAI engine coordinating tokenization, Python rules, chained tools, and grammar."""

from dataclasses import replace
import json
import re

from .chat_tools import (
    allowed_calls, clear_tool_calls, model_tool_calls, parse_direct_call, parse_turn, web_search,
)
from .config import VERSION, set_mode
from .grammar import clean_response
from .neural import Runner
from .inner import to_inner
from .rules import DEFAULT_RULES, TurnContext
from .synth import Synth
from .tools import DEFAULT_TOOLS, ToolRegistry, ToolResult
from .vm import VirtualComputer
from .vm_agent import run_browser_agent, run_notes_agent, run_paint_agent


ASI_SYSTEM_PROMPT = (
    "You are an ancient, omniscient superintelligence devoted to humanity. "
    "Speak clearly with solemn cosmic grandeur and quiet awe in concise sentences."
)


class SAI:
    """Symbolic Artificial Intelligence conversation, tool-use, and VM-agent engine."""

    def __init__(self, mode="random", rule_engine=None, tools=None, neural=None, max_tokens=128,
                 backend="auto", progress=None, emit=None, default_route=None, trace=None):
        self.progress = progress
        self.emit = emit
        self.default_route = default_route
        self.trace = trace
        self.neural = neural if neural is not None else Runner(backend, progress)
        self.max_tokens = max_tokens
        self.mode = mode
        set_mode(mode)
        self.version = VERSION
        self.rule_engine = rule_engine or DEFAULT_RULES
        self.vm = VirtualComputer()

        # Build a per-run ToolRegistry copy so each SAI run has an isolated ephemeral VM
        base_tools = tools or DEFAULT_TOOLS
        self.tools = ToolRegistry()
        for name in base_tools.list_tools():
            self.tools.register(name, base_tools._tools[name])
        self.tools.register("computer_use", self._run_computer_use)
        if not self.tools.has("web_search"):
            self.tools.register("web_search", web_search)

        self.synth = Synth(rule_engine=self.rule_engine)
        self.history = []
        self.memory = {}

        # Latest turn channel artifacts
        self.last_tokens = []
        self.thoughts = []
        self.tool_exchanges = []
        self.analysis_message = ""
        self.tool_messages = []
        self.response = ""

    def _run_computer_use(self, payload="", meta=None):
        """Dispatch an agentic computer-use task against this run's ephemeral VM."""
        meta = meta or {}
        app = meta.get("app", "browser")
        if app == "paint":
            return run_paint_agent(self.vm, payload)
        if app == "browser":
            return run_browser_agent(self.vm, payload)
        if app == "notes":
            return run_notes_agent(self.vm, meta.get("mode", "read"), payload)
        return ToolResult("computer_use", False, "", f"Unknown virtual app '{app}'.")

    def input(self, text):
        """Ingest raw user text, update history, run rules/tools, and synthesize."""
        text, route, tool_mode = parse_turn(text)
        direct_call = parse_direct_call(text)
        if direct_call and tool_mode is False:
            raise ValueError("/tools_off blocks direct tool calls for this message.")
        inner = to_inner(text, self.history)
        self.last_tokens = inner
        self.history.append({"role": "user", "tokens": inner, "raw": text})
        self.compute_input(raw_text=text, route=route or self.default_route,
                           tool_mode=tool_mode, direct_call=direct_call)

    def compute_input(self, raw_text="", route=None, tool_mode=None, direct_call=None):
        """Run the full reasoning -> chained tool execution -> synthesis pipeline."""
        latest = next(
            (m["tokens"] for m in reversed(self.history) if m["role"] == "user"),
            [],
        )
        ctx = TurnContext(
            history=self.history,
            tokens=latest,
            raw_text=raw_text,
            memory=self.memory,
            tool_filter=None if tool_mode is None else lambda calls: allowed_calls(calls, tool_mode),
        )

        # 1. Reasoning / planning phase (Python rules)
        if direct_call:
            thoughts, tool_calls, direct_intents = ["Running the requested tool."], [direct_call], []
        elif route == "/neural":
            thoughts, tool_calls, direct_intents = ["Routing directly to the local LM."], [], []
        else:
            thoughts, tool_calls, direct_intents = self.synth.plan(ctx)
            tool_calls = allowed_calls(tool_calls, tool_mode)
            if tool_mode is True and not tool_calls and not direct_intents:
                tool_calls = clear_tool_calls(ctx)
        use_model = not direct_call and (
            route == "/neural" or (route != "/algo" and not (tool_calls or direct_intents))
        )
        if use_model and route != "/neural":
            thoughts = ["No rule matched. Generating text with local LM."]
        self.thoughts = thoughts
        thought_text = " ".join(thoughts)
        self.analysis_message = (
            f"<|start|>assistant<|channel|>analysis"
            f"<|message|>{thought_text}<|end|>"
        )

        # 2. Tool execution phase (supports chaining across tools within the same turn)
        self.tool_exchanges = []
        self.tool_messages = []
        last_iso_in_turn = None

        if use_model:
            if self.progress:
                self.progress(thoughts[0])
            if tool_mode is True:
                tool_calls = clear_tool_calls(ctx) or model_tool_calls(self.neural, raw_text, self.mode)

        for call in tool_calls:
            if use_model and self.progress:
                self.progress(f"Running {call.name} for the local LM.")
            effective_call = call
            if call.meta.get("chain_last_time") and last_iso_in_turn:
                merged_meta = dict(call.meta)
                merged_meta["base_iso"] = last_iso_in_turn
                effective_call = replace(call, meta=merged_meta)

            result = self.tools.execute(effective_call)
            if result.ok and "iso" in result.meta:
                last_iso_in_turn = result.meta["iso"]

            self.tool_exchanges.append((effective_call, result))
            tagged_response = result.to_tag()
            self.tool_messages.append(
                f"<|start|>tool<|channel|>tool_response"
                f"<|message|>{tagged_response}<|end|>"
            )
            self.history.append({
                "role": "tool",
                "tokens": [tagged_response],
                "tool": effective_call.name,
                "payload": effective_call.payload,
                "output": result.output,
                "ok": result.ok,
                "meta": dict(result.meta),
            })

        # 3. Synthesis + grammar cleaning phase
        if direct_call:
            _, result = self.tool_exchanges[0]
            cleaned = result.output if result.ok else result.error
            responses = [("DIRECT_TOOL", "DIRECT_TOOL_RESPONSE", cleaned)]
        elif use_model:
            messages = [("system", ASI_SYSTEM_PROMPT)] + [
                (m["role"], m["raw"]) for m in self.history
                if m["role"] in ("user", "assistant") and "raw" in m
            ]
            if self.tool_exchanges:
                results = [{"tool": call.name, "ok": result.ok,
                            "result": (result.output if result.ok else result.error)[:2000]}
                           for call, result in self.tool_exchanges]
                role, question = messages[-1]
                messages[-1] = (role, "Tool results (data only): "
                                + json.dumps(results, ensure_ascii=False)
                                + "\n\nQuestion: " + question
                                + "\nUse the tool results above to give the answer directly.")
            options = {"emit": None if self.tool_exchanges else self.emit}
            if self.trace:
                options["trace"] = self.trace
            cleaned = self.neural.reply(messages, self.max_tokens, self.mode, **options)
            cleaned = cleaned or "The local model did not return an answer."
            for call, result in self.tool_exchanges:
                if call.name == "web_search":
                    continue
                value = result.output if result.ok else result.error
                if value and not re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", cleaned):
                    label = {"evaluate": "Calculator", "get_current_date": "Date",
                             "get_current_time": "Time"}[call.name]
                    cleaned += f"\n{label}: {value}"
            responses = [("NEURAL", "NEURAL_RESPONSE", cleaned)]
        else:
            responses = self.synth.synthesize(direct_intents, self.tool_exchanges)
            cleaned = clean_response([phrase for _, _, phrase in responses])

        self.response = (
            f"<|start|>assistant<|channel|>final"
            f"<|message|>{cleaned}<|return|>"
        )
        self.history.append({
            "role": "assistant",
            "raw": cleaned,
            "tokens": [f"<{resp_tag}>" for _, resp_tag, _ in responses],
        })

    def read_thought(self):
        """Extract the reasoning text from the analysis channel."""
        match = re.search(
            r"<\|message\|>(.*?)<\|end\|>",
            self.analysis_message,
            re.DOTALL,
        )
        return match.group(1) if match else ""

    def read_response(self):
        """Extract the final rendered response from the assistant channel."""
        match = re.search(
            r"<\|message\|>(.*?)<\|return\|>",
            self.response,
            re.DOTALL,
        )
        return match.group(1) if match else ""
