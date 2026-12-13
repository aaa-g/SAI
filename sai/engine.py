"""Core SAI engine coordinating tokenization, Python rules, chained tools, and grammar."""

from dataclasses import replace
import re

from .config import VERSION, set_mode
from .grammar import clean_response
from .neural import Runner
from .inner import to_inner
from .rules import DEFAULT_RULES, TurnContext
from .synth import Synth
from .tools import DEFAULT_TOOLS, ToolRegistry, ToolResult
from .vm import VirtualComputer
from .vm_agent import run_browser_agent, run_notes_agent, run_paint_agent


class SAI:
    """Symbolic Artificial Intelligence conversation, tool-use, and VM-agent engine."""

    def __init__(self, mode="random", rule_engine=None, tools=None, neural=None, max_tokens=48,
                 backend="auto", progress=None, emit=None):
        self.progress = progress
        self.emit = emit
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
        inner = to_inner(text, self.history)
        self.last_tokens = inner
        self.history.append({"role": "user", "tokens": inner, "raw": text})
        self.compute_input(raw_text=text)

    def compute_input(self, raw_text=""):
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
        )

        # 1. Reasoning / planning phase (Python rules)
        thoughts, tool_calls, direct_intents = self.synth.plan(ctx)
        use_model = not (tool_calls or direct_intents)
        if use_model:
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

        for call in tool_calls:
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
        responses = self.synth.synthesize(direct_intents, self.tool_exchanges)
        cleaned = clean_response([phrase for _, _, phrase in responses])
        if use_model:
            messages = [(m["role"], m["raw"]) for m in self.history
                        if m["role"] in ("user", "assistant") and "raw" in m]
            if self.progress:
                self.progress(thoughts[0])
            answer = self.neural.reply(messages, self.max_tokens, self.mode, emit=self.emit)
            if answer:
                cleaned = answer
                responses = [("NEURAL", "NEURAL_RESPONSE", answer)]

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
