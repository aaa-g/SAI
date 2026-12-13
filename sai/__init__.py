"""SAI: Symbolic Artificial Intelligence — package entry point."""

from .config import VERSION, choice, get_mode, set_mode
from .engine import SAI
from .rules import DEFAULT_RULES, RuleAction, RuleEngine, TurnContext
from .synth import Synth
from .tools import DEFAULT_TOOLS, ToolCall, ToolRegistry, ToolResult
from .vm import VirtualComputer

__version__ = VERSION
__all__ = [
    "DEFAULT_RULES",
    "DEFAULT_TOOLS",
    "RuleAction",
    "RuleEngine",
    "SAI",
    "Synth",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "TurnContext",
    "VERSION",
    "VirtualComputer",
    "__version__",
    "choice",
    "get_mode",
    "set_mode",
]
