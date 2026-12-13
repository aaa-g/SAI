"""Cyberpunk streaming terminal UI for SAI."""

import sys
import time

from .config import VERSION
from .engine import SAI

_COLOR = sys.stdout.isatty()

if _COLOR:
    YEL = "\033[38;2;252;238;10m"  # Cyberpunk signature yellow
    CYN = "\033[38;2;0;240;255m"
    MAG = "\033[38;2;255;0;160m"
    RED = "\033[38;2;255;0;60m"
    GRN = "\033[38;2;0;255;159m"
    DIM = "\033[2m"
    BLD = "\033[1m"
    RST = "\033[0m"
else:
    YEL = CYN = MAG = RED = GRN = DIM = BLD = RST = ""


def _stream(text, style="", delay=0.014):
    """Stream text to stdout in interactive terminals; print instantly if piped."""
    if not _COLOR or delay <= 0:
        sys.stdout.write(f"{style}{text}{RST}\n")
        sys.stdout.flush()
        return

    # Speed up streaming for long multiline code blocks so they feel crisp
    effective_delay = 0.002 if "\n" in text and len(text) > 160 else delay
    sys.stdout.write(style)
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(effective_delay)
    sys.stdout.write(f"{RST}\n")
    sys.stdout.flush()


def boot(mode="random"):
    """Render the Night City Net uplink banner."""
    print()
    print(f"{YEL}  ══════════════════════════════════════════════════════════{RST}")
    print(f"{YEL}  ███████╗ █████╗ ██╗{CYN}      // SYMBOLIC ARTIFICIAL INTELLIGENCE{RST}")
    print(f"{YEL}  ██╔════╝██╔══██╗██║{CYN}      // v{VERSION} · PYTHON RULES + TOOL DAEMONS{RST}")
    print(f"{YEL}  ███████╗███████║██║{MAG}      // UPLINK: NIGHT CITY NET ({mode.upper()}){RST}")
    print(f"{YEL}  ╚════██║██╔══██║██║{DIM}      // TOOLS: eval · time · date · code · vm{RST}")
    print(f"{YEL}  ███████║██║  ██║██║{GRN}      // ● READY{RST}")
    print(f"{YEL}  ╚══════╝╚═╝  ╚═╝╚═╝{RST}")
    print(f"{YEL}  ══════════════════════════════════════════════════════════{RST}")
    print(f"{DIM}  type 'help' for capabilities · 'q' to sever the link{RST}")
    print()


def _render_turn(sai):
    """Stream reasoning, tool call preludes/responses, and final SAI reply."""
    thought = sai.read_thought()
    if thought:
        sys.stdout.write(f"{DIM}{CYN}◈ THOUGHT{RST} {DIM}▸{RST} ")
        sys.stdout.flush()
        _stream(thought, style=DIM, delay=0.008)

    for call, result in sai.tool_exchanges:
        prelude = call.prelude or f"Invoking `{call.name}`..."
        sys.stdout.write(f"{MAG}⚡ TOOL{RST}{DIM}[{call.name}]{RST} {DIM}▸{RST} ")
        sys.stdout.flush()
        _stream(prelude, style=CYN, delay=0.01)

        # Show virtual computer-use GUI steps (cursor moves, clicks, strokes, typing)
        vm_steps = result.meta.get("steps", [])
        if vm_steps:
            # Show compact summary of key actions (cap verbose stroke dumps at 12 lines)
            shown = [s for s in vm_steps if s[0] not in ("move_cursor", "mouse_down", "mouse_up")]
            for act, detail in shown[:14]:
                print(f"{DIM}  [VM] {CYN}{act:<13}{RST}{DIM} ▸ {detail}{RST}")
            if len(shown) > 14:
                print(f"{DIM}  [VM] ... +{len(shown) - 14} more GUI actions{RST}")

        status_color = GRN if result.ok else RED
        print(f"{DIM}  ↳ {RST}{status_color}{result.to_tag()}{RST}")

    sys.stdout.write(f"{MAG}◤ SAI{RST} {DIM}▸{RST} ")
    sys.stdout.flush()
    _stream(sai.read_response(), style=YEL, delay=0.015)
    print()


def run_cli(mode="deterministic", backend="auto", max_tokens=48):
    """Launch the interactive streaming SAI terminal session."""
    boot(mode=mode)
    def progress(message):
        print(f"{CYN}◈ PROCESS{RST} {DIM}▸ {message}{RST}", flush=True)

    def emit(chunk):
        nonlocal streaming
        if not chunk:
            return
        if not streaming:
            print(f"{MAG}◤ SAI{RST} {DIM}▸{RST} {YEL}", end="")
            streaming = True
        print(chunk, end="", flush=True)

    sai = SAI(mode=mode, backend=backend, max_tokens=max_tokens, progress=progress, emit=emit)
    while True:
        try:
            user_input = input(
                f"{CYN}◢ USER{RST}{DIM}@{RST}{CYN}NIGHT_CITY{RST} "
                f"{DIM}▸{RST} "
            )
        except (EOFError, KeyboardInterrupt):
            print()
            print(f"{RED}◇ UPLINK SEVERED ◇{RST}")
            return

        if user_input.strip().lower() == "q":
            print(f"\n{RED}◇ UPLINK TERMINATED ◇{RST}")
            return
        if not user_input.strip():
            continue

        streaming = False
        try:
            sai.input(user_input)
        except KeyboardInterrupt:
            print(RST)
            return
        if streaming:
            print(f"{RST}\n")
        else:
            _render_turn(sai)
