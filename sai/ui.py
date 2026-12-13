"""Cyberpunk streaming terminal UI for SAI."""

import sqlite3
import sys
import time

from .config import VERSION
from .compute import ComputeTracker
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


def _show_help():
    print(
        "Chat commands\n"
        "  help or /help      Show this guide.\n"
        "  /neural MESSAGE    Send this message straight to the local language model.\n"
        "  /algo MESSAGE      Use only the symbolic engine for this message.\n"
        "  /tools_on MESSAGE  Allow calculate, date, time, and web search, including\n"
        "                     when the local model handles the message.\n"
        "  /tools_off MESSAGE Disable all tools for this message on either path.\n"
        "  /benchmark_tps [LABEL]  Measure and log neural decoding speed and compute units.\n"
        "  /compute_units        Show the ten latest benchmark runs.\n"
        "  @calc(5^5-2)      Run the calculator directly.\n"
        "  @date             Show the current local date.\n"
        "  @time             Show the current local time.\n"
        "  @search(QUERY)     Search the web directly.\n"
        "  q                 Exit the session.\n"
        "Put flags before the message. For example, /neural /tools_on Calculate 34*19.\n"
        "Without flags, standard chat tries symbolic rules and their usual tools first.\n"
        "The local model needs /tools_on to call tools. Flags apply to one message.\n"
        "Send an @ command by itself to display its result. /tools_off blocks it."
    )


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
    _show_help()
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
        if (call.name == "web_search" and result.ok and "\n" in result.output
                and "<NEURAL_RESPONSE>" in sai.history[-1]["tokens"]):
            _stream(result.output, style=DIM, delay=0)

    sys.stdout.write(f"{MAG}◤ SAI{RST} {DIM}▸{RST} ")
    sys.stdout.flush()
    _stream(sai.read_response(), style=YEL, delay=0.015)
    print()


def _run_benchmark(runner, tracker, label):
    if len(label) > 80 or (label and not label.isprintable()):
        raise ValueError("Use a benchmark label of up to 80 printable characters.")
    run = runner.benchmark()
    rate = run.tokens_per_second
    speed = f"{rate:.2f} tokens/s" if rate is not None else "too few tokens to measure"
    print(f"{run.backend.upper()} decode: {speed} ({run.generated_tokens} tokens generated)")
    print(f"Prompt prefill: {run.prompt_tokens} tokens in {run.prefill_seconds:.2f} s")
    if rate is not None:
        units, baseline, is_first = tracker.record(run, label)
        if is_first:
            print(f"Compute units: 1.00 CU (baseline set at {baseline:.2f} tokens/s)")
        elif units is None:
            print("Compute units unavailable. The prompt or generated tokens differ from the baseline.")
        else:
            print(f"Compute units: {units:.2f} CU ({(units - 1) * 100:+.1f}% vs. "
                  f"the {baseline:.2f} tokens/s baseline)")
    print()


def _show_compute_history(tracker):
    runs = tracker.recent()
    if not runs:
        print("No benchmark history yet. Run /benchmark_tps to set a baseline.\n")
        return
    print("Compute history (latest first, UTC)")
    for row, units in runs:
        score = f"{units:.2f} CU" if units is not None else "different tokens"
        label = f" | {row['label']}" if row["label"] else ""
        print(f"  {row['measured_at']} | {row['profile']} | "
              f"{row['tps']:.2f} tokens/s | {score}{label}")
    print()


def run_cli(mode="deterministic", backend="auto", max_tokens=48, default_route=None, trace=None):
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

    sai = SAI(mode=mode, backend=backend, max_tokens=max_tokens, progress=progress, emit=emit,
              default_route=default_route, trace=trace)
    tracker = ComputeTracker()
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

        command = user_input.strip().lower()
        if command == "q":
            print(f"\n{RED}◇ UPLINK TERMINATED ◇{RST}")
            return
        if not command:
            continue
        if command in ("help", "/help"):
            _show_help()
            continue
        parts = user_input.strip().split(None, 1)
        if parts[0].lower() == "/benchmark_tps":
            try:
                _run_benchmark(sai.neural, tracker, parts[1] if len(parts) == 2 else "")
            except KeyboardInterrupt:
                print("\nBenchmark stopped.\n")
            except (ValueError, OSError, sqlite3.Error) as exc:
                print(f"{RED}Benchmark error: {exc}{RST}\n")
            continue
        if command == "/compute_units":
            try:
                _show_compute_history(tracker)
            except (OSError, sqlite3.Error) as exc:
                print(f"{RED}Could not read compute history: {exc}{RST}\n")
            continue

        streaming = False
        try:
            sai.input(user_input)
        except KeyboardInterrupt:
            print(RST)
            return
        except ValueError as exc:
            print(f"{RED}{exc}{RST}")
            continue
        if streaming:
            print(f"{RST}\n")
        else:
            _render_turn(sai)
