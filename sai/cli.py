"""Command-line entry point shared by main.py and python -m sai."""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="SAI local symbolic and neural runner")
    parser.add_argument("--neural", action="store_true", help="run only the offline language model")
    parser.add_argument("--backend", choices=["auto", "c", "python"], default="auto")
    parser.add_argument("--mode", choices=["deterministic", "random"])
    parser.add_argument("--tokens", type=int, default=128, help="maximum new tokens per neural reply")
    parser.add_argument("--trace", action="store_true", help="show layer values with --neural")
    parser.add_argument("prompt", nargs="?", help="one-shot prompt with --neural")
    args = parser.parse_args()
    if (args.prompt is not None or args.trace) and not args.neural:
        parser.error("use --neural for a prompt or a layer trace")
    if not 1 <= args.tokens < 8192:
        parser.error("--tokens must be between 1 and 8191")
    from .neural import Runner
    mode = args.mode or "deterministic"
    if not args.neural:
        from .ui import run_cli
        return run_cli(mode, args.backend, args.tokens)
    def trace(position, layer, state):
        print(f"position={position} layer={layer} Q20={state[:5]}", file=sys.stderr)

    if args.prompt is None:
        from .ui import run_cli
        return run_cli(mode, args.backend, args.tokens, default_route="/neural",
                       trace=trace if args.trace else None)

    if not args.prompt.strip():
        parser.error("empty prompt")
    runner = Runner(args.backend, lambda s: print(s, file=sys.stderr, flush=True))
    try:
        runner.reply([("user", args.prompt)], args.tokens, mode,
                     lambda s: print(s, end="", flush=True),
                     trace if args.trace else None)
        print()
    except KeyboardInterrupt:
        print()
    except ValueError as exc:
        parser.error(str(exc))
