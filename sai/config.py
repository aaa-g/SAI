"""Runtime configuration and selection mode for SAI."""

import random

VERSION = "0.7"

_mode = "random"


def get_mode():
    """Return the active selection mode ('random' or 'deterministic')."""
    return _mode


def set_mode(new_mode):
    """Set the active selection mode ('random' or 'deterministic')."""
    global _mode
    if new_mode in ("deterministic", "random"):
        _mode = new_mode
    else:
        raise ValueError("Mode must be 'deterministic' or 'random'.")


def choice(options):
    """Select an option according to the active runtime mode."""
    if _mode == "deterministic":
        return options[0]
    if _mode == "random":
        return random.choice(options)
    raise ValueError("Mode must be 'deterministic' or 'random'.")
