#!/usr/bin/env python3
# SAI: Symbolic Artificial Intelligence
# version = "0.6"
#
# What's new vs 0.5:
#   • Context-aware token resolution — the *same word* maps to a
#     different tag depending on what the assistant last said.
#       "good" after "how are you?" → WELL_BEING_STATEMENT_POSITIVE
#       "good" after "i'm doing well" → AGREEMENT
#       "bad"  after "how are you?" → WELL_BEING_STATEMENT_NEGATIVE
#       "bad"  after "i'm doing well" → DISAGREEMENT
#   • Assistant turns can emit multiple intents (GREETING + WELL_BEING_QUESTION)
#     so it can actually *ask* "how are you?" and set up the next turn's context.
#   • Rules layer is a plain dict today, but every rule reads (history,
#     token) — swap the dict for a callable later and nothing else changes.
#   • Cyberpunk terminal UI: Night-City yellow, cyan, magenta, dim medians.

import random
import re
import sys

# ── Terminal styling ────────────────────────────────────────────────
_COLOR = sys.stdout.isatty()

if _COLOR:
    YEL = "\033[38;2;252;238;10m"      # Cyberpunk signature yellow
    CYN = "\033[38;2;0;240;255m"
    MAG = "\033[38;2;255;0;160m"
    RED = "\033[38;2;255;0;60m"
    GRN = "\033[38;2;0;255;159m"
    DIM = "\033[2m"
    BLD = "\033[1m"
    RST = "\033[0m"
else:
    YEL = CYN = MAG = RED = GRN = DIM = BLD = RST = ""


# ── Mode ────────────────────────────────────────────────────────────
mode = "deterministic"

def set_mode(new_mode):
    global mode
    if new_mode in ("deterministic", "random"):
        mode = new_mode
    else:
        raise ValueError("Mode must be 'deterministic' or 'random'.")

def choice(options):
    if mode == "deterministic":
        return options[0]
    if mode == "random":
        return random.choice(options)
    raise ValueError("Mode must be 'deterministic' or 'random'.")


# ── Input lexicon (context-free phrases) ────────────────────────────
# A surface form is a single token even if it contains spaces.
INPUT_CLASSES = {
    "GREETING":            ["hi", "hello", "greetings", "salutations"],
    "FAREWELL":            ["bye", "goodbye", "farewell", "sayonara"],
    "WELL_BEING_QUESTION": ["how are you", "how are you doing",
                            "how's it going", "what's up", "hru"],
    "WELL_BEING_STATEMENT_POSITIVE": [
        "i'm good", "i'm fine", "i'm well", "i'm great",
        "i'm doing well", "i'm doing fine",
        "doing well", "doing great", "not bad",
    ],
    "WELL_BEING_STATEMENT_NEGATIVE": [
        "i'm bad", "i'm terrible", "i'm awful",
        "i'm doing bad", "doing bad", "not good",
    ],
}

# Context-dependent single-word inputs.
# Key: surface form → {context key → resolved tag}. "after:<INTENT>"
# matches if the previous assistant turn emitted <INTENT>.
CONTEXTUAL_LEXICON = {
    # positive
    "good":    {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                "after:WELL_BEING_RESPONSE": "AGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    "great":   {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                "after:WELL_BEING_RESPONSE": "AGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    "fine":    {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                "after:WELL_BEING_RESPONSE": "AGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    "okay":    {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                "after:WELL_BEING_RESPONSE": "AGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    "ok":      {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_POSITIVE",
                "after:WELL_BEING_RESPONSE": "AGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_POSITIVE"},
    # negative
    "bad":     {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_NEGATIVE",
                "after:WELL_BEING_RESPONSE": "DISAGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_NEGATIVE"},
    "terrible":{"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_NEGATIVE",
                "after:WELL_BEING_RESPONSE": "DISAGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_NEGATIVE"},
    "awful":   {"after:WELL_BEING_QUESTION": "WELL_BEING_STATEMENT_NEGATIVE",
                "after:WELL_BEING_RESPONSE": "DISAGREEMENT",
                "default":                   "WELL_BEING_STATEMENT_NEGATIVE"},
}

# ── Response lexicon (output intents) ───────────────────────────────
RESPONSE_CLASSES = {
    "GREETING":                 ["hi", "hello"],
    "FAREWELL":                 ["bye", "goodbye"],
    "WELL_BEING_QUESTION":      ["how are you?", "how's it going?"],
    "WELL_BEING_RESPONSE":      ["i'm doing well", "all good"],
    "ACKNOWLEDGE":              ["glad to hear it", "that's good"],
    "SYMPATHIZE":               ["sorry to hear that", "that's rough"],
    "ACKNOWLEDGE_AGREEMENT":    ["glad we agree", "of course"],
    "ACKNOWLEDGE_DISAGREEMENT": ["fair enough", "noted"],
    "FALLBACK":                 ["i don't understand"],
}

# ── Rules: input tag → list of response intents ─────────────────────
# A greeting *asks back*, which is what arms the next context. This is
# the seam where future context-dependent rules would live — replace
# this dict with a `resolve(history, tag)` callable and nothing else
# needs to change.
RULES = {
    "GREETING":                      ["GREETING", "WELL_BEING_QUESTION"],
    "FAREWELL":                      ["FAREWELL"],
    "WELL_BEING_QUESTION":           ["WELL_BEING_RESPONSE"],
    "WELL_BEING_STATEMENT_POSITIVE": ["ACKNOWLEDGE"],
    "WELL_BEING_STATEMENT_NEGATIVE": ["SYMPATHIZE"],
    "AGREEMENT":                     ["ACKNOWLEDGE_AGREEMENT"],
    "DISAGREEMENT":                  ["ACKNOWLEDGE_DISAGREEMENT"],
}

# Longest-first phrase table for context-free matching.
_INPUT_PHRASES = sorted(
    [(p, name) for name, forms in INPUT_CLASSES.items() for p in forms],
    key=lambda x: (-len(x[0].split()), -len(x[0])),
)

# Surface forms of greeting *responses* — used by the grammar cleaner.
_GREETING_RESPONSES = {p.lower() for p in RESPONSE_CLASSES["GREETING"]}


# ── Context resolution ──────────────────────────────────────────────
def _last_assistant_intents(history):
    """Response tags of the most recent assistant turn, newest first."""
    for m in reversed(history):
        if m["role"] == "assistant":
            return [t[1:-1] for t in reversed(m["tokens"])
                    if t.startswith("<") and t.endswith(">")]
    return []

def _resolve_context(surface, context_intents):
    mapping = CONTEXTUAL_LEXICON[surface]
    for intent in context_intents:
        key = f"after:{intent}"
        if key in mapping:
            return mapping[key]
    return mapping["default"]


# ── Inner language: raw text ↔ tagged tokens ────────────────────────
def clean_token(token):
    lower = token.strip().lower()
    for name, forms in INPUT_CLASSES.items():
        if lower in (f.lower() for f in forms):
            return f"<{name}>"
    return token

def to_inner(text, history):
    """Raw text → inner tokens (context-aware).

    Steps:
      1. Substitute context-free phrases longest-first.
      2. Resolve remaining single words through CONTEXTUAL_LEXICON using
         the last assistant turn as context.
    Order is preserved throughout.
    """
    text = text.strip().lower()
    for phrase, name in _INPUT_PHRASES:
        text = re.sub(
            r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
            f" <{name}> ", text,
        )
    context = _last_assistant_intents(history)
    out = []
    for tok in text.split():
        if tok.startswith("<") and tok.endswith(">"):
            out.append(tok)
        elif tok in CONTEXTUAL_LEXICON:
            out.append(f"<{_resolve_context(tok, context)}>")
        else:
            out.append(tok)
    return out


# ── Grammar cleaner ─────────────────────────────────────────────────
_TAG_SPECIAL = re.compile(r"<\|.*?\|>")
_TAG_INNER   = re.compile(r"<[^|<>]+>")
_TRAIL_PUNCT = re.compile(r"^(.*?)([.!?,;:]*)$")
_STANDALONE_I = re.compile(r"\bi\b")

def _strip_tags(word):
    return _TAG_INNER.sub("", _TAG_SPECIAL.sub("", word)).strip()

def _split_punct(word):
    return _TRAIL_PUNCT.match(word).groups()

def _cap_first(s):
    return (s[:1].upper() + s[1:]) if s else s

def _cap_english_i(s):
    return _STANDALONE_I.sub("I", s)

def clean_response(words):
    """Strip tags + apply grammar.
    Multi-word phrase tokens are treated as single units.
    """
    raw = [w for w in (_strip_tags(w) for w in words if w) if w]
    if not raw:
        return ""

    # 1. split trailing punctuation into (core, punct) pairs
    tokens = []
    for w in raw:
        core, punct = _split_punct(w)
        if core:
            tokens.append([core, punct])
        elif punct and tokens:
            tokens[-1][1] += punct
    if not tokens:
        return ""

    # 2. standalone English "I" is always capitalized
    for t in tokens:
        t[0] = _cap_english_i(t[0])

    # 3. first token always capitalized
    tokens[0][0] = _cap_first(tokens[0][0])

    # 4. connector + sentence capitalization
    for i in range(1, len(tokens)):
        prev_punct = tokens[i - 1][1]
        if not prev_punct or prev_punct[-1] not in ".,!?":
            if i - 1 == 0 and tokens[0][0].lower() in _GREETING_RESPONSES:
                tokens[i - 1][1] = (prev_punct or "") + ","
            else:
                tokens[i - 1][1] = (prev_punct or "") + "."
        if tokens[i - 1][1][-1] in ".!?":
            tokens[i][0] = _cap_first(tokens[i][0])

    # 5. final token ends with sentence-ending mark
    last = tokens[-1][1]
    if not last or last[-1] not in ".!?":
        tokens[-1][1] = last + "."

    # 6. assemble with punctuation glued to its token
    return " ".join(core + punct for core, punct in tokens)


# ── Synthesizer ────────────────────────────────────────────────────
class Synth:
    def __init__(self):
        self.name = "synthetizer"

    def compute(self, history, latest_user_tokens):
        """Return (analysis, [(input_tag, response_tag, phrase), ...])."""
        context = _last_assistant_intents(history)
        matched_inputs = [t[1:-1] for t in latest_user_tokens
                          if t.startswith("<") and t.endswith(">")
                          and t[1:-1] in RULES]

        if not matched_inputs:
            analysis = (f"ctx={context or ['∅']} · in={latest_user_tokens} "
                        f"· no-rule → FALLBACK")
            return analysis, [("UNKNOWN", "FALLBACK",
                              choice(RESPONSE_CLASSES["FALLBACK"]))]

        seen = set()
        intents = []
        for tag in matched_inputs:
            for resp_tag in RULES[tag]:
                if resp_tag not in seen:
                    seen.add(resp_tag)
                    intents.append((tag, resp_tag))

        responses = [(it, rt, choice(RESPONSE_CLASSES[rt]))
                     for it, rt in intents]
        analysis = (f"ctx={context or ['∅']} · in={matched_inputs} "
                    f"· out={[rt for _, rt in intents]}")
        return analysis, responses


# ── SAI system ─────────────────────────────────────────────────────
class SAI:
    def __init__(self, mode):
        self.mode = mode
        set_mode(mode)
        self.version = "0.6"
        self.synth = Synth()
        self.history = []
        self.response = ""
        self.analysis_message = ""

    def input(self, text):
        inner = to_inner(text, self.history)
        self.history.append({"role": "user", "tokens": inner})
        self.compute_input()

    def compute_input(self):
        latest = next((m["tokens"] for m in reversed(self.history)
                       if m["role"] == "user"), [])
        analysis, responses = self.synth.compute(self.history, latest)
        cleaned = clean_response([phrase for _, _, phrase in responses])

        self.analysis_message = (f"<|start|>assistant<|channel|>analysis"
                                 f"<|message|>{analysis}<|end|>")
        self.response = (f"<|start|>assistant<|channel|>final"
                         f"<|message|>{cleaned}<|return|>")
        self.history.append({
            "role": "assistant",
            "tokens": [f"<{rt}>" for _, rt, _ in responses],
        })

    def read_response(self):
        m = re.search(r"<\|message\|>(.*?)<\|return\|>",
                      self.response, re.DOTALL)
        return m.group(1) if m else ""


# ── Cyberpunk terminal UI ──────────────────────────────────────────
def _boot():
    print()
    print(f"{YEL}  ══════════════════════════════════════════════════════════{RST}")
    print(f"{YEL}  ███████╗ █████╗ ██╗{CYN}      // SYMBOLIC ARTIFICIAL INTELLIGENCE{RST}")
    print(f"{YEL}  ██╔════╝██╔══██╗██║{CYN}      // v0.6 · CONTEXT-AWARE ENGINE{RST}")
    print(f"{YEL}  ███████╗███████║██║{MAG}      // UPLINK: NIGHT CITY NET{RST}")
    print(f"{YEL}  ╚════██║██╔══██║██║{DIM}      // SIGNAL: STABLE{RST}")
    print(f"{YEL}  ███████║██║  ██║██║{GRN}      // ● READY{RST}")
    print(f"{YEL}  ╚══════╝╚═╝  ╚═╝╚═╝{RST}")
    print(f"{YEL}  ══════════════════════════════════════════════════════════{RST}")
    print(f"{DIM}  type 'q' to sever the link{RST}")
    print()


def main():
    _boot()
    sai = SAI(mode="deterministic")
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

        sai.input(user_input)
        print(f"{MAG}◤ SAI{RST} {DIM}▸{RST} {YEL}{sai.read_response()}{RST}")
        print()


if __name__ == "__main__":
    main()