# SAI: Symbolic Artificial Intelligence
# version = "0.5"
import random
import re

mode = "deterministic"

def set_mode(new_mode): # Set the sampling mode to deterministic or random
    global mode
    if new_mode in ["deterministic", "random"]:
        mode = new_mode
    else:
        raise ValueError("Mode must be 'deterministic' or 'random'.")

def choice(options): # Pick an item from a list
    global mode
    if mode == "deterministic":
        return options[0]
    if mode == "random":
        return random.choice(options)
    raise ValueError("Mode must be 'deterministic' or 'random'.")


# --- Input classes: what the user said ---
# Each entry is a tag -> list of surface forms. A surface form is one
# token, even if it contains spaces (e.g. "how are you").
INPUT_CLASSES = {
    "GREETING":             ["hi", "hello", "greetings", "salutations"],
    "FAREWELL":             ["bye", "goodbye", "farewell", "sayonara"],
    "WELL_BEING_QUESTION":  ["how are you", "what's up", "hru"],
    "WELL_BEING_STATEMENT": ["i'm fine", "i'm good", "i'm glad",
                             "doing well", "doing great", "not bad"],
}

# --- Response classes: what we say back ---
# Deliberately separate from INPUT_CLASSES. A WELL_BEING_QUESTION does
# not echo "how are you" back — it produces a WELL_BEING_RESPONSE. This
# is the core of v0.5: input tags and response intents are independent.
RESPONSE_CLASSES = {
    "GREETING":             ["hi", "hello"],
    "FAREWELL":             ["bye", "goodbye"],
    "WELL_BEING_RESPONSE":  ["i'm doing well", "all good"],
    "ACKNOWLEDGE":          ["glad to hear it", "that's good"],
    "FALLBACK":             ["i don't understand"],
}

# --- Rule layer: input tag -> response intent ---
# Kept as a plain dict so it can become a function later (e.g. one that
# inspects `history` for context-dependent replies) without changing
# call sites. For now every rule is (input tag) -> (response tag).
RULES = {
    "GREETING":             "GREETING",
    "FAREWELL":             "FAREWELL",
    "WELL_BEING_QUESTION":  "WELL_BEING_RESPONSE",
    "WELL_BEING_STATEMENT": "ACKNOWLEDGE",
}

FALLBACK_RESPONSE = RESPONSE_CLASSES["FALLBACK"][0]

# Longest phrases match first so "how are you" beats any single word.
_INPUT_PHRASES = sorted(
    [(p, name) for name, forms in INPUT_CLASSES.items() for p in forms],
    key=lambda x: (-len(x[0].split()), -len(x[0])),
)

# Surface forms (lowercase) of greeting *responses* — used by the
# grammar cleaner to decide comma vs period after the first token.
_GREETING_SURFACE = {p.lower() for p in RESPONSE_CLASSES["GREETING"]}


# --- Inner language: raw text <-> tagged tokens ---
def clean_token(token):
    """Map one token to an input-class tag if it matches, else keep it."""
    lower = token.strip().lower()
    for name, forms in INPUT_CLASSES.items():
        if lower in (f.lower() for f in forms):
            return f"<{name}>"
    return token

def to_inner(text):
    """Raw user text -> inner-language tokens.
    Multi-word phrases collapse into a single tag token; other words
    survive unchanged. Order is preserved."""
    text = text.strip().lower()
    for phrase, name in _INPUT_PHRASES:
        text = re.sub(
            r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
            f" <{name}> ",
            text,
        )
    return text.split()


# --- Grammar cleaner for outgoing replies ---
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
    # English always capitalizes the standalone pronoun "I".
    return _STANDALONE_I.sub("I", s)

def clean_response(words):
    """Strip tags from the reply and apply grammar:
      - first token capitalized
      - greeting as first token -> comma; otherwise -> period
      - tokens following . ! ? are capitalized (new sentences)
      - every token is separated by punctuation (no run-ons)
      - final token ends with a sentence-ending mark
      - punctuation glued to its token (no "word ." bugs)
      - standalone English "I" always capitalized
    Multi-word phrase tokens are treated as single units.
    """
    # 1. strip tags, drop empties
    raw = [w for w in (_strip_tags(w) for w in words if w) if w]
    if not raw:
        return ""

    # 2. split trailing punctuation into (core, punct) pairs
    tokens = []
    for w in raw:
        core, punct = _split_punct(w)
        if core:
            tokens.append([core, punct])
        elif punct and tokens:
            tokens[-1][1] += punct
    if not tokens:
        return ""

    # 3. normalize standalone "I" everywhere
    for t in tokens:
        t[0] = _cap_english_i(t[0])

    # 4. first token always capitalized
    tokens[0][0] = _cap_first(tokens[0][0])

    # 5. connectors between adjacent tokens + sentence capitalization
    for i in range(1, len(tokens)):
        prev_punct = tokens[i - 1][1]
        # add a boundary if the previous token doesn't already end one
        if not prev_punct or prev_punct[-1] not in ".,!?":
            if i - 1 == 0 and tokens[0][0].lower() in _GREETING_SURFACE:
                tokens[i - 1][1] = (prev_punct or "") + ","
            else:
                tokens[i - 1][1] = (prev_punct or "") + "."
        # capitalize the start of a new sentence
        if tokens[i - 1][1][-1] in ".!?":
            tokens[i][0] = _cap_first(tokens[i][0])

    # 6. final token must end with a sentence-ending mark
    last = tokens[-1][1]
    if not last or last[-1] not in ".!?":
        tokens[-1][1] = last + "."

    # 7. assemble: punctuation glued to its token, single spaces between
    return " ".join(core + punct for core, punct in tokens)


# --- Synthesizer ---
class Synth:
    def __init__(self):
        self.name = "synthetizer"

    def compute(self, history, latest_user_tokens):
        """Produce a reply. `history` is the full inner-language
        transcript (available for future context-aware rules; unused
        today). Only the latest user message drives the response.

        Returns (analysis, responses) where responses is a list of
        (input_tag, response_tag, surface_phrase) triples.
        """
        answered = set()   # response tags already emitted (dedupe)
        responses = []

        for token in latest_user_tokens:
            if not (token.startswith("<") and token.endswith(">")):
                continue
            input_tag = token[1:-1]
            response_tag = RULES.get(input_tag)
            if response_tag and response_tag not in answered:
                answered.add(response_tag)
                responses.append(
                    (input_tag, response_tag, choice(RESPONSE_CLASSES[response_tag]))
                )

        if responses:
            analysis = (
                "Matched "
                + ", ".join(f"<{i}>→<{r}>" for i, r, _ in responses)
                + "."
            )
        else:
            analysis = "No rules matched; emitting fallback."
            responses = [("UNKNOWN", "FALLBACK", FALLBACK_RESPONSE)]

        return analysis, responses


# --- SAI system ---
class SAI:
    def __init__(self, mode):
        self.mode = mode
        set_mode(mode)
        self.version = "0.5"
        self.synth = Synth()
        self.history = []           # inner-language transcript (full context)
        self.response = ""          # tagged assistant final message
        self.analysis_message = ""  # tagged assistant analysis message (hidden)

    def input(self, text):
        self.history.append({"role": "user", "tokens": to_inner(text)})
        self.compute_input()

    def compute_input(self):
        # Full transcript goes to the model; only the latest user
        # message is read for now.
        latest = next(
            (m["tokens"] for m in reversed(self.history) if m["role"] == "user"),
            [],
        )
        analysis, responses = self.synth.compute(self.history, latest)
        words = [phrase for _, _, phrase in responses]
        cleaned = clean_response(words)

        # Hidden intermediate reasoning (never shown to the user).
        self.analysis_message = (
            f"<|start|>assistant<|channel|>analysis<|message|>"
            f"{analysis}<|end|>"
        )
        # Final user-facing reply, wrapped in the assistant protocol.
        self.response = (
            f"<|start|>assistant<|channel|>final<|message|>"
            f"{cleaned}<|return|>"
        )

        # Persist the reply back into inner language using response tags,
        # so future context-aware rules can distinguish what we said.
        self.history.append({
            "role": "assistant",
            "tokens": [f"<{response_tag}>" for _, response_tag, _ in responses],
        })

    def read_response(self):
        """Return only the final message content (tags stripped)."""
        m = re.search(r"<\|message\|>(.*?)<\|return\|>", self.response, re.DOTALL)
        return m.group(1) if m else ""


if __name__ == "__main__":
    sai = SAI(mode="deterministic")

    print("=== SAI ===")
    running = True
    while running:
        user_input = input("Enter a message (or 'q' to quit): ")
        if user_input.strip().lower() == "q":
            print("=== EOS ===")
            running = False
            break

        sai.input(user_input)
        print(f"\nSAI: {sai.read_response()}")