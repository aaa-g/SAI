# SAI: Symbolic Artificial Intelligence
# version = "0.4"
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
        return options[0] # Always return the first item in deterministic mode
    if mode == "random":
        return random.choice(options)
    raise ValueError("Mode must be 'deterministic' or 'random'.")


# --- Classifiers ---
# Dict form: tag name -> surface forms. Each surface form is a single
# "word" for token purposes even when it contains spaces (e.g. "how are you").
CLASSIFICATIONS = {
    "GREETING":   ["hi", "hello", "greetings", "salutations"],
    "FAREWELL":   ["bye", "goodbye", "farewell", "sayonara"],
    "WELL_BEING": ["how are you", "what's up", "hru"],
}

# Longest-first ordering: multi-word phrases must match before their parts.
_PHRASES = sorted(
    [(p, name) for name, forms in CLASSIFICATIONS.items() for p in forms],
    key=lambda x: (-len(x[0].split()), -len(x[0])),
)

# Surface-form greetings (lowercase) — used by the grammar cleaner.
_GREETING_SURFACE = {g.lower() for g in CLASSIFICATIONS["GREETING"]}

# Reply emitted when no intent is detected (keeps the system conversational).
FALLBACK_RESPONSE = "i don't understand"


# --- Inner language: raw text <-> tagged tokens ---
def clean_token(token):
    """Map one token to its class tag if it matches, else keep it verbatim."""
    lower = token.strip().lower()
    for name, forms in CLASSIFICATIONS.items():
        if lower in (f.lower() for f in forms):
            return f"<{name}>"
    return token

def to_inner(text):
    """Convert raw user text to inner-language tokens.
    Multi-word phrases collapse into a single tag token; other words are
    kept as-is. Order is preserved, and whitespace inside phrases does
    not create extra tokens."""
    text = text.strip().lower()
    for phrase, name in _PHRASES:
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

def _strip_tags(word):
    word = _TAG_SPECIAL.sub("", word)
    word = _TAG_INNER.sub("", word)
    return word.strip()

def _split_punct(word):
    core, punct = _TRAIL_PUNCT.match(word).groups()
    return core, punct

def clean_response(words):
    """Turn raw reply words (which may contain tags, multi-word phrase
    tokens, and stray punctuation) into a polished sentence string:
      - tags stripped
      - first token capitalized
      - greeting as first token -> comma; otherwise -> period
      - tokens after . ! ? are capitalized (new sentences)
      - last token ends with a sentence-ending mark
      - punctuation glued to its token (no "word ." bugs)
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
            tokens[-1][1] += punct   # punctuation-only token attaches to previous
    if not tokens:
        return ""

    # 3. first token always capitalized (only the very first character)
    tokens[0][0] = tokens[0][0][:1].upper() + tokens[0][0][1:]

    # 4. first-to-second connector: greeting -> comma; otherwise -> period
    if len(tokens) >= 2 and not tokens[0][1]:
        tokens[0][1] = "," if tokens[0][0].lower() in _GREETING_SURFACE else "."

    # 5. capitalize every token that follows sentence-ending punctuation
    for i in range(1, len(tokens)):
        prev = tokens[i - 1][1]
        if prev and prev[-1] in ".!?":
            tokens[i][0] = tokens[i][0][:1].upper() + tokens[i][0][1:]

    # 6. last token must end with a sentence-ending mark
    last = tokens[-1][1]
    if not last or last[-1] not in ".!?":
        tokens[-1][1] = last.rstrip(".,;:") + "."

    # 7. assemble: punctuation stays glued to its token, no space before it
    return " ".join(core + punct for core, punct in tokens)


# --- Synthesizer ---
class Synth:
    def __init__(self):
        self.name = "synthetizer"

    def compute(self, history, latest_user_tokens):
        """`history` is the full inner-language transcript (kept so the
        model always sees complete context even though today only the
        latest user message drives the response)."""
        answered = set()
        response_words = []
        for token in latest_user_tokens:
            if token.startswith("<") and token.endswith(">"):
                name = token[1:-1]
                if name in CLASSIFICATIONS and name not in answered:
                    answered.add(name)
                    response_words.append(choice(CLASSIFICATIONS[name]))

        if answered:
            analysis = (
                f"Detected intents: {', '.join(sorted(answered))}. "
                f"Responding once per intent."
            )
        else:
            analysis = "No known intents detected; emitting fallback."
            response_words = [FALLBACK_RESPONSE]

        return analysis, response_words


# --- SAI system ---
class SAI:
    def __init__(self, mode):
        self.mode = mode
        set_mode(mode)
        self.version = "0.4"
        self.synth = Synth()
        self.history = []           # inner-language transcript (full context)
        self.response = ""          # full tagged assistant final message
        self.analysis_message = ""  # full tagged assistant analysis message (hidden)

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
        analysis, words = self.synth.compute(self.history, latest)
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

        # Persist the reply back into inner language for future context.
        self.history.append({
            "role": "assistant",
            "tokens": [clean_token(w) for w in words],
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