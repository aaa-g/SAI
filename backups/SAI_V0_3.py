# SAI: Symbolic Artificial Intelligence
# version = "0.3"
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
# Dict form: tag name -> surface forms.
# The key becomes the inner-language tag, e.g. "<GREETING>".
CLASSIFICATIONS = {
    "GREETING":   ["hi", "hello", "greetings", "salutations"],
    "FAREWELL":   ["bye", "goodbye", "farewell", "sayonara"],
    "WELL_BEING": ["how are you", "what's up", "hru"],
}

# Flat set of greeting words (used by the grammar cleaner).
GREETING_WORDS = {w.lower() for w in CLASSIFICATIONS["GREETING"]}


# --- Inner language (clean tokens) ---
# Phrases matched longest-first so "how are you" wins over a lone "how".
_PHRASES = sorted(
    [(p, name) for name, forms in CLASSIFICATIONS.items() for p in forms],
    key=lambda x: -len(x[0].split()),
)

def clean_token(token: str): # map a single raw word to its tag (or keep it)
    for name, forms in CLASSIFICATIONS.items():
        if token in forms:
            return f"<{name}>"
    return token

def to_inner(text: str): # raw user text -> list of inner tokens (tags + leftovers)
    text = text.strip().lower()
    for phrase, name in _PHRASES:
        text = re.sub(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", f" <{name}> ", text)
    return text.split()


# --- Grammar cleaner for outgoing replies ---
_TAG_FULL = re.compile(r"^<\|.*?\|>$|^<[^>]+>$")
_TAG_SUB  = re.compile(r"<\|.*?\|>|<[^>]+>")
_PUNCT_SPLIT = re.compile(r"^(.*?)([.!?,;:]+)?$")

def clean_response(words): # take raw reply words -> polished sentence
    # 1. strip special tags (<|...|> and <TAG>)
    raw = []
    for w in words:
        if not w:
            continue
        if _TAG_FULL.match(w):
            continue
        w = _TAG_SUB.sub("", w).strip()
        if w:
            raw.append(w)
    if not raw:
        return ""

    # 2. split trailing punctuation off each token so it can be attached cleanly
    toks = []  # each entry: [core, punct]
    for w in raw:
        core, punct = _PUNCT_SPLIT.match(w).groups()
        if core:
            toks.append([core, punct or ""])
        elif punct and toks:
            toks[-1][1] += punct
    if not toks:
        return ""

    # 3. first word always capitalized
    toks[0][0] = toks[0][0][:1].upper() + toks[0][0][1:]

    out = []
    for i, (core, punct) in enumerate(toks):
        if i == 0:
            out.append(core + punct)
            continue

        prev_core, prev_punct = toks[i - 1]
        if prev_punct and prev_punct[-1] in ".!?,;:":
            # previous token already carries punctuation -> just a space
            sep = " "
        else:
            # first -> second: greeting gets a comma, anything else gets a period
            if i - 1 == 0:
                prev_punct += "," if prev_core.lower() in GREETING_WORDS else "."
            toks[i - 1][1] = prev_punct
            out[-1] = prev_core + prev_punct
            sep = " "

        # sentences start capitalized (only after . ! ?)
        if prev_punct and prev_punct[-1] in ".!?":
            core = core[:1].upper() + core[1:]

        out.append(core + punct)

    # 4. final token must end with sentence punctuation
    if not toks[-1][1] or toks[-1][1][-1] not in ".!?":
        toks[-1][1] += "."
        out[-1] = toks[-1][0] + toks[-1][1]

    return " ".join(out)


# --- Synthesizer ---
class Synth:
    def __init__(self):
        self.name = "synthetizer"

    def compute(self, history, latest_user_tokens):
        # `history` is the full inner-language transcript (kept for future use).
        # For now the synthesizer only reacts to the latest user message.
        answered = set()
        response_words = []
        for token in latest_user_tokens:
            if token.startswith("<") and token.endswith(">"):
                name = token[1:-1]
                if name in CLASSIFICATIONS and name not in answered:
                    answered.add(name)
                    response_words.append(choice(CLASSIFICATIONS[name]))

        if answered:
            analysis = "matched " + ", ".join(sorted(answered))
        else:
            analysis = "no known intents"
        return analysis, response_words


# --- SAI system ---
class SAI:
    def __init__(self, mode):
        self.mode = mode
        set_mode(mode)
        self.version = "0.3"
        self.synth = Synth()
        self.history = []          # [{"role": "user"|"assistant", "tokens": [...]}]
        self.response = ""         # full assistant final message (with tags)
        self.analysis_message = "" # full assistant analysis message (hidden)

    def input(self, text: str):
        self.history.append({"role": "user", "tokens": to_inner(text)})
        self.compute_input()

    def compute_input(self):
        # Full transcript goes to the model; only the latest user msg is used.
        latest = next(
            (m["tokens"] for m in reversed(self.history) if m["role"] == "user"),
            [],
        )
        analysis, words = self.synth.compute(self.history, latest)
        cleaned = clean_response(words)  # grammar-polished final reply

        self.analysis_message = (
            f"<|start|>assistant<|channel|>analysis<|message|>{analysis}<|end|>"
        )
        self.response = (
            f"<|start|>assistant<|channel|>final<|message|>{cleaned}<|return|>"
        )

        # Store the assistant reply back into inner language for future context.
        self.history.append({
            "role": "assistant",
            "tokens": [clean_token(w) for w in words],
        })

    def read_response(self): # user-facing reply: content only, tags stripped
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
        response = sai.read_response()
        print(f"\nSAI: {response}")