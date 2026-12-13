"""Inner language tokenizer, math splitter, and context-aware token resolver."""

import re

from .lexicon import CONTEXTUAL_LEXICON, INPUT_CLASSES, INPUT_PHRASES

MATH_OPERATORS = frozenset({"+", "-", "*", "/", "%", "^", "(", ")"})
_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_MATH_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?|[+\-*/%^()])")
_EDGE_PUNCT_RE = re.compile(r"^[,;!?]+|[,;!?]+$")


def is_number_token(tok):
    return bool(_NUMBER_RE.match(tok))


def is_math_operator(tok):
    return tok in MATH_OPERATORS


def is_math_token(tok):
    return is_number_token(tok) or is_math_operator(tok)


def is_tag(tok):
    return tok.startswith("<") and tok.endswith(">")


def tag_name(tok):
    return tok[1:-1] if is_tag(tok) else None


def last_assistant_intents(history):
    """Return response tags of the most recent assistant turn, newest first."""
    for message in reversed(history):
        if message["role"] == "assistant":
            return [
                tok[1:-1]
                for tok in reversed(message["tokens"])
                if is_tag(tok)
            ]
    return []


def resolve_context(surface, context_intents):
    """Resolve a context-dependent surface token against recent assistant intents."""
    mapping = CONTEXTUAL_LEXICON[surface]
    for intent in context_intents:
        key = f"after:{intent}"
        if key in mapping:
            return mapping[key]
    return mapping["default"]


def clean_token(token):
    """Map a single context-free token to its inner tag if known."""
    lower = token.strip().lower()
    for name, forms in INPUT_CLASSES.items():
        if lower in (f.lower() for f in forms):
            return f"<{name}>"
    return token


def _split_piece(piece):
    """Split a non-tag piece into ordered sub-tokens (separating math ops/nums)."""
    stripped = _EDGE_PUNCT_RE.sub("", piece)
    if stripped.endswith(".") and not stripped[:-1].endswith("."):
        stripped = stripped[:-1]
    if not stripped:
        return []

    if any(ch in MATH_OPERATORS for ch in stripped) and (
        any(ch.isdigit() for ch in stripped) or all(ch in MATH_OPERATORS for ch in stripped)
    ):
        return [p for p in _MATH_TOKEN_RE.split(stripped) if p]

    return [stripped]


def to_inner(text, history):
    """Convert raw text to context-aware, ordered inner tokens.

    Steps:
      1. Substitute context-free phrases longest-first.
      2. Split math expressions into ordered atomic tokens ('5+5' -> '5', '+', '5').
      3. Resolve context-dependent words through CONTEXTUAL_LEXICON using
         the last assistant turn as context.
    Order is preserved throughout.
    """
    working = text.strip().lower()
    for phrase, name in INPUT_PHRASES:
        working = re.sub(
            r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
            f" <{name}> ",
            working,
        )

    context = last_assistant_intents(history)
    out = []
    for raw_piece in working.split():
        if is_tag(raw_piece):
            out.append(raw_piece)
            continue
        for tok in _split_piece(raw_piece):
            if tok in CONTEXTUAL_LEXICON:
                out.append(f"<{resolve_context(tok, context)}>")
            else:
                out.append(tok)
    return out


def find_math_spans(tokens):
    """Locate contiguous arithmetic expression spans in an ordered token list.

    Returns a list of (start_idx, end_idx, expr_tokens) where end_idx is exclusive.
    """
    spans = []
    i = 0
    n = len(tokens)
    while i < n:
        if is_math_token(tokens[i]):
            start = i
            while i < n and is_math_token(tokens[i]):
                i += 1
            span = tokens[start:i]
            has_num = any(is_number_token(t) for t in span)
            has_op = any(t in {"+", "-", "*", "/", "%", "^"} for t in span)
            if has_num and has_op:
                spans.append((start, i, span))
        else:
            i += 1
    return spans
