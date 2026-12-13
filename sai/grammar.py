"""Grammar cleaner and surface-form assembler for SAI responses."""

import re

from .lexicon import GREETING_RESPONSES

_TAG_SPECIAL = re.compile(r"<\|.*?\|>")
_TAG_INNER = re.compile(r"<[^|<>]+>")
_TRAIL_PUNCT = re.compile(r"^(.*?)([.!?,;:]*)$")
_STANDALONE_I = re.compile(r"\bi\b")


def _strip_tags(word):
    return _TAG_INNER.sub("", _TAG_SPECIAL.sub("", word)).strip()


def _split_punct(word):
    return _TRAIL_PUNCT.match(word).groups()


def _cap_first(text):
    return (text[:1].upper() + text[1:]) if text else text


def _cap_english_i(text):
    return _STANDALONE_I.sub("I", text)


def _clean_prose(prose_words):
    raw = [w for w in (_strip_tags(w) for w in prose_words if w) if w]
    if not raw:
        return ""

    # 1. Split trailing punctuation into (core, punct) pairs
    tokens = []
    for word in raw:
        core, punct = _split_punct(word)
        if core:
            tokens.append([core, punct])
        elif punct and tokens:
            tokens[-1][1] += punct
    if not tokens:
        return ""

    # 2. Standalone English "I" is always capitalized
    for token in tokens:
        token[0] = _cap_english_i(token[0])

    # 3. First token is always capitalized
    tokens[0][0] = _cap_first(tokens[0][0])

    # 4. Connector punctuation + sentence capitalization
    for i in range(1, len(tokens)):
        prev_punct = tokens[i - 1][1]
        if not prev_punct or prev_punct[-1] not in ".,!?:":
            if i - 1 == 0 and tokens[0][0].lower() in GREETING_RESPONSES:
                tokens[i - 1][1] = (prev_punct or "") + ","
            else:
                tokens[i - 1][1] = (prev_punct or "") + "."
        if tokens[i - 1][1][-1] in ".!?":
            tokens[i][0] = _cap_first(tokens[i][0])

    # 5. Final token ends with a sentence-ending mark (or colon before code)
    last = tokens[-1][1]
    if not last or last[-1] not in ".!?:":
        tokens[-1][1] = last + "."

    # 6. Assemble with punctuation glued to its token
    return " ".join(core + punct for core, punct in tokens)


def clean_response(words):
    """Strip internal tags and apply grammar while preserving fenced code blocks and poetic multi-line blocks verbatim."""
    segments = []
    prose_buf = []

    def flush_prose():
        if prose_buf:
            cleaned = _clean_prose(prose_buf)
            if cleaned:
                segments.append(cleaned)
            prose_buf.clear()

    for item in words:
        if not item:
            continue
        stripped = item.strip()
        if stripped.startswith("```"):
            flush_prose()
            segments.append(stripped)
        elif "\n" in stripped:
            # Preserve intentional multi-line ASI cadence verbatim
            flush_prose()
            segments.append(_strip_tags(stripped))
        else:
            prose_buf.append(item)

    flush_prose()
    return "\n\n".join(segments)
