"""Byte-level BPE. Chat delimiters are inserted only by the formatter."""
import re
import unicodedata
from functools import lru_cache

from .model import rows

PATTERN = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[a-z]+| ?#| ?[^a-z#\s]+|\s+(?!\S)|\s+")


def classify(ch):
    if 'a' <= ch <= 'z' or ch == "'" or ch.isspace():
        return ch
    return {"L": "x", "N": "#"}.get(unicodedata.category(ch)[0], "!")


def pieces(text):
    start = 0
    mask = "".join(map(classify, text))
    for digit in re.finditer("#", mask):
        for match in PATTERN.finditer(mask, start, digit.start()):
            yield text[match.start():match.end()]
        yield text[digit.start()]
        start = digit.end()
    for match in PATTERN.finditer(mask, start):
        yield text[match.start():match.end()]


class Tokenizer:
    def __init__(self):
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        extra = iter(range(256, 512))
        self.alphabet = [chr(i if i in visible else next(extra)) for i in range(256)]
        inverse = {c: i for i, c in enumerate(self.alphabet)}
        self.vocab = dict(rows("vocab"))
        self.ranks = {pair: i for i, pair in enumerate(rows("merges"))}
        self.special = dict(rows("special"))
        self.bytes = {i: bytes(inverse[c] for c in word) for word, i in self.vocab.items()}

    @lru_cache(maxsize=4096)
    def bpe(self, piece):
        symbols = [self.alphabet[b] for b in piece.encode("utf8")]
        while len(symbols) > 1:
            pairs = zip(symbols, symbols[1:])
            best = min(pairs, key=lambda pair: self.ranks.get(pair, 10**9))
            if best not in self.ranks:
                break
            merged = []
            i = 0
            while i < len(symbols):
                if i+1 < len(symbols) and (symbols[i], symbols[i+1]) == best:
                    merged.append(symbols[i] + symbols[i+1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return tuple(self.vocab[s] for s in symbols)

    def encode(self, text):
        return [t for piece in pieces(text) for t in self.bpe(piece)]

    def decode(self, tokens):
        return b"".join(self.bytes[t] for t in tokens).decode("utf8", "replace")

    def chat(self, messages, system=True):
        if system and messages and messages[0][0] != "system":
            messages = [("system", "You are a helpful AI assistant."),
                        *messages]
        result = []
        for role, content in messages:
            result.append(self.special["<|im_start|>"])
            result.extend(self.encode(role + "\n" + content))
            result.append(self.special["<|im_end|>"])
            result.extend(self.encode("\n"))
        return result + [1] + self.encode("assistant\n")
