"""Lazy offline neural text generation for SAI."""
import codecs
import subprocess
from .model import Model, LIMIT
from .tokenizer import Tokenizer


class Runner:
    def __init__(self, backend="auto", progress=None):
        if backend not in ("auto", "c", "python"):
            raise ValueError("Unknown inference backend")
        self.backend = backend
        self.progress = progress or (lambda message: None)
        self.tokenizer = self.model = None

    def load(self):
        if self.model is not None:
            return
        self.progress("Reading vocabulary and BPE merges from weights/*.py")
        self.tokenizer = Tokenizer()
        if self.backend != "python":
            try:
                from .native import NativeModel
                self.progress("Initializing C inference")
                self.model = NativeModel(self.progress)
                self.backend = "c"
                return
            except (ImportError, OSError, subprocess.CalledProcessError) as exc:
                if self.backend == "c":
                    raise
                self.progress(f"C unavailable ({exc}). Switching to Python.")
        self.backend = "python"
        self.model = Model(self.progress)

    def reply(self, messages, count=48, mode="deterministic", emit=None, trace=None):
        self.load()
        prompt = self.tokenizer.chat(messages)
        keep = int(bool(messages) and messages[0][0] == "system")
        while len(prompt) + count > LIMIT and len(messages) > 2 + keep:
            messages = messages[:keep] + messages[keep+2:]
            prompt = self.tokenizer.chat(messages)
        if len(prompt) + count > LIMIT:
            raise ValueError("Message and reply exceed the 8192-token context")
        self.progress(f"Processing {len(prompt)} prompt tokens with {self.backend.upper()} ({mode})")
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        chunks = []
        for token in self.model.generate(prompt, count, mode, trace, self.progress):
            chunk = decoder.decode(self.tokenizer.bytes[token])
            chunks.append(chunk)
            if emit:
                emit(chunk)
        tail = decoder.decode(b"", final=True)
        if emit and tail:
            emit(tail)
        return "".join(chunks) + tail
