"""Lazy offline neural text generation for SAI."""
import codecs
from hashlib import sha256
import json
import subprocess
from time import perf_counter
from ..compute import BenchmarkRun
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

    def benchmark(self):
        """Measure prefill and steady-state decoding with a fixed prompt."""
        self.load()
        prompt = self.tokenizer.chat([
            ("user", "Write a long story about a lighthouse keeper during a storm.")
        ])
        self.model.reset()
        try:
            self.progress(f"Processing the {len(prompt)}-token benchmark prompt.")
            start = perf_counter()
            for token in prompt:
                self.model.step(token)
            prefill = perf_counter() - start
            self.progress("Measuring up to 32 generated tokens.")
            first = last = None
            generated = []
            for token in self.model.generate(prompt, 32, "deterministic"):
                last = perf_counter()
                if first is None:
                    first = last
                generated.append(token)
            count = len(generated)
            rate = (count - 1) / (last - first) if count > 1 and last > first else None
            input_digest = sha256(json.dumps(prompt).encode("ascii")).hexdigest()
            output_digest = sha256(json.dumps(generated).encode("ascii")).hexdigest()
            return BenchmarkRun(self.backend, len(prompt), prefill, count, rate,
                                input_digest, output_digest)
        finally:
            self.model.reset()
