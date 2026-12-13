"""Forward pass. Activations are integers in units of 2**-20."""
import ast
import math
import random
import operator
from functools import lru_cache
from pathlib import Path


def _dot(a, b):
    return sum(map(operator.mul, a, b))


sumprod = getattr(math, "sumprod", _dot)

ROOT = Path(__file__).with_name("weights")
ONE = 1 << 20
WIDTH = 576
HEAD = 64
LIMIT = 8192


def rows(name):
    files = sorted(ROOT.glob(name + "_[0-9][0-9][0-9].py"))
    if not files:
        raise FileNotFoundError(f"Missing weights for {name} in {ROOT}")
    for path in files:
        yield from ast.literal_eval(path.read_text("ascii").split("ROWS = ", 1)[1])


def matrix(name, height, width):
    result = [(scale, memoryview(bytes.fromhex(data)).cast("b")) for scale, data in rows(name)]
    if len(result) != height or any(len(row) != width for _, row in result):
        raise ValueError(f"Invalid shape for {name}")
    return result


def linear(weights, x):
    return [(sumprod(row, x) * scale) >> 40 for scale, row in weights]


def norm(x, gains):
    rms = math.isqrt(sumprod(x, x) // WIDTH + ONE**2 // 100000)
    return [(v * g) // (rms << 10) for v, g in zip(x, gains)]


def exp_negative(x):
    """exp(x / ONE) in Q40 for nonpositive x, by repeated squaring."""
    if x <= -28 * ONE:
        return 0
    value = (1 << 40) + (x << 2)
    for _ in range(18):
        value = value * value >> 40
    return value


def silu(x):
    decay = exp_negative(-abs(x))
    return x * ((1 << 40) if x >= 0 else decay) // ((1 << 40) + decay)


@lru_cache(maxsize=8192)
def rotation(position):
    """RoPE frequencies 100000**(-i/32) using integer roots and Taylor series."""
    unit = 1 << 64
    ratio = unit // 100000
    for _ in range(5):
        ratio = math.isqrt(ratio * unit)
    angle = position * unit
    result = []
    for _ in range(32):
        x = angle % 115904311329233965478  # 2*pi in Q64
        sine, cosine, term = 0, unit, unit
        for n in range(1, 49):
            term = term * x // (unit * n)
            if n % 4 >= 2:
                term = -term
            if n % 2:
                sine += term
            else:
                cosine += term
            term = abs(term)
        result.append((cosine >> 34, sine >> 34))
        angle = angle * ratio // unit
    return result


def heads(vector, position=None):
    for offset in range(0, len(vector), HEAD):
        head = vector[offset:offset + HEAD]
        if position is not None:
            for i, (c, s) in enumerate(rotation(position)):
                a, b = head[i], head[i + 32]
                head[i] = (a*c - b*s) >> 30
                head[i+32] = (a*s + b*c) >> 30
        yield head


def attend(query, cache, group):
    scores = [sumprod(query, k[group]) // (8 * ONE) for k, _ in cache]
    peak = max(scores)
    probs = [exp_negative(v - peak) for v in scores]
    total = sum(probs)
    return [sumprod(probs, column) // total
            for column in zip(*(v[group] for _, v in cache))]


class Layer:
    def __init__(self, index):
        prefix = f"layers_{index}_"
        self.before = next(rows(prefix + "input_layernorm"))
        self.after = next(rows(prefix + "post_attention_layernorm"))
        for name, size in (("q", WIDTH), ("k", 192), ("v", 192), ("o", WIDTH)):
            setattr(self, name, matrix(prefix + "self_attn_" + name + "_proj", size, WIDTH))
        self.gate = matrix(prefix + "mlp_gate_proj", 1536, WIDTH)
        self.up = matrix(prefix + "mlp_up_proj", 1536, WIDTH)
        self.down = matrix(prefix + "mlp_down_proj", WIDTH, 1536)

    def forward(self, x, cache):
        pos = len(cache)
        h = norm(x, self.before)
        queries = heads(linear(self.q, h), pos)
        cache.append((list(heads(linear(self.k, h), pos)), list(heads(linear(self.v, h)))))
        mixed = []
        for i, q in enumerate(queries):
            mixed.extend(attend(q, cache, i // 3))
        x = [a+b for a, b in zip(x, linear(self.o, mixed))]
        h = norm(x, self.after)
        product = [silu(a)*b >> 20 for a, b in zip(linear(self.gate, h), linear(self.up, h))]
        return [a+b for a, b in zip(x, linear(self.down, product))]


def continues_loop(generated, token):
    """Catch exact cycles in the current reply before a third long pass."""
    n = len(generated)
    for period in range(1, min(n // 2, 128) + 1):
        if generated[-period] != token:
            continue
        span = max(2 * period, 6)
        if n >= span and generated[-span:-period] == generated[-span+period:]:
            return True
    return False


class Model:
    def __init__(self, progress=lambda message: None):
        progress("Reading embed_tokens_*.py")
        self.embeddings = matrix("embed_tokens", 49152, WIDTH)
        self.layers = []
        for i in range(30):
            if i % 5 == 0:
                progress(f"Loading layers {i+1}–{i+5} of 30 from layers_{i}_*.py onward")
            self.layers.append(Layer(i))
        self.final = next(rows("norm"))
        progress("Reading lm_head_*.py")
        self.output = matrix("lm_head", 49152, WIDTH)
        self.reset()

    def reset(self):
        self.cache = [[] for _ in self.layers]
        self.prefix = []
        self.hidden = None

    def step(self, token, trace=None):
        scale, row = self.embeddings[token]
        x = [v * scale >> 20 for v in row]
        for i, layer in enumerate(self.layers):
            x = layer.forward(x, self.cache[i])
            if trace:
                trace(len(self.prefix), i, tuple(x))
        self.hidden = norm(x, self.final)
        self.prefix.append(token)

    def scores(self):
        return linear(self.output, self.hidden)

    def best_token(self):
        scores = self.scores()
        return max(range(len(scores)), key=scores.__getitem__)

    def advance_greedy(self, token, trace):
        self.step(token, trace)
        return self.best_token()

    def generate(self, prompt, count, mode="deterministic", trace=None, progress=None):
        if not prompt or count < 1 or len(prompt) + count > LIMIT:
            raise ValueError("Need a prompt and positive token budget within 8192 tokens")
        if mode not in ("random", "deterministic"):
            raise ValueError("Invalid generation mode")
        if trace or prompt[:len(self.prefix)] != self.prefix:
            self.reset()
        try:
            for token in prompt[len(self.prefix):]:
                self.step(token, trace)
                if progress and len(self.prefix) % 16 == 0:
                    progress(f"Processed {len(self.prefix)} of {len(prompt)} prompt tokens")
            if progress:
                progress(f"Decoding up to {count} new tokens")
            generated = []
            for i in range(count):
                if mode == "random":
                    if i:
                        self.step(token, trace)
                    scores = self.scores()
                    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:20]
                    token = random.choices(top, [exp_negative(scores[t]-scores[top[0]]) for t in top])[0]
                else:
                    token = self.advance_greedy(token, trace) if i else self.best_token()
                if token in (0, 1, 2) or continues_loop(generated, token):
                    break
                generated.append(token)
                yield token
        except BaseException:
            self.reset()
            raise
