"""Standard-library bridge to the native CPU kernels."""
import atexit
import ctypes as ct
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

from .model import ROOT, Model, rotation, WIDTH, LIMIT

I = ct.c_int64
Ptr = ct.POINTER(I)
Vector = I * WIDTH
SOURCE = Path(__file__).with_name("inference.c")
LIB_SUFFIX = ".dll" if os.name == "nt" else ".so"
LIB = SOURCE.with_name("_sai_" + sha256(SOURCE.read_bytes()).hexdigest()[:16] + LIB_SUFFIX)


def build():
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise OSError("GCC or Clang is needed to build the C backend")
    with tempfile.TemporaryDirectory(dir=SOURCE.parent) as folder:
        output = Path(folder) / LIB.name
        flags = ["-static-libgcc"] if os.name == "nt" else ["-fPIC"]
        subprocess.run([compiler, "-O3", "-std=c11", "-shared", *flags,
                        str(SOURCE), "-o", str(output)], check=True)
        try:
            output.replace(LIB)
        except PermissionError:
            if not LIB.is_file():
                raise


class Matrix(ct.Structure):
    _fields_ = [("scale", Ptr), ("data", ct.POINTER(ct.c_int8)),
                ("height", ct.c_int), ("width", ct.c_int)]


class Layer(ct.Structure):
    _fields_ = [(name, Matrix) for name in ("q", "k", "v", "o", "gate", "up", "down")]
    _fields_ += [("before", Vector), ("after", Vector)]


def library():
    if not LIB.exists():
        build()
    lib = ct.CDLL(str(LIB))
    lib.read_rows.argtypes = [ct.c_char_p, ct.POINTER(Matrix), ct.c_int]
    lib.embed.argtypes = [ct.POINTER(Matrix), ct.c_int, Ptr]
    lib.forward.argtypes = [ct.POINTER(Layer), Ptr, Ptr, ct.c_int, Ptr, ct.c_void_p]
    lib.step_all.argtypes = [
        ct.POINTER(Matrix), ct.POINTER(Layer), ct.c_int, Ptr,
        ct.POINTER(Ptr), ct.c_int, ct.c_int, Ptr, Ptr, ct.c_void_p,
    ]
    lib.step_and_best.argtypes = [
        ct.POINTER(Matrix), ct.POINTER(Layer), ct.c_int, Ptr,
        ct.POINTER(Matrix), ct.POINTER(Ptr), ct.c_int, ct.c_int,
        Ptr, Ptr, Ptr, ct.c_void_p,
    ]
    lib.normalize.argtypes = [Ptr, Ptr, Ptr]
    lib.project.argtypes = [ct.POINTER(Matrix), Ptr, Ptr]
    lib.best_token.argtypes = [ct.POINTER(Matrix), Ptr, Ptr, ct.c_void_p]
    lib.team_bytes.argtypes = []
    lib.team_bytes.restype = ct.c_size_t
    lib.init_team.argtypes = [ct.c_void_p, ct.c_int]
    lib.work.argtypes = [ct.c_void_p, ct.c_int]
    lib.stop_team.argtypes = [ct.c_void_p]
    lib.work.restype = lib.stop_team.restype = None
    return lib


class NativeModel(Model):
    def load(self, name, height=1, width=WIDTH):
        norm = height == 1
        matrix = Matrix(Vector() if norm else (I * height)(),
                        None if norm else (ct.c_int8 * (height * width))(), height, width)
        start = 0
        for path in sorted(ROOT.glob(name + "_[0-9][0-9][0-9].py")):
            start = self.lib.read_rows(path.read_bytes(), matrix, start)
            if start < 0:
                raise ValueError(f"Malformed weight file {path}")
        if start != height:
            raise ValueError(f"Expected {height} rows in {name}, got {start}")
        return Vector(*matrix.scale[:WIDTH]) if norm else matrix

    def __init__(self, progress=lambda message: None, helpers=None):
        self.lib = library()
        progress("Reading embed_tokens_*.py")
        self.embeddings = self.load("embed_tokens", 49152)
        self.layers = []
        for i in range(30):
            if i % 5 == 0:
                progress(f"Loading layers {i+1}–{i+5} of 30 from layers_{i}_*.py onward")
            p = f"layers_{i}_"
            self.layers.append(Layer(
                *(self.load(p+"self_attn_"+key+"_proj", n) for key, n in
                  (("q", WIDTH), ("k", 192), ("v", 192), ("o", WIDTH))),
                self.load(p+"mlp_gate_proj", 1536),
                self.load(p+"mlp_up_proj", 1536),
                self.load(p+"mlp_down_proj", WIDTH, 1536),
                self.load(p+"input_layernorm"),
                self.load(p+"post_attention_layernorm")))
        self.layers_array = (Layer * len(self.layers))(*self.layers)
        self.final = self.load("norm")
        progress("Reading lm_head_*.py")
        self.output = self.load("lm_head", 49152, WIDTH)
        self.score_buffer = (I * 49152)()

        cpu_count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        if helpers is None:
            # 10 workers (9 helpers) hits the sweet spot on 16+ thread CPUs
            target_workers = min(10, max(1, cpu_count // 2 if cpu_count >= 20 else cpu_count))
            self.helpers = max(0, target_workers - 1)
        else:
            self.helpers = min(15, max(0, helpers))

        self._team = None
        self._threads = []
        self._angles_cache = {}
        atexit.register(self.close)
        self.reset()

    def _ensure_team(self):
        if not self.helpers:
            return None
        if self._team is None:
            team = ct.create_string_buffer(self.lib.team_bytes())
            if not self.lib.init_team(team, self.helpers):
                raise ValueError("Invalid inference worker count")
            self._team = team
            self._threads = []
            for idx in range(self.helpers):
                t = threading.Thread(target=self.lib.work, args=(team, idx), daemon=True)
                t.start()
                self._threads.append(t)
        return self._team

    def close(self):
        if self._team is not None:
            self.lib.stop_team(self._team)
            for t in self._threads:
                t.join(timeout=0.5)
            self._threads = []
            self._team = None

    @contextmanager
    def workers(self):
        yield self._ensure_team()

    def reset(self):
        self.prefix = []
        self.hidden = Vector()
        self.cache = [(I * (384 * 64))() for _ in self.layers]
        self.cache_ptrs = (Ptr * len(self.layers))(*[ct.cast(c, Ptr) for c in self.cache])

    def _get_angles(self, pos):
        arr = self._angles_cache.get(pos)
        if arr is None:
            arr = (I * 64)(*(v for pair in rotation(pos) for v in pair))
            self._angles_cache[pos] = arr
        return arr

    def step(self, token, trace=None):
        self._step(token, trace, self._ensure_team())

    def _step(self, token, trace, team):
        pos = len(self.prefix)
        if not 0 <= token < 49152 or pos >= LIMIT:
            raise ValueError("Invalid token or position")
        angles = self._get_angles(pos)
        for i in range(len(self.layers)):
            if pos * 384 >= len(self.cache[i]):
                old = self.cache[i]
                self.cache[i] = (I * (2 * len(old)))()
                ct.memmove(self.cache[i], old, ct.sizeof(old))
                self.cache_ptrs[i] = ct.cast(self.cache[i], Ptr)

        if trace is None:
            rc = self.lib.step_all(
                self.embeddings, self.layers_array, len(self.layers),
                self.final, self.cache_ptrs, token, pos, angles, self.hidden, team,
            )
            if rc <= 0:
                raise OverflowError(f"Native fixed-point range exceeded (code {rc})")
            self.prefix.append(token)
            return

        x = Vector()
        self.lib.embed(self.embeddings, token, x)
        for i, layer in enumerate(self.layers):
            if not self.lib.forward(layer, x, self.cache[i], pos, angles, team):
                raise OverflowError(f"Native fixed-point range exceeded in layer {i}")
            trace(pos, i, tuple(x))
        if not self.lib.normalize(x, self.final, self.hidden):
            raise OverflowError("Native normalization range exceeded")
        self.prefix.append(token)

    def scores(self):
        out = self.score_buffer
        if not self.lib.project(self.output, self.hidden, out):
            raise OverflowError("Native projection range exceeded")
        return list(out)

    def best_token(self):
        return self._best_token(self._ensure_team())

    def advance_greedy(self, token, trace):
        team = self._ensure_team()
        if trace is not None:
            self._step(token, trace, team)
            return self._best_token(team)
        pos = len(self.prefix)
        if not 0 <= token < 49152 or pos >= LIMIT:
            raise ValueError("Invalid token or position")
        angles = self._get_angles(pos)
        for i in range(len(self.layers)):
            if pos * 384 >= len(self.cache[i]):
                old = self.cache[i]
                self.cache[i] = (I * (2 * len(old)))()
                ct.memmove(self.cache[i], old, ct.sizeof(old))
                self.cache_ptrs[i] = ct.cast(self.cache[i], Ptr)
        nxt = self.lib.step_and_best(
            self.embeddings, self.layers_array, len(self.layers),
            self.final, self.output, self.cache_ptrs, token, pos,
            angles, self.hidden, self.score_buffer, team,
        )
        if nxt < 0:
            raise OverflowError("Native fixed-point range exceeded")
        self.prefix.append(token)
        return nxt

    def _best_token(self, team):
        token = self.lib.best_token(self.output, self.hidden, self.score_buffer, team)
        if token < 0:
            raise OverflowError("Native projection range exceeded")
        return token
