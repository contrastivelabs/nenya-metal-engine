# The engine session: a thin Python front end over the compiled engine library (ctypes over engine.mm's C API).
#
# The library is prebuilt inside the wheel (nenya_mac/lib/), so users need no Xcode tools; the Metal kernels sit
# next to it and are compiled at load for the model's dimensions. build_wheel.sh builds both from the engine sources
# in engine/.

import ctypes
import os
import sys

_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
LIB_NAME = "libnenya_engine.dylib"       # the compiled engine (engine.mm)
KERNELS_NAME = "kernels.metal"           # the kernel source, compiled at load for the model's dimensions

_NO_LIBRARY = ("the Metal engine library is missing: {} and {} belong in {}. This is a source checkout: build the "
               "wheel with ./build_wheel.sh and install it (README.md, \"Build from source\")")

HEAD_NONE, HEAD_SAMPLE, HEAD_LOGITS = 0, 1, 2
MAX_STOP = 8                             # stop ids checked on the GPU
PREFILL_MIN = int(os.environ.get("NENYA_PREFILL_MIN", "6"))   # prompts this long or longer run batched


def library_path():
    return os.path.join(_LIB_DIR, LIB_NAME)


def kernels_path():
    return os.path.join(_LIB_DIR, KERNELS_NAME)


_LIB = None


def _load_library():
    global _LIB
    if _LIB is not None:
        return _LIB
    path = library_path()
    if not os.path.exists(path):
        return None
    lib = ctypes.CDLL(path)
    P, I, F, U = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint
    IP = ctypes.POINTER(I)
    lib.oe_metal_available.restype = I
    lib.oe_metal_available.argtypes = []
    lib.oe_create.restype = P
    lib.oe_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, I, I, ctypes.c_char_p, I]
    lib.oe_destroy.argtypes = [P]
    lib.oe_reset.argtypes = [P]
    lib.oe_append.restype = I
    lib.oe_append.argtypes = [P, IP, I, I]
    lib.oe_sampling.restype = I
    lib.oe_sampling.argtypes = [P, F, I, F, F, U]
    lib.oe_set_stop.restype = I
    lib.oe_set_stop.argtypes = [P, IP, I]
    lib.oe_run.restype = I
    lib.oe_run.argtypes = [P, I, I, I]
    lib.oe_head.restype = I
    lib.oe_head.argtypes = [P, I]
    lib.oe_prefill.restype = I
    lib.oe_prefill.argtypes = [P, I, I]
    lib.oe_prefill_supported.restype = I
    lib.oe_prefill_supported.argtypes = [P]
    for f in ("oe_pos", "oe_vocab", "oe_vocab_text"):
        getattr(lib, f).restype = I
        getattr(lib, f).argtypes = [P]
    lib.oe_read_tokens.argtypes = [P, IP, I, I]
    lib.oe_read_logits.argtypes = [P, ctypes.POINTER(F)]
    lib.oe_error.restype = ctypes.c_char_p
    lib.oe_error.argtypes = [P]
    _LIB = lib
    return lib


def available():
    """True when the engine library exists and loads on this Mac and a Metal device exists."""
    if sys.platform != "darwin":
        return False
    try:
        lib = _load_library()
        return lib is not None and os.path.exists(kernels_path()) and bool(lib.oe_metal_available())
    except OSError:
        return False


def _ints(xs):
    return (ctypes.c_int * len(xs))(*[int(x) for x in xs])


class Engine:
    """One decoding session: the MLA latent cache, the GDN-2 and Engram state, the token sequence.

    Contract (nenya/mac.py relies on exactly this; ENGINE_API_VERSION 3):
        Engine(weights: str, max_ctx: int = 16384)
        reset()                                   forget the sequence
        append(token_ids: list[int])              feed tokens (prefill); the state advances
        logits() -> numpy.ndarray [vocab] fp32    next-token logits after the last token fed (padding rows -inf)
        generate(prompt, max_new, temperature=0.0, top_k=0, seed=0, stop=None, top_p=1.0, min_p=0.0) -> list[int]
                                                  the continuation only (prompt is appended first; may be empty
                                                  to continue the sequence). temperature 0 = greedy; > 0 exact
                                                  sampling from softmax(logits / T) after top-k (0 = off; logits
                                                  tied with the k-th stay in), top-p (1 = off) and min-p (0 = off),
                                                  transformers' order. seed: same seed + same sequence = same
                                                  tokens. stops after any id in `stop` (<= 8 ids, checked on the
                                                  GPU; the stop id is included). Never emits an id >= 100,278 (the
                                                  padding rows). The generated tokens join the sequence.
        pos -> int                                tokens in the sequence so far
    """

    def __init__(self, weights, max_ctx=16384):
        lib = _load_library()
        if lib is None:
            raise RuntimeError(_NO_LIBRARY.format(LIB_NAME, KERNELS_NAME, _LIB_DIR))
        if not os.path.exists(weights):
            raise FileNotFoundError(f"engine weight file not found: {weights}")
        self.lib, self.weights, self.max_ctx = lib, weights, int(max_ctx)
        err = ctypes.create_string_buffer(4096)
        self.h = lib.oe_create(weights.encode(), kernels_path().encode(), self.max_ctx, 0, err, 4096)
        if not self.h:
            raise RuntimeError(f"engine: {err.value.decode()}")
        self.vocab = lib.oe_vocab(self.h)
        self.vocab_text = lib.oe_vocab_text(self.h)
        self.prefill_ok = bool(lib.oe_prefill_supported(self.h))   # batched prompt processing
        self._n = 0                 # tokens in the sequence (processed + pending)
        self._logits = None

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.oe_destroy(self.h)
            self.h = None

    def reset(self):
        self.lib.oe_reset(self.h)
        self._n = 0
        self._logits = None

    def append(self, token_ids):
        token_ids = [int(t) for t in token_ids]
        if not token_ids:
            return
        if self._n + len(token_ids) > self.max_ctx:
            raise RuntimeError(f"context overflow: {self._n} + {len(token_ids)} tokens > max_ctx {self.max_ctx}")
        self._check(self.lib.oe_append(self.h, _ints(token_ids), len(token_ids), self._n))
        self._n += len(token_ids)
        self._process_pending()

    def logits(self):
        import numpy as np
        if self._n == 0:
            raise RuntimeError("logits() needs at least one token in the sequence")
        self._process_pending()
        if self._logits is None:
            self._check(self.lib.oe_head(self.h, HEAD_LOGITS))
            out = np.empty(self.vocab, dtype=np.float32)
            self.lib.oe_read_logits(self.h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            out[self.vocab_text:] = -np.inf
            self._logits = out
        return self._logits.copy()

    def generate(self, prompt, max_new, temperature=0.0, top_k=0, seed=0, stop=None, top_p=1.0, min_p=0.0):
        if prompt:
            self.append(prompt)
        if self._n == 0:
            raise RuntimeError("generate() needs a prompt or a sequence to continue")
        if max_new <= 0:
            return []
        if self._n + max_new > self.max_ctx:
            raise RuntimeError(f"context overflow: {self._n} + {max_new} tokens > max_ctx {self.max_ctx}")
        stop = [int(s) for s in (stop or [])]
        if len(stop) > MAX_STOP:
            raise ValueError(f"at most {MAX_STOP} stop ids")
        self._process_pending()
        self.lib.oe_sampling(self.h, float(temperature), int(top_k or 0), float(1.0 if top_p is None else top_p),
                             float(min_p or 0.0), int(seed) & 0xFFFFFFFF)
        self.lib.oe_set_stop(self.h, _ints(stop), len(stop))
        start = self._n
        self._check(self.lib.oe_append(self.h, _ints([]), 0, start))
        self._check(self.lib.oe_head(self.h, HEAD_SAMPLE))       # the first new token from the current state
        if max_new > 1:
            self._check(self.lib.oe_run(self.h, max_new - 1, HEAD_SAMPLE, 8))
        n_gen = self.lib.oe_pos(self.h) - start + 1
        buf = (ctypes.c_int * n_gen)()
        self.lib.oe_read_tokens(self.h, buf, start, n_gen)
        out = list(buf)
        self._n = start + n_gen                                   # the last new token is pending (not yet run)
        self.lib.oe_append(self.h, _ints(out), len(out), start)
        self.lib.oe_set_stop(self.h, _ints([]), 0)                # clears the stopped flag
        self._logits = None
        return out

    @property
    def pos(self):
        return self._n

    def _process_pending(self):
        pending = self._n - self.lib.oe_pos(self.h)
        if pending > 0:
            if self.prefill_ok and pending >= PREFILL_MIN:     # batched: every layer over chunks of the prompt
                self._check(self.lib.oe_prefill(self.h, pending, 0))
            else:
                self._check(self.lib.oe_run(self.h, pending, HEAD_NONE, 64))
            self._logits = None

    def _check(self, r):
        if r < 0:
            raise RuntimeError(f"engine: {self.lib.oe_error(self.h).decode()}")
        return r
