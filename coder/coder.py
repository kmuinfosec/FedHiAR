"""Python interface of the FedHiAR entropy coder (fedhiar_coder.c, compiled with gcc on first use)."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC, LIB = HERE / "fedhiar_coder.c", HERE / "libfedhiar_coder.so"


def _load() -> ctypes.CDLL:
    if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(LIB), str(SRC), "-lm"], check=True)
    lib = ctypes.CDLL(str(LIB))
    lib.coder_new.restype = ctypes.c_void_p
    lib.coder_new.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.coder_message.restype = ctypes.c_int64
    lib.coder_message.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)]
    lib.coder_chosen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.coder_check.restype = ctypes.c_int64
    lib.coder_check.argtypes = [ctypes.c_void_p]
    lib.coder_free.argtypes = [ctypes.c_void_p]
    return lib


class Coder:
    """Encoder and decoder of all clients. message() codes one message, decodes it again and returns its size in bits."""

    def __init__(self, num_clients: int, layer_sizes: list[int], l_max: int = 8, frac_bits: int = 8):
        self.lib = _load()
        self.l_max = l_max
        self.sizes = np.ascontiguousarray(layer_sizes, dtype=np.int32)
        self.h = self.lib.coder_new(num_clients, len(layer_sizes), self.sizes.ctypes.data, l_max, frac_bits)
        if not self.h:
            raise ValueError("l_max must be between 0 and 15")
        self.mismatches = 0

    def message(self, cid: int, symbols: np.ndarray) -> int:
        """symbols: uint8 array (0 = zero, 1 = +, 2 = -) of all layers, concatenated in layer order."""
        s = np.ascontiguousarray(symbols, dtype=np.uint8)
        bits = ctypes.c_int64()
        bad = self.lib.coder_message(self.h, cid, s.ctypes.data, ctypes.byref(bits))
        if bad < 0:
            raise RuntimeError(f"coder error {bad}")
        self.mismatches += bad
        return int(bits.value)

    def chosen_depths(self) -> list[int]:
        out = np.zeros(self.l_max + 1, dtype=np.int64)
        self.lib.coder_chosen(self.h, out.ctypes.data)
        return out.tolist()

    def check(self) -> int:
        """Decoding mismatches so far plus the depths whose encoder and decoder counts differ (0 = lossless)."""
        return self.mismatches + int(self.lib.coder_check(self.h))

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.coder_free(self.h)
            self.h = None
