"""Position code for sparse vectors (Ozfatura et al., TCS, Sec. II-E).

The d-dimensional vector is split into consecutive blocks of B = 1/phi entries.
The stream lists the blocks in order; inside a block every non-zero entry is
written as '1' followed by its position in the block (ceil(log2 B) bits), and
the block is closed by a single '0'. Hence

    bits = n_nonzero * (1 + ceil(log2 B)) + n_blocks,   n_blocks = ceil(d / B)

which is "log2(1/phi) + 2 bits per non-zero on average" in the paper. With
phi = 1e-2 and 32-bit values this gives the 0.41 bits/parameter the TCS paper
reports for top-K, and 0.363 for TCS.

`position_bits` is what the algorithms charge; `encode`/`decode` exist so that
the count can be checked against an actual bit stream.
"""

from __future__ import annotations

import math

import numpy as np


def block_size(phi: float) -> int:
    return max(1, int(round(1.0 / phi)))


def position_bits(n_nonzero: int, d: int, phi: float) -> int:
    B = block_size(phi)
    return n_nonzero * (1 + math.ceil(math.log2(B))) + math.ceil(d / B)


def encode(positions: np.ndarray, d: int, phi: float) -> str:
    B = block_size(phi)
    w = math.ceil(math.log2(B))
    pos = np.sort(np.asarray(positions, dtype=np.int64))
    out, j = [], 0
    for blk in range(math.ceil(d / B)):
        while j < len(pos) and pos[j] // B == blk:
            out.append("1" + format(int(pos[j] % B), f"0{w}b"))
            j += 1
        out.append("0")
    return "".join(out)


def decode(bits: str, d: int, phi: float) -> np.ndarray:
    B = block_size(phi)
    w = math.ceil(math.log2(B))
    pos, blk, i = [], 0, 0
    while i < len(bits):
        if bits[i] == "1":
            pos.append(blk * B + int(bits[i + 1:i + 1 + w], 2))
            i += 1 + w
        else:
            blk += 1
            i += 1
    return np.array(pos, dtype=np.int64)
