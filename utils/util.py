"""Paths, hashing, JSON and logging shared by every script."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

# utils/util.py -> the repository root is two levels up
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "output"


def sha256_file(path: Path, chunk: int = 1 << 23) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    """Atomic write: readers see the old file or the new one, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return time.time() - self.t0


def log(msg: str, timer: Timer | None = None) -> None:
    prefix = f"[{timer():8.1f}s] " if timer else ""
    print(prefix + msg, flush=True)


ALL_DATASETS = ("edge-iiotset", "ton-iot-v2", "ciciot2023")
# client-partition scenario -> Dirichlet concentration (None = IID)
SCENARIOS = {"iid": None, "dir0.5": 0.5, "dir0.1": 0.1}
