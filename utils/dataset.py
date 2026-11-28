"""Load the frozen Train / Test split and the client partitions, verifying them on the way in.

Every experiment reads its data through these two functions, so a run can only start if
  * every array file matches the checksum written when it was created,
  * the partition was built on exactly this y_train (fingerprint),
  * the client files cover the Train set exactly once, and each client's X and y equal the
    Train rows its idx points to.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from utils import PROCESSED_DIR, SCENARIOS, read_json, sha256_array, sha256_file

SPLITS = ("train", "test")
DEFAULT_NUM_CLIENTS = 20


def partition_dir(dataset: str, scenario: str, num_clients: int = DEFAULT_NUM_CLIENTS) -> Path:
    """data/processed/<dataset>/train/c<N>/<scenario>"""
    return PROCESSED_DIR / dataset / "train" / f"c{num_clients}" / scenario


class DataIntegrityError(RuntimeError):
    pass


def load_processed(dataset: str, verify: bool = True) -> dict:
    d = PROCESSED_DIR / dataset
    meta_path = d / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found; run utils/preprocess.py first")
    meta = read_json(meta_path)
    out = {"meta": meta, "dir": d}
    for s in SPLITS:
        for kind in ("X", "y", "rows"):
            f = d / f"{kind}_{s}.npy"
            if verify and sha256_file(f) != meta["files_sha256"][f.name]:
                raise DataIntegrityError(f"{f} does not match its checksum in meta.json")
            out[f"{kind}_{s}"] = np.load(f)
    if verify and sha256_array(out["y_train"]) != meta["fingerprints"]["y_train"]:
        raise DataIntegrityError("y_train fingerprint mismatch")
    return out


def load_partition(dataset: str, scenario: str, data: dict | None = None,
                   verify: bool = True, num_clients: int = DEFAULT_NUM_CLIENTS) -> dict:
    """Returns {'manifest', 'idx': [np.ndarray per client], 'sizes'}."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}; choose from {list(SCENARIOS)}")
    data = data or load_processed(dataset, verify=verify)
    d = partition_dir(dataset, scenario, num_clients)
    mpath = d / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"{mpath} not found; run utils/make_partitions.py first "
                                f"(--num-clients {num_clients})")
    man = read_json(mpath)
    if man["num_clients"] != num_clients:
        raise DataIntegrityError(f"{d} holds {man['num_clients']} clients, expected {num_clients}")
    if man["y_train_fingerprint"] != data["meta"]["fingerprints"]["y_train"]:
        raise DataIntegrityError(
            f"partition {d} was built on a different Train split; rebuild it with --force")
    idx = []
    for c in range(man["num_clients"]):
        f = d / f"client_{c:03d}.npz"
        if verify and sha256_file(f) != man["files_sha256"][f.name]:
            raise DataIntegrityError(f"{f} does not match its checksum")
        z = np.load(f)
        i = z["idx"]
        if verify:
            if not np.array_equal(z["y"], data["y_train"][i]):
                raise DataIntegrityError(f"{f}: labels differ from y_train[idx]")
            if not np.array_equal(z["X"], data["X_train"][i]):
                raise DataIntegrityError(f"{f}: features differ from X_train[idx]")
        idx.append(i)
    if verify:
        flat = np.concatenate(idx)
        if len(flat) != len(data["y_train"]) or \
                not np.array_equal(np.sort(flat), np.arange(len(data["y_train"]))):
            raise DataIntegrityError(f"{d}: clients do not cover the Train set exactly once")
    return {"manifest": man, "idx": idx, "sizes": np.array([len(i) for i in idx])}
