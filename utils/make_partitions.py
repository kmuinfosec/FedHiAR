#!/usr/bin/env python3
"""Split the TRAIN set of a processed dataset across clients, once, and save it.

Defaults: 20 clients; iid, dir0.5, dir0.1; seed 0; min size 10. For each scenario this writes
    data/processed/<dataset>/train/c<N>/<scenario>/client_000.npz ... client_<N-1>.npz
        X    float32  the client's samples (rows of X_train)
        y    int64    their labels
        idx  int64    their row numbers in X_train / y_train
    data/processed/<dataset>/train/c<N>/<scenario>/manifest.json
        parameters, per-client sizes and class counts, the checksum of every
        client file, and the fingerprint of y_train the partition was built on
and a summary in output/preprocess/<dataset>_partitions_c<N>.txt.

The Test split is never partitioned: it is the global test set held by the server.

Partition rules
---------------
iid     A random permutation of the train rows cut into N equal parts
        (sizes differ by at most one).
dirK    For every class k, client shares p_k ~ Dirichlet(K * 1_N) are drawn and
        the (shuffled) rows of class k are cut at the cumulative shares, so
        labels and client sizes are skewed together. The whole draw is repeated
        until every client holds at least --min-size rows; the number of draws
        is recorded.
Every scenario uses its own random generator seeded from --seed and the
scenario name, so adding or rebuilding one scenario never changes another.

The partitions are fixed for all experiments: experiment seeds change model
initialisation and batch order, never which client holds which row. Existing
partitions are never overwritten unless --force is given.

Usage
  python utils/make_partitions.py --dataset edge-iiotset
  python utils/make_partitions.py --dataset ton-iot-v2
  python utils/make_partitions.py --dataset edge-iiotset --num-clients 10
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from utils import (ALL_DATASETS, OUTPUT_DIR, PROCESSED_DIR, SCENARIOS, Timer,  # noqa: E402
                   log, read_json, sha256_array, sha256_file, write_json)
from utils.dataset import DEFAULT_NUM_CLIENTS, load_processed, partition_dir  # noqa: E402


def scenario_rng(seed: int, scenario: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(scenario.encode())])


def iid_partition(n: int, num_clients: int, rng) -> tuple[list[np.ndarray], int]:
    perm = rng.permutation(n)
    return [np.sort(p) for p in np.array_split(perm, num_clients)], 1


def dirichlet_partition(y: np.ndarray, num_clients: int, alpha: float, rng,
                        min_size: int, max_draws: int = 10_000):
    classes = np.unique(y)
    by_class = [np.where(y == k)[0] for k in classes]
    for draw in range(1, max_draws + 1):
        buckets: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
        for rows in by_class:
            rows = rows.copy()
            rng.shuffle(rows)
            p = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(p)[:-1] * len(rows)).astype(np.int64)
            for c, part in enumerate(np.split(rows, cuts)):
                if len(part):
                    buckets[c].append(part)
        sizes = [sum(len(b) for b in bs) for bs in buckets]
        if min(sizes) >= min_size:
            parts = [np.sort(np.concatenate(bs)) if bs else np.empty(0, np.int64)
                     for bs in buckets]
            return parts, draw
    raise RuntimeError(f"no partition with min size {min_size} after {max_draws} draws")


def stats(parts: list[np.ndarray], y: np.ndarray, n_classes: int) -> dict:
    sizes = np.array([len(p) for p in parts])
    cc = np.stack([np.bincount(y[p], minlength=n_classes) for p in parts])
    held = (cc > 0)
    return {
        "size_min": int(sizes.min()), "size_max": int(sizes.max()),
        "size_mean": float(sizes.mean()), "size_median": float(np.median(sizes)),
        "size_cv": float(sizes.std() / sizes.mean()),
        "classes_per_client_min": int(held.sum(1).min()),
        "classes_per_client_mean": float(held.sum(1).mean()),
        "classes_per_client_max": int(held.sum(1).max()),
        "empty_client_class_pairs_share": float(1 - held.mean()),
        "clients_holding_each_class": held.sum(0).tolist(),
    }


def build(dataset: str, scenario: str, num_clients: int, seed: int, min_size: int,
          force: bool, timer: Timer, lines: list[str]) -> None:
    data = load_processed(dataset, verify=True)
    y = data["y_train"]
    X = data["X_train"]
    n_classes = data["meta"]["n_classes"]
    out = partition_dir(dataset, scenario, num_clients)
    if (out / "manifest.json").exists() and not force:
        log(f"[keep] {out} exists (frozen); use --force to rebuild", timer)
        return

    alpha = SCENARIOS[scenario]
    rng = scenario_rng(seed, scenario)
    if alpha is None:
        parts, draws = iid_partition(len(y), num_clients, rng)
    else:
        parts, draws = dirichlet_partition(y, num_clients, alpha, rng, min_size)

    # exact cover of the train set, no row twice
    flat = np.concatenate(parts)
    assert len(flat) == len(y), "partition does not cover the train set"
    assert np.array_equal(np.sort(flat), np.arange(len(y))), "partition repeats or misses rows"

    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("client_*.npz"):
        old.unlink()
    files = {}
    for c, p in enumerate(parts):
        f = out / f"client_{c:03d}.npz"
        np.savez(f, X=X[p], y=y[p], idx=p.astype(np.int64))
        files[f.name] = sha256_file(f)

    st = stats(parts, y, n_classes)
    manifest = {
        "dataset": dataset, "scenario": scenario,
        "rule": "iid" if alpha is None else "per-class Dirichlet",
        "alpha": alpha, "num_clients": num_clients, "seed": seed,
        "min_size": min_size if alpha is not None else None, "draws": draws,
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "y_train_fingerprint": data["meta"]["fingerprints"]["y_train"],
        "sizes": [int(len(p)) for p in parts],
        "class_counts": [np.bincount(y[p], minlength=n_classes).tolist() for p in parts],
        "partition_fingerprint": sha256_array(np.concatenate(
            [np.array([len(p)], np.int64) for p in parts] + parts)),
        "stats": st,
        "files_sha256": files,
    }
    write_json(out / "manifest.json", manifest)
    log(f"[built] {dataset}/{scenario}: draws={draws} sizes {st['size_min']:,}-{st['size_max']:,} "
        f"classes/client {st['classes_per_client_min']}-{st['classes_per_client_max']}", timer)



def summarize(out: Path, names: list[str], lines: list[str]) -> None:
    m = read_json(out / "manifest.json")
    st = m["stats"]
    lines.append(f"{m['scenario']:<7} [built {m['created']}]  draws={m['draws']}  sizes "
                 f"min/median/mean/max = {st['size_min']:,}/{st['size_median']:,.0f}/"
                 f"{st['size_mean']:,.0f}/{st['size_max']:,}  CV={st['size_cv']:.2f}")
    lines.append(f"        classes per client min/mean/max = {st['classes_per_client_min']}/"
                 f"{st['classes_per_client_mean']:.1f}/{st['classes_per_client_max']}"
                 f"  empty (client, class) pairs = {100 * st['empty_client_class_pairs_share']:.1f}%")
    lines.append("        clients holding each class: " + ", ".join(
        f"{n}={k}" for n, k in zip(names, st["clients_holding_each_class"])))
    lines.append(f"        partition fingerprint: {m['partition_fingerprint']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=list(ALL_DATASETS))
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    p.add_argument("--num-clients", type=int, default=DEFAULT_NUM_CLIENTS)
    p.add_argument("--seed", type=int, default=0, help="partition seed (fixed for all experiments)")
    p.add_argument("--min-size", type=int, default=10, help="Dirichlet: minimum rows per client")
    p.add_argument("--force", action="store_true", help="rebuild existing partitions")
    a = p.parse_args()
    if not (PROCESSED_DIR / a.dataset / "meta.json").exists():
        p.error(f"{PROCESSED_DIR / a.dataset / 'meta.json'} not found; run utils/preprocess.py first")

    timer = Timer()
    lines = [f"PARTITIONS: {a.dataset}  (clients={a.num_clients}, seed={a.seed}, "
             f"min_size={a.min_size})", ""]
    for s in a.scenarios:
        build(a.dataset, s, a.num_clients, a.seed, a.min_size, a.force, timer, lines)
    # the summary always covers every scenario that exists, built now or earlier
    names = read_json(PROCESSED_DIR / a.dataset / "meta.json")["class_names"]
    for s in SCENARIOS:
        d = partition_dir(a.dataset, s, a.num_clients)
        if (d / "manifest.json").exists():
            summarize(d, names, lines)
    rp = OUTPUT_DIR / "preprocess" / f"{a.dataset}_partitions_c{a.num_clients}.txt"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"summary -> {rp}", timer)


if __name__ == "__main__":
    main()
