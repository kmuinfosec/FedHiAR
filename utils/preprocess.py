#!/usr/bin/env python3
"""Preprocess each dataset as its authors describe it and freeze one Train / Test split.

Output (per dataset <ds>)
  data/processed/<ds>/{X,y,rows}_{train,test}.npy   X float32, y int64, rows = raw-CSV row number
  data/processed/<ds>/meta.json                     steps, features, classes, scaler, checksums
  output/preprocess/<ds>_report.txt                 human-readable report

Only Train and Test are produced: neither paper gives a validation split for its reported
results. Client partitioning (IID / Non-IID over K clients) is applied later to the TRAIN split
only; the Test split is the global test set held by the server.

Edge-IIoTset  (Ferrag et al., "Edge-IIoTset: A New Comprehensive Realistic Cyber Security
Dataset of IoT and IIoT Applications for Centralized and Federated Learning",
IEEE Access 10:40281-40306, 2022, doi:10.1109/ACCESS.2022.3165809)
  Sec. V-A.6 Steps 4-10, Algorithm 1 lines 20-27, Sec. VI:
    drop the 15 identifier / payload columns named in Sec. VI
    dropna, drop_duplicates (all remaining columns, labels included)
    shuffle, pd.get_dummies on the 7 text columns ("encode_text_dummy" of the authors' code)
    train_test_split (Step 7)                -> stratified 80 / 20 (the ratio is given only by
                                                Table 11, where every class is split 80/20)
    StandardScaler fitted on Train (Step 9)
    SMOTE (Step 10)                          -> NOT applied: Sec. VI ties it to the centralised
                                                DNN data, and in FL it would need the server to
                                                see all client data before partitioning
  Class column Attack_type (15 classes). Attack_label (binary) is not a feature.
  FL protocol of the paper (Sec. VI-B, Tables 9 and 15), for the later partition step:
    K = 5, 10, 15 clients; IID and Non-IID; 10 global rounds; 3 local epochs; batch 100;
    DNN 2 x 90 ReLU, L2, softmax, Adam. The Non-IID rule itself is not given.

NF-ToN-IoT-v2  (Sarhan, Layeghy, Portmann, "Towards a Standard Feature Set for Network
Intrusion Detection System Datasets", Mobile Netw. Appl. 27:357-370, 2022; arXiv:2101.11315)
  Sec. 4:
    "flow identifiers such as IDs, source/destination IP and ports, timestamps, and start/end
     time are dropped"                       -> IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_SRC_PORT,
                                                L4_DST_PORT (the file has no other ID/time column)
    "the min-max normalisation technique has been applied to scale all datasets' values
     between 0 and 1"                        -> fitted on Train only (default, as in our paper) and
                                                Test values clipped to [0, 1] (one Test value of
                                                SRC_TO_DST_SECOND_BYTES, 8.9e304, would overflow);
                                                --minmax-fit all fits it on every row instead
    "split into 70%-30% for training and testing" -> stratified 70 / 30 (stratification is not
                                                stated; one frozen split instead of five CV
                                                repetitions)
    no row removal described                 -> all rows kept (rows with NaN / inf would be
                                                dropped and counted; the file has none)
  Class column Attack (10 classes). Label (binary) is not a feature. The paper is not a
  federated-learning paper, so it gives no client-partition rule.

CICIoT2023  (Neto, Dadkhah, Ferreira, Zohourian, Lu, Ghorbani, "CICIoT2023: A Real-Time Dataset
and Benchmark for Large-Scale Attacks in IoT Environment", Sensors 23(13):5941, 2023,
doi:10.3390/s23135941)
  The current official release (MERGED_CSV.zip) differs from the paper's:
  63 shuffled files of 39 features (the paper: 169 files of 46 features). The paper's protocol
  is applied to it as written:
    Sec. 5 / Example notebook: "the dataset is divided into the train (80%) and test (20%) sets",
      implemented on the sorted file list: the first int(0.8 n) files are Train, the rest Test
      -> Merged01-50 Train, Merged51-63 Test (no stratification: the files are one shuffled set)
    StandardScaler fitted on Train
    no duplicate removal, no re-balancing (none described)
    rows with a missing label or a non-finite feature are removed and counted
  8 classes (the paper's dict_7classes + Benign): DDoS-*, DoS-*, Mirai-*, Recon-* and
  VulnerabilityScan, DNS_Spoofing and MITM-ArpSpoofing (Spoofing), DictionaryBruteForce
  (BruteForce), BrowserHijacking / Backdoor_Malware / XSS / Uploading_Attack / SqlInjection /
  CommandInjection (Web), BenignTraffic (Benign). The paper is not a federated-learning paper.

For information only (nothing is removed) the report gives, per class, the share of Test rows
whose raw feature vector also occurs in Train.

The split is frozen: an existing output is never overwritten unless --force is given.

Usage
  python utils/preprocess.py --dataset edge-iiotset
  python utils/preprocess.py --dataset ton-iot-v2
  python utils/preprocess.py --dataset ciciot2023
"""

from __future__ import annotations

import argparse
import datetime as dt
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from utils import (OUTPUT_DIR, PROCESSED_DIR, RAW_DIR, REPO_ROOT, Timer,  # noqa: E402
                   log, sha256_array, sha256_file, write_json)

SPLITS = ("train", "test")

# ---- Edge-IIoTset ------------------------------------------------------------------------------
EDGE_DROP = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
             "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp",
             "http.request.uri.query", "tcp.options", "tcp.payload", "tcp.srcport",
             "tcp.dstport", "udp.port", "mqtt.msg"]
EDGE_TEXT = ["http.request.method", "http.referer", "http.request.version", "dns.qry.name.len",
             "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]

# ---- NF-ToN-IoT-v2 -----------------------------------------------------------------------------
TON_DROP = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]

# ---- CICIoT2023 -------------------------------------------------------------------------------
CIC_WEB = {"BROWSERHIJACKING", "BACKDOOR_MALWARE", "XSS", "UPLOADING_ATTACK", "SQLINJECTION", "COMMANDINJECTION"}


def cic_class8(label: str) -> str:
    """34 CICIoT2023 labels -> the paper's 8 classes (Example notebook dict_7classes + Benign)."""
    u = label.strip().upper()
    if u.startswith("DDOS-"):
        return "DDoS"
    if u.startswith("DOS-"):
        return "DoS"
    if u.startswith("MIRAI-"):
        return "Mirai"
    if u.startswith("RECON-") or u == "VULNERABILITYSCAN":
        return "Recon"
    if u in ("DNS_SPOOFING", "MITM-ARPSPOOFING"):
        return "Spoofing"
    if u == "DICTIONARYBRUTEFORCE":
        return "BruteForce"
    if u in CIC_WEB:
        return "Web"
    if u in ("BENIGN", "BENIGNTRAFFIC"):
        return "Benign"
    raise ValueError(f"unknown CICIoT2023 label {label!r}")


SPECS = {
    "edge-iiotset": dict(
        src=RAW_DIR / "edge-iiotset" / "DNN-EdgeIIoT-dataset.csv", rows=2_219_201,
        sha="1d3ef6c7cc22784a528a117f1158f5cad750273679437e18a39c360ee6b79fd7",
        target="Attack_type", binary="Attack_label", test_frac=0.20, scaler="standard",
        paper="Ferrag et al., IEEE Access 10:40281-40306, 2022 (doi:10.1109/ACCESS.2022.3165809)",
        fl_protocol={"num_clients": [5, 10, 15], "distributions": ["IID", "Non-IID"],
                     "global_rounds": 10, "local_epochs": 3, "batch_size": 100,
                     "model": "DNN 2 hidden layers x 90, ReLU, L2, softmax, Adam",
                     "non_iid_rule": None,
                     "source": "Sec. VI-B, Table 9, Table 15, Algorithm 3 (FedAvg)"}),
    "ton-iot-v2": dict(
        src=RAW_DIR / "ton-iot-v2" / "NF-ToN-IoT-v2.csv", rows=16_940_496,
        sha="7751fb955ca50a2c113ec455eddd39ca23fcfa99eb1ab488c4526c43c2a20081",
        target="Attack", binary="Label", test_frac=0.30, scaler="minmax",
        paper="Sarhan, Layeghy, Portmann, Mobile Netw. Appl. 27:357-370, 2022 (arXiv:2101.11315)",
        fl_protocol=None),
    "ciciot2023": dict(
        src=RAW_DIR / "ciciot2023" / "MERGED_CSV.zip", rows=45_019_243,
        sha="7900eafc6edddd2cfae0b7ac32c62213f98babcd005a23d3fb8360c262c412e2",
        target="Label (34 labels -> 8 classes)", binary="-", test_frac=None, scaler="standard",
        paper="Neto et al., Sensors 23(13):5941, 2023 (doi:10.3390/s23135941)",
        fl_protocol=None),
}


@dataclass
class Loaded:
    X: np.ndarray                       # float64, unscaled
    y_names: np.ndarray                 # class name per row
    rows: np.ndarray                    # row number in the raw CSV (0 = first data row)
    features: list[str]
    n_raw: int
    steps: list[str]
    class_counts: dict[str, pd.Series] = field(default_factory=dict)
    split: dict[str, np.ndarray] | None = None     # predefined Train / Test row indices


def encode_text_dummy(df: pd.DataFrame, name: str) -> None:
    """The authors' published helper: one indicator column "<name>-<value>" per value."""
    dummies = pd.get_dummies(df[name])
    for x in dummies.columns:
        df[f"{name}-{x}"] = dummies[x]
    df.drop(name, axis=1, inplace=True)


def load_edge_iiotset(src: Path, seed: int, timer: Timer) -> Loaded:
    df = pd.read_csv(src, low_memory=False)
    n_raw, header = len(df), list(df.columns)
    missing = [c for c in EDGE_DROP + EDGE_TEXT if c not in header]
    if missing:
        raise SystemExit(f"[error] columns not found in {src.name}: {missing}")
    log(f"read {n_raw:,} rows x {len(header)} columns", timer)
    counts = {"raw": df["Attack_type"].value_counts()}
    df.drop(EDGE_DROP, axis=1, inplace=True)
    n0 = len(df)
    df.dropna(axis=0, how="any", inplace=True)
    n_na = n0 - len(df)
    n0 = len(df)
    df.drop_duplicates(keep="first", inplace=True)
    n_dup = n0 - len(df)
    counts["final"] = df["Attack_type"].value_counts()
    df = shuffle(df, random_state=seed)
    for c in EDGE_TEXT:
        df[c] = df[c].astype(str)
        encode_text_dummy(df, c)
    log(f"dropna {n_na:,}, drop_duplicates {n_dup:,}, {len(df):,} rows left", timer)
    feats = [c for c in df.columns if c not in ("Attack_type", "Attack_label")]
    steps = [f"read_csv: {n_raw:,} rows x {len(header)} columns",
             f"drop {len(EDGE_DROP)} identifier/payload columns (paper Sec. VI): {EDGE_DROP}",
             f"dropna(how='any'): {n_na:,} rows removed",
             f"drop_duplicates on all {len(header) - len(EDGE_DROP)} remaining columns "
             f"(labels included): {n_dup:,} rows removed",
             f"shuffle(random_state={seed})",
             f"pd.get_dummies on the 7 text columns {EDGE_TEXT}",
             "features: every remaining column except Attack_type (class) and Attack_label (binary)"]
    return Loaded(X=df[feats].astype(np.float64).to_numpy(),
                  y_names=df["Attack_type"].astype(str).str.strip().to_numpy(),
                  rows=df.index.to_numpy(dtype=np.int64), features=feats, n_raw=n_raw,
                  steps=steps, class_counts=counts)


def load_nf_ton_iot_v2(src: Path, seed: int, timer: Timer) -> Loaded:
    header = list(pd.read_csv(src, nrows=0).columns)
    missing = [c for c in TON_DROP + ["Attack", "Label"] if c not in header]
    if missing:
        raise SystemExit(f"[error] columns not found in {src.name}: {missing}")
    use = [c for c in header if c not in TON_DROP]
    df = pd.read_csv(src, usecols=use, engine="pyarrow")
    n_raw = len(df)
    log(f"read {n_raw:,} rows x {len(header)} columns ({len(TON_DROP)} identifiers not read)", timer)
    counts = {"raw": df["Attack"].value_counts()}
    y = df["Attack"].astype(str).str.strip().to_numpy()
    feats = [c for c in use if c not in ("Attack", "Label")]
    X = df[feats].to_numpy(dtype=np.float64)
    del df
    rows = np.arange(n_raw, dtype=np.int64)
    bad = ~np.isfinite(X).all(axis=1)
    n_bad = int(bad.sum())
    if n_bad:
        X, y, rows = X[~bad], y[~bad], rows[~bad]
    counts["final"] = pd.Series(y).value_counts()
    steps = [f"read_csv: {n_raw:,} rows x {len(header)} columns",
             f"drop the flow identifiers {TON_DROP} (paper Sec. 4)",
             f"rows with missing / infinite values removed: {n_bad:,}",
             "no duplicate removal (none described by the authors)",
             "features: every remaining column except Attack (class) and Label (binary)"]
    return Loaded(X=X, y_names=y, rows=rows, features=feats, n_raw=n_raw, steps=steps,
                  class_counts=counts)


def load_ciciot2023(src: Path, seed: int, timer: Timer) -> Loaded:
    files = sorted((src.parent / "extracted" / "MERGED_CSV").glob("Merged*.csv"))
    if len(files) != 63:
        raise SystemExit(f"[error] expected 63 MERGED_CSV files next to {src}, found {len(files)}")
    n_tr = int(len(files) * 0.8)                         # the paper's file split
    Xs, ys, which, n_raw, feats = [], [], [], 0, None
    for k, f in enumerate(files):
        df = pd.read_csv(f, low_memory=False)          # C engine: a truncated line gets NaN fields
        if feats is None:
            feats = [c for c in df.columns if c != "Label"]
        elif [c for c in df.columns if c != "Label"] != feats:
            raise SystemExit(f"[error] {f.name}: columns differ from {files[0].name}")
        Xs.append(df[feats].to_numpy(dtype=np.float64))
        ys.append(df["Label"].to_numpy(dtype=object))
        which.append(np.full(len(df), k, dtype=np.int16))
        n_raw += len(df)
    log(f"read {n_raw:,} rows x {len(feats) + 1} columns from {len(files)} files", timer)
    X, y34, fidx = np.concatenate(Xs), np.concatenate(ys), np.concatenate(which)
    del Xs, ys
    rows = np.arange(n_raw, dtype=np.int64)
    no_label = pd.isna(y34)
    bad = no_label | ~np.isfinite(X).all(axis=1)
    counts = {"raw (34 labels)": pd.Series(y34[~no_label]).map(str.upper).value_counts()}
    X, y34, fidx, rows = X[~bad], y34[~bad], fidx[~bad], rows[~bad]
    y = np.array([cic_class8(v) for v in pd.unique(y34)], dtype=object)
    y = pd.Series(y34).map(dict(zip(pd.unique(y34), y))).to_numpy()
    counts["final (8 classes)"] = pd.Series(y).value_counts()
    split = {"train": np.where(fidx < n_tr)[0], "test": np.where(fidx >= n_tr)[0]}
    steps = [f"current official release: MERGED_CSV.zip, {len(files)} shuffled files, {n_raw:,} rows x {len(feats)} features",
             f"rows without a label (truncated lines in the CSV) removed: {int(no_label.sum()):,}; rows with a non-finite feature removed: "
             f"{int((bad & ~no_label).sum()):,}",
             "no duplicate removal, no re-balancing (none described by the authors)",
             "34 labels -> 8 classes (the paper's dict_7classes + Benign)",
             f"file split as the paper's code: sorted files, the first int(0.8 x {len(files)}) = {n_tr} "
             f"({files[0].name}-{files[n_tr - 1].name}) Train, the other {len(files) - n_tr} Test"]
    return Loaded(X=X, y_names=y, rows=rows, features=feats, n_raw=n_raw, steps=steps,
                  class_counts=counts, split=split)


LOADERS = {"edge-iiotset": load_edge_iiotset, "ton-iot-v2": load_nf_ton_iot_v2,
           "ciciot2023": load_ciciot2023}


def split_train_test(y: np.ndarray, test_frac: float, seed: int,
                     stratify: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the Train and Test sets (sklearn train_test_split, as in both papers)."""
    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=test_frac, random_state=seed,
                                           stratify=y if stratify else None)
    return idx_train, idx_test


def fit_scaler(X: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """(loc, scale) so that (X - loc) / scale is the scaled data. Zero scale is set to 1,
    as sklearn's StandardScaler / MinMaxScaler do."""
    if kind == "standard":                       # StandardScaler: population std
        loc, scale = X.mean(axis=0), X.std(axis=0)
    elif kind == "minmax":                       # MinMaxScaler to [0, 1]
        loc = X.min(axis=0)
        scale = X.max(axis=0) - loc
    else:
        raise ValueError(kind)
    return loc, scale


def _row_hash(X: np.ndarray) -> np.ndarray:
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _table(df: pd.DataFrame) -> list[str]:
    with pd.option_context("display.max_rows", None, "display.width", 250):
        return df.to_string().splitlines()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", choices=list(SPECS), required=True)
    p.add_argument("--src", type=Path, default=None, help="raw CSV (default: data/raw/...)")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--no-stratify", action="store_true")
    p.add_argument("--minmax-fit", choices=["all", "train"], default="train",
                   help="NF-ToN-IoT-v2 min-max: fitted on Train (default) or on every row")
    p.add_argument("--force", action="store_true",
                   help="rebuild even if the split exists (invalidates every partition)")
    a = p.parse_args()

    sp = SPECS[a.dataset]
    src = a.src or sp["src"]
    out_dir = PROCESSED_DIR / a.dataset
    report_path = OUTPUT_DIR / "preprocess" / f"{a.dataset}_report.txt"
    if (out_dir / "meta.json").exists() and not a.force:
        log(f"[keep] {out_dir} already holds the frozen split; nothing to do (--force rebuilds it)")
        return
    if not src.exists():
        raise SystemExit(f"[error] raw file not found: {src}")
    timer = Timer()

    log("checksum of the raw file", timer)
    raw_sha = sha256_file(src)
    if raw_sha != sp["sha"]:
        log("[warn] raw file differs from the published one analysed earlier", timer)

    d = LOADERS[a.dataset](src, a.split_seed, timer)
    class_names = sorted(pd.unique(d.y_names).tolist())
    lookup = {c: i for i, c in enumerate(class_names)}
    y = pd.Series(d.y_names).map(lookup).to_numpy(dtype=np.int64)

    if d.split is not None:                      # predefined by the paper (CICIoT2023: files)
        idx_train, idx_test = d.split["train"], d.split["test"]
        log(f"predefined split: {len(idx_train):,} Train / {len(idx_test):,} Test rows", timer)
    else:
        log(f"{'stratified ' if not a.no_stratify else ''}split "
            f"{1 - sp['test_frac']:.0%} / {sp['test_frac']:.0%}", timer)
        idx_train, idx_test = split_train_test(y, sp["test_frac"], a.split_seed, not a.no_stratify)
    parts = {"train": idx_train, "test": idx_test}

    log("feature-vector overlap Test -> Train (information only)", timer)
    hf = _row_hash(d.X)
    in_train = np.isin(hf[idx_test], hf[idx_train])
    y_te = y[idx_test]
    overlap = {c: float(in_train[y_te == i].mean()) if (y_te == i).any() else float("nan")
               for i, c in enumerate(class_names)}
    del hf

    fit_on = "all" if (sp["scaler"] == "minmax" and a.minmax_fit == "all") else "train"
    log(f"{sp['scaler']} scaler fitted on {fit_on}", timer)
    loc, scale = fit_scaler(d.X if fit_on == "all" else d.X[idx_train], sp["scaler"])
    zero = [d.features[i] for i in np.where(scale == 0)[0]]
    scale_safe = np.where(scale == 0, 1.0, scale)

    out_dir.mkdir(parents=True, exist_ok=True)
    files, cc, xrange = {}, {}, {}
    for s in SPLITS:
        ii = parts[s]
        Xs = (d.X[ii] - loc) / scale_safe
        if fit_on == "train" and sp["scaler"] == "minmax":    # Test values outside the Train range
            Xs = np.clip(Xs, 0.0, 1.0)
        Xs = Xs.astype(np.float32)
        xrange[s] = [float(Xs.min()), float(Xs.max())]
        for kind, arr in (("X", Xs), ("y", y[ii]), ("rows", d.rows[ii])):
            f = out_dir / f"{kind}_{s}.npy"
            np.save(f, arr)
            files[f.name] = sha256_file(f)
        cc[s] = np.bincount(y[ii], minlength=len(class_names)).tolist()
        del Xs

    # ---- report ---------------------------------------------------------------------------
    L = [f"PREPROCESSING REPORT: {a.dataset}",
         f"created    : {dt.datetime.now().isoformat(timespec='seconds')}",
         f"paper      : {sp['paper']}",
         f"raw file   : {_rel(src)}",
         f"raw sha256 : {raw_sha} ({'matches' if raw_sha == sp['sha'] else 'DIFFERS from'} the published file)",
         f"raw rows   : {d.n_raw:,} (published {sp['rows']:,}: "
         f"{'match' if d.n_raw == sp['rows'] else 'MISMATCH'})",
         f"python     : {platform.python_version()}  pandas {pd.__version__}  numpy {np.__version__}",
         "", "1. Steps", "--------"]
    L += ["  " + s for s in d.steps]
    L += [(f"  split: {'stratified' if not a.no_stratify else 'random'} "
           f"{1 - sp['test_frac']:.0%} Train / {sp['test_frac']:.0%} Test, random_state={a.split_seed}")
          if d.split is None else f"  split: predefined (see the steps above): {len(idx_train):,} / {len(idx_test):,} rows",
          f"  scaler: {'StandardScaler' if sp['scaler'] == 'standard' else 'min-max [0, 1]'} "
          f"fitted on {fit_on}; zero-range features (scale 1): {zero or 'none'}",
          f"  value range after scaling: {xrange}",
          "", "2. Features", "-----------", f"{len(d.features)} features"]
    L += [f"  {i:>3}  {c}" for i, c in enumerate(d.features)]
    if d.split is None:
        st = pd.DataFrame(d.class_counts).fillna(0).astype(int).sort_values("raw", ascending=False)
        st["test_rows_vector_in_train"] = pd.Series(overlap).map(lambda v: f"{100 * v:.1f}%")
        L += ["", "3. Rows per class", "-----------------"] + _table(st)
    else:                                        # 34 raw labels vs 8 final classes
        L += ["", "3. Rows per class", "-----------------"]
        for k, v in d.class_counts.items():
            L += [f"  {k}:"] + ["    " + ln for ln in v.to_string().splitlines()]
        L += ["  Test rows whose feature vector also occurs in Train, per class: "
              + ", ".join(f"{c} {100 * v:.1f}%" for c, v in overlap.items())]
    L += [f"Test rows whose feature vector also occurs in Train (information only): "
          f"{100 * in_train.mean():.2f}%"]
    spl = pd.DataFrame(cc, index=class_names)
    spl["total"] = spl.sum(axis=1)
    spl.loc["TOTAL"] = spl.sum(axis=0)
    L += ["", "4. Split", "--------"] + _table(spl)
    if sp["fl_protocol"]:
        L += ["", "5. Federated protocol of the paper (for the partition step)", "-" * 59]
        L += [f"  {k}: {v}" for k, v in sp["fl_protocol"].items()]
    L += ["", "6. Output", "---------", f"directory: {_rel(out_dir)}"]
    L += [f"  {f:<16} {h}" for f, h in files.items()]
    L += [f"[finished in {timer():.1f} s]"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")

    write_json(out_dir / "meta.json", {
        "dataset": a.dataset, "paper": sp["paper"],
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "raw_file": _rel(src), "raw_sha256": raw_sha, "raw_rows": d.n_raw,
        "target_column": sp["target"], "binary_label_column (not used)": sp["binary"],
        "steps": d.steps, "rows_final": int(len(y)),
        "features": d.features, "n_features": len(d.features),
        "class_names": class_names, "n_classes": len(class_names),
        "split": {"seed": a.split_seed, "test_frac": sp["test_frac"],
                  "stratified": not a.no_stratify and d.split is None,
                  "predefined": d.split is not None,
                  "sizes": {s: int(len(parts[s])) for s in SPLITS}, "class_counts": cc},
        "transform": {"type": sp["scaler"], "fit_on": fit_on, "loc": loc.tolist(),
                      "scale": scale.tolist(), "zero_range_features": zero},
        "info_test_rows_vector_in_train": {"all": float(in_train.mean()), "per_class": overlap},
        "paper_fl_protocol": sp["fl_protocol"],
        "fingerprints": {"y_train": sha256_array(y[idx_train])},
        "files_sha256": files,
    })
    log(f"saved {out_dir}", timer)
    log(f"report -> {report_path}", timer)


if __name__ == "__main__":
    main()
