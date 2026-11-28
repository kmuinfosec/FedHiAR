"""Federated training loop shared by every method.

One process trains several runs (seeds) of one method, dataset and partition at once. All their clients share one
BatchedTrainer (models/Update.py), whose slices are independent, so each run is exactly what it would be alone;
packing them together only fills the GPU.

Per round, for every run
  1. the server samples the participants (all clients, or round(frac * N) of them, drawn from (seed, round))
  2. local training of every participant from the run's global model
  3. each participant encodes its update; the server decodes it (algorithms/base.py)
  4. the server aggregates the decoded updates into the new global model
  5. the global models are evaluated on the Test split (accuracy, macro-F1)
  6. one row is appended to the run's rounds.csv
  7. a run whose global model becomes NaN / infinite is recorded as diverged and stops

Uplink = the payload bits of all participants (every transmitted bit); MB = 10^6 bytes.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from models.Nets import build_mlp
from models.Update import LINEAR, BatchedTrainer, full_gradients
from models.metrics import scores
from utils import Timer, log, write_json
from utils.dataset import load_partition, load_processed

CSV_COLUMNS = ["round", "participants", "train_loss", "test_acc", "test_macro_f1", "uplink_bits_round",
               "kb_per_message", "uplink_MB_cum", "time_round_s"]
NAMES = [f"{l}.{t}" for l in LINEAR for t in ("weight", "bias")]


@dataclass
class RunConfig:
    dataset: str
    scenario: str                    # iid | dir0.5 | dir0.1
    method: str
    seeds: list = field(default_factory=lambda: [0])
    rounds: int = 300
    local_epochs: int = 1
    batch_size: int = 100
    optimizer: str = "sgd"
    lr: float = 0.1
    num_clients: int = 20
    hidden: tuple[int, int] = (90, 90)
    participation: float = 1.0
    device: str = "cuda:0"
    cuda_graph: bool = True          # replay the local steps from CUDA graphs (same kernels, less CPU overhead)
    log_every: int = 10


def _logits(W: dict, x: torch.Tensor) -> torch.Tensor:
    """x (n, F) -> logits (R, n, C) of the R stacked MLPs."""
    h = torch.matmul(x, W["0.weight"].transpose(1, 2)) + W["0.bias"].unsqueeze(1)
    h = torch.matmul(h.clamp_min(0), W["2.weight"].transpose(1, 2)) + W["2.bias"].unsqueeze(1)
    return torch.matmul(h.clamp_min(0), W["4.weight"].transpose(1, 2)) + W["4.bias"].unsqueeze(1)


@torch.no_grad()
def evaluate_many(W: dict, X: torch.Tensor, y: torch.Tensor, C: int) -> list[dict]:
    R = next(iter(W.values())).shape[0]
    cm = torch.zeros(R * C * C, dtype=torch.long, device=X.device)
    off = (torch.arange(R, device=X.device) * C * C).unsqueeze(1)
    step = max(1024, int(2 ** 26 // (R * 128)))                           # ~256 MB of activations per chunk
    for i in range(0, len(y), step):
        pred = _logits(W, X[i:i + step]).argmax(2)                        # (R, n)
        cm += torch.bincount((off + y[i:i + step] * C + pred).reshape(-1), minlength=R * C * C)
    cm = cm.view(R, C, C).cpu().numpy()
    return [scores(cm[r]) for r in range(R)]


def _stack(params: list[dict]) -> dict:
    return {n: torch.stack([p[n] for p in params]) for n in NAMES}


class _Run:
    """State and files of one seed."""

    def __init__(self, seed: int, algo, out_dir: Path, G: dict, header: dict):
        self.seed, self.algo, self.out, self.G = seed, algo, out_dir, G
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "config.json", header)
        self.f = open(out_dir / "rounds.csv", "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        self.w.writeheader()
        self.up, self.msgs = 0, 0
        self.hist, self.diverged, self.last, self.te = [], None, 0, None


def run_federated(cfg: RunConfig, make_algo, out_root: Path) -> list[dict]:
    """make_algo() -> a fresh algorithm. Files go to out_root/seed<k>/. Returns the summaries."""
    timer = Timer()
    torch.backends.cuda.matmul.allow_tf32 = False      # exact fp32
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(cfg.device)

    data = load_processed(cfg.dataset)
    part = load_partition(cfg.dataset, cfg.scenario, data=data, num_clients=cfg.num_clients)
    meta = data["meta"]
    C, F_ = meta["n_classes"], meta["n_features"]
    X = torch.from_numpy(data["X_train"]).to(dev)
    y = torch.from_numpy(data["y_train"]).to(dev)
    X_te = torch.from_numpy(data["X_test"]).to(dev)
    y_te = torch.from_numpy(data["y_test"]).to(dev)
    client_idx = [torch.from_numpy(i).to(dev) for i in part["idx"]]
    sizes = [int(s) for s in part["sizes"]]
    N = len(sizes)
    del data

    runs: list[_Run] = []
    for seed in cfg.seeds:
        torch.manual_seed(seed)                         # model initialisation: run seed only
        model = build_mlp(F_, C, tuple(cfg.hidden)).to(dev)
        G = {n: p.detach().clone() for n, p in model.named_parameters()}
        algo = make_algo()
        algo.configure(seed=seed)
        algo.setup(G)
        header = {**{k: v for k, v in cfg.__dict__.items() if k != "seeds"}, "seed": seed,
                  "algo_hparams": algo.hp, "n_params": algo.d, "n_classes": C, "n_features": F_,
                  "client_sizes": sizes, "torch": torch.__version__}
        runs.append(_Run(seed, algo, out_root / f"seed{seed}", G, header))
    d = runs[0].algo.d
    corr = runs[0].algo.grad_correction(0) is not None
    partial = cfg.participation < 1.0

    def make_trainer(slices: list[int], cuda_graph: bool) -> BatchedTrainer:
        """Slice ri * N + c = client c of run ri."""
        return BatchedTrainer(
            X, y, [client_idx[s % N] for s in slices], epochs=cfg.local_epochs,
            batch_size=cfg.batch_size, lr=cfg.lr, cids=[s % N for s in slices],
            run_seeds=[runs[s // N].seed for s in slices],
            mu=[runs[s // N].algo.prox_mu() for s in slices],
            use_correction=corr, cuda_graph=cuda_graph and X.is_cuda, optimizer=cfg.optimizer)
    # full participation: one trainer for every slice, its graphs recorded once. Partial participation: a trainer
    # for the sampled slices of each round, run eagerly. A slice's result depends only on its own client, run seed
    # and round, so both give the participants the same local step.
    trainer = None if partial else make_trainer(list(range(len(runs) * N)), cfg.cuda_graph)
    steps_all = [cfg.local_epochs * -(-len(i) // cfg.batch_size) for i in part["idx"]] * len(runs)
    log(f"{cfg.dataset}/{cfg.scenario}: {cfg.method}, seeds {cfg.seeds}, N={N}, participation {cfg.participation}, "
        f"d={d:,}, train={len(y):,}, {cfg.optimizer} lr={cfg.lr}, local epochs {cfg.local_epochs}", timer)

    for rnd in range(1, cfg.rounds + 1):
        t0 = time.time()
        if all(r.diverged is not None for r in runs):
            break
        m = max(1, int(round(cfg.participation * N)))
        part_of = {}
        for r in runs:
            rng = np.random.default_rng([r.seed, rnd, 77])
            part_of[r.seed] = list(range(N)) if m == N else sorted(rng.choice(N, size=m, replace=False).tolist())
        corr_all, globals_all = [], []
        for r in runs:
            r.algo.begin_round(rnd)
            r.algo.participants = part_of[r.seed]
            if r.algo.needs_full_grad:
                for c, g in enumerate(full_gradients(r.G, X, y, client_idx, n_features=F_, n_classes=C)):
                    r.algo.set_full_grad(c, g)
            globals_all += [r.G] * N
            corr_all += [r.algo.grad_correction(c) if corr else None for c in range(N)]
        if not partial:
            deltas, losses, steps = trainer.run(globals_all, None, rnd, corrections=corr_all if corr else None,
                                                lr=cfg.lr)
        else:
            sl = [ri * N + c for ri, r in enumerate(runs) for c in part_of[r.seed]]
            d_, l_, _ = make_trainer(sl, False).run([globals_all[s] for s in sl], None, rnd,
                                                    corrections=[corr_all[s] for s in sl] if corr else None,
                                                    lr=cfg.lr)
            deltas, losses, steps = [None] * len(globals_all), [float("nan")] * len(globals_all), steps_all
            for j, s in enumerate(sl):
                deltas[s], losses[s] = d_[j], l_[j]
        finite = []
        for ri, r in enumerate(runs):
            if r.diverged is not None:
                finite.append(False)
                continue
            dl = deltas[ri * N:(ri + 1) * N]
            part = part_of[r.seed]
            if getattr(r.algo, "needs_local_info", False):             # SCAFFOLD Option II
                r.algo.set_local_info(steps[ri * N:(ri + 1) * N], cfg.lr)
            ok = all(bool(torch.isfinite(v).all()) for c in part for v in dl[c].values())
            up_bits = 0
            if ok:
                decoded = []
                for c in part:
                    pl = r.algo.encode(c, dl[c], r.G)
                    up_bits += pl.bits
                    decoded.append(r.algo.decode(c, pl, r.G))
                newG = r.algo.aggregate(r.G, decoded, [sizes[c] for c in part])
                ok = all(bool(torch.isfinite(v).all()) for v in newG.values())
                if ok:
                    r.G = newG
            r.up += up_bits
            r.msgs += len(part)
            r.row = {"participants": len(part), "uplink_bits_round": up_bits,
                     "kb_per_message": up_bits / len(part) / 8000, "uplink_MB_cum": r.up / 8e6,
                     "train_loss": float(np.average([losses[ri * N + c] for c in part],
                                                    weights=[sizes[c] for c in part]))}
            finite.append(ok)
        live = [ri for ri, r in enumerate(runs) if r.diverged is None]
        tes = evaluate_many(_stack([runs[ri].G for ri in live]), X_te, y_te, C)
        for ri, te in zip(live, tes):
            r = runs[ri]
            r.w.writerow({"round": rnd, **r.row, "test_acc": te["acc"], "test_macro_f1": te["macro_f1"],
                          "time_round_s": time.time() - t0})
            r.f.flush()
            r.hist.append((te["acc"], te["macro_f1"]))
            r.last, r.te = rnd, te
            if not finite[ri]:
                r.diverged = rnd
                log(f"  seed {r.seed} round {rnd}: DIVERGED (non-finite parameters)", timer)
        if rnd == 1 or rnd % cfg.log_every == 0 or rnd == cfg.rounds:
            dt = time.time() - t0
            mf = "  ".join(f"seed{r.seed} {100 * r.hist[-1][1]:.1f}" for r in runs)
            log(f"  round {rnd:>4}/{cfg.rounds}  {dt:.1f}s/round  ~{dt * (cfg.rounds - rnd) / 60:.0f} min left"
                f" | macro-F1 {mf}", timer)

    out = []
    for r in runs:
        r.f.close()
        last10 = np.array(r.hist[-10:])
        summary = {
            "dataset": cfg.dataset, "scenario": cfg.scenario, "method": cfg.method, "seed": r.seed,
            "rounds_completed": r.last, "diverged": r.diverged is not None, "diverged_round": r.diverged,
            "final_test_macro_f1": r.te["macro_f1"], "final_test_acc": r.te["acc"],
            "last10_test_macro_f1": float(last10[:, 1].mean()),
            "per_class_f1": dict(zip(meta["class_names"], r.te["per_class_f1"])),
            "kb_per_message": r.up / max(r.msgs, 1) / 8000, "uplink_MB_cum": r.up / 8e6,
            "n_params": d, "num_clients": N, "participation": cfg.participation, "wall_time_s": timer(),
            **(r.algo.summary() if hasattr(r.algo, "summary") else {}),
        }
        torch.save({k: v.cpu() for k, v in r.G.items()}, r.out / "final_model.pt")
        write_json(r.out / "summary.json", summary)
        out.append(summary)
    log(f"done in {timer() / 60:.1f} min", timer)
    return out
