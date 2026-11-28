"""Local training of all clients of a round at once.

What one client does in one round
  * start from the global model; plain SGD (no momentum, no weight decay), or a fresh Adam optimizer
    (no state survives between rounds) when optimizer="adam"
  * `local_epochs` passes over its own rows; each pass visits them in the order of
    torch.randperm drawn from the client's own generator, seeded by (run seed, round, client),
    in mini-batches of `batch_size` (the last one of a pass may be smaller)
  * per mini-batch: mean cross-entropy over the batch, plus the FedProx term
    mu/2 ||w - w_global||^2 and the SCAFFOLD correction (c - c_i) added to the gradient when
    the algorithm asks for them, then one optimizer step
  * returns delta = w_local - w_global and the mean batch loss

The model is the MLP of models/Nets.py, so the clients' weights are stacked along a leading
client axis and one step of every client is computed with batched matrix products (bmm).
Clients never share anything: each slice of the stacked tensors is exactly that client's
model, gradient and optimizer state, and step s of client c uses exactly the rows of its own
s-th mini-batch. Clients are ordered by their number of steps (largest first), so the
clients still training at step s are a prefix [:a] of the stack and the others are not
touched. A shorter last mini-batch is padded with row 0 at weight 0, which contributes an
exact zero to the gradient. Forward and backward are written out (linear layers, ReLU,
softmax cross-entropy); the result equals one client trained alone with torch.nn and torch.optim.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from models.Nets import build_mlp

LINEAR = ("0", "2", "4")          # names of the Linear layers in build_mlp's Sequential


def hidden_of(params: dict) -> tuple[int, int]:
    """The two hidden widths of an MLP given by its parameters."""
    return int(params["0.weight"].shape[0]), int(params["2.weight"].shape[0])


def seed_for(run_seed: int, rnd: int, cid: int) -> int:
    return (run_seed * 1_000_003 + rnd * 10_007 + cid) % (2 ** 63 - 1)


def client_order(idx: torch.Tensor, epochs: int, gen: torch.Generator) -> list[torch.Tensor]:
    """The client's row order for each local epoch."""
    n = idx.numel()
    return [idx[torch.randperm(n, generator=gen, device=idx.device)] for _ in range(epochs)]


# ------------------------------------------------------------------------------------------
# batched: every client of the round at once
# ------------------------------------------------------------------------------------------
class BatchedTrainer:
    """Local training of a fixed set of clients, all at once (see the module docstring).

    Created once per run: the clients' sizes, hence their step counts, never change, so every
    buffer has a fixed shape and address. With cuda_graph=True the step loop is replayed from
    CUDA graphs (one graph of `unroll` steps and one of a single step per number of active
    clients); a graph replays exactly the kernels of the eager step, so the result is the
    same computation, only launched without per-kernel CPU overhead.
    """

    def __init__(self, X: torch.Tensor, y: torch.Tensor, client_idx: list[torch.Tensor], *,
                 epochs: int, batch_size: int, lr: float, cids: list[int] | None = None,
                 run_seeds: list[int] | None = None, mu: float | list[float] = 0.0,
                 use_correction: bool = False, cuda_graph: bool = False, unroll: int = 64,
                 optimizer: str = "adam", betas=(0.9, 0.999), eps: float = 1e-8):
        """client_idx[k], cids[k], run_seeds[k] (and mu[k]) describe slice k: one client of one
        run. Several runs (seeds, methods) can share the trainer; their slices are as independent
        as the clients of one run. The mini-batch order depends only on (run seed, round,
        client), so slices with the same run seed and client share one batch plan."""
        self.X, self.y, self.client_idx = X, y, client_idx
        self.C = len(client_idx)
        self.cids = list(range(self.C)) if cids is None else cids
        self.run_seeds = run_seeds
        if optimizer not in ("adam", "sgd"):
            raise ValueError(optimizer)
        self.optimizer = optimizer
        self.epochs, self.B, self.lr = epochs, batch_size, lr
        # the learning rate of the round lives on the device (float64), so that a schedule can
        # change it without recording the CUDA graphs again
        self.lr_t = torch.tensor(float(lr), dtype=torch.float64, device=X.device)
        mu_list = list(mu) if isinstance(mu, (list, tuple)) else [float(mu)] * self.C
        self.any_mu = any(m > 0 for m in mu_list)
        self.b1, self.b2 = betas
        self.eps = eps
        self.use_corr = use_correction
        self.per_epoch = [math.ceil(i.numel() / batch_size) for i in client_idx]
        self.steps = [e * epochs for e in self.per_epoch]
        self.order = sorted(range(self.C), key=lambda k: -self.steps[k])     # longest first
        self.inv = {k: j for j, k in enumerate(self.order)}
        n_steps = [self.steps[k] for k in self.order]
        self.S = n_steps[0]
        # active clients per step -> segments [s0, s1) of a constant prefix size a
        self.segments, s0 = [], 0
        for j in range(self.C - 1, -1, -1):
            s1 = n_steps[j]
            if s1 > s0:
                self.segments.append((s0, s1, j + 1))
                s0 = s1
        dev, dt = X.device, X.dtype
        # one batch plan per distinct (run seed, client); slice j (in step order) uses plan
        # splan[j], stored flat: row (plan_off[plan] + step) of rows / cnt. Each plan holds only its own client's
        # steps (no padding to the longest client, which would cost much memory with 100 clients)
        keys = [(None if run_seeds is None else run_seeds[k], self.cids[k]) for k in range(self.C)]
        self.plan_keys = list(dict.fromkeys(keys[k] for k in self.order))
        pid = {key: i for i, key in enumerate(self.plan_keys)}
        self.plan_slice = {pid[keys[k]]: k for k in self.order}      # a slice using each plan
        self.splan = torch.tensor([pid[keys[k]] for k in self.order], dtype=torch.long, device=dev)
        plan_len = [self.steps[self.plan_slice[p_]] for p_ in range(len(self.plan_keys))]
        self.plan_off = [0]
        for n_ in plan_len[:-1]:
            self.plan_off.append(self.plan_off[-1] + n_)
        self.soff = torch.tensor([self.plan_off[pid[keys[k]]] for k in self.order], dtype=torch.long, device=dev)
        self.rows = torch.zeros(sum(plan_len), batch_size, dtype=torch.int32, device=dev)
        self.cnt = torch.ones(sum(plan_len), 1, dtype=dt, device=dev)
        self.mu_vec = torch.tensor([mu_list[k] for k in self.order], dtype=dt, device=dev)
        self.names = [f"{l}.{t}" for l in LINEAR for t in ("weight", "bias")]
        self.P = self.M = self.V = self.G = self.corr = None
        self.loss_sum = torch.zeros(self.C, dtype=dt, device=dev)
        self.ar = torch.arange(batch_size, device=dev)
        self.t = torch.zeros((), dtype=torch.float64, device=dev)   # Adam steps taken (float64,
        # so the bias corrections are as exact as torch.optim.Adam's Python floats)
        self.cuda_graph = cuda_graph and dev.type == "cuda"
        self.unroll = unroll
        self.graphs: dict = {}
        # one memory pool for all graphs: they run one after another on one stream, every
        # result lives in the buffers above, so their temporaries may share memory
        self.pool = torch.cuda.graph_pool_handle() if self.cuda_graph else None

    # ---- per round ---------------------------------------------------------------------
    def _load_plan(self, run_seed: int | None, rnd: int) -> None:
        for p_, (rs, c) in enumerate(self.plan_keys):
            k = self.plan_slice[p_]
            idx = self.client_idx[k]
            gen = torch.Generator(device=idx.device)
            gen.manual_seed(seed_for(run_seed if rs is None else rs, rnd, c))
            pe, base = self.per_epoch[k], self.plan_off[p_]
            for e, order in enumerate(client_order(idx, self.epochs, gen)):
                pad = pe * self.B - order.numel()
                blk = torch.cat([order, order.new_zeros(pad)]).view(pe, self.B)
                lo = base + e * pe
                self.rows[lo:lo + pe] = blk.to(torch.int32)
                self.cnt[lo:lo + pe] = self.B
                self.cnt[lo + pe - 1] = idx.numel() - (pe - 1) * self.B

    def _load_state(self, global_params, corrections) -> None:
        """global_params: one dict for every slice, or a list with one dict per slice."""
        gl = global_params if isinstance(global_params, list) else [global_params] * self.C
        if self.P is None:
            self.P = {n: torch.stack([gl[k][n] for k in self.order]).contiguous() for n in self.names}
            self.G = {n: torch.zeros_like(self.P[n]) for n in self.names}
            self.M = {n: torch.zeros_like(self.P[n]) for n in self.names}
            self.V = {n: torch.zeros_like(self.P[n]) for n in self.names}
            if self.use_corr:
                self.corr = {n: torch.zeros_like(self.P[n]) for n in self.names}
        for n in self.names:
            self.G[n].copy_(torch.stack([gl[k][n] for k in self.order]))
            self.P[n].copy_(self.G[n])
            self.M[n].zero_()
            self.V[n].zero_()
            if self.use_corr:
                self.corr[n].copy_(torch.stack([
                    corrections[k][n] if corrections[k] is not None else torch.zeros_like(gl[k][n])
                    for k in self.order]))
        self.loss_sum.zero_()

    # ---- one step of the first a clients (eager; also what the graphs record) ----------
    def _step(self, a: int) -> None:
        X, y, P, B = self.X, self.y, self.P, self.B
        flat = self.soff[:a] + self.t.long()                                  # plan row of step s
        ids = self.rows.index_select(0, flat)                                  # (a, B)
        k = self.cnt.index_select(0, flat)                                     # (a, 1)
        x, yy = X[ids], y[ids].unsqueeze(2)
        w = (self.ar < k).to(X.dtype) / k                                      # mean over real rows
        W1, B1, W2, B2, W3, B3 = (P[n][:a] for n in self.names)
        z1 = torch.baddbmm(B1.unsqueeze(1), x, W1.transpose(1, 2))
        h1 = z1.clamp_min(0)
        z2 = torch.baddbmm(B2.unsqueeze(1), h1, W2.transpose(1, 2))
        h2 = z2.clamp_min(0)
        z3 = torch.baddbmm(B3.unsqueeze(1), h2, W3.transpose(1, 2))
        lse = torch.logsumexp(z3, dim=2, keepdim=True)
        ce = (lse - z3.gather(2, yy)).squeeze(2)
        self.loss_sum[:a] += (ce * w).sum(1)
        dz3 = torch.exp(z3 - lse)
        dz3.scatter_add_(2, yy, -torch.ones_like(z3[..., :1]))
        dz3 = dz3 * w.unsqueeze(2)
        g = {"4.weight": torch.bmm(dz3.transpose(1, 2), h2), "4.bias": dz3.sum(1)}
        dz2 = torch.bmm(dz3, W3) * (z2 > 0)
        g["2.weight"], g["2.bias"] = torch.bmm(dz2.transpose(1, 2), h1), dz2.sum(1)
        dz1 = torch.bmm(dz2, W2) * (z1 > 0)
        g["0.weight"], g["0.bias"] = torch.bmm(dz1.transpose(1, 2), x), dz1.sum(1)
        # Adam (torch.optim.Adam, single-tensor path), Adam step t = s + 1
        t = self.t + 1
        step_size = (self.lr_t / (1 - self.b1 ** t)).to(X.dtype)
        bc2_sqrt = torch.sqrt(1 - self.b2 ** t).to(X.dtype)
        for n in self.names:
            p, gr = P[n][:a], g[n]
            if self.any_mu:                             # FedProx: + mu (w - w_global)
                gr = gr + self.mu_vec[:a].view(-1, *([1] * (p.dim() - 1))) * (p - self.G[n][:a])
            if self.use_corr:
                gr = gr + self.corr[n][:a]
            if self.optimizer == "sgd":                 # torch.optim.SGD, no momentum
                p.sub_(self.lr_t.to(X.dtype) * gr)
                continue
            m, v = self.M[n][:a], self.V[n][:a]
            m.lerp_(gr, 1 - self.b1)
            v.mul_(self.b2).addcmul_(gr, gr, value=1 - self.b2)
            denom = (v.sqrt() / bc2_sqrt).add_(self.eps)
            p.sub_(step_size * m / denom)
        self.t += 1

    def _graph(self, a: int, n: int):
        key = (a, n)
        if key not in self.graphs:
            t0 = self.t.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):                       # warm-up outside the graph
                for _ in range(n):
                    self._step(a)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                for _ in range(n):
                    self._step(a)
            self.graphs[key] = g
            self.t.copy_(t0)                                 # the caller restores the state
            return g, True
        return self.graphs[key], False

    def run(self, global_params, run_seed: int | None, rnd: int, corrections=None,
            lr: float | None = None):
        """One round of local training (learning rate `lr`, default: the constructor's).
        Returns (deltas, mean losses, steps) per slice."""
        self.lr_t.fill_(self.lr if lr is None else lr)
        self._load_plan(run_seed, rnd)
        if self.cuda_graph:
            for s0, s1, a in self.segments:                  # record every graph once, on a
                for n in {min(self.unroll, s1 - s0), 1}:     # scratch copy of the state
                    self._load_state(global_params, corrections)
                    self._graph(a, n)
        self._load_state(global_params, corrections)
        self.t.zero_()
        for s0, s1, a in self.segments:
            done = s0
            if self.cuda_graph:
                n = min(self.unroll, s1 - s0)
                gU, _ = self._graph(a, n)
                while s1 - done >= n:
                    gU.replay()
                    done += n
                g1, _ = self._graph(a, 1)
                while done < s1:
                    g1.replay()
                    done += 1
            else:
                while done < s1:
                    self._step(a)
                    done += 1
        deltas, losses = [], []
        for k in range(self.C):
            j = self.inv[k]
            deltas.append({n: self.P[n][j] - self.G[n][j] for n in self.names})
            losses.append(float(self.loss_sum[j]) / max(self.steps[k], 1))
        return deltas, losses, self.steps


def full_gradients(global_params: dict, X: torch.Tensor, y: torch.Tensor,
                   client_idx: list[torch.Tensor], *, n_features: int, n_classes: int,
                   chunk: int = 1 << 16) -> list[dict]:
    """Gradient of each client's mean cross-entropy at the global model (SCAFFOLD Option I)."""
    model = build_mlp(n_features, n_classes, hidden_of(global_params)).to(device=X.device, dtype=X.dtype)
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(global_params[n])
    out = []
    for idx in client_idx:
        model.zero_grad(set_to_none=True)
        for i in range(0, idx.numel(), chunk):
            sel = idx[i:i + chunk]
            (F.cross_entropy(model(X[sel]), y[sel], reduction="sum") / idx.numel()).backward()
        out.append({n: p.grad.detach().clone() for n, p in model.named_parameters()})
    return out
