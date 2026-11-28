"""FedHiAR: ternary quantization with error feedback, entropy-coded with persistent per-client symbol-history
contexts, and server momentum.

Client i, layer l (a weight matrix or a bias vector), with error-feedback residual e_i (initially 0):
    u      = delta_l + e_l
    theta  = lambda_l * mean|u|; the coordinates with |u_j| >= theta are sent. If none passes, the largest |u_j|
             is sent (theta = min(lambda_l mean|u|, max|u|)), so every message moves every layer.
    mu     = mean |u_j| over the sent coordinates, rounded to FP16
    Q(u)_j = +mu / -mu on the sent coordinates (by the sign of u_j), 0 elsewhere
    e_l    = u - Q(u)
    symbols 0 (zero), 1 (+), 2 (-) of all layers -> coder/fedhiar_coder.c (lossless)
    lambda_l = lam_big for layers with more than big_size entries, lam otherwise
Server: Q(u) of the participants is averaged with equal weights, then heavy-ball momentum
    m <- beta m + mean_i Q(u_i),   w <- w + m
Message size: the actual arithmetic code of the symbols (depth per layer, termination, byte padding) + 16 bits
per layer for mu. The coder is lossless, so it changes neither the training nor the macro-F1.
"""

from __future__ import annotations

import numpy as np
import torch

from coder.coder import Coder
from .base import FederatedAlgorithm, Params, Payload


def _fp16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


class FedHiAR(FederatedAlgorithm):
    name = "fedhiar"
    default_hparams = {"lam": 2.0, "lam_big": 3.0, "big_size": 5000, "server_mom": 0.5, "l_max": 8}

    def setup(self, global_params: Params) -> None:
        super().setup(global_params)
        self.err: dict[int, Params] = {}                    # error-feedback residual of each client
        self.mom: Params | None = None                      # server momentum
        self.coder = Coder(self.num_clients, [v.numel() for v in global_params.values()], int(self.hp["l_max"]))

    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        err = self.err.get(cid)
        lam, lam_big, big = float(self.hp["lam"]), float(self.hp["lam_big"]), int(self.hp["big_size"])
        tensors, new_err, symbols = {}, {}, []
        for k, d in delta.items():
            x = d.detach().reshape(-1)
            if err is not None:
                x = x + err[k].reshape(-1)
            mag = x.abs()
            sent = mag >= (lam_big if x.numel() > big else lam) * mag.mean()
            if not bool(sent.any()) and bool(mag.max() > 0):
                sent[torch.argmax(mag)] = True
            pos = x >= 0
            rec = torch.zeros_like(x)
            if bool(sent.any()):
                mu = _fp16(mag[sent].mean())
                rec[sent] = torch.where(pos[sent], mu, -mu)
            symbols.append(torch.where(sent, torch.where(pos, 1, 2), 0).to(torch.uint8))
            tensors[k] = rec
            new_err[k] = (x - rec).view_as(d)
        self.err[cid] = new_err
        bits = self.coder.message(cid, torch.cat(symbols).cpu().numpy())
        return Payload(tensors=tensors, bits=bits)

    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        return {k: payload.tensors[k].view_as(w) for k, w in global_params.items()}

    def aggregate(self, global_params: Params, deltas: list[Params], sizes: list[int]) -> Params:
        w = torch.full((len(deltas),), 1.0 / len(deltas), dtype=torch.float64)
        w = w.to(torch.float32).to(next(iter(global_params.values())).device)
        step = {k: torch.tensordot(w, torch.stack([d[k] for d in deltas]), dims=([0], [0])) for k in global_params}
        beta = float(self.hp["server_mom"])
        if beta > 0:
            if self.mom is None:
                self.mom = {k: torch.zeros_like(v) for k, v in step.items()}
            self.mom = {k: beta * self.mom[k] + step[k] for k in step}
            step = self.mom
        return {k: g + step[k] for k, g in global_params.items()}

    def summary(self) -> dict:
        return {"coder_mismatches": self.coder.check(), "chosen_depths": self.coder.chosen_depths()}
