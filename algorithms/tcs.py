"""Time-Correlated Sparsification, TCS (Ozfatura et al., ISIT 2021;
extended version arXiv:2101.08837), Algorithm 2 (TCS with error accumulation).

Round t, client n (e_n = error accumulator, initially 0):
    m_global = top-K_global entries of |Delta_{t-1}|  (Delta_{t-1}: previous global
               update, broadcast by the server, so the server knows m_global too)
    v        = delta_n + e_n
    m_local  = top-K_local entries of |v| outside m_global
    send       the values of v on m_global (no positions: the server knows the mask)
               and on m_local (values + positions)
    e_n      = v - (sent part)
Server:  Delta_t = (1/N) * sum_n (sent part of client n),   x <- x + Delta_t

Masks are taken over the whole parameter vector (the operator S_top of the
paper acts on R^d). Warm-up: no sparsification in the first `warmup` rounds
(the paper's protocol uses 5 warm-up epochs; one round here is one local epoch),
during which the full update is sent at 32 bits per parameter.

Uplink bits after warm-up:
    32 * (K_global + K_local) + block code of the K_local positions (Sec. II-E)
which reproduces the paper's 0.363 bits/param for phi_global = 1e-2,
phi_local = 1e-3. Warm-up rounds are charged at 32 bits/param.

No public code was found; the implementation follows the paper.

Hyper-parameters
  phi_global  1e-2 (paper)      phi_local  1e-3 (paper)      warmup  5 (paper)
"""

from __future__ import annotations

import math

import torch

from . import position_code
from .base import FederatedAlgorithm, Params, Payload


class TCS(FederatedAlgorithm):
    name = "tcs"
    default_hparams = {"phi_global": 0.01, "phi_local": 0.001, "warmup": 5}

    def setup(self, global_params: Params) -> None:
        self.d = sum(v.numel() for v in global_params.values())
        self.Kg = max(1, math.ceil(float(self.hp["phi_global"]) * self.d))
        self.Kl = max(1, math.ceil(float(self.hp["phi_local"]) * self.d))
        self.e: dict[int, torch.Tensor] = {}
        self.prev_update: torch.Tensor | None = None      # Delta_{t-1}, known to all

    def _warmup(self) -> bool:
        return self.round <= int(self.hp["warmup"]) or self.prev_update is None

    def _global_idx(self) -> torch.Tensor:
        return torch.topk(self.prev_update.abs(), self.Kg, sorted=False).indices.sort().values

    # ---- client side -------------------------------------------------------------
    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        flat = self.flatten(delta).detach()
        if self._warmup():
            return Payload(tensors={"dense": flat.clone()}, bits=32 * self.d)
        v = flat + self.e[cid] if cid in self.e else flat
        gidx = self._global_idx()
        score = v.abs().clone()
        score[gidx] = -1.0                                   # exclude the global mask
        lidx = torch.topk(score, self.Kl, sorted=False).indices.sort().values
        err = v.clone()
        err[gidx] = 0.0
        err[lidx] = 0.0
        self.e[cid] = err
        bits = 32 * (self.Kg + self.Kl) + position_code.position_bits(
            self.Kl, self.d, float(self.hp["phi_local"]))
        return Payload(tensors={"g_vals": v[gidx].clone(), "l_idx": lidx,
                                "l_vals": v[lidx].clone()}, bits=bits)

    # ---- server side ---------------------------------------------------------------
    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        t = payload.tensors
        if "dense" in t:
            return self.unflatten(t["dense"], global_params)
        vec = torch.zeros(self.d, device=t["g_vals"].device)
        vec[self._global_idx()] = t["g_vals"]                # mask from server state only
        vec[t["l_idx"]] = t["l_vals"]
        return self.unflatten(vec, global_params)

    def aggregate(self, global_params: Params, deltas: list[Params], sizes: list[int]) -> Params:
        mean = {k: torch.stack([d[k] for d in deltas]).mean(0) for k in global_params}
        self.prev_update = self.flatten(mean).detach().clone()
        return {k: global_params[k] + mean[k] for k in global_params}
