"""Fed-EF (Li & Li, ICML 2023), Algorithm 1, Fed-EF-SGD, with the three compressors that
FedSMU (Lu et al., ICML 2025) compares against: FedEF-TopK, FedEF-Sign and FedEF-HS.

Client i, with local error accumulator e_i (initially 0):
    v_i = delta_i + e_i,   send C(v_i),   e_i <- v_i - C(v_i)
Server:  x <- x + eta * mean_i C(v_i)          (simple average, global SGD step eta)

Compressors, applied per layer (tensor) as in the paper's experiments:
  topk  keep the max(1, floor(k d_l)) entries of largest magnitude of each tensor
        (Definition 1 and footnote 2: "layer-wise ... we pick max(1, floor(k d_i))")
  sign  Grouped Sign (Definition 1), one group per tensor:  ||v_l||_1 / d_l * sign(v_l)
  hs    heavy-Sign (Definition 2): Sign applied to the TopK output, i.e. on each tensor
        ||topk(v_l)||_1 / d_l * sign(topk(v_l))  (non-zero only on the TopK entries)

Uplink bits per tensor of d_l entries:
  topk  32 per kept value + the block position code of TCS (position_code.py; the paper
        does not encode positions)
  sign  d_l sign bits + 32 for the scale
  hs    1 sign bit per kept entry + position code + 32 for the scale

Hyper-parameters
  compressor  topk | sign | hs
  k           0.01 for topk and hs (the paper tests k in {0.001, 0.01, 0.05} for TopK and
              {0.01, 0.05, 0.1} for heavy-Sign; FedSMU does not report its k)
  eta         global learning rate; 1 (Fed-EF-SGD with eta = 1)
  server      "sgd" (Fed-EF-SGD, above) or "ams": FedCAMS (Wang, Lin & Chen, ICML 2022, Algorithm 2
              with the server update of Algorithm 1, Option 1 "max stabilization"):
                  m <- beta1 m + (1 - beta1) D,  v <- beta2 v + (1 - beta2) D^2,
                  vhat <- max(vhat, v, eps),     x <- x + eta m / sqrt(vhat)
              with D the mean of the decoded updates. The paper's settings (Appendix E.1):
              beta1 = 0.9, beta2 = 0.99, max stabilization eps = 1e-3, eta = 1.0; its compressors
              are scaled sign (= "sign" here) and top-k with ratio r = 1/64 (k = 1/64 here,
              applied per tensor like the other Fed-EF variants; the paper's top-k is global).
"""

from __future__ import annotations

import math

import torch

from . import position_code
from .base import FederatedAlgorithm, Params, Payload


class FedEF(FederatedAlgorithm):
    name = "fedef"
    default_hparams = {"compressor": "topk", "k": 0.01, "eta": 1.0,
                       "server": "sgd", "beta1": 0.9, "beta2": 0.99, "eps": 1e-3}

    def setup(self, global_params: Params) -> None:
        super().setup(global_params)
        if self.hp["compressor"] not in ("topk", "sign", "hs"):
            raise ValueError(f"fedef: unknown compressor {self.hp['compressor']}")
        if self.hp["server"] not in ("sgd", "ams"):
            raise ValueError(f"fedef: unknown server update {self.hp['server']}")
        self.e: dict[int, Params] = {}
        self.ams: dict[str, Params] | None = None

    def _kk(self, n: int) -> int:
        return max(1, math.floor(float(self.hp["k"]) * n))

    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        comp, k = self.hp["compressor"], float(self.hp["k"])
        err = self.e.get(cid)
        tensors, new_err, bits = {}, {}, 0
        for name, x in delta.items():
            v = x.detach().reshape(-1)
            if err is not None:
                v = v + err[name]
            n = v.numel()
            if comp == "sign":
                scale = v.abs().sum() / n
                sent = scale * torch.sign(v)
                tensors[f"s::{name}"] = v >= 0
                tensors[f"z::{name}"] = v != 0
                tensors[f"a::{name}"] = scale.reshape(1)
                bits += n + 32
            else:
                kk = self._kk(n)
                idx = torch.topk(v.abs(), kk, sorted=False).indices.sort().values
                sent = torch.zeros_like(v)
                if comp == "topk":
                    sent[idx] = v[idx]
                    tensors[f"v::{name}"] = v[idx].clone()
                    bits += 32 * kk + position_code.position_bits(kk, n, k)
                else:                                                # hs
                    scale = v[idx].abs().sum() / n
                    sent[idx] = scale * torch.sign(v[idx])
                    tensors[f"s::{name}"] = torch.sign(v[idx]).to(torch.int8)
                    tensors[f"a::{name}"] = scale.reshape(1)
                    bits += kk + position_code.position_bits(kk, n, k) + 32
                tensors[f"i::{name}"] = idx
            new_err[name] = v - sent
        self.e[cid] = new_err
        return Payload(tensors=tensors, bits=bits)

    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        comp, t, out = self.hp["compressor"], payload.tensors, {}
        for name, w in global_params.items():
            flat = torch.zeros(w.numel(), dtype=w.dtype, device=w.device)
            if comp == "sign":
                flat = t[f"a::{name}"] * torch.where(t[f"s::{name}"], 1.0, -1.0) * t[f"z::{name}"]
            elif comp == "topk":
                flat[t[f"i::{name}"]] = t[f"v::{name}"]
            else:
                flat[t[f"i::{name}"]] = t[f"a::{name}"] * t[f"s::{name}"].to(w.dtype)
            out[name] = flat.view_as(w)
        return out

    def aggregate(self, global_params: Params, deltas: list[Params], sizes: list[int]) -> Params:
        eta = float(self.hp["eta"])
        mean = {k: torch.stack([d[k] for d in deltas]).mean(0) for k in global_params}
        if self.hp["server"] == "sgd":
            return {k: g + eta * mean[k] for k, g in global_params.items()}
        b1, b2, eps = float(self.hp["beta1"]), float(self.hp["beta2"]), float(self.hp["eps"])
        if self.ams is None:
            z = {k: torch.zeros_like(g) for k, g in global_params.items()}
            self.ams = {"m": dict(z), "v": {k: t.clone() for k, t in z.items()},
                        "vhat": {k: t.clone() for k, t in z.items()}}
        out = {}
        for k, g in global_params.items():
            m = self.ams["m"][k] = b1 * self.ams["m"][k] + (1 - b1) * mean[k]
            v = self.ams["v"][k] = b2 * self.ams["v"][k] + (1 - b2) * mean[k] ** 2
            vh = self.ams["vhat"][k] = torch.maximum(torch.maximum(self.ams["vhat"][k], v),
                                                     torch.full_like(v, eps))
            out[k] = g + eta * m / vh.sqrt()
        return out
