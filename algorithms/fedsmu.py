"""FedSMU (Lu et al., ICML 2025), Algorithm 1.

Client i keeps a momentum m_i across rounds (initially 0). After local training it has
g_i = y_{t,K} - y_{t,0} (the local update) and sends
    u_i = Sign(beta1 * m_i + (1 - beta1) * g_i),   then m_i <- beta2 * m_i + (1 - beta2) * g_i
Server:  x <- x + gamma1 * (mean_i u_i - gamma2 * x)

Sign(0) is taken as +1, so every coordinate is exactly one bit. Uplink: 1 bit/param.

Hyper-parameters: the paper's values (Appendix A) for CIFAR-10, its closest setting to ours
(a small model): beta1 = beta2 = 0.9, gamma1 = 0.015, gamma2 = 0.01. The per-round decay of
gamma1 in the official code's README is not part of the paper and is not used.
"""

from __future__ import annotations

import torch

from .base import FederatedAlgorithm, Params, Payload


class FedSMU(FederatedAlgorithm):
    name = "fedsmu"
    default_hparams = {"beta1": 0.9, "beta2": 0.9, "gamma1": 0.015, "gamma2": 0.01}

    def setup(self, global_params: Params) -> None:
        super().setup(global_params)
        self.m: dict[int, torch.Tensor] = {}

    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        g = self.flatten(delta).detach()
        m = self.m.get(cid, torch.zeros_like(g))
        b1, b2 = float(self.hp["beta1"]), float(self.hp["beta2"])
        u = torch.where(b1 * m + (1 - b1) * g >= 0, 1, -1).to(torch.int8)
        self.m[cid] = b2 * m + (1 - b2) * g
        return Payload(tensors={"u": u}, bits=self.d)

    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        return self.unflatten(payload.tensors["u"].to(torch.float32), global_params)

    def aggregate(self, global_params: Params, deltas: list[Params], sizes: list[int]) -> Params:
        g1, g2 = float(self.hp["gamma1"]), float(self.hp["gamma2"])
        return {k: x + g1 * (torch.stack([d[k] for d in deltas]).mean(0) - g2 * x)
                for k, x in global_params.items()}
