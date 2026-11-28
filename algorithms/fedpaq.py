"""FedPAQ (Reisizadeh et al., AISTATS 2020), Algorithm 1.

Each client quantises its update x = delta with the low-precision quantizer of the paper
(Example 1, the QSGD quantizer):
    Q(x)_i = ||x|| * sign(x_i) * xi_i,
    xi_i   = (l + 1)/s with probability s|x_i|/||x|| - l, else l/s,   l = floor(s |x_i| / ||x||)
which is unbiased; x is the whole update vector. The server averages the quantised updates:
x <- x + (1/r) * sum Q(delta_i).

Uplink bits: the paper specifies no encoding, so each coordinate is charged
ceil(log2(2s + 1)) bits (sign and level) plus 32 bits for the norm; s = 1 gives 2 bits/param.
Random draws use a generator seeded by (run seed, round, client).

Hyper-parameter
  s   quantisation levels; 1 as in all comparisons of the paper
"""

from __future__ import annotations

import math

import torch

from .base import FederatedAlgorithm, Params, Payload


class FedPAQ(FederatedAlgorithm):
    name = "fedpaq"
    default_hparams = {"s": 1}

    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        x = self.flatten(delta).detach()
        s = int(self.hp["s"])
        norm = x.norm()
        if norm == 0:
            level = torch.zeros_like(x, dtype=torch.int32)
        else:
            r = s * x.abs() / norm
            low = torch.floor(r)
            up = torch.rand(x.shape, generator=self.generator(cid, x.device), device=x.device) < (r - low)
            level = ((low + up.to(r.dtype)) * torch.sign(x)).to(torch.int32)
        bits = self.d * math.ceil(math.log2(2 * s + 1)) + 32
        return Payload(tensors={"norm": norm.reshape(1), "level": level}, bits=bits)

    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        s = int(self.hp["s"])
        vec = payload.tensors["norm"] * payload.tensors["level"].to(torch.float32) / s
        return self.unflatten(vec, global_params)
