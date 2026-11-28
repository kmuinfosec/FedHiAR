"""FedAvg (McMahan et al., AISTATS 2017).

Clients send their full-precision (FP32) update; the server adds the sample-size weighted
average of the updates to the global model: x <- x + sum_i (n_i / n) delta_i.

Hyper-parameter
  agg         "samples" (default, the paper) | "uniform": weight 1/K per participant, the weighting of
              FedHiAR, Fed-EF, TCS, FedPAQ and FedSMU
  server_mom  beta > 0: FedAvgM (Hsu et al., 2019), m <- beta * m + aggregate, x <- x + m;
              agg uniform with beta 0.5 is FedHiAR without compression
"""

from __future__ import annotations

import torch

from .base import FederatedAlgorithm, Params, Payload


class FedAvg(FederatedAlgorithm):
    name = "fedavg"
    default_hparams = {"agg": "samples", "server_mom": 0.0}

    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        return Payload(tensors={k: v.detach().clone() for k, v in delta.items()}, bits=32 * self.d)

    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        return payload.tensors

    def aggregate(self, global_params: Params, deltas: list[Params], sizes: list[int]) -> Params:
        w = torch.tensor(sizes if self.hp["agg"] == "samples" else [1] * len(sizes),
                         dtype=torch.float64)
        w = (w / w.sum()).to(torch.float32).to(next(iter(global_params.values())).device)
        step = {k: torch.tensordot(w, torch.stack([d[k] for d in deltas]), dims=([0], [0]))
                for k in global_params}
        beta = float(self.hp["server_mom"])
        if beta > 0:
            if not hasattr(self, "mom"):
                self.mom = {k: torch.zeros_like(v) for k, v in step.items()}
            self.mom = {k: beta * self.mom[k] + step[k] for k in step}
            step = self.mom
        return {k: g + step[k] for k, g in global_params.items()}
