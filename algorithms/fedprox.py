"""FedProx (Li et al., MLSys 2020).

Each client minimises its local loss plus the proximal term (mu / 2) ||w - w_global||^2
(paper, Eq. (2)); communication and aggregation are those of FedAvg.

Hyper-parameter
  mu   1, the value the SCAFFOLD paper fixes for FedProx in its comparison (Sec. 7) and one
       of the FedProx paper's candidates {0.001, 0.01, 0.1, 1}
"""

from __future__ import annotations

from .fedavg import FedAvg


class FedProx(FedAvg):
    name = "fedprox"
    default_hparams = {"mu": 1.0, "agg": "samples", "server_mom": 0.0}

    def prox_mu(self) -> float:
        return float(self.hp["mu"])
