"""SCAFFOLD (Karimireddy et al., ICML 2020), Algorithm 1.

Client i, starting from the global model x with control variates c (server) and c_i (client):
    local steps   gradient g_i(y) is replaced by g_i(y) - c_i + c
    control       Option II (the paper's choice in all its experiments, default):
                      c_i+ = c_i - c + (x - y_i) / (K_i * eta_l)
                  K_i = the client's number of local steps (clients differ in size), eta_l the
                  local learning rate; valid for plain SGD steps (the local optimizer here)
                  Option I: c_i+ = full local gradient at x (computed by the engine,
                  models/Update.py full_gradients; does not depend on the local optimizer)
    upload        (dy_i, dc_i) = (y_i - x, c_i+ - c_i);  then c_i <- c_i+
Server, with S the participating clients and N all clients:
    x <- x + eta_g * mean_S(dy_i),   c <- c + (|S| / N) * mean_S(dc_i)

Uplink: dy and dc, 32 bits each per parameter. Downlink: the model and c.

Hyper-parameters
  eta_g   global step size; 1 as in all experiments of the paper
  option  "II" (paper) | "I"
"""

from __future__ import annotations

import torch

from .base import FederatedAlgorithm, Params, Payload


class Scaffold(FederatedAlgorithm):
    name = "scaffold"
    default_hparams = {"eta_g": 1.0, "option": "II"}

    def setup(self, global_params: Params) -> None:
        super().setup(global_params)
        if self.hp["option"] not in ("I", "II"):
            raise ValueError("scaffold: option must be 'I' or 'II'")
        self.needs_full_grad = self.hp["option"] == "I"
        self.needs_local_info = self.hp["option"] == "II"
        self.c = {k: torch.zeros_like(v) for k, v in global_params.items()}
        self.ci: dict[int, Params] = {}
        self._c_plus: dict[int, Params] = {}

    def _client_c(self, cid: int) -> Params:
        if cid not in self.ci:
            self.ci[cid] = {k: torch.zeros_like(v) for k, v in self.c.items()}
        return self.ci[cid]

    # ---- engine hooks ---------------------------------------------------------------------
    def set_full_grad(self, cid: int, grad: Params) -> None:        # Option I
        self._c_plus[cid] = grad

    def set_local_info(self, steps: list[int], lr: float) -> None:    # Option II
        self._steps, self._lr = steps, lr

    # ---- client side --------------------------------------------------------------------
    def grad_correction(self, cid: int) -> Params:
        ci = self._client_c(cid)
        return {k: self.c[k] - ci[k] for k in self.c}

    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        ci = self._client_c(cid)
        if self.hp["option"] == "II":
            k_eta = max(self._steps[cid], 1) * self._lr
            c_plus = {k: ci[k] - self.c[k] - delta[k] / k_eta for k in ci}      # x - y = -delta
        else:
            c_plus = self._c_plus.pop(cid)
        tensors = {**{f"dy::{k}": v.detach().clone() for k, v in delta.items()},
                   **{f"dc::{k}": (c_plus[k] - ci[k]).detach().clone() for k in ci}}
        self.ci[cid] = c_plus
        return Payload(tensors=tensors, bits=64 * self.d)

    # ---- server side ----------------------------------------------------------------------
    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        return payload.tensors

    def aggregate(self, global_params: Params, deltas: list[Params], sizes: list[int]) -> Params:
        n, eta_g = len(deltas), float(self.hp["eta_g"])
        new = {}
        for k, g in global_params.items():
            new[k] = g + eta_g * torch.stack([d[f"dy::{k}"] for d in deltas]).mean(0)
            self.c[k] = self.c[k] + (n / self.num_clients) * torch.stack(
                [d[f"dc::{k}"] for d in deltas]).mean(0)
        return new

    def downlink_bits(self, global_params: Params) -> int:
        return 64 * self.d
