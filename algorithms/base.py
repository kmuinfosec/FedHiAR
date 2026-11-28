"""Interface every federated algorithm implements.

One round, as the engine (models/Server.py) runs it:

    server : algo.begin_round(rnd)
    client : delta_i = local_train(global model)            # done by the engine, for all
                                                             # clients at once (models/Update.py)
             payload = algo.encode(cid, delta_i, global)     # client side
    server : delta_hat = algo.decode(cid, payload, global)  # server side
             new_global = algo.aggregate(global, [delta_hat_i], sizes)

encode() runs "on the client" and may use only what that client holds; decode() runs "on
the server" and receives only the payload and what the server holds. Whatever decode() needs
must travel in the payload (and be counted in its bits) or be derivable from server state.

Hooks that change local training (all optional):
  prox_mu()              FedProx: the local loss gets + mu/2 ||w - w_global||^2
  grad_correction(cid)   SCAFFOLD: added to every local gradient
  needs_full_grad        SCAFFOLD Option I: if True, the engine computes each client's full
                         local gradient at the global model before training and passes it to
                         set_full_grad(cid, grad)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

Params = dict[str, torch.Tensor]


@dataclass
class Payload:
    """What one client sends in one round."""
    tensors: dict[str, torch.Tensor]
    bits: int                                     # every transmitted bit
    info: dict = field(default_factory=dict)      # diagnostics, not transmitted


class FederatedAlgorithm:
    name = "base"
    default_hparams: dict = {}
    needs_full_grad = False

    def __init__(self, num_clients: int, **hparams):
        self.num_clients = num_clients
        unknown = set(hparams) - set(self.default_hparams)
        if unknown:
            raise ValueError(f"{self.name}: unknown hyper-parameters {sorted(unknown)}")
        self.hp = {**self.default_hparams, **hparams}

    # ---- lifecycle ------------------------------------------------------------------
    def configure(self, seed: int) -> None:
        self.seed = seed
        self.round = 0

    def setup(self, global_params: Params) -> None:
        """Called once before round 1."""
        self.d = sum(v.numel() for v in global_params.values())

    def begin_round(self, rnd: int) -> None:
        self.round = rnd

    def generator(self, cid: int, device) -> torch.Generator:
        """Random generator seeded by (run seed, round, client)."""
        g = torch.Generator(device=device)
        g.manual_seed((self.seed * 1_000_003 + self.round * 10_007 + cid + 7) % (2 ** 63 - 1))
        return g

    # ---- local training hooks ---------------------------------------------------------
    def prox_mu(self) -> float:
        return 0.0

    def grad_correction(self, cid: int) -> Params | None:
        return None

    def set_full_grad(self, cid: int, grad: Params) -> None:
        pass

    # ---- communication ------------------------------------------------------------------
    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        raise NotImplementedError

    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        raise NotImplementedError

    def downlink_bits(self, global_params: Params) -> int:
        """Bits the server sends to ONE client per round (default: the FP32 model)."""
        return 32 * self.d

    # ---- aggregation ----------------------------------------------------------------------
    def aggregate(self, global_params: Params, deltas: list[Params], sizes: list[int]) -> Params:
        """Default: simple average of the decoded updates, global step 1."""
        return {k: g + torch.stack([d[k] for d in deltas]).mean(0)
                for k, g in global_params.items()}

    # ---- helpers ----------------------------------------------------------------------------
    @staticmethod
    def flatten(p: Params) -> torch.Tensor:
        return torch.cat([v.reshape(-1) for v in p.values()])

    @staticmethod
    def unflatten(vec: torch.Tensor, like: Params) -> Params:
        out, i = {}, 0
        for k, v in like.items():
            n = v.numel()
            out[k] = vec[i:i + n].view_as(v)
            i += n
        return out
