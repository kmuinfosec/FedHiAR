"""Methods selectable with --method in main_fed.py: name -> (class, hyper-parameters).
Hyper-parameters not listed take the class defaults; main_fed.py can override some (see its --help)."""

from .base import FederatedAlgorithm, Payload
from .dnnc import DNNC
from .fedavg import FedAvg
from .fedef import FedEF
from .fedhiar import FedHiAR
from .fedpaq import FedPAQ
from .fedprox import FedProx
from .fedsmu import FedSMU
from .scaffold import Scaffold
from .tcs import TCS

METHODS = {
    "fedhiar":    (FedHiAR, {}),
    "fedavg":     (FedAvg, {"agg": "samples"}),
    "fedavgm":    (FedAvg, {"agg": "uniform", "server_mom": 0.5}),     # = FedHiAR without compression
    "fedprox":    (FedProx, {"mu": 0.001}),
    "scaffold":   (Scaffold, {"eta_g": 1.0, "option": "II"}),
    "fedef_sign": (FedEF, {"compressor": "sign", "eta": 1.0}),
    "fedef_topk": (FedEF, {"compressor": "topk", "k": 0.01, "eta": 1.0}),
    "fedpaq":     (FedPAQ, {"s": 1}),
    "tcs":        (TCS, {"phi_global": 0.01, "phi_local": 0.001, "warmup": 5}),
    "fedsmu":     (FedSMU, {"beta1": 0.9, "beta2": 0.9, "gamma1": 0.015, "gamma2": 0.01}),
    "dnnc":       (DNNC, {"qp": -6}),                                    # needs NNCodec 2.1.3
}


def build_algorithm(method: str, num_clients: int, **overrides) -> FederatedAlgorithm:
    cls, hp = METHODS[method]
    return cls(num_clients, **{**hp, **overrides})


__all__ = ["METHODS", "FederatedAlgorithm", "Payload", "build_algorithm"]
