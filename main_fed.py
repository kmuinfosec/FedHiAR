"""Federated training of one method on one dataset and client partition (see readme.txt)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from algorithms import METHODS, build_algorithm  # noqa: E402
from models.Server import RunConfig, run_federated  # noqa: E402

# method hyper-parameters that can be set from the command line: option -> (hyper-parameter, methods)
OVERRIDES = {"lam": ("lam", ["fedhiar"]), "lam_big": ("lam_big", ["fedhiar"]), "l_max": ("l_max", ["fedhiar"]),
             "server_mom": ("server_mom", ["fedhiar", "fedavgm"]), "mu": ("mu", ["fedprox"]),
             "gamma1": ("gamma1", ["fedsmu"]), "qp": ("qp", ["dnnc"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=list(METHODS), default="fedhiar")
    p.add_argument("--dataset", choices=["edge-iiotset", "ton-iot-v2", "ciciot2023"], required=True)
    p.add_argument("--iid", choices=["iid", "Dirichlet"], default="iid")
    p.add_argument("--rule_arg", type=float, choices=[0.5, 0.1], default=0.5, help="Dirichlet concentration alpha")
    p.add_argument("--num_users", type=int, default=20, help="number of clients N (20 or 100)")
    p.add_argument("--frac", type=float, default=1.0, help="share of clients per round")
    p.add_argument("--epochs", type=int, default=300, help="communication rounds")
    p.add_argument("--lr", type=float, default=0.1, help="local SGD learning rate")
    p.add_argument("--local_ep", type=int, default=1)
    p.add_argument("--local_bs", type=int, default=100)
    p.add_argument("--seed", type=int, nargs="+", default=[0], help="one or more seeds (trained together)")
    p.add_argument("--gpu", type=int, default=0, help="GPU id, -1 for the CPU")
    p.add_argument("--filepath", type=Path, default=None, help="output directory (default: results/...)")
    p.add_argument("--lam", type=float, help="FedHiAR: lambda of the small layers (2)")
    p.add_argument("--lam_big", type=float, help="FedHiAR: lambda of the layers with more than 5,000 entries (3)")
    p.add_argument("--l_max", type=int, help="FedHiAR: largest history depth (8)")
    p.add_argument("--server_mom", type=float, help="FedHiAR / FedAvgM: server momentum beta (0.5)")
    p.add_argument("--mu", type=float, help="FedProx: proximal weight (0.001)")
    p.add_argument("--gamma1", type=float, help="FedSMU: global learning rate gamma1 (0.015)")
    p.add_argument("--qp", type=int, help="dNNC: quantization parameter (-6)")
    a = p.parse_args()

    over = {}
    for opt, (hp, methods) in OVERRIDES.items():
        v = getattr(a, opt)
        if v is not None:
            if a.method not in methods:
                p.error(f"--{opt} applies to {', '.join(methods)} only")
            over[hp] = v
    scenario = "iid" if a.iid == "iid" else f"dir{a.rule_arg:g}"
    out = a.filepath or ROOT / "results" / f"{a.dataset}_{scenario}_N{a.num_users}_frac{a.frac:g}" / a.method
    cfg = RunConfig(dataset=a.dataset, scenario=scenario, method=a.method, seeds=a.seed, rounds=a.epochs,
                    local_epochs=a.local_ep, batch_size=a.local_bs, lr=a.lr, num_clients=a.num_users,
                    participation=a.frac, device="cpu" if a.gpu < 0 else f"cuda:{a.gpu}")
    res = run_federated(cfg, lambda: build_algorithm(a.method, a.num_users, **over), out)
    for s in res:
        print(f"seed {s['seed']}: macro-F1 {100 * s['final_test_macro_f1']:.2f}%  "
              f"(mean of the last 10 rounds {100 * s['last10_test_macro_f1']:.2f}%)  "
              f"uplink {s['kb_per_message']:.3f} KB per message"
              + (f"  coder mismatches {s['coder_mismatches']}" if "coder_mismatches" in s else ""))
    print("results:", out)


if __name__ == "__main__":
    main()
