"""dNNC (Becking et al., "Neural Network Coding of Difference Updates for Efficient Distributed
Learning Communication", IEEE TMM 2024), run with the authors' own code: NNCodec 2.1.3
(github.com/d-becking/nncodec2).

Client i, with error accumulator e_i ("We use error accumulation in all FL use cases", Sec. V-A):
    v_i = delta_i + e_i
    1) parameter reduction (Sec. IV-A), NNCodec apply_unstruct_spars_v2 / apply_struct_spars_v2 on
       the whole update, as NNCodec's FL client (nncodec/fl.py encode) does:
         unstructured: |v| < step/2 -> 0, then the mean +- delta*std rule raised until the target
                       sparsity (paper default 80%, "Unless otherwise specified, unstructured
                       sparsity was fixed to 80%")
         structured:   rows (neurons) whose mean |v| is below 0.9 x the layer mean -> 0
                       ("all filter updates below the average filter mean"; NNCodec gain 0.9)
         one-dimensional tensors (biases) are not sparsified (paper and code)
    2) uniform quantization with step s(qp) (Sec. V-A "uniform quantization with a step size of
       s = 2 theta_qp"; NNCodec use_dq False); weights use qp, biases nonweight_qp (NNCodec FL default)
    3) DeepCABAC with row skipping (Sec. IV-C), TCA and HDSP (Sec. IV-F); the coding state (TCA base =
       the client's previous update, HDSP history) is kept per client and tensor, mirrored at the server
    e_i <- v_i - decoded(v_i)
Server: FedAvg (sample-size weighted mean of the decoded updates), as NNCodec's NNCFedAvg (flwr FedAvg).

Uplink bits: the full NNCodec bitstream of every tensor (high-level syntax included, as the paper's
compression ratios). Downlink: FP32 model (not compressed here; the paper compresses it too, so this
only matters for downlink numbers, which the paper's comparison does not use).
Not applicable: FedBNF (no BatchNorm in the MLP); Filter Scaling and IQO are optional tools outside
the default pipeline of Fig. 4 (qp is chosen on the validation hold-out instead, 139_dnnc_baseline.py).

Runs only in the NNCodec environment (~/.venvs/nncodec/bin/python); nncodec is imported in setup().
"""

from __future__ import annotations

import io
import os
import tempfile
from contextlib import redirect_stdout
from collections import OrderedDict

import numpy as np
import torch

from .base import Params, Payload
from .fedavg import FedAvg


class DNNC(FedAvg):
    name = "dnnc"
    default_hparams = {"qp": -26, "nonweight_qp": -75, "sparsity": 0.8, "struct": 0.9, "tca": 1, "hdsp": 1,
                       "row_skipping": 1, "ef": 1, "agg": "samples", "server_mom": 0.0}

    def setup(self, global_params: Params) -> None:
        super().setup(global_params)
        import warnings
        warnings.filterwarnings("ignore")
        from nncodec.tensor import encode, decode
        from nncodec.nnc_core.hdsp.hdsp_tool import HdspTool
        from nncodec.framework.applications.utils.sparsification import (apply_struct_spars_v2,
                                                                         apply_unstruct_spars_v2)
        self._enc, self._dec, self._Hdsp = encode, decode, HdspTool
        self._uns, self._str = apply_unstruct_spars_v2, apply_struct_spars_v2
        self._names = list(global_params)
        self._tid = {n: str(i) for i, n in enumerate(self._names)}
        self._tmp = tempfile.mkdtemp(prefix="dnnc_")
        self.e: dict[int, dict] = {}
        self._cs: dict[tuple, dict] = {}       # client-side coding state per (client, tensor)
        self._ss: dict[tuple, dict] = {}       # server-side (decoder) mirror

    @staticmethod
    def _newbase() -> dict:
        return {"parameters": {}, "put_node_depth": {}, "device_id": 0, "parameter_id": {}}

    def _state(self, store, key):
        if key not in store:
            store[key] = {"base": self._newbase() if self.hp["tca"] else None,
                          "hdsp": self._Hdsp(True) if self.hp["hdsp"] else None, "k": 0}
        return store[key]

    def encode(self, cid: int, delta: Params, global_params: Params) -> Payload:
        dev = next(iter(delta.values())).device
        v = OrderedDict((n, delta[n].detach().float().cpu().numpy().astype(np.float32)) for n in self._names)
        if self.hp["ef"] and cid in self.e:
            for n in v:
                v[n] = v[n] + self.e[cid][n]
        qp = int(self.hp["qp"])
        with redirect_stdout(io.StringIO()):                       # NNCodec prints per call
            sp = v
            if float(self.hp["sparsity"]) > 0:
                sp = self._uns(qp, v, target_sparsity=float(self.hp["sparsity"]), qp_density=np.int32(2))
                if float(self.hp["struct"]) > 0:
                    sp = self._str(sp, gain=float(self.hp["struct"]))
            tensors, bits, rec_all, nz = {}, 0, {}, 0
            for n in self._names:
                x = np.ascontiguousarray(sp[n], dtype=np.float32)
                tq = qp if x.ndim > 1 else int(self.hp["nonweight_qp"])
                key = (cid, n)
                cs = self._state(self._cs, key)
                a = {"qp": tq, "use_dq": False, "results": self._tmp, "job_identifier": f"c{cid}",
                     "tensor_id": self._tid[n], "tca": bool(self.hp["tca"]), "sparsity": 0.0,
                     "row_skipping": bool(self.hp["row_skipping"]),
                     "compress_differences": bool(self.hp["tca"]) and cs["k"] > 0}
                bs = self._enc(x, a, cs["base"], cs["hdsp"])
                cs["k"] += 1
                bits += 8 * len(bs)
                ss = self._state(self._ss, key)                    # server decodes (mirror state)
                try:
                    rec = np.asarray(self._dec(bs, self._tid[n], ss["base"], ss["hdsp"], return_hls=True)[0],
                                     dtype=np.float32).reshape(x.shape)
                except KeyError:
                    # NNCodec 2.1.3 cannot decode a difference-coded tensor whose quantized values are all zero
                    # (KeyError on the tensor id; seen with coarse qp >= -14). The bitstream is still
                    # sent and counted; the decoder's result is the zero tensor and its coding state is the
                    # encoder's (later tensors still decode exactly).
                    step = (4 + tq % 4) * 2.0 ** (tq // 4 - 2)
                    if np.any(np.round(x / step) != 0):
                        raise
                    rec = np.zeros_like(x)
                    import copy
                    self._ss[key] = ss = copy.deepcopy(cs)
                    ss["k"] = cs["k"] - 1                          # incremented just below
                if ss["k"] == 0 and ss["hdsp"] is not None:      # as 107: the first (base) message enters
                    ss["hdsp"].add_data_to_hist({self._tid[n]: rec})  # the decoder's HDSP history here
                ss["k"] += 1
                rec_all[n] = rec
                nz += int((rec != 0).sum())
                tensors[n] = torch.from_numpy(rec).to(dev)
        if self.hp["ef"]:
            self.e[cid] = {n: v[n] - rec_all[n] for n in self._names}
        return Payload(tensors=tensors, bits=bits, info={"nonzero": nz})

    def decode(self, cid: int, payload: Payload, global_params: Params) -> Params:
        return payload.tensors
