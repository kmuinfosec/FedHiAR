We provide the code of FedHiAR and of the compared methods. The datasets, model architecture and hyperparameters are described in detail in the paper.

Requirements: Python 3.12, PyTorch 2.x, gcc (the entropy coder in coder/ is compiled on first use), and the packages in requirement.txt. dNNC additionally needs NNCodec 2.1.3 (pip install nncodec==2.1.3).

Datasets (not included; download them from their authors and place them as below):
  Edge-IIoTset   data/raw/edge-iiotset/DNN-EdgeIIoT-dataset.csv
  NF-ToN-IoT-v2  data/raw/ton-iot-v2/NF-ToN-IoT-v2.csv
  CICIoT2023     data/raw/ciciot2023/MERGED_CSV.zip

Preprocess each dataset once and split its training set across 20 and 100 clients (IID, Dirichlet 0.5 and 0.1):

python utils/preprocess.py --dataset edge-iiotset
python utils/make_partitions.py --dataset edge-iiotset --num-clients 20
python utils/make_partitions.py --dataset edge-iiotset --num-clients 100

(the same for ton-iot-v2 and ciciot2023). The preprocessing checks the checksum of the downloaded file.

For 20 clients with full participation and Dirichlet (0.1) split, you can run the code below.

FedHiAR:
python main_fed.py --method fedhiar --dataset edge-iiotset --iid Dirichlet --rule_arg 0.1 --num_users 20 --frac 1.0 --epochs 300 --lr 0.1 --local_ep 1 --local_bs 100 --seed 0 --gpu 0

python main_fed.py --method fedhiar --dataset ton-iot-v2 --iid Dirichlet --rule_arg 0.1 --num_users 20 --frac 1.0 --epochs 300 --lr 0.1 --local_ep 1 --local_bs 100 --seed 0 --gpu 0

python main_fed.py --method fedhiar --dataset ciciot2023 --iid Dirichlet --rule_arg 0.1 --num_users 20 --frac 1.0 --epochs 300 --lr 0.1 --local_ep 1 --local_bs 100 --seed 0 --gpu 0

For 100 clients with 10% participation, use --num_users 100 --frac 0.1. For the IID split, use --iid iid.

The compared methods run with the same command and --method fedavg, fedavgm, fedprox, scaffold, fedef_sign, fedef_topk, fedpaq, tcs, fedsmu or dnnc. Settings that differ by dataset (see the paper):
  scaffold  --lr 0.03 on edge-iiotset (0.01 with Dirichlet 0.1), --lr 0.01 on ciciot2023,
            --lr 0.1 on ton-iot-v2 (0.003 with Dirichlet 0.1 and 100 clients)
  fedsmu    --gamma1 0.0075 on edge-iiotset
  dnnc      --qp -14 on ciciot2023

FedHiAR uses lambda = 2 (lambda = 3 for layers with more than 5,000 entries), server momentum beta = 0.5 and history depth up to 8 (--lam, --lam_big, --server_mom, --l_max). The reported uplink is the size of the actual arithmetic code of every message (coder/fedhiar_coder.c); each message is decoded again and "coder mismatches 0" confirms that the coding is lossless. The simulation assumes that every message is delivered.

Each run writes rounds.csv (macro-F1 and uplink per round), summary.json and the final model to results/ (or --filepath). Several seeds can be trained together, e.g. --seed 0 1 2 3 4.
