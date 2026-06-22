# Federated Learning with Embedded Devices using Flower

## What this project does

This repository trains convolutional neural networks on **CIFAR-10** using **federated learning**. Instead of sending raw images to a central server, each **client** (here, a Raspberry Pi or similar device) keeps its data partition locally and only exchanges model updates. The server aggregates those updates with **FedAvg** so the global model improves across rounds without centralizing the training data.

Four model architectures are included so you can compare capacity and the effect of self-attention under federated training (see [Models](#models)).

## How it works

1. **Data**: CIFAR-10 is split into disjoint partitions (one per device) with `generate_dataset.py`. Each partition is copied to the corresponding Raspberry Pi.
2. **SuperLink** (laptop): Long-running coordinator that exposes the Control API for your run.
3. **SuperNodes** (Pis): Each runs `flower-supernode`, points at the SuperLink, and passes `dataset-path` in `--node-config` so the client knows where its local partition lives.
4. **Run**: From the project directory on the laptop, `flwr run` starts the Flower app: the **ServerApp** (`fedavg/server_app.py`) runs **FedAvg** for several rounds; each round, **ClientApp** (`fedavg/client_app.py`) trains/evaluates on local data and returns weights and metrics.
5. **Artifacts**: Each run writes to `flwr_runs/{dataset-name}_{timestamp}/` (model, metrics, config); set `dataset-name` in [pyproject.toml](pyproject.toml) (see `fedavg/run_artifacts.py`).

## Models

The architecture for a run is selected with `model-architecture` in [pyproject.toml](pyproject.toml) (`[tool.flwr.app.config]`) and instantiated by `create_model()` in `fedavg/task.py`. Four architectures are available:

| `model-architecture` | Class | Description |
| --- | --- | --- |
| `baseline` | `BaselineNet` | Small LeNet-style CNN (PyTorch "60 Minute Blitz" baseline). |
| `attention` | `AttnNet` | CNN backbone with multi-head self-attention before classification. |
| `resnet` | `ResNet` | Residual CNN backbone **without** attention — a clean ablation baseline. |
| `res-attention` | `ResAttentionNet` | Residual CNN backbone **with** multi-head self-attention. |

We ran the federation once per architecture, producing **four runs** (one per model) under `flwr_runs/`. `evaluate_final_models.py` re-evaluates those four saved final models on every client partition (accuracy + macro-F1).

## Repository layout

```
Federated_Learning
├── fedavg/
│   ├── client_app.py   # ClientApp: local train/eval
│   ├── server_app.py   # ServerApp: FedAvg orchestration
│   ├── task.py         # Models, data loading, train/test
│   └── run_artifacts.py
├── generate_dataset.py       # Partition CIFAR-10 for each SuperNode
├── evaluate_final_models.py  # Post-hoc eval of the four saved final models
├── pyproject.toml
└── README.md
```

## Getting started (laptop)

Clone or copy this project onto the machine that will run the SuperLink and `flwr run`, then install:

```bash
pip install -e .
```


## Preparing data on each device

Unless each device already has images, partition CIFAR-10 and copy one folder per Pi. This setup uses **two** Pis, so create two partitions:

```shell
# Two partitions for two SuperNodes
python generate_dataset.py --num-supernodes=2
```

This creates directories `datasets/cifar10_part_1` and `datasets/cifar10_part_2`. Copy each partition to the matching device, for example:

```shell
# Send Part 1 to Pi 1
scp -r datasets/cifar10_part_1 <user>@<host>:/path/on/pi1/

# Send Part 2 to Pi 2
scp -r datasets/cifar10_part_2 <user>@<host>:/path/on/pi2/
```


## Running federated learning on Raspberry Pis

The steps below match this setup: **one laptop** runs SuperLink and the Flower app; **two Raspberry Pis** each run a SuperNode with a different local dataset path. Replace IPs, usernames, and paths with your own.

### On the laptop — SuperLink

```shell
flower-superlink --insecure
```

Leave this process running. Note the laptop's IP address on the LAN (the Pis must reach it on the SuperLink port, default **9092**).

### On each Raspberry Pi — SuperNode

Install client-side dependencies in your Pi environment:

```shell
pip install -U flwr
pip install torch torchvision datasets
```

**Two Pis** (SuperLink at `192.168.x.x`; adjust `dataset-path` to where you copied each partition):

**Pi 1:**

```shell
flower-supernode --insecure --superlink="192.168.x.x:9092" \
  --node-config="dataset-path='/home/admin/fed_learning/cifar10_part_1'"
```

**Pi 2:**

```shell
flower-supernode --insecure --superlink="192.168.x.x:9092" \
  --node-config="dataset-path='/home/admin/fed_learning/cifar10_part_2'"
```


### On the laptop — Flower configuration and app run

Point `flwr` at your SuperLink's Control API. List the config file location:

```shell
flwr config list
```

On **Windows**, that command prints where `config.toml` lives; this worked for editing it:

```shell
notepad C:\Users\<your-username>\.flwr\config.toml
```

(Adjust the path to match your user folder, or open the file shown by `flwr config list`.)

Add a SuperLink connection (example paths from Flower docs):

```toml
[superlink.embedded-federation]
address = "127.0.0.1:9093"  # Control API of your SuperLink
insecure = true
```

Pick the architecture for the run by setting `model-architecture` in [pyproject.toml](pyproject.toml), then start the app from the **project root** (with SuperLink and SuperNodes already running):

```shell
flwr run . embedded-federation --stream
```

`--stream` prints logs from the run to your terminal. You can omit it if you do not need streaming output. To reproduce all four model runs, repeat this once per `model-architecture` value.


## Evaluating the saved models

After the runs finish, re-evaluate each saved final model on every client partition:

```shell
python evaluate_final_models.py --num-partitions=2
```

This loads each run's `{dataset}_final_model.pt`, runs `test()` on every partition, and writes a `{dataset}_posthoc_eval.json` per run plus a combined `flwr_runs/posthoc_eval_summary.json` (accuracy, macro-F1, loss — per client and aggregate). Use `--run-dir` to target specific run folders and `--partitions-root` to point at where your `cifar10_part_*` folders live.


## Embedded Federated AI (details)

For this project we use the CIFAR-10 dataset: 10 classes of `32×32` RGB images (60k train, 10k test). Hyperparameters such as rounds, batch size, and learning rate are set in [pyproject.toml](pyproject.toml) under `[tool.flwr.app.config]`.

When using `--node-config`, the `dataset-path` value is delivered to each SuperNode so the `ClientApp` can load the correct local partition.

Run parameters are configured in `pyproject.toml` (e.g. `num-server-rounds`, `fraction-evaluate`, `local-epochs`, `learning-rate`, `batch-size`, `model-architecture`).
</content>
</invoke>
