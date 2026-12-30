import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data_loader import KnowAir, prepare
from model import Model

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "datasets" / "KnowAir"
DEFAULT_CONFIG = ROOT / "configs" / "run.yaml"


def config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    m = cfg["model"]
    if m["horizon"] != 24 or m["interval_hours"] != 3:
        raise ValueError("KnowAir requires 24 steps at 3 h in this release")
    for key in ("source_weather_mode", "advection_weather_mode"):
        if m[key] not in ("daily_repeat", "persistence", "weather"):
            raise ValueError(f"Invalid {key}")
    return cfg


def requires_weather(cfg):
    return any(
        cfg["model"][k] == "weather"
        for k in ("source_weather_mode", "advection_weather_mode")
    )


def profile(cfg):
    return "run" if cfg["model"] == config(DEFAULT_CONFIG)["model"] else "custom"


def build_model(cfg, data, graph=DEFAULT_DATA / "graph_data.npz"):
    with np.load(graph, allow_pickle=False) as g:
        return Model(
            adj_mx=g["adj_mx"],
            edge_index=g["edge_index"].T,
            edge_attr=g["edge_attr"],
            node_attr=g["node_attr"],
            wind_mean=data.mean,
            wind_std=data.std,
            num_nodes=184,
            input_dim=6,
            output_dim=1,
            rnn_units=64,
            cheb_k=2,
            **cfg["model"],
        ).float()


def loader(data, cfg, split, batch_size=None):
    training = split == "train"
    return DataLoader(
        data.split(split, observed=requires_weather(cfg)),
        batch_size=batch_size or cfg["train"]["batch_size"],
        shuffle=training,
        drop_last=training,
        num_workers=0,
    )


def setup(train):
    parser = argparse.ArgumentParser(description="AirDDE / KnowAir")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA / "KnowAir.npy")
    parser.add_argument("--graph", type=Path, default=DEFAULT_DATA / "graph_data.npz")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out", type=Path, help="New run directory; existing paths are not overwritten"
    )
    if not train:
        parser.add_argument(
            "--checkpoint",
            type=Path,
            required=True,
            help="Path to best.pt saved by train.py with the same model configuration",
        )
        parser.add_argument("--batch-size", type=int, help="Override evaluation batch size")
    args = parser.parse_args()
    cfg = config(args.config)
    seed = cfg["train"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    name = profile(cfg)
    print(
        "Protocol:",
        name,
        "source:",
        cfg["model"]["source_weather_mode"],
        "advection:",
        cfg["model"]["advection_weather_mode"],
    )
    data = KnowAir(args.data)
    net = build_model(cfg, data, args.graph).to(args.device)
    if not train:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if ckpt.get("model_config") != cfg["model"]:
            raise ValueError("Checkpoint and requested model/weather configuration differ")
        net.load_state_dict(ckpt["state_dict"], strict=True)
    if args.out is None:
        args.out = Path("runs") / ("train" if train else "eval") / name
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("Output:", args.out, flush=True)
    return args, cfg, data, net


def huber(pred, target, delta):
    valid = target >= 1e-4
    error = torch.nn.functional.huber_loss(pred, target, delta=delta, reduction="none")
    return error.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def predict(net, batches, device):
    net.eval()
    preds = []
    labels = []
    for batch in batches:
        inputs, y = prepare(batch, device)
        preds.append(net(**inputs).cpu())
        labels.append(y.cpu())
    return torch.cat(preds, 1), torch.cat(labels, 1)


def metrics(pred, true):
    results = {}
    for key, part in [
        ("day1", slice(0, 8)),
        ("day2", slice(8, 16)),
        ("day3", slice(16, 24)),
        ("overall", slice(None)),
    ]:
        p, y = pred[part].double(), true[part].double()
        if not torch.isfinite(p).all() or not torch.isfinite(y).all():
            raise FloatingPointError("Nonfinite predictions or targets")
        mask = y >= 1e-4
        if not mask.any():
            raise ValueError("No valid targets")
        err = (p - y).abs()
        ratio = err / ((p.abs() + y.abs()) / 2 + 1e-8)
        valid = err[mask]
        results[key] = {
            "mae": valid.mean().item(),
            "rmse": valid.square().mean().sqrt().item(),
            "smape_masked": ratio[mask].mean().item(),
            "smape_legacy": ratio.mean().item(),
            "valid": int(mask.sum()),
            "total": y.numel(),
        }
    return results
