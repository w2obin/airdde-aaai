import json
import time

import torch

from data_loader import prepare
from experiment import huber, loader, metrics, predict, setup


def train_epoch(net, batches, optimizer, data, device, delta):
    net.train()
    total = 0.0
    for batch in batches:
        inputs, labels = prepare(batch, device)
        optimizer.zero_grad(set_to_none=True)
        preds = net(**inputs)
        loss = huber(data.inverse(preds), data.inverse(labels), delta)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(batches)


def main():
    args, cfg, data, net = setup(train=True)
    params = cfg["train"]
    batches = loader(data, cfg, "train")
    val = loader(data, cfg, "val")
    optimizer = torch.optim.Adam(net.parameters(), lr=params["lr"], eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    best = float("inf")
    stale = 0
    for epoch in range(1, params["epochs"] + 1):
        start = time.monotonic()
        train_loss = train_epoch(net, batches, optimizer, data, args.device, params["huber_delta"])
        pred, target = predict(net, val, args.device)
        score = torch.nn.functional.l1_loss(pred, target).item()
        if not torch.isfinite(torch.tensor(score)):
            raise FloatingPointError("Nonfinite validation loss")
        result = metrics(data.inverse(pred), data.inverse(target))
        info = {
            "epoch": epoch,
            "train_huber": train_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "validation_l1": score,
            "validation_mae": {k: v["mae"] for k, v in result.items()},
            "seconds": time.monotonic() - start,
        }
        print(json.dumps(info), flush=True)
        with (args.out / "history.jsonl").open("a") as log:
            log.write(json.dumps(info, allow_nan=False) + "\n")
        scheduler.step(score)
        if score <= best:
            best = score
            stale = 0
            tmp = args.out / "best.pt.tmp"
            torch.save(
                {
                    "model_config": cfg["model"],
                    "state_dict": net.state_dict(),
                    "epoch": epoch,
                    "val_l1": score,
                },
                tmp,
            )
            tmp.replace(args.out / "best.pt")
            (args.out / "best.json").write_text(json.dumps(info, indent=2) + "\n")
        else:
            stale += 1
            if stale >= params["patience"]:
                break


if __name__ == "__main__":
    main()
