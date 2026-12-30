import json

import numpy as np

from experiment import loader, metrics, predict, setup, requires_weather


def main():
    args, cfg, data, net = setup(train=False)
    batches = loader(data, cfg, "test", args.batch_size)
    predictions, targets = predict(net, batches, args.device)
    p, y = map(data.inverse, (predictions, targets))
    report = metrics(p, y)
    report["protocol"] = {
        key: cfg["model"][key] for key in ("source_weather_mode", "advection_weather_mode")
    }
    report["protocol"]["input_scope"] = (
        "history_and_prediction_window_observations" if requires_weather(cfg) else "history_only"
    )
    report["checkpoint"] = args.checkpoint.name
    np.save(args.out / "prediction.npy", p.transpose(0, 1).numpy())
    np.save(args.out / "truths.npy", y.transpose(0, 1).numpy())
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
