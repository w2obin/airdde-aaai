import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Recompute evaluation metrics from saved predictions and raw KnowAir targets."
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/KnowAir/KnowAir.npy")
    args = parser.parse_args()
    report = json.loads((args.run / "metrics.json").read_text())
    raw = np.load(args.data, allow_pickle=False, mmap_mode="r")
    p = np.load(args.run / "prediction.npy", allow_pickle=False, mmap_mode="r")
    y = np.load(args.run / "truths.npy", allow_pickle=False, mmap_mode="r")
    if not (p.shape == y.shape == (2875, 24, 184)):
        raise ValueError("Expected 2875 complete 72-hour windows")
    original = raw[np.arange(8790, 11665)[:, None] + np.arange(24), :, -1]
    np.testing.assert_allclose(y, original, atol=1e-4, rtol=1e-6)
    np.testing.assert_array_equal(y >= 1e-4, original >= 1e-4)
    for key, part in [
        ("day1", slice(0, 8)),
        ("day2", slice(8, 16)),
        ("day3", slice(16, 24)),
        ("overall", slice(None)),
    ]:
        pred, target = p[:, part].astype("float64"), original[:, part]
        valid = target >= 1e-4
        if valid.sum() != report[key]["valid"] or valid.size != report[key]["total"]:
            raise ValueError("Target mask mismatch")
        err = np.abs(pred - target)
        ratio = err / ((np.abs(pred) + np.abs(target)) / 2 + 1e-8)
        for metric, value in [
            ("mae", err[valid].mean()),
            ("rmse", np.sqrt((err[valid] ** 2).mean())),
            ("smape_masked", ratio[valid].mean()),
            ("smape_legacy", ratio.mean()),
        ]:
            np.testing.assert_allclose(value, report[key][metric], atol=1e-5, rtol=1e-6)
        print("PASS", key, "valid targets:", valid.sum())


if __name__ == "__main__":
    main()
