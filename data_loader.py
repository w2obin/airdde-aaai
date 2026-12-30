from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = {"train": (0, 5844), "val": (5844, 8766), "test": (8766, 11688)}
HISTORY = HORIZON = 24


def weather_columns(raw):
    u, v = raw[..., 0], raw[..., 1]
    speed = np.hypot(u, v) * 3.6
    direction = 90 - np.rad2deg(np.arctan2(-v, -u))
    direction[direction <= 0] += 360
    direction[speed == 0] = 0
    return np.stack((raw[..., 3], raw[..., 9], raw[..., 6], speed, direction), axis=-1)


class KnowAir:
    def __init__(self, path):
        self.raw = np.load(Path(path), allow_pickle=False, mmap_mode="r")
        if self.raw.shape != (11688, 184, 18):
            raise ValueError("Expected KnowAir array [11688,184,18]")
        train = self.raw[: SPLITS["train"][1]]
        features = np.concatenate((train[..., -1:], weather_columns(train)), axis=-1).reshape(-1, 6)
        self.mean = features.mean(0)
        self.std = features.std(0)
        if not (
            np.isfinite(self.mean).all() and np.isfinite(self.std).all() and (self.std > 0).all()
        ):
            raise ValueError("Invalid training statistics")

    def split(self, name, observed=False):
        start, end = SPLITS[name]
        return Windows(self.raw[start:end], self.mean, self.std, observed)

    def inverse(self, pm):
        return pm * float(self.std[0]) + float(self.mean[0])


class Windows(Dataset):
    def __init__(self, raw, mean, std, observed=False):
        self.observed = observed
        limit = len(raw) if observed else len(raw) - HORIZON
        self.pm = ((raw[..., -1:] - mean[0]) / std[0]).astype("float32")
        self.weather = ((weather_columns(raw[:limit]) - mean[1:]) / std[1:]).astype("float32")
        if not np.isfinite(self.pm).all() or not np.isfinite(self.weather).all():
            raise ValueError("Nonfinite data")

    def __len__(self):
        return len(self.pm) - HISTORY - HORIZON + 1

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        t = index + HISTORY
        history = np.concatenate((self.pm[index:t], self.weather[index:t]), axis=-1)
        sample = {"history": history, "target": self.pm[t : t + HORIZON].copy()}
        if self.observed:
            sample["weather"] = self.weather[t : t + HORIZON].copy()
        return sample


def prepare(batch, device):
    def time_major(key):
        return batch[key].transpose(0, 1).to(device=device, dtype=torch.float32)

    inputs = {"x": time_major("history")}
    if "weather" in batch:
        inputs["weather"] = time_major("weather")
    return inputs, time_major("target").squeeze(-1)
