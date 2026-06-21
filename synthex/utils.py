"""Small shared utilities: seeding, device selection, and lightweight logging."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """Pick a torch device. ``auto`` uses CUDA if present, else CPU.

    Apple MPS is intentionally avoided by default: the models here are tiny and
    MPS occasionally disagrees with CPU on small ops, which would muddy the
    "is the world model faithful?" measurements.
    """
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def to_serializable(obj: Any) -> Any:
    """Recursively convert dataclasses / numpy types into JSON-friendly values."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(to_serializable(obj), f, indent=2)


def load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


class CSVLogger:
    """Append-only CSV logger. Writes a header on first row."""

    def __init__(self, path: str, fields: list[str]):
        self.path = path
        self.fields = fields
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(",".join(fields) + "\n")

    def log(self, **row: Any) -> None:
        vals = [row.get(k, "") for k in self.fields]
        with open(self.path, "a") as f:
            f.write(",".join(str(v) for v in vals) + "\n")


class Timer:
    """Context manager that prints wall-clock time for a labeled block."""

    def __init__(self, label: str, verbose: bool = True):
        self.label = label
        self.verbose = verbose

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.dt = time.time() - self.t0
        if self.verbose:
            print(f"[time] {self.label}: {self.dt:.1f}s")
