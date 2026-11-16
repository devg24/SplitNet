"""Lightweight CIFAR-10 data loader with zero external dependencies.

Uses torchvision if available; otherwise loads directly from the official
CIFAR-10 Python pickle files (and downloads the canonical archive if missing).
"""
import hashlib
from pathlib import Path
import pickle
import tarfile
import urllib.request

import numpy as np
import torch

CIFAR10_URL = "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"


class CIFAR10Dataset:
    """Minimal CIFAR-10 container matching torchvision.datasets.CIFAR10 interface."""

    def __init__(self, data_root="data", train=False, download=True):
        self.data_root = Path(data_root)
        self.train = train
        batches_dir = self.data_root / "cifar-10-batches-py"

        if not batches_dir.is_dir():
            if not download:
                raise FileNotFoundError(f"CIFAR-10 not found at {batches_dir}")
            self._download_and_extract()

        if train:
            file_names = [f"data_batch_{i}" for i in range(1, 6)]
        else:
            file_names = ["test_batch"]

        data_arrays = []
        self.targets = []
        for name in file_names:
            file_path = batches_dir / name
            with open(file_path, "rb") as f:
                entry = pickle.load(f, encoding="bytes")
            data_arrays.append(entry[b"data"])
            self.targets.extend(entry[b"labels"])

        # Shape: (N, 32, 32, 3) in uint8 to match torchvision.datasets.CIFAR10.data
        raw_stacked = np.vstack(data_arrays)
        self.data = raw_stacked.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    def __len__(self):
        return len(self.targets)

    def _download_and_extract(self):
        self.data_root.mkdir(parents=True, exist_ok=True)
        archive_path = self.data_root / "cifar-10-python.tar.gz"

        if not archive_path.is_file():
            print(f"Downloading CIFAR-10 archive to {archive_path}...")
            urllib.request.urlretrieve(CIFAR10_URL, archive_path)

        # Verify MD5
        md5 = hashlib.md5()
        with open(archive_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                md5.update(chunk)
        if md5.hexdigest() != CIFAR10_MD5:
            raise ValueError(f"CIFAR-10 archive MD5 mismatch: {md5.hexdigest()} != {CIFAR10_MD5}")

        print(f"Extracting {archive_path}...")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(self.data_root)
        print("CIFAR-10 ready.")


def get_cifar10(data_root="data", train=False, download=True):
    """Return a CIFAR-10 dataset object with .data and .targets."""
    try:
        from torchvision.datasets import CIFAR10
        return CIFAR10(root=data_root, train=train, download=download)
    except ImportError:
        return CIFAR10Dataset(data_root=data_root, train=train, download=download)
