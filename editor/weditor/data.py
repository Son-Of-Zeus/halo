from pathlib import Path

import torch
from torchvision import datasets, transforms

DATA_ROOT = Path(__file__).resolve().parent.parent / "data" / "vision_datasets"
_CACHE = None


def load_mnist(root=None):
    global _CACHE
    if root is None and _CACHE is not None:
        return _CACHE
    root = Path(root) if root is not None else DATA_ROOT
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_ds = datasets.MNIST(root, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root, train=False, download=True, transform=transform)

    def materialize(ds):
        x = ds.data.float().div_(255.0).sub_(0.1307).div_(0.3081).unsqueeze(1).clone()
        return x, ds.targets.clone()

    data = {
        "train": materialize(train_ds),
        "test": materialize(test_ds),
    }
    perm = torch.randperm(10000, generator=torch.Generator().manual_seed(1234))
    data["probe_ids"] = perm[:2000]
    data["hidden_ids"] = perm[2000:]
    data["probe"] = (data["test"][0][data["probe_ids"]], data["test"][1][data["probe_ids"]])
    data["hidden"] = (data["test"][0][data["hidden_ids"]], data["test"][1][data["hidden_ids"]])
    if root == DATA_ROOT:
        _CACHE = data
    return data


def synthetic_data(n_train=256, n_test=128, seed=999):
    g = torch.Generator().manual_seed(seed)
    xtr = torch.randn(n_train, 1, 28, 28, generator=g)
    ytr = torch.randint(0, 10, (n_train,), generator=g)
    xte = torch.randn(n_test, 1, 28, 28, generator=g)
    yte = torch.randint(0, 10, (n_test,), generator=g)
    half = n_test // 2
    return {
        "train": (xtr, ytr),
        "test": (xte, yte),
        "probe_ids": torch.arange(half),
        "hidden_ids": torch.arange(half, n_test),
        "probe": (xte[:half], yte[:half]),
        "hidden": (xte[half:], yte[half:]),
    }
