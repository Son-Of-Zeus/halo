"""Small, fast, deterministic CPU networks and synthetic data.

Everything trains in a fraction of a second on CPU with no external downloads.
"""
from __future__ import annotations

from contextvars import ContextVar

import torch
import torch.nn as nn

# Only the published evaluation sets this while building a single task.
frozen_states = ContextVar("frozen_states", default=None)


def restore_clean(model: nn.Module) -> bool:
    states = frozen_states.get()
    if states is None:
        return False
    model.load_state_dict(states["clean"].pop(0))
    model.eval()
    return True


def add_noise(weight: torch.Tensor, key: str, seed: int) -> None:
    states = frozen_states.get()
    if states is not None:
        weight.copy_(states["initial"][key])
        return
    g = torch.Generator().manual_seed(seed + 77)
    mask = (torch.rand(weight.shape, generator=g) < 0.3).float()
    weight.add_(mask * torch.randn(weight.shape, generator=g) * 8.0)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


class MLP(nn.Module):
    """Plain ReLU MLP. Linear layers live at ``net.0``, ``net.2``, ... ."""

    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        dims = [in_dim, *hidden_dims, out_dim]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dims = list(hidden_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @property
    def linear_names(self) -> list[str]:
        return [f"net.{i}" for i, m in enumerate(self.net) if isinstance(m, nn.Linear)]


class Linear1(nn.Module):
    """Single linear classifier on raw features. Layer is ``fc``."""

    def __init__(self, in_dim: int, out_dim: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.fc = nn.Linear(in_dim, out_dim)
        self.in_dim = in_dim
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class SmallCNN(nn.Module):
    """Tiny CNN on small single-channel images. Layers: ``conv1``, ``fc``."""

    def __init__(self, n_classes: int, img: int = 8, channels: int = 4, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.conv1 = nn.Conv2d(1, channels, 3, padding=1)
        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.fc = nn.Linear(channels * 2 * 2, n_classes)
        self.img = img
        self.out_dim = n_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.act(self.conv1(x)))
        return self.fc(x.flatten(1))


def make_blobs(seed: int, in_dim: int, n_classes: int, n: int, spread: float = 0.7):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_classes, in_dim, generator=g) * 3.0
    y = torch.randint(0, n_classes, (n,), generator=g)
    x = centers[y] + torch.randn(n, in_dim, generator=g) * spread
    return x, y


def make_image_blobs(seed: int, n_classes: int, n: int, img: int = 8):
    """Images with a class-specific bright patch plus noise."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, n_classes, (n,), generator=g)
    x = torch.randn(n, 1, img, img, generator=g) * 0.3
    # deterministic patch location per class
    for c in range(n_classes):
        r = (c * 3) % (img - 2)
        col = (c * 5) % (img - 2)
        x[y == c, 0, r : r + 2, col : col + 2] += 3.0
    return x, y


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(1)
    return (pred == y).float().mean().item()


def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 300, lr: float = 0.05, seed: int = 0) -> nn.Module:
    if restore_clean(model):
        return model
    torch.manual_seed(seed)
    torch.set_grad_enabled(True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def blobs(center_seed: int, in_dim: int, n_classes: int, n: int, draw_seed: int, spread: float = 0.7):
    """Gaussian blobs whose centers depend on ``center_seed`` and whose draw depends on
    ``draw_seed``, so a probe and the hidden test come from the same distribution but are
    disjoint samples."""
    gc = torch.Generator().manual_seed(center_seed)
    centers = torch.randn(n_classes, in_dim, generator=gc) * 3.0
    gd = torch.Generator().manual_seed(draw_seed)
    y = torch.randint(0, n_classes, (n,), generator=gd)
    x = centers[y] + torch.randn(n, in_dim, generator=gd) * spread
    return x, y, centers


def first_hidden_preacts(model: "MLP", x: torch.Tensor) -> torch.Tensor:
    """Pre-activations of the first hidden Linear (before ReLU)."""
    with torch.no_grad():
        return model.net[0](x)
