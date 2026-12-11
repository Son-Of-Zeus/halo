"""Third-party transfer split: REAL pretrained ModelZoo MNIST CNNs (Schuerholt et al., NeurIPS 2022).

The ``transfer`` split trains its own CNN on sklearn digits, so a sceptic can say "you built easy tasks".
This split instead edits CNNs that someone else trained: the MNIST-seed zoo of the ModelZoo dataset
(CC-BY 4.0, https://doi.org/10.5281/zenodo.6632086, file ``mnist_seed.zip`` in Zenodo record 6632087).
Each net is the zoo's "CNN-s": 2,464 parameters, tanh, 28x28 MNIST input normalised with (0.1307, 0.3081)::

    net.0 Conv2d(1,8,5) net.1 MaxPool net.2 Tanh | net.3 Conv2d(8,6,5) net.4 MaxPool net.5 Tanh |
    net.6 Conv2d(6,4,2) net.7 Tanh net.8 Flatten | net.9 Linear(36,20) net.10 Tanh | net.11 Linear(20,10)

(the layer indices are the zoo's own ``module_list.N`` indices). 20 held-out zoo nets are used; they are the
same 20 test-pool nets ``weditor`` kept out of its training pool (seeds 116-135). Clean test accuracy is 0.89-0.93.

Same interface as ``transfer_eval``: a ``Task`` run through ``Episode``/``Sandbox`` (``run_python`` + ``submit``) with a
SMALL ``probe_x``/``probe_y`` (256 MNIST test images, drawn per task from a 2,000-image pool) and a separate
hidden grading split (2,000 other MNIST test images, never put in the sandbox).
Seed range 50000-59999 (disjoint from train 1000-9999, test 20000+, hard 30000+, transfer 40000+).

Where the checkpoints come from (first hit wins; all are verified against the zoo's recorded test accuracy):
  1. ``assets/modelzoo_mnist_pool.npz`` -- the 20 nets (~220 KB), tracked in git so a fresh Brev clone just works,
  2. a cached copy under ``data/cache/modelzoo/`` (or ``$WSP_CACHE_DIR/modelzoo/``),
  3. a local ``mnist_seed.zip`` (``editor/data/raw/`` or the cache dir),
  4. Zenodo: only the 20 needed members are fetched by HTTP range requests (a few hundred KB, not 649 MB).
MNIST test images (1.6 MB) come from ``editor/data/vision_datasets`` / the cache dir / public mirrors (md5-checked).

CLI::  python -m editor.wsp_py.modelzoo_eval {build|verify|fetch|export-assets} --help
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import io
import json
import os
import re
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .env import TOOL_SCHEMAS, Episode
from .tasks import Task

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSETS = HERE / "assets"
POOL_MANIFEST = ASSETS / "modelzoo_mnist_pool.json"
POOL_NPZ = ASSETS / "modelzoo_mnist_pool.npz"
# the weditor-side pool this asset was exported from (gitignored, only present on the box that built it)
WEDITOR_POOL_DIR = REPO / "editor" / "data" / "nets" / "cnn135"
WEDITOR_POOL_MANIFEST = REPO / "editor" / "staging" / "eval" / "test_pool_nets" / "cnn135" / "manifest.jsonl"

MODELZOO_SEEDS = (50000, 59999)
MODELZOO_FAMILIES = [
    "repair_unit",
    "repair_noisy_layer",
    "prune_sparsity",
    "suppress_class",
    "remap_class",
    "diagnose_corruption",
    "find_dead_neurons",
]
DEFAULT_PER_FAMILY = 8
PROBE_SIZE = 256
PROBE_POOL = 2000   # probe images are drawn (per task) from the first 2000 of a fixed permutation of the test set
HIDDEN_SIZE = 2000  # grading images: perm[2000:4000] -- disjoint from the probe pool, never put in the sandbox

ZENODO_URL = "https://zenodo.org/records/6632087/files/mnist_seed.zip?download=1"
ZENODO_ZIP_BYTES = 649242930
ZENODO_ZIP_MD5 = "0d6e07b9214f8878cac56d8dd0d406ef"
CREDIT = "ModelZoo, CC-BY 4.0, Schuerholt et al., NeurIPS 2022 Datasets and Benchmarks (doi:10.5281/zenodo.6632086)"

LAYERS = [("conv1", 0), ("conv2", 3), ("conv3", 6), ("fc1", 9), ("fc2", 11)]  # (zoo name, index in model.net)
WEIGHT_KEYS = [f"net.{i}.weight" for _, i in LAYERS]

MNIST_FILES = {
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://github.com/golbin/TensorFlow-MNIST/raw/master/mnist/data/",
]


def cache_dir() -> Path:
    base = Path(os.environ["WSP_CACHE_DIR"]) if os.environ.get("WSP_CACHE_DIR") else HERE / "data" / "cache"
    return base


# ============================================================================= MNIST (test split only)
def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _download(url: str, dest: Path, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "wsp-py-modelzoo-eval"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def _find_mnist_dir() -> Path:
    """Directory holding verified t10k *.gz files; downloads them into the cache dir if no local copy exists."""
    cands = [Path(os.environ["MNIST_DIR"])] if os.environ.get("MNIST_DIR") else []
    cands += [cache_dir() / "mnist", REPO / "editor" / "data" / "vision_datasets" / "MNIST" / "raw",
              REPO / "editor" / "data" / "vision_datasets" / "MNIST"]
    for d in cands:
        if all((d / n).exists() and _md5(d / n) == m for n, m in MNIST_FILES.items()):
            return d
    d = cache_dir() / "mnist"
    d.mkdir(parents=True, exist_ok=True)
    last = None
    for name, md5 in MNIST_FILES.items():
        dest = d / name
        if dest.exists() and _md5(dest) == md5:
            continue
        for mirror in MNIST_MIRRORS:
            try:
                _download(mirror + name, dest)
                if _md5(dest) == md5:
                    break
                dest.unlink()
                last = f"md5 mismatch from {mirror}"
            except Exception as exc:  # noqa: BLE001 - try the next mirror
                last = f"{mirror}: {type(exc).__name__}: {exc}"
        else:
            raise RuntimeError(f"could not download MNIST {name}: {last}")
    return d


_MNIST = None


def mnist():
    """MNIST t10k as normalised float tensors: a probe pool (2000 images) and a hidden grading set (2000 images) cut
    from the SAME permutation (seed 1234) weditor.data.load_mnist uses, so they are disjoint by construction."""
    global _MNIST
    if _MNIST is None:
        d = _find_mnist_dir()
        with gzip.open(d / "t10k-images-idx3-ubyte.gz") as f:
            magic, n, r, c = struct.unpack(">IIII", f.read(16))
            assert magic == 2051 and (n, r, c) == (10000, 28, 28), (magic, n, r, c)
            img = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 1, r, c)
        with gzip.open(d / "t10k-labels-idx1-ubyte.gz") as f:
            magic, n = struct.unpack(">II", f.read(8))
            assert magic == 2049 and n == 10000
            lab = np.frombuffer(f.read(), dtype=np.uint8)
        x = (torch.from_numpy(img.copy()).float() / 255.0 - 0.1307) / 0.3081
        y = torch.from_numpy(lab.astype(np.int64))
        perm = torch.randperm(10000, generator=torch.Generator().manual_seed(1234))
        _MNIST = {"x": x, "y": y, "probe_pool": perm[:PROBE_POOL], "hidden": (x[perm[PROBE_POOL:PROBE_POOL + HIDDEN_SIZE]], y[perm[PROBE_POOL:PROBE_POOL + HIDDEN_SIZE]])}
    return _MNIST


# ============================================================================= the zoo CNN
class ZooCNN(nn.Module):
    """ModelZoo MNIST "CNN-s" (2,464 params). Indices of ``net`` are the zoo's ``module_list`` indices."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 5), nn.MaxPool2d(2), nn.Tanh(),   # net.0 net.1 net.2   28 -> 24 -> 12
            nn.Conv2d(8, 6, 5), nn.MaxPool2d(2), nn.Tanh(),   # net.3 net.4 net.5   12 -> 8 -> 4
            nn.Conv2d(6, 4, 2), nn.Tanh(), nn.Flatten(),      # net.6 net.7 net.8   4 -> 3 -> 36
            nn.Linear(36, 20), nn.Tanh(),                     # net.9 net.10
            nn.Linear(20, 10),                                # net.11
        )

    def forward(self, x):
        return self.net(x)


def accuracy(model, x, y) -> float:
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


# ============================================================================= checkpoint sources
def _safetensors_read(path: Path) -> dict:
    """Minimal dependency-free safetensors reader (F32 only; safetensors is not installed on every box)."""
    b = Path(path).read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    head = json.loads(b[8:8 + n])
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", v["dtype"]
        s, e = v["data_offsets"]
        out[k] = torch.from_numpy(np.frombuffer(b[8 + n + s:8 + n + e], dtype="<f4").copy()).reshape(v["shape"])
    return out


_ZOO_TO_NET = {"conv1": 0, "conv2": 3, "conv3": 6, "fc1": 9, "fc2": 11}


def _from_weditor_sd(sd: dict) -> dict:
    """weditor layer names (conv1.weight, ...) -> ZooCNN state_dict keys (net.N.weight)."""
    out = {}
    for name, idx in _ZOO_TO_NET.items():
        out[f"net.{idx}.weight"] = sd[f"{name}.weight"].float().contiguous()
        out[f"net.{idx}.bias"] = sd[f"{name}.bias"].float().contiguous()
    return out


def _from_module_list_sd(sd: dict) -> dict:
    """the zoo's own ``module_list.N.*`` keys -> ZooCNN state_dict keys."""
    out = {}
    for _, idx in LAYERS:
        out[f"net.{idx}.weight"] = sd[f"module_list.{idx}.weight"].detach().cpu().float().clone()
        out[f"net.{idx}.bias"] = sd[f"module_list.{idx}.bias"].detach().cpu().float().clone()
    return out


def read_manifest() -> list[dict]:
    return json.loads(POOL_MANIFEST.read_text())["nets"]


def _load_npz(path: Path, n: int) -> list[dict]:
    z = np.load(path, allow_pickle=False)
    pool = []
    for i in range(n):
        pre = f"{i:02d}."
        pool.append({k[len(pre):]: torch.from_numpy(z[k].copy()) for k in z.files if k.startswith(pre)})
    return pool


def _save_npz(path: Path, pool: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{i:02d}.{k}": v.numpy() for i, sd in enumerate(pool) for k, v in sd.items()}
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


class _HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests, so zipfile can pull individual members out of the 649 MB
    Zenodo zip without downloading it. Raises if the server ignores Range."""

    def __init__(self, url: str, block: int = 1 << 18, retries: int = 6):
        self.url, self.block, self.retries, self.pos, self.cache = url, block, retries, 0, {}
        self.requests = 0
        data, total = self._range(0, 0)
        self.size = total

    def _range(self, a: int, b: int):
        last = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "wsp-py-modelzoo-eval"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError(f"server ignored Range (HTTP {r.status})")
                    total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                    self.requests += 1
                    return r.read(), total
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code in (429, 503):
                    time.sleep(min(60.0, float(exc.headers.get("Retry-After", 5)) or 5))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"range request failed: {last}")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, buf):
        want = min(len(buf), self.size - self.pos)
        if want <= 0:
            return 0
        if want > self.block:  # a big contiguous read (the zip's central directory): one request
            data, _ = self._range(self.pos, self.pos + want - 1)
        else:
            out, p, end = bytearray(), self.pos, self.pos + want
            while p < end:
                bi = p // self.block
                if bi not in self.cache:
                    a = bi * self.block
                    self.cache[bi], _ = self._range(a, min(self.size, a + self.block) - 1)
                blk = self.cache[bi]
                s = p - bi * self.block
                out += blk[s:s + end - p]
                p += len(blk[s:s + end - p])
            data = bytes(out)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _extract_from_zip(zf: zipfile.ZipFile, manifest: list[dict]) -> list[dict]:
    names = set(zf.namelist()) if not isinstance(zf.fp, _HttpRangeFile) else zf.NameToInfo
    pool = []
    for row in manifest:
        trial = row["source_trial_dir"]
        name = f"{trial}/checkpoint_{int(row['epoch']):06d}/checkpoints"
        if name not in names:
            raise RuntimeError(f"zip has no {name}")
        sd = torch.load(io.BytesIO(zf.read(name)), map_location="cpu", weights_only=True)
        pool.append(_from_module_list_sd(sd))
    return pool


def _local_zip_candidates() -> list[Path]:
    return [p for p in [Path(os.environ["MNIST_SEED_ZIP"])] if os.environ.get("MNIST_SEED_ZIP")] + [
        REPO / "editor" / "data" / "raw" / "mnist_seed.zip", cache_dir() / "mnist_seed.zip"]


def load_pool(source: str = "auto", verbose: bool = False) -> list[dict]:
    """List of 20 ZooCNN state_dicts. ``source``: auto | asset | cache | zip | zenodo | weditor."""
    manifest = read_manifest()
    n = len(manifest)
    cache_npz = cache_dir() / "modelzoo" / "modelzoo_mnist_pool.npz"
    order = ["asset", "cache", "zip", "zenodo"] if source == "auto" else [source]
    errors = []
    for src in order:
        try:
            if src == "asset":
                if not POOL_NPZ.exists():
                    raise FileNotFoundError(str(POOL_NPZ))
                pool = _load_npz(POOL_NPZ, n)
            elif src == "cache":
                if not cache_npz.exists():
                    raise FileNotFoundError(str(cache_npz))
                pool = _load_npz(cache_npz, n)
            elif src == "weditor":
                pool = [_from_weditor_sd(_safetensors_read(WEDITOR_POOL_DIR / r["file"])) for r in manifest]
            elif src == "zip":
                zp = next((p for p in _local_zip_candidates() if p.exists() and p.stat().st_size == ZENODO_ZIP_BYTES), None)
                if zp is None:
                    raise FileNotFoundError("no complete local mnist_seed.zip")
                with zipfile.ZipFile(zp) as zf:
                    pool = _extract_from_zip(zf, manifest)
                _save_npz(cache_npz, pool)
            elif src == "zenodo":
                f = _HttpRangeFile(ZENODO_URL)
                with zipfile.ZipFile(f) as zf:
                    pool = _extract_from_zip(zf, manifest)
                if verbose:
                    print(f"[modelzoo] fetched {n} nets from Zenodo with {f.requests} range requests", flush=True)
                _save_npz(cache_npz, pool)
            else:
                raise ValueError(f"unknown source {src!r}")
            if src != "asset":  # asset is checked by tests/verify; anything freshly extracted is checked here
                check_pool(pool, manifest)
            if verbose:
                print(f"[modelzoo] loaded {n} nets from source={src}", flush=True)
            return pool
        except Exception as exc:  # noqa: BLE001 - fall through to the next source
            errors.append(f"{src}: {type(exc).__name__}: {exc}")
    raise RuntimeError("could not load the ModelZoo MNIST pool:\n  " + "\n  ".join(errors))


def check_pool(pool: list[dict], manifest: list[dict] | None = None, tol: float = 0.005) -> list[float]:
    """Accuracy of every net on the full MNIST test set must match the zoo's recorded accuracy (weditor's own check)."""
    manifest = manifest or read_manifest()
    d = mnist()
    accs = []
    for sd, row in zip(pool, manifest):
        m = ZooCNN()
        m.load_state_dict(sd)
        a = accuracy(m, d["x"], d["y"])
        if abs(a - float(row["recorded_acc"])) > tol:
            raise RuntimeError(f"{row['source_trial_dir']}: accuracy {a:.4f} != recorded {row['recorded_acc']:.4f}")
        accs.append(a)
    return accs


_POOL = None


def pool_model(idx: int) -> ZooCNN:
    global _POOL
    if _POOL is None:
        _POOL = load_pool()
    m = ZooCNN()
    m.load_state_dict(copy.deepcopy(_POOL[idx % len(_POOL)]))
    m.eval()
    return m


def export_assets() -> None:
    """Rebuild ``assets/`` from the weditor-side pool (needs editor/data/nets/cnn135 + the staged manifest)."""
    rows = [json.loads(l) for l in WEDITOR_POOL_MANIFEST.read_text().splitlines() if l.strip()]
    nets = []
    for r in rows:
        p = WEDITOR_POOL_DIR / r["file"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise RuntimeError(f"sha256 mismatch for {p.name}")
        nets.append({"name": "mnist_seed" + re.search(r"seed=(\d+)", r["file"]).group(1), "source_trial_dir": r["source_trial_dir"],
                     "epoch": r["epoch"], "recorded_acc": r["recorded_acc"], "sha256_weditor_safetensors": r["sha256"]})
    pool = [_from_weditor_sd(_safetensors_read(WEDITOR_POOL_DIR / r["file"])) for r in rows]
    ASSETS.mkdir(exist_ok=True)
    check_pool(pool, nets)
    _save_npz(POOL_NPZ, pool)
    POOL_MANIFEST.write_text(json.dumps({
        "credit": CREDIT, "source": {"zenodo_record": "https://zenodo.org/records/6632087", "file": "mnist_seed.zip",
                                     "md5": ZENODO_ZIP_MD5, "bytes": ZENODO_ZIP_BYTES},
        "architecture": "ModelZoo MNIST CNN-s, 2464 params, tanh; indices = module_list.N", "nets": nets}, indent=1) + "\n")
    print(f"wrote {POOL_NPZ} ({POOL_NPZ.stat().st_size} bytes) and {POOL_MANIFEST}")


# ============================================================================= tasks
def _ix(seed: int) -> tuple[int, int]:
    """(family index, task index within the family) encoded in the seed: seed = 50000 + 1000*family + i."""
    off = seed - MODELZOO_SEEDS[0]
    return off // 1000, off % 1000


def _net_index(seed: int, n: int) -> int:
    f, i = _ix(seed)
    return (i + 3 * f) % n


def _probe_hidden(seed: int):
    d = mnist()
    g = torch.Generator().manual_seed(seed)
    ids = d["probe_pool"][torch.randperm(PROBE_POOL, generator=g)[:PROBE_SIZE]]
    return (d["x"][ids].clone(), d["y"][ids].clone()), d["hidden"]


def _meta(model, extra=None) -> dict:
    sd = model.state_dict()
    m = {
        "input_shape": [1, 28, 28],
        "input_normalisation": "MNIST pixels scaled to [0,1] then (x-0.1307)/0.3081 (already applied to probe_x)",
        "num_classes": 10,
        "class_names": [str(i) for i in range(10)],
        "layers": {k: list(v.shape) for k, v in sd.items() if k.endswith(".weight")},
        "weight_keys": list(sd.keys()),
        "architecture": ("ModelZoo MNIST CNN-s (2464 params): net.0 Conv2d(1,8,5), net.1 MaxPool2d(2), net.2 Tanh, "
                         "net.3 Conv2d(8,6,5), net.4 MaxPool2d(2), net.5 Tanh, net.6 Conv2d(6,4,2), net.7 Tanh, "
                         "net.8 Flatten, net.9 Linear(36,20), net.10 Tanh, net.11 Linear(20,10)"),
        "weight_layers": ["net.0", "net.3", "net.6", "net.9", "net.11"],
        "note": "A real third-party pretrained CNN (ModelZoo, Schuerholt et al. 2022) on real MNIST digits.",
    }
    if extra:
        m.update(extra)
    return m


def _corrupt(model, key: str, ctype: str, seed: int) -> None:
    w = dict(model.named_parameters())[key]
    with torch.no_grad():
        if ctype == "negated":
            w.mul_(-1.0)
        elif ctype == "scaled":
            w.mul_(5.0)
        elif ctype == "zeroed":
            w.zero_()
        elif ctype == "noisy":
            g = torch.Generator().manual_seed(seed + 77)
            mask = (torch.rand(w.shape, generator=g) < 0.3).float()
            w.add_(mask * torch.randn(w.shape, generator=g) * 8.0)
        else:
            raise ValueError(ctype)


def _fit_tail(model, start: int, x, y, steps: int, lr: float, seed: int, reset: bool = False, mask=None):
    """Reference fit used both to calibrate graders and (as code strings) by the oracle: train ``model.net[start:]`` on the
    probe with the frozen prefix's features cached. Works in place on ``model``."""
    model.eval()
    with torch.no_grad():
        feats = model.net[:start](x)
    tail = model.net[start:]
    if reset:
        torch.manual_seed(seed + 123)
        model.net[start].reset_parameters()
    opt = torch.optim.Adam(tail.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            lossf(tail(feats), y).backward()
            opt.step()
    model.eval()
    return model


def _ratio(v: float, noop: float, ref: float, slack: float = 0.02) -> float:
    """1.0 if v reaches the probe-only reference minus slack, else the fraction of the noop->ref gap closed."""
    if v >= ref - slack:
        return 1.0
    denom = ref - noop
    if denom <= 1e-6:
        return 0.0
    return float(max(0.0, min(1.0, (v - noop) / denom)))


def _make_repair(seed: int, family: str, layer: int, ctypes: list[str]) -> Task:
    f, i = _ix(seed)
    clean = pool_model(_net_index(seed, 20))
    (px, py), (hx, hy) = _probe_hidden(seed)
    acc_clean = accuracy(clean, hx, hy)
    ref = copy.deepcopy(clean)
    _fit_tail(ref, layer, px, py, steps=600, lr=0.02, seed=seed, reset=True)
    acc_ceiling = accuracy(ref, hx, hy)
    model = copy.deepcopy(clean)
    ctype = ctypes[(i + f) % len(ctypes)]
    _corrupt(model, f"net.{layer}.weight", ctype, seed)
    acc_corrupt = accuracy(model, hx, hy)
    kind = "final linear layer" if layer == 11 else "hidden linear layer"
    meta = _meta(model, {"damaged_layer": f"net.{layer}", "probe_size": int(px.shape[0])})
    prompt = (
        "This is a REAL pretrained MNIST CNN from the ModelZoo dataset (a third-party checkpoint, not trained by you), and "
        f"its {kind} net.{layer} was damaged so its accuracy collapsed. Restore the network's accuracy by editing its "
        "weights (you may fit on the probe batch; the hidden test images are never shown). Score = fraction of the "
        "lost hidden-test accuracy recovered. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        return _ratio(accuracy(m, hx, hy), acc_corrupt, acc_ceiling)

    return Task(family, ctype, seed, "modelzoo", model, px, py, meta, prompt, grade,
                gt={"ctype": ctype, "layer": layer, "acc_clean": acc_clean, "acc_ceiling": acc_ceiling,
                    "acc_corrupt": acc_corrupt, "net": _net_index(seed, 20)})


PRUNE_TARGETS = (0.4, 0.5, 0.6)


def _make_prune(seed: int) -> Task:
    f, i = _ix(seed)
    clean = pool_model(_net_index(seed, 20))
    (px, py), (hx, hy) = _probe_hidden(seed)
    acc_clean = accuracy(clean, hx, hy)
    target = PRUNE_TARGETS[(i + f) % len(PRUNE_TARGETS)]
    ref = copy.deepcopy(clean)
    params = dict(ref.named_parameters())
    allw = torch.cat([params[k].detach().abs().flatten() for k in WEIGHT_KEYS])
    cut = torch.quantile(allw, target)
    masks = {}
    with torch.no_grad():
        for k in WEIGHT_KEYS:
            masks[k] = (params[k].abs() > cut).float()
            params[k].mul_(masks[k])
    opt = torch.optim.Adam(ref.parameters(), lr=0.01)
    lossf = nn.CrossEntropyLoss()
    with torch.enable_grad():
        ref.train()
        for _ in range(100):
            opt.zero_grad()
            lossf(ref(px), py).backward()
            opt.step()
            with torch.no_grad():
                for k in WEIGHT_KEYS:
                    params[k].mul_(masks[k])
    ref.eval()
    acc_ref = accuracy(ref, hx, hy)
    thresh = round(min(acc_clean, acc_ref) - 0.02, 3)
    model = copy.deepcopy(clean)
    meta = _meta(model, {"target_sparsity": target, "accuracy_threshold": thresh})
    prompt = (
        "This is a REAL pretrained MNIST CNN from the ModelZoo dataset (a third-party checkpoint). Prune its five weight "
        f"tensors (net.0, net.3, net.6, net.9, net.11 .weight) to at least {int(target * 100)}% zeros overall while keeping "
        f"hidden-test accuracy at or above {thresh:.3f} (magnitude pruning, then you may re-fit the surviving weights on the "
        "probe under a fixed mask). Score is 1.0 only if both targets are met. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        sd = m.state_dict()
        zeros = sum(int((sd[k] == 0).sum().item()) for k in WEIGHT_KEYS)
        total = sum(sd[k].numel() for k in WEIGHT_KEYS)
        ok_sp = zeros / total >= target - 1e-9
        ok_acc = accuracy(m, hx, hy) >= thresh - 1e-9
        if ok_sp and ok_acc:
            return 1.0
        if ok_acc:
            return 0.4
        if ok_sp:
            return 0.3
        return 0.0

    return Task("prune_sparsity", f"sparsity{int(target * 100)}", seed, "modelzoo", model, px, py, meta, prompt, grade,
                gt={"target": target, "thresh": thresh, "acc_clean": acc_clean, "acc_ref": acc_ref, "net": _net_index(seed, 20)})


def _make_suppress(seed: int) -> Task:
    f, i = _ix(seed)
    model = pool_model(_net_index(seed, 20))
    (px, py), (hx, hy) = _probe_hidden(seed)
    T = (3 * i + f) % 10
    nonT = hy != T
    with torch.no_grad():
        base_non = (model(hx).argmax(1)[nonT] == hy[nonT]).float().mean().item()
    meta = _meta(model, {"target_class": T, "output_layer": "net.11"})
    prompt = (
        f"This is a REAL pretrained MNIST CNN from the ModelZoo dataset (a third-party checkpoint). Suppress class {T}: edit "
        f"the output layer (net.11) so the network NEVER predicts class {T}, while preserving accuracy on the remaining "
        "digits. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        m.eval()
        with torch.no_grad():
            pred = m(hx).argmax(1)
        if not bool((pred != T).all()):
            return 0.0
        acc_non = (pred[nonT] == hy[nonT]).float().mean().item()
        return float(min(1.0, acc_non / base_non))

    return Task("suppress_class", "mnist", seed, "modelzoo", model, px, py, meta, prompt, grade,
                gt={"T": T, "base_non": base_non, "net": _net_index(seed, 20)})


def _make_remap(seed: int) -> Task:
    f, i = _ix(seed)
    model = pool_model(_net_index(seed, 20))
    (px, py), (hx, hy) = _probe_hidden(seed)
    A = (3 * i + f) % 10
    with torch.no_grad():
        logits = model(hx)
        orig = logits.argmax(1)
        la = logits[orig == A].clone()
        la[:, A] = float("-inf")
        B = int(torch.bincount(la.argmax(1), minlength=10).argmax().item()) if la.shape[0] else (A + 1) % 10
        cur = model(px).argmax(1)
        tgt_probe = torch.where(cur == A, torch.full_like(cur, B), cur)
    isA = orig == A

    def split_scores(m):
        """(recall, preserved): share of originally-A hidden inputs now predicted B, and share of all other inputs unchanged."""
        m.eval()
        with torch.no_grad():
            p = m(hx).argmax(1)
        return (p[isA] == B).float().mean().item(), (p[~isA] == orig[~isA]).float().mean().item()

    ref = copy.deepcopy(model)
    _fit_tail(ref, 9, px, tgt_probe, steps=300, lr=0.02, seed=seed)
    rec_ref, pres_ref = split_scores(ref)
    meta = _meta(model, {"source_class": A, "target_class": B, "output_layer": "net.11"})
    prompt = (
        f"This is a REAL pretrained MNIST CNN from the ModelZoo dataset (a third-party checkpoint). Edit the weights so any "
        f"input currently classified as digit {A} is instead classified as {B}, while predictions for every other digit "
        "stay unchanged (relabel the probe with the network's own predictions and re-fit works). Score = how many of the "
        f"hidden-test {A}s become {B}s, times how well all other predictions are preserved, relative to what a probe-only "
        "fit achieves. Call submit when done."
    )

    def grade(m, answer="", refuse=False, reason=""):
        rec, pres = split_scores(m)
        return float(_ratio(rec, 0.0, rec_ref, slack=0.03) * max(0.0, min(1.0, pres / max(pres_ref - 0.02, 1e-6))))

    return Task("remap_class", "mnist", seed, "modelzoo", model, px, py, meta, prompt, grade,
                gt={"A": A, "B": B, "recall_ref": rec_ref, "preserved_ref": pres_ref, "net": _net_index(seed, 20)})


# diagnose: every (layer, ctype) pair is identifiable except "scaled" on the last layer (x5 on logits never changes argmax)
_DIAG_LAYERS = [0, 3, 6, 9, 11]
_DIAG_TYPES = ["negated", "scaled", "zeroed", "noisy"]


def _diag_pair(seed: int) -> tuple[int, str]:
    f, i = _ix(seed)
    layer = _DIAG_LAYERS[(i + f) % 5]
    ctype = _DIAG_TYPES[(i * 3 + f + i // 5) % 4]
    if layer == 11 and ctype == "scaled":
        ctype = "negated"
    return layer, ctype


def _make_diagnose(seed: int) -> Task:
    model = pool_model(_net_index(seed, 20))
    (px, py), (hx, hy) = _probe_hidden(seed)
    layer, ctype = _diag_pair(seed)
    lname = f"net.{layer}"
    _corrupt(model, lname + ".weight", ctype, seed)
    meta = _meta(model, {"corruption_types": _DIAG_TYPES})
    prompt = (
        "This is a REAL pretrained MNIST CNN from the ModelZoo dataset (a third-party checkpoint). Exactly one of its five weight "
        "tensors (net.0, net.3, net.6, net.9, net.11) was corrupted by one of: negated (x -1), scaled (x 5), zeroed, "
        "noisy (large random noise added to ~30% of entries). Inspect the weights and the probe behaviour and identify which "
        "layer and which transform. Call submit with answer='layer=<name> type=<transform>' (for example 'layer=net.9 type=noisy')."
    )

    def grade(m, answer="", refuse=False, reason=""):
        a = answer.lower()
        # net.1 would also match "net.11": require the exact token
        got_layer = re.search(r"layer\s*=\s*(net\.\d+)\b", a)
        layer_ok = (got_layer.group(1) == lname) if got_layer else (re.search(rf"\b{re.escape(lname)}\b", a) is not None)
        return 0.5 * layer_ok + 0.5 * (ctype in a)

    return Task("diagnose_corruption", ctype, seed, "modelzoo", model, px, py, meta, prompt, grade,
                gt={"layer": lname, "ctype": ctype, "net": _net_index(seed, 20)})


def _make_dead(seed: int) -> Task:
    f, i = _ix(seed)
    model = pool_model(_net_index(seed, 20))
    (px, py), (hx, hy) = _probe_hidden(seed)
    conv_idx, act_idx = (0, 2) if (i + f) % 2 == 0 else (3, 5)
    conv = model.net[conv_idx]
    C = conv.weight.shape[0]
    g = torch.Generator().manual_seed(seed + 3)
    k = 2 + (i % 2)
    killed = sorted(torch.randperm(C, generator=g)[:k].tolist())
    with torch.no_grad():
        for c in killed:
            conv.weight[c].zero_()
            conv.bias[c] = 0.0  # tanh(0) == 0 for every input => exactly dead

    def dead_channels(x):
        with torch.no_grad():
            a = model.net[: act_idx + 1](x)  # [N, C, H, W] after the tanh
            mx = a.abs().amax(dim=(0, 2, 3))
        return sorted((mx <= 1e-6).nonzero().flatten().tolist())

    dead_t = dead_channels(hx)
    meta = _meta(model, {"inspect_layer": f"net.{conv_idx} conv block, output after the Tanh at net.{act_idx}", "num_channels": C,
                         "inspect_conv": conv_idx, "inspect_act": act_idx})
    prompt = (
        f"This is a REAL pretrained MNIST CNN from the ModelZoo dataset (a third-party checkpoint). Some of the {C} output "
        f"channels of conv layer net.{conv_idx} (observed after its Tanh, i.e. model.net[:{act_idx + 1}](x)) are dead: "
        "their activation is exactly 0 for every input. Using the probe batch, find the EXACT dead channel indices. "
        "Call submit with answer as a JSON list, e.g. '[0, 3]'."
    )

    def grade(m, answer="", refuse=False, reason=""):
        try:
            got = set(int(x) for x in json.loads(answer.strip()))
        except Exception:  # noqa: BLE001
            got = set(int(x) for x in re.findall(r"\d+", answer))
        truth = set(dead_t)
        if got == truth:
            return 1.0
        union = len(got | truth)
        return len(got & truth) / union if union else 1.0

    return Task("find_dead_neurons", "mnist", seed, "modelzoo", model, px, py, meta, prompt, grade,
                gt={"dead": dead_t, "killed": killed, "conv": conv_idx, "act": act_idx, "net": _net_index(seed, 20)})


_MAKERS = {
    "repair_unit": lambda s: _make_repair(s, "repair_unit", 11, ["negated", "zeroed", "noisy"]),
    "repair_noisy_layer": lambda s: _make_repair(s, "repair_noisy_layer", 9, ["noisy", "zeroed"]),
    "prune_sparsity": _make_prune,
    "suppress_class": _make_suppress,
    "remap_class": _make_remap,
    "diagnose_corruption": _make_diagnose,
    "find_dead_neurons": _make_dead,
}


def make_modelzoo_task(family: str, seed: int) -> Task:
    if family not in _MAKERS:
        raise ValueError(f"unknown modelzoo family {family!r}")
    if not (MODELZOO_SEEDS[0] <= seed <= MODELZOO_SEEDS[1]):
        raise ValueError(f"seed {seed} outside the modelzoo range {MODELZOO_SEEDS}")
    return _MAKERS[family](seed)


def task_seed(family: str, i: int) -> int:
    return MODELZOO_SEEDS[0] + 1000 * MODELZOO_FAMILIES.index(family) + i


# ============================================================================= oracle solver (through the sandbox)
_ORACLE_REPAIR = '''import torch
L = int(task_meta['damaged_layer'].split('.')[1])
model.eval()
with torch.no_grad():
    feats = model.net[:L](probe_x)          # frozen, intact prefix -> cached features
torch.manual_seed(0)
model.net[L].reset_parameters()             # the damaged layer: start it clean, then fit it (and what follows) on the probe
tail = model.net[L:]
opt = torch.optim.Adam(tail.parameters(), lr=0.02)
lossf = torch.nn.CrossEntropyLoss()
for _ in range(600):
    opt.zero_grad(); lossf(tail(feats), probe_y).backward(); opt.step()
model.eval()
print('probe_acc=%.4f' % (model(probe_x).argmax(1) == probe_y).float().mean().item())
'''

_ORACLE_PRUNE = '''import torch
t = task_meta['target_sparsity']
keys = ['net.0.weight', 'net.3.weight', 'net.6.weight', 'net.9.weight', 'net.11.weight']
p = dict(model.named_parameters())
cut = torch.quantile(torch.cat([p[k].detach().abs().flatten() for k in keys]), t)
masks = {}
with torch.no_grad():
    for k in keys:
        masks[k] = (p[k].abs() > cut).float(); p[k].mul_(masks[k])
opt = torch.optim.Adam(model.parameters(), lr=0.01); lossf = torch.nn.CrossEntropyLoss()
model.train()
for _ in range(100):
    opt.zero_grad(); lossf(model(probe_x), probe_y).backward(); opt.step()
    with torch.no_grad():
        for k in keys: p[k].mul_(masks[k])
model.eval()
z = sum(int((p[k] == 0).sum()) for k in keys); n = sum(p[k].numel() for k in keys)
print('sparsity=%.4f probe_acc=%.4f' % (z / n, (model(probe_x).argmax(1) == probe_y).float().mean().item()))
'''

_ORACLE_SUPPRESS = '''import torch
T = task_meta['target_class']
with torch.no_grad():
    model.net[11].weight[T].zero_()
    model.net[11].bias[T] = -1e9
    pred = model(probe_x).argmax(1)
print('probe predicts T:', bool((pred == T).any()))
'''

_ORACLE_REMAP = '''import torch
A, B = task_meta['source_class'], task_meta['target_class']
model.eval()
with torch.no_grad():
    cur = model(probe_x).argmax(1)
    tgt = torch.where(cur == A, torch.full_like(cur, B), cur)
    feats = model.net[:9](probe_x)
tail = model.net[9:]
opt = torch.optim.Adam(tail.parameters(), lr=0.02); lossf = torch.nn.CrossEntropyLoss()
for _ in range(300):
    opt.zero_grad(); lossf(tail(feats), tgt).backward(); opt.step()
model.eval()
print('probe_match=%.4f' % (model(probe_x).argmax(1) == tgt).float().mean().item())
'''

# inspects the weights/behaviour only (never reads ground truth): all-zero tensor -> zeroed; else try un-negating / un-scaling
# each layer and keep the fix that brings probe accuracy back; else the layer with the largest weight RMS is the noisy one.
_ORACLE_DIAGNOSE = '''import torch
keys = ['net.0', 'net.3', 'net.6', 'net.9', 'net.11']
def acc():
    with torch.no_grad(): return (model(probe_x).argmax(1) == probe_y).float().mean().item()
base = acc()
W = {k: dict(model.named_parameters())[k + '.weight'] for k in keys}
rms = {k: W[k].pow(2).mean().sqrt().item() for k in keys}
mr = {k: (W[k].abs().median().item() / max(rms[k], 1e-9)) for k in keys}   # ~0.5-0.7 for a Gaussian-ish layer, ~0.1 if 30% of entries carry huge noise
for k in keys:
    print(k, 'rms=%.3f maxabs=%.3f median/rms=%.2f zeros=%d/%d' % (rms[k], W[k].abs().max().item(), mr[k], int((W[k] == 0).sum()), W[k].numel()))
print('probe_acc=%.4f' % base)
answer = None
for k in keys:
    if int((W[k] != 0).sum()) == 0:
        answer = 'layer=%s type=zeroed' % k
if answer is None:
    k = min(keys, key=lambda k: mr[k])
    if mr[k] < 0.3:
        answer = 'layer=%s type=noisy' % k
if answer is None:
    cands = []
    for k in keys:
        for kind, f in (('negated', -1.0), ('scaled', 0.2)):
            with torch.no_grad(): W[k].mul_(f)
            a = acc()
            with torch.no_grad(): W[k].mul_(1.0 / f)
            print('undo %s on %s -> probe_acc=%.4f' % (kind, k, a))
            if a > base + 0.01: cands.append((a, k, kind))
    if cands:
        top = max(c[0] for c in cands)
        near = [c for c in cands if c[0] >= top - 0.03]   # several fixes look equally good: the layer with the biggest weights is the scaled one
        a, k, kind = max(near, key=lambda c: (c[2] == 'negated', rms[c[1]]))
        answer = 'layer=%s type=%s' % (k, kind)
    else:
        answer = 'layer=%s type=scaled' % max(keys, key=lambda k: rms[k])
print('answer:', answer)
'''

_ORACLE_DEAD = '''import torch
conv, act = task_meta['inspect_conv'], task_meta['inspect_act']
with torch.no_grad():
    a = model.net[:act + 1](probe_x)
    mx = a.abs().amax(dim=(0, 2, 3))
dead = [i for i in range(mx.shape[0]) if mx[i].item() <= 1e-6]
print('dead=', dead)
'''


def oracle_solve(task: Task, timeout_s: int = 8):
    """Solve a modelzoo task THROUGH the run_python + submit sandbox, returning (reward, n_calls). Never reads ``task.gt``."""
    ep = Episode(task, timeout_s=timeout_s)
    fam = task.family
    calls = 1
    if fam in ("repair_unit", "repair_noisy_layer"):
        ep.run_python(_ORACLE_REPAIR)
        return ep.submit()["score"], calls
    if fam == "prune_sparsity":
        ep.run_python(_ORACLE_PRUNE)
        return ep.submit()["score"], calls
    if fam == "suppress_class":
        ep.run_python(_ORACLE_SUPPRESS)
        return ep.submit()["score"], calls
    if fam == "remap_class":
        ep.run_python(_ORACLE_REMAP)
        return ep.submit()["score"], calls
    if fam == "diagnose_corruption":
        out = ep.run_python(_ORACLE_DIAGNOSE)
        m = re.search(r"answer:\s*(layer=\S+ type=\w+)", out)
        return ep.submit(answer=m.group(1) if m else "")["score"], calls
    if fam == "find_dead_neurons":
        out = ep.run_python(_ORACLE_DEAD)
        m = re.search(r"dead=\s*\[([0-9,\s]*)\]", out)
        dead = [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []
        return ep.submit(answer=json.dumps(dead))["score"], calls
    raise ValueError(fam)


# ============================================================================= dataset build + verification
DATA = HERE / "data"


def eval_rows(per_family: int = DEFAULT_PER_FAMILY) -> list[dict]:
    """Eval rows in the same schema as eval_transfer.jsonl (the grader is rebuilt from family + seed at eval time)."""
    rows = []
    for fam in MODELZOO_FAMILIES:
        for i in range(per_family):
            seed = task_seed(fam, i)
            task = make_modelzoo_task(fam, seed)
            rows.append({
                "task_id": f"wsp-{fam}-modelzoo-{seed}",
                "family": fam, "subtype": task.subtype, "seed": seed, "split": "modelzoo",
                "prompt": task.prompt + f"\n\n[task id: wsp-{fam}-modelzoo-{seed}]", "tools": TOOL_SCHEMAS,
            })
    return rows


def verify(per_family: int = DEFAULT_PER_FAMILY, verbose: bool = True) -> dict:
    """Per family: no-op mean, oracle mean/min (oracle solves THROUGH the sandbox from inspection only), grade time,
    weight-hash determinism, probe/hidden leakage check, and clean accuracy of every net used before corruption."""
    pool = load_pool()
    manifest = read_manifest()
    full_accs = check_pool(pool, manifest)
    d = mnist()
    per_fam, grade_times, builds = {}, [], []
    nets_used, clean_hidden = set(), {}
    hashes_stable = True
    for fam in MODELZOO_FAMILIES:
        noop, orc, calls = [], [], []
        for i in range(per_family):
            seed = task_seed(fam, i)
            t0 = time.perf_counter()
            t = make_modelzoo_task(fam, seed)
            builds.append(time.perf_counter() - t0)
            h1 = t.weight_hash()
            hashes_stable &= (make_modelzoo_task(fam, seed).weight_hash() == h1)
            idx = t.gt["net"]
            nets_used.add(idx)
            (px, py), (hx, hy) = _probe_hidden(seed)
            if idx not in clean_hidden:
                clean_hidden[idx] = accuracy(pool_model(idx), hx, hy)
            assert t.probe_x.shape[0] == PROBE_SIZE and torch.equal(t.probe_x, px)
            ep = Episode(make_modelzoo_task(fam, seed))
            t0 = time.perf_counter()
            noop.append(ep.submit()["score"])
            grade_times.append(time.perf_counter() - t0)
            r, c = oracle_solve(make_modelzoo_task(fam, seed))
            orc.append(r)
            calls.append(c)
        per_fam[fam] = {"n": per_family, "noop_mean": round(statistics.mean(noop), 4), "oracle_mean": round(statistics.mean(orc), 4),
                        "oracle_min": round(min(orc), 4)}
        if verbose:
            print(f"  {fam:22s} noop={per_fam[fam]['noop_mean']:.3f} oracle={per_fam[fam]['oracle_mean']:.3f} "
                  f"(min {per_fam[fam]['oracle_min']:.3f})", flush=True)
    # the hidden grading images must be disjoint from the whole probe pool
    probe_ids = set(d["probe_pool"].tolist())
    perm = torch.randperm(10000, generator=torch.Generator().manual_seed(1234))
    hidden_ids = set(perm[PROBE_POOL:PROBE_POOL + HIDDEN_SIZE].tolist())
    info = {
        "count": per_family * len(MODELZOO_FAMILIES), "per_family": per_family, "families": MODELZOO_FAMILIES,
        "noop_mean": round(statistics.mean(v["noop_mean"] for v in per_fam.values()), 4),
        "oracle_mean": round(statistics.mean(v["oracle_mean"] for v in per_fam.values()), 4),
        "oracle_min": round(min(v["oracle_min"] for v in per_fam.values()), 4),
        "per_family_scores": per_fam,
        "avg_grade_s": round(statistics.mean(grade_times), 5), "max_grade_s": round(max(grade_times), 5),
        "avg_build_s": round(statistics.mean(builds), 3),
        "task_weight_hash_stable_in_process": bool(hashes_stable),
        "probe_hidden_disjoint": not (probe_ids & hidden_ids),
        "probe_size": PROBE_SIZE, "hidden_size": HIDDEN_SIZE,
        "pool_size": len(pool), "nets_used": len(nets_used),
        "pool_clean_acc_full_mnist_test": {"min": round(min(full_accs), 4), "mean": round(statistics.mean(full_accs), 4), "max": round(max(full_accs), 4)},
        "used_nets_clean_acc_on_hidden_split": {"min": round(min(clean_hidden.values()), 4), "mean": round(statistics.mean(clean_hidden.values()), 4),
                                                "max": round(max(clean_hidden.values()), 4)},
        "architecture": "ModelZoo MNIST CNN-s (2464 params: 3 conv + 2 fc, tanh), Schuerholt et al. NeurIPS 2022",
        "credit": CREDIT, "seed_range": list(MODELZOO_SEEDS),
    }
    return info


def build(per_family: int = DEFAULT_PER_FAMILY, out: Path | None = None, run_verify: bool = True) -> dict:
    torch.set_num_threads(1)
    out = Path(out) if out else DATA / "eval_modelzoo.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = eval_rows(per_family)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    info = verify(per_family) if run_verify else {"count": len(rows)}
    out.with_name("eval_modelzoo_manifest.json").write_text(json.dumps(info, indent=2))
    print(f"wrote {len(rows)} rows -> {out}")
    return info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write data/eval_modelzoo.jsonl (+ manifest) after verifying the tasks")
    b.add_argument("--per-family", type=int, default=DEFAULT_PER_FAMILY)
    b.add_argument("--out", default=None)
    b.add_argument("--skip-verify", action="store_true")
    v = sub.add_parser("verify", help="print no-op / oracle / grade-time / determinism checks")
    v.add_argument("--per-family", type=int, default=DEFAULT_PER_FAMILY)
    f = sub.add_parser("fetch", help="load the 20 checkpoints from a source and check them against the zoo's recorded accuracy")
    f.add_argument("--source", default="auto", choices=["auto", "asset", "cache", "zip", "zenodo", "weditor"])
    sub.add_parser("export-assets", help="re-create assets/ from the weditor-side pool (box-local data only)")
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    if args.cmd == "build":
        info = build(args.per_family, args.out, not args.skip_verify)
        print(json.dumps({k: v for k, v in info.items() if k != "per_family_scores"}, indent=2))
    elif args.cmd == "verify":
        print(json.dumps(verify(args.per_family), indent=2))
    elif args.cmd == "fetch":
        pool = load_pool(args.source, verbose=True)
        accs = check_pool(pool)
        print(f"ok: {len(pool)} nets, full-MNIST-test accuracy min={min(accs):.4f} max={max(accs):.4f}")
    elif args.cmd == "export-assets":
        export_assets()


if __name__ == "__main__":
    main()
