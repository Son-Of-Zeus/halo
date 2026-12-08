import hashlib
import io
import json
import zipfile
from pathlib import Path

import torch

from weditor.data import load_mnist
from weditor.nets import Layer, Net

ZIP_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "mnist_seed.zip"
EXPECTED_MD5 = "0d6e07b9214f8878cac56d8dd0d406ef"
EXPECTED_BYTES = 649242930
CONV_KEYS = ["module_list.0", "module_list.3", "module_list.6", "module_list.9", "module_list.11"]
OUR_NAMES = ["conv1", "conv2", "conv3", "fc1", "fc2"]
KINDS = ["conv2d", "conv2d", "conv2d", "linear", "linear"]
POSTS = [["maxpool2", "tanh"], ["maxpool2", "tanh"], ["tanh", "flatten"], ["tanh"], []]


def check_zip(path=ZIP_PATH):
    path = Path(path)
    if not path.exists() or path.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError(f"zip incomplete: size {path.stat().st_size if path.exists() else 'missing'}, expected {EXPECTED_BYTES}")
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != EXPECTED_MD5:
        raise RuntimeError(f"zip md5 {digest}, expected {EXPECTED_MD5}")
    return path


def convert_state(sd):
    layers = []
    for prefix, name, kind, post in zip(CONV_KEYS, OUR_NAMES, KINDS, POSTS):
        layers.append(Layer(name, kind, sd[f"{prefix}.weight"].detach().cpu().float().clone(), sd[f"{prefix}.bias"].detach().cpu().float().clone(), list(post)))
    return Net(layers)


@torch.inference_mode()
def accuracy(net, x, y, batch=2048):
    correct = 0
    for i in range(0, len(x), batch):
        correct += int((net.forward(x[i : i + batch]).argmax(1) == y[i : i + batch]).sum())
    return correct / len(x)


def read_trial(z, trial):
    params = json.loads(z.read(f"{trial}/params.json"))
    lines = [x for x in z.read(f"{trial}/result.json").decode().splitlines() if x.strip()]
    result = json.loads(lines[-1])
    checkpoints = []
    prefix = f"{trial}/checkpoint_"
    for name in z.namelist():
        if name.startswith(prefix) and name.endswith("/checkpoints"):
            epoch = int(name.rsplit("/", 2)[1].split("_")[1])
            checkpoints.append((epoch, name))
    epoch, ckname = max(checkpoints)
    sd = torch.load(io.BytesIO(z.read(ckname)), map_location="cpu", weights_only=True)
    return params, result, epoch, convert_state(sd)


def scan_trials(zip_path=ZIP_PATH):
    check_zip(zip_path)
    z = zipfile.ZipFile(zip_path)
    trials = sorted({"/".join(n.split("/")[:2]) for n in z.namelist() if n.startswith("tune_zoo") and len(n.split("/")) > 2 and n.split("/")[1]})
    return z, trials


def export_pool(out_dir=None, count=15, min_acc=0.85):
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(out_dir) if out_dir else root / "data" / "nets" / "cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    z, trials = scan_trials()
    data = load_mnist()
    xte, yte = data["test"]
    rows = []
    facts = []
    comparisons = []
    for trial in trials:
        if len(rows) >= count:
            break
        params, result, epoch, net = read_trial(z, trial)
        facts.append({"trial": trial, "nlin": params.get("model::nlin"), "dropout": params.get("model::dropout"), "init_type": params.get("model::init_type"), "optimizer": params.get("optim::optimizer"), "lr": params.get("optim::lr"), "wd": params.get("optim::wd")})
        recorded = float(result["test_acc"])
        if recorded < min_acc:
            continue
        if params.get("model::nlin") != "tanh" or float(params.get("model::dropout", -1)) != 0.0:
            raise RuntimeError(f"unexpected config in {trial}: nlin={params.get('model::nlin')} dropout={params.get('model::dropout')}")
        ours = accuracy(net, xte, yte)
        diff = abs(ours - recorded)
        comparisons.append({"trial": trial, "epoch": epoch, "recorded_acc": recorded, "our_acc": ours, "abs_diff": diff})
        if diff > 0.005:
            raise RuntimeError(f"accuracy mismatch for {trial}: recorded {recorded}, ours {ours}, diff {diff}")
        safe_trial = trial.replace("/", "__")
        fname = f"{len(rows):02d}_{safe_trial}.safetensors"
        path = out_dir / fname
        net.save(path)
        row = {
            "file": fname,
            "source_trial_dir": trial,
            "epoch": epoch,
            "recorded_acc": recorded,
            "our_acc": ours,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "credit": "ModelZoo, CC-BY 4.0, Schürholt et al., NeurIPS 2022 Datasets and Benchmarks",
        }
        rows.append(row)
    if len(rows) < count:
        raise RuntimeError(f"only {len(rows)} models met acc >= {min_acc}")
    with (out_dir / "manifest.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    report = {"config_facts": facts, "comparisons": comparisons, "pool": rows}
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    export_pool()
