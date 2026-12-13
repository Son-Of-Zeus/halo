"""Score the original Nemotron or the step-64 adapter on the three published WSP splits.

Run in a disposable environment without credentials. The agent executes Python.
"""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from . import DATASET, DATASET_REVISION, eval_runner

MERGED = "Son-Of-Zeus/Nemotron-8B-WSP-SFT-Merged"
ADAPTER = "Son-Of-Zeus/Nemotron-8B-Weight-Space-Programming"
BASE_REVISION = "26df4b9aad5abdc5b7871ee4c71063ce888feb26"
MERGED_REVISION = "30afe7ab71d4f46d08a5b443c4c682915b83cd6a"
ADAPTER_REVISION = "f3bd0b8c3819508cca05ff33c1647861c96ebec9"
ADAPTER_SHA256 = "454af0972c96bc2c099eaaa81689af8eb266bcbbb6f22af8b15a17ec17fd0c54"
WEIGHTS_SHA256 = "b5b27a01e94ed5b8e74bc5b478e6ba262dd88b2c00c102e33d4be7d0b119df8f"
INPUTS = (
    ("hard", 34, "de126f8b6bcb651017cd086ad9974a76a155cfa62af03a916f0f611d8c3260cc"),
    ("transfer", 28, "73874680d0561e04b1cfbcd8ec227f5d5f990315d109568aa91ea26f279f8fbf"),
    ("modelzoo", 56, "534ff40153214e1f7c7ed7974004c91279538d2772296a3bd870c260224f7bfc"),
)


def verify_file(path: Path, digest: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}. Use the released file.")


def prepare_inputs(data_dir: Path | None, work: Path) -> Path:
    for split, _, digest in INPUTS:
        name = eval_runner.SPLIT_FILES[split]
        if data_dir is None:
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/data/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                (work / name).write_bytes(response.read())
        verify_file((data_dir or work) / name, digest)
    return data_dir or work


def prepare_weights(path: Path | None, work: Path) -> Path:
    if path is None:
        path = work / "eval_weights.zip"
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/assets/eval_weights.zip"
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    verify_file(path, WEIGHTS_SHA256)
    return path


def server_command(model: str, work: Path, port: int) -> list[str]:
    command = [
        "vllm", "serve", eval_runner.DEFAULT_MODEL if model == "base" else MERGED,
        "--revision", BASE_REVISION if model == "base" else MERGED_REVISION,
        "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
        "--max-model-len", str(eval_runner.CONTEXT_WINDOW), "--gpu-memory-utilization", "0.90",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3",
    ]
    if model == "trained":
        folder = work / "adapter"
        subprocess.run(
            ["hf", "download", ADAPTER, "adapter_model.safetensors", "adapter_config.json",
             "--revision", ADAPTER_REVISION, "--local-dir", str(folder)], check=True,
        )
        verify_file(folder / "adapter_model.safetensors", ADAPTER_SHA256)
        config = json.loads((folder / "adapter_config.json").read_text())
        if config["base_model_name_or_path"] != MERGED or config["r"] != 64 or config["lora_alpha"] != 128:
            raise ValueError("Expected the step-64 LoRA for the merged SFT v3 model")
        command.extend(["--enable-lora", "--max-lora-rank", "64", "--max-loras", "1",
                        "--lora-modules", f"grpo-v4={folder}"])
    return command


def verify_endpoint(url: str, name: str) -> None:
    with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=10) as response:
        available = {entry["id"] for entry in json.load(response)["data"]}
    if name not in available:
        raise ValueError(f"Expected {name} at {url}, found {sorted(available)}")


@contextmanager
def serving(args, work, name):
    if args.base_url:
        verify_endpoint(args.base_url, name)
        yield args.base_url
        return

    url = f"http://127.0.0.1:{args.port}/v1"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    command = server_command(args.model, work, args.port)
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
    with subprocess.Popen(command, env=env) as server:
        try:
            deadline = time.monotonic() + 1500
            while server.poll() is None:
                try:
                    verify_endpoint(url, name)
                    break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("vLLM startup exceeded 25 minutes") from None
                    time.sleep(3)
            else:
                raise RuntimeError(f"vLLM exited during startup with status {server.returncode}")
            yield url
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()


def parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integer seeds") from exc
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError("Use distinct nonnegative seeds")
    return seeds


def verify_summary(summary: dict, seeds: list[int]) -> None:
    for split, count, _ in INPUTS:
        if summary["per_split"][split]["n"] != count * len(seeds):
            raise ValueError(f"Incomplete evaluation for {split}")
    expected = sum(count for _, count, _ in INPUTS)
    if summary["seeds"] != seeds or any(summary["per_seed"].get(str(s), {}).get("n") != expected for s in seeds):
        raise ValueError("Incomplete evaluation for requested seeds")
    for stop in ("task_build_error", "api_error", "worker_error"):
        if summary["stop_reasons"].get(stop):
            raise RuntimeError(f"Invalid run due to {stop}. Inspect the episode logs.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("base", "trained"))
    parser.add_argument("--seeds", type=parse_seeds, default="0,1,2",
                        help="Comma-separated sampling seeds (default 0,1,2). Task seeds stay fixed.")
    parser.add_argument("--data-dir", type=Path, help="Use the released dataset's local data directory")
    parser.add_argument("--weights-file", type=Path, help="Local copy of the released assets/eval_weights.zip")
    parser.add_argument("--base-url", help="Use an existing vLLM /v1 endpoint instead of launching one")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output-dir", type=Path, help="New directory outside the checkout")
    args = parser.parse_args(argv)
    name = eval_runner.DEFAULT_MODEL if args.model == "base" else "grpo-v4"
    if args.output_dir:
        work = args.output_dir.resolve()
        if work.is_relative_to(Path(__file__).resolve().parents[2]):
            parser.error("Choose an output directory outside the checkout")
        work.mkdir(parents=True, exist_ok=False)
    else:
        work = Path(tempfile.mkdtemp(prefix=f"wsp-{args.model}-"))
    sys.stdout.write(f"Evaluation output: {work}\n")
    sys.stdout.flush()
    data_dir = prepare_inputs(args.data_dir, work)
    weights = prepare_weights(args.weights_file, work)
    os.environ.setdefault("WSP_CACHE_DIR", str(work / "cache"))
    with serving(args, work, name) as url:
        summary = eval_runner.main([
            "--base-url", url, "--model", name, "--mode", "reason", "--seeds", ",".join(map(str, args.seeds)),
            "--temperature", "0.6", "--top-p", "0.95", "--max-turns", "15", "--concurrency", "16",
            "--splits", ",".join(split for split, _, _ in INPUTS),
            "--data-dir", str(data_dir), "--output-dir", str(work),
        ], frozen_weights=weights)
        verify_summary(summary, args.seeds)


if __name__ == "__main__":
    main()
