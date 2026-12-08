# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "vllm==0.34.0",
#   "torchvision",
#   "safetensors",
#   "numpy",
#   "gymnasium",
#   "httpx",
#   "transformers",
#   "huggingface-hub",
# ]
# ///
"""HF Jobs entry: serve Nemotron-Orchestrator-8B with vLLM and run TEST evaluation for the seeds in SEEDS (default "0,1,2"), one after another."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

MODEL = "nvidia/Nemotron-Orchestrator-8B"
VLLM_VERSION = "0.34.0"
PORT = 8000
ROOT = Path("/tmp/weditor_job")
UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "").strip().strip("/") or "orchestrator-eval-h200"


def parse_seeds(text=None):
    text = os.environ.get("SEEDS", "0,1,2") if text is None else text
    seeds = [int(x) for x in text.split(",") if x.strip()]
    if not seeds:
        raise ValueError("SEEDS is empty")
    return seeds


def copy_inputs():
    src = Path(os.environ.get("WEDITOR_CODE", "/work"))
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True)
    for name in ["weditor", "tasks"]:
        shutil.copytree(src / name, ROOT / name)
    (ROOT / "data").mkdir()
    shutil.copytree(src / "data" / "generated_nets", ROOT / "data" / "generated_nets")
    (ROOT / "data" / "nets").mkdir()
    for name in ["cartpole", "cnn135", "mlp"]: shutil.copytree(src / "data" / "nets" / name, ROOT / "data" / "nets" / name)


def wait_port(proc, log):
    deadline = time.time() + 1800
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited:\n" + log.read_text()[-5000:])
        try:
            socket.create_connection(("127.0.0.1", PORT), timeout=2).close()
            return
        except OSError:
            time.sleep(3)
    raise TimeoutError("vLLM did not start")


def upload_results(seeds):
    """Upload each seed to orchestrator-eval-h200/seed{N}; the older orchestrator-eval/ folder is left alone."""
    from huggingface_hub import HfApi
    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/halo-weditor-eval-results"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for seed in seeds:
        dest = f"{UPLOAD_DIR}/seed{seed}"
        if (ROOT / "results" / f"eval_seed{seed}").exists():
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(ROOT / "results" / f"eval_seed{seed}"), path_in_repo=dest)
        if (ROOT / "vllm.log").exists():
            api.upload_file(repo_id=repo, repo_type="dataset", path_or_fileobj=str(ROOT / "vllm.log"), path_in_repo=f"{dest}/vllm.log")
        print(f"UPLOADED {repo}/{dest}", flush=True)
    return repo


def seed_previous_results():
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        user = api.whoami()["name"]
        repo = f"{user}/halo-weditor-eval-results"
        name = "orchestrator-eval/pilot_runs/orchestrator-8b__hint-off.jsonl"
        path = hf_hub_download(repo_id=repo, repo_type="dataset", filename=name)
        rows = [json.loads(x) for x in open(path) if x.strip()]
        rows = [r for r in rows if r.get("stop_reason") != "runner_error"]
        if rows:
            out = ROOT / "results" / "pilot_runs" / "orchestrator-8b__hint-off.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w") as f:
                for row in rows:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
            print(f"RESUMED_ROWS {len(rows)}", flush=True)
    except Exception as exc:
        print("RESUME_SKIP " + str(exc)[:300], flush=True)


def main():
    seeds = parse_seeds()
    print(f"SEEDS {seeds}", flush=True)
    copy_inputs()
    os.environ["PYTHONPATH"] = str(ROOT)
    sys.path.insert(0, str(ROOT))
    from weditor.data import load_mnist
    load_mnist()
    seed_previous_results()
    os.environ["VLLM_SERVER_URL"] = f"http://127.0.0.1:{PORT}"
    log_path = ROOT / "vllm.log"
    log = log_path.open("w")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL,
        "--dtype", "bfloat16",
        "--max-model-len", "40960",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "hermes",
        "--reasoning-parser", "qwen3",
        "--port", str(PORT),
    ]
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    error = None
    try:
        wait_port(proc, log_path)
        import httpx
        check = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Call the describe_network tool."}],
            "tools": [{"type": "function", "function": {"name": "describe_network", "description": "Describe the network.", "parameters": {"type": "object", "properties": {}}}}],
            "max_tokens": 512,
        }, timeout=120)
        check.raise_for_status()
        message = check.json()["choices"][0]["message"]
        if not message.get("tool_calls"):
            raise RuntimeError("format check produced no tool_calls: " + json.dumps(message)[:1000])
        print("FORMAT_CHECK_OK tool_calls present", flush=True)
        
        for seed in seeds:  # one seed at a time; stop at the first failure
            start = time.time()
            code = subprocess.run([sys.executable, "-m", "weditor.eval", "run", "--server-url", os.environ["VLLM_SERVER_URL"], "--model", "orchestrator-8b", "--seed", str(seed), "--tasks", "test", "--concurrency", "16", "--out", f"results/eval_seed{seed}"], cwd=ROOT).returncode
            print(f"EVAL_SEED {seed} WALL_TIME_SEC {time.time()-start}", flush=True)
            if code:
                raise RuntimeError(f"seed {seed} exit {code}")
    except Exception as exc:
        error = exc
        print("JOB_ERROR " + str(exc)[:2000], flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        repo = upload_results(seeds)
        summary = {"seeds": seeds, "model": MODEL, "vllm": VLLM_VERSION, "repo": repo, "error": str(error) if error else None, "results": str(ROOT / "results")}
        print("SUMMARY_JSON_BEGIN", flush=True)
        print(json.dumps(summary, sort_keys=True), flush=True)
        print("SUMMARY_JSON_END", flush=True)
    if error:
        raise error


if __name__ == "__main__":
    main()
