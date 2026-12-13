"""ModelZoo MNIST transfer split: checkpoint loading, clean accuracy, no-op vs oracle, determinism, leak checks,
eval_runner wiring (mock vLLM + --resume) and the run_modelzoo_eval.sh helper (dry run only, never starts vLLM).

Needs MNIST test images: found under editor/data/vision_datasets or downloaded (md5-checked) into data/cache; tests skip
if neither works (no network on a bare box). The opt-in Zenodo test only runs with WSP_TEST_NETWORK=1.
"""
import hashlib
import http.server
import io
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest
import torch

from editor.wsp_py import eval_runner as ER
from editor.wsp_py import modelzoo_eval as MZ
from editor.wsp_py import transfer_eval as TE
from editor.wsp_py.env import Episode
from editor.wsp_py.tests.test_eval_runner import mock, rows_of, run  # noqa: F401  (mock is a pytest fixture)

HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parent.parent
SCRIPT = HERE / "jobs" / "run_modelzoo_eval.sh"


@pytest.fixture(scope="module", autouse=True)
def _one_thread_and_mnist():
    torch.set_num_threads(1)  # same as eval_runner --build-threads 1
    try:
        MZ.mnist()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"MNIST test images unavailable: {exc}")


@pytest.fixture(scope="module")
def pool():
    return MZ.load_pool()


def test_hf_download_rejects_modified_bytes(tmp_path, monkeypatch):
    dest = tmp_path / "pool.npz"
    monkeypatch.setattr(MZ.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        MZ._download(MZ.POOL_URL, dest, sha256=MZ.POOL_SHA256)
    assert not dest.exists()


def test_cache_checks_weights_before_reuse(pool, tmp_path, monkeypatch):
    monkeypatch.setenv("WSP_CACHE_DIR", str(tmp_path))
    path = tmp_path / "modelzoo" / "modelzoo_mnist_pool.npz"
    MZ._save_npz(path, pool)
    assert len(MZ.load_pool("cache")) == 20
    altered = [dict(sd) for sd in pool]
    altered[0]["net.0.weight"] = altered[0]["net.0.weight"] + 1
    MZ._save_npz(path, altered)
    with pytest.raises(RuntimeError, match="tensor SHA-256 mismatch"):
        MZ.load_pool("cache")


# ------------------------------------------------------------------ checkpoints
def test_pool_has_20_real_zoo_cnns_with_2464_params(pool):
    assert len(pool) == 20 == len(MZ.read_manifest())
    for sd in pool:
        m = MZ.ZooCNN()
        m.load_state_dict(sd)
        assert sum(p.numel() for p in m.parameters()) == 2464
        assert [tuple(sd[f"net.{i}.weight"].shape) for i in (0, 3, 6, 9, 11)] == [(8, 1, 5, 5), (6, 8, 5, 5), (4, 6, 2, 2), (20, 36), (10, 20)]


def test_clean_accuracy_matches_zoo_record_and_is_above_90pct_on_average(pool):
    manifest = MZ.read_manifest()
    accs = MZ.check_pool(pool, manifest)  # raises if any net differs from the zoo's recorded test accuracy by > 0.005
    assert min(accs) > 0.88 and statistics.mean(accs) > 0.90, accs
    assert all(r["epoch"] == 50 for r in manifest)
    assert "CC-BY 4.0" in json.loads(MZ.POOL_MANIFEST.read_text())["credit"]


def test_asset_is_bit_identical_to_weditor_pool_when_present(pool):
    if not any(MZ.WEDITOR_POOL_DIR.glob("*.safetensors")):
        pytest.skip("weditor pool not on this machine")
    for sd, row in zip(pool, MZ.read_manifest()):
        ref = MZ._from_weditor_sd(MZ._safetensors_read(MZ.WEDITOR_POOL_DIR / next(
            p.name for p in MZ.WEDITOR_POOL_DIR.glob("*.safetensors") if f"seed={row['name'][len('mnist_seed'):]}_" in p.name)))
        assert all(torch.equal(sd[k], ref[k]) for k in sd)


def test_mnist_probe_pool_and_hidden_are_disjoint():
    d = MZ.mnist()
    perm = torch.randperm(10000, generator=torch.Generator().manual_seed(1234))
    assert set(d["probe_pool"].tolist()).isdisjoint(set(perm[MZ.PROBE_POOL:MZ.PROBE_POOL + MZ.HIDDEN_SIZE].tolist()))
    assert d["hidden"][0].shape[0] == MZ.HIDDEN_SIZE


def test_extract_from_zip_reads_module_list_checkpoints(pool, tmp_path):
    """The Zenodo zip stores torch state dicts keyed module_list.N.*; fake one with the real layout and read it back."""
    manifest = MZ.read_manifest()[:3]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for sd, row in zip(pool, manifest):
            b = io.BytesIO()
            torch.save({f"module_list.{i}.{kind}": sd[f"net.{i}.{kind}"] for i in (0, 3, 6, 9, 11) for kind in ("weight", "bias")}, b)
            zf.writestr(f"{row['source_trial_dir']}/checkpoint_{row['epoch']:06d}/checkpoints", b.getvalue())
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
        out = MZ._extract_from_zip(zf, manifest)
    assert all(torch.equal(a[k], b[k]) for a, b in zip(out, pool) for k in a)


def test_http_range_file_reads_zip_members_without_the_whole_file(pool):
    """_HttpRangeFile + zipfile against a local server that honours Range (what the Zenodo path uses)."""
    manifest = MZ.read_manifest()[:2]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("filler/big.bin", os.urandom(3_000_000))  # the members we need are a tiny part of the archive
        for sd, row in zip(pool, manifest):
            b = io.BytesIO()
            torch.save({f"module_list.{i}.{k}": sd[f"net.{i}.{k}"] for i in (0, 3, 6, 9, 11) for k in ("weight", "bias")}, b)
            zf.writestr(f"{row['source_trial_dir']}/checkpoint_{row['epoch']:06d}/checkpoints", b.getvalue())
    blob = buf.getvalue()
    served = {"bytes": 0}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            a, b = re.match(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups()
            a, b = int(a), min(int(b), len(blob) - 1)
            data = blob[a:b + 1]
            served["bytes"] += len(data)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        f = MZ._HttpRangeFile(f"http://127.0.0.1:{srv.server_address[1]}/x.zip")
        with zipfile.ZipFile(f) as zf:
            out = MZ._extract_from_zip(zf, manifest)
    finally:
        srv.shutdown()
    assert all(torch.equal(a[k], b[k]) for a, b in zip(out, pool[:2]) for k in a)
    assert served["bytes"] < len(blob) / 4, "should not have downloaded the big filler member"


@pytest.mark.skipif(os.environ.get("WSP_TEST_NETWORK") != "1", reason="set WSP_TEST_NETWORK=1 to hit Zenodo (~1 MB via range requests)")
def test_zenodo_range_fetch_matches_release(pool, tmp_path, monkeypatch):
    monkeypatch.setenv("WSP_CACHE_DIR", str(tmp_path))
    got = MZ.load_pool("zenodo")
    assert all(torch.equal(a[k], b[k]) for a, b in zip(got, pool) for k in a)
    assert (tmp_path / "modelzoo" / "modelzoo_mnist_pool.npz").exists()
    again = MZ.load_pool("cache")
    assert all(torch.equal(a[k], b[k]) for a, b in zip(again, pool) for k in a)


# ------------------------------------------------------------------ tasks
def _task(fam, i=0):
    return MZ.make_modelzoo_task(fam, MZ.task_seed(fam, i))


def test_seed_range_disjoint_from_every_other_split():
    from editor.wsp_py import tasks as T
    assert MZ.MODELZOO_SEEDS[0] > TE.TRANSFER_SEEDS[1] > TE.TRANSFER_SEEDS[0] > T.HARD_SEEDS[1]
    assert MZ.MODELZOO_FAMILIES == TE.TRANSFER_FAMILIES
    assert len(MZ.MODELZOO_FAMILIES) == 7
    with pytest.raises(ValueError):
        MZ.make_modelzoo_task("repair_unit", 40000)


@pytest.mark.parametrize("fam", MZ.MODELZOO_FAMILIES)
def test_oracle_solves_and_noop_does_not(fam):
    """Per family over 2 tasks: oracle (inspection + edits through run_python, never reading gt) >= 0.95; no-op <= 0.45."""
    oracle, noop = [], []
    for i in (0, 1):
        reward, calls = MZ.oracle_solve(_task(fam, i))
        oracle.append(reward)
        noop.append(Episode(_task(fam, i)).submit()["score"])
        assert calls >= 1
    assert min(oracle) >= 0.95, (fam, oracle)
    assert statistics.mean(noop) <= 0.45, (fam, noop)


def test_tasks_use_zoo_cnn_with_small_probe_and_hidden_split_stays_out_of_the_sandbox():
    hidden_x = MZ.mnist()["hidden"][0]
    hidden_rows = {hashlib.md5(r.numpy().tobytes()).hexdigest() for r in hidden_x}
    for fam in MZ.MODELZOO_FAMILIES:
        t = _task(fam, 3)
        assert isinstance(t.model, MZ.ZooCNN) and t.split == "modelzoo"
        assert t.probe_x.shape == (MZ.PROBE_SIZE, 1, 28, 28) and t.probe_y.shape == (MZ.PROBE_SIZE,)
        assert not ({hashlib.md5(r.numpy().tobytes()).hexdigest() for r in t.probe_x} & hidden_rows), "probe leaks into hidden split"
        ns = Episode(t)._sandbox.ns
        for k, v in ns.items():  # nothing hidden-sized (or the grader / ground truth) is reachable from the sandbox
            assert not (torch.is_tensor(v) and v.ndim == 4 and v.shape[0] >= MZ.HIDDEN_SIZE), k
        assert not any(k in ns for k in ("grade", "gt", "hx", "hy", "task"))
        assert "net.11.weight" in ns["state_dict"] and ns["task_meta"]["num_classes"] == 10


def test_negative_cases_are_scored_low():
    # wrong diagnosis, wrong dead set, class not suppressed, nothing pruned
    t = _task("diagnose_corruption", 0)
    assert Episode(t).submit(answer="layer=net.9 type=zeroed")["score"] in (0.0, 0.5)
    assert Episode(_task("diagnose_corruption", 0)).submit(answer="")["score"] == 0.0
    assert Episode(_task("find_dead_neurons", 0)).submit(answer="[]")["score"] < 1.0
    assert Episode(_task("suppress_class", 0)).submit()["score"] == 0.0
    assert Episode(_task("prune_sparsity", 0)).submit()["score"] == pytest.approx(0.4)


def test_diagnose_grading_does_not_confuse_net1_with_net11():
    t = _task("diagnose_corruption", 0)
    lname = t.gt["layer"]
    ctype = t.gt["ctype"]
    assert Episode(_task("diagnose_corruption", 0)).submit(answer=f"layer={lname} type={ctype}")["score"] == 1.0
    wrong = "net.1" if lname == "net.11" else "net.11"
    assert Episode(_task("diagnose_corruption", 0)).submit(answer=f"layer={wrong} type={ctype}")["score"] == 0.5


def test_diagnose_oracle_inspection_is_right_on_a_grid_of_nets_layers_and_types():
    t = _task("diagnose_corruption", 0)
    bad = []
    for net in (0, 5, 9, 14):
        for layer in MZ._DIAG_LAYERS:
            for ct in MZ._DIAG_TYPES:
                if layer == 11 and ct == "scaled":  # x5 on the logits never changes the argmax: excluded by the generator
                    continue
                m = MZ.pool_model(net)
                (px, py), _ = MZ._probe_hidden(55000 + net)
                MZ._corrupt(m, f"net.{layer}.weight", ct, 55000 + net)
                t.model, t.probe_x, t.probe_y = m, px, py
                out = Episode(t, timeout_s=8).run_python(MZ._ORACLE_DIAGNOSE)
                ans = re.search(r"answer:\s*(layer=\S+ type=\w+)", out).group(1)
                if ans != f"layer=net.{layer} type={ct}":
                    bad.append((net, layer, ct, ans))
    assert not bad, bad


def test_grading_is_fast():
    for fam in MZ.MODELZOO_FAMILIES:
        ep = Episode(_task(fam, 1))
        t0 = time.perf_counter()
        ep.submit(answer="[0]" if fam == "find_dead_neurons" else "layer=net.0 type=noisy")
        assert time.perf_counter() - t0 < 0.5, fam


def test_task_weight_hash_is_deterministic_in_process_and_across_processes():
    seeds = [(f, MZ.task_seed(f, i)) for f in MZ.MODELZOO_FAMILIES for i in (0, 4)]
    here = {f"{f}:{s}": MZ.make_modelzoo_task(f, s).weight_hash() for f, s in seeds}
    assert here == {f"{f}:{s}": MZ.make_modelzoo_task(f, s).weight_hash() for f, s in seeds}
    code = ("import json,torch; torch.set_num_threads(1)\n"
            "from editor.wsp_py import modelzoo_eval as MZ\n"
            f"print(json.dumps({{f'{{f}}:{{s}}': MZ.make_modelzoo_task(f, s).weight_hash() for f, s in {seeds!r}}}))")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    assert json.loads(r.stdout.strip().splitlines()[-1]) == here
    assert len(set(here.values())) == len(here)  # tasks really differ


def test_eval_rows_schema_matches_transfer_rows():
    rows = MZ.eval_rows(per_family=1)
    assert len(rows) == 7
    ref = json.loads((HERE / "data" / "eval_transfer.jsonl").read_text().splitlines()[0]) if (HERE / "data" / "eval_transfer.jsonl").exists() else None
    for r in rows:
        assert set(r) == {"task_id", "family", "subtype", "seed", "split", "prompt", "tools"}
        assert r["split"] == "modelzoo" and r["task_id"].startswith("wsp-") and r["prompt"].endswith(f"[task id: {r['task_id']}]")
        assert r["prompt"].startswith(MZ.make_modelzoo_task(r["family"], r["seed"]).prompt)
        if ref:
            assert set(r) == set(ref)


# ------------------------------------------------------------------ eval_runner wiring
@pytest.fixture()
def mz_data(tmp_path, monkeypatch):
    data = tmp_path / "data"
    MZ.build(per_family=1, out=data / "eval_modelzoo.jsonl", run_verify=False)
    monkeypatch.setattr(ER, "DATA", data)
    return data


def test_default_splits_unchanged_and_modelzoo_is_opt_in():
    assert ER.ALL_SPLITS == ["test", "hard", "transfer"]
    assert ER.SPLIT_FILES["modelzoo"] == "eval_modelzoo.jsonl"
    assert ER.parse_args(["--output-dir", "x"]).splits == "all"


def test_splits_modelzoo_with_mock_vllm_and_resume_reruns_nothing(mock, mz_data, tmp_path):
    out = tmp_path / "out"
    s = run(mock, out, "mock-ok", splits="modelzoo", limit=7, seeds="0,1")
    assert s["n_episodes"] == 14 and s["per_split"]["modelzoo"]["n"] == 14 and set(s["per_split"]) == {"modelzoo"}
    assert len(s["per_family"]["modelzoo"]) == 7
    for sd in (0, 1):
        rows = rows_of(out, "modelzoo", "noreason", sd)
        assert len(rows) == 7
        for r in rows:
            assert r["split"] == "modelzoo" and r["task_seed"] >= 50000 and r["task_weight_hash"]
            assert r["stop_reason"] == "submit" and 0.0 <= r["reward"] <= 1.0 and r["n_turns"] == 2
    n_requests = len(mock.requests)
    s2 = run(mock, out, "mock-ok", splits="modelzoo", limit=7, seeds="0,1", extra=("--resume",))
    assert s2["episodes_run_this_invocation"] == 0 and len(mock.requests) == n_requests  # 0 re-runs
    assert s2["n_episodes"] == 14
    # resume completes a partly finished run: drop one row, only that one is re-run
    p = out / "modelzoo_noreason_seed0.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n")
    s3 = run(mock, out, "mock-ok", splits="modelzoo", limit=7, seeds="0,1", extra=("--resume",))
    assert s3["episodes_run_this_invocation"] == 1 and s3["n_episodes"] == 14


def test_all_plus_modelzoo_runs_four_splits_and_plain_all_stays_three(mock, mz_data, tmp_path):
    import shutil
    for name in ("eval_test.jsonl", "eval_hard.jsonl", "eval_transfer.jsonl"):  # the patched DATA dir needs the other splits too
        shutil.copy(HERE / "data" / name, mz_data / name)
    s = run(mock, tmp_path / "a", "mock-ok", splits="all,modelzoo", limit=1, seeds="0")
    assert set(s["per_split"]) == {"test", "hard", "transfer", "modelzoo"} and s["splits"] == ["test", "hard", "transfer", "modelzoo"]
    s = run(mock, tmp_path / "b", "mock-ok", splits="all", limit=1, seeds="0")
    assert set(s["per_split"]) == {"test", "hard", "transfer"}
    s = run(mock, tmp_path / "c", "mock-ok", splits="test,hard,transfer,modelzoo,modelzoo", limit=1, seeds="0")
    assert s["splits"] == ["test", "hard", "transfer", "modelzoo"]


def test_unknown_split_and_missing_modelzoo_file_give_clear_errors(mock, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="unknown split"):
        run(mock, tmp_path / "x", "mock-ok", splits="nope")
    monkeypatch.setattr(ER, "DATA", tmp_path / "empty")
    with pytest.raises(SystemExit, match="modelzoo_eval build"):
        run(mock, tmp_path / "y", "mock-ok", splits="modelzoo")


def test_compare_summaries_shows_modelzoo_row(mock, mz_data, tmp_path):
    from editor.wsp_py import compare_summaries as CS
    run(mock, tmp_path / "base", "mock-ok", splits="modelzoo", limit=2, seeds="0")
    run(mock, tmp_path / "ep1", "mock-ok", splits="modelzoo", limit=2, seeds="0")
    table = CS.table([CS.load(str(tmp_path / "base")), CS.load(str(tmp_path / "ep1"))])
    assert "split modelzoo" in table and "identical task networks across runs: True" in table


# ------------------------------------------------------------------ run_modelzoo_eval.sh
def _dry(extra_env=None):
    env = {"PATH": "/usr/bin:/bin", **(extra_env or {})}
    return subprocess.run(["bash", str(SCRIPT), "--dry-run"], capture_output=True, text=True, env=env, cwd=REPO)


def test_script_is_valid_bash_safe_and_executable():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0
    text = SCRIPT.read_text()
    assert "modal" not in text.lower() and re.search(r"set -[a-z]*u", text) and os.access(SCRIPT, os.X_OK)


def test_script_dry_run_lists_base_ep1_ep2_modelzoo_resume_and_compare(tmp_path):
    out_root = tmp_path / "results"
    r = _dry({"OUT_ROOT": str(out_root), "CKPT_DIR": str(tmp_path / "no_ckpts")})
    assert r.returncode == 0, r.stderr
    o = r.stdout
    assert "DRY RUN" in o and "vllm.entrypoints.openai.api_server" in o and "--enable-lora" in o
    assert "snapshot_download('Son-Of-Zeus/nemotron-orchestrator-8b-wsp-py-sft'" in o and "ep1/*" in o  # adapters absent -> HF
    for name in ("nvidia/Nemotron-Orchestrator-8B", "--model ep1", "--model ep2"):
        assert name in o
    assert o.count("--splits modelzoo") == 3 and o.count("--resume") == 3 and "--mode reason" in o and "--mode noreason" not in o
    assert "editor.wsp_py.compare_summaries" in o and f"{out_root}/base_reason" in o
    assert not out_root.exists(), "dry run must not create anything"


def test_script_dry_run_uses_local_checkpoints_and_configurable_modes_models(tmp_path):
    ck = tmp_path / "ck"
    for n in (47, 94):
        (ck / f"checkpoint-{n}").mkdir(parents=True)
    r = _dry({"CKPT_DIR": str(ck), "MODES": "noreason reason", "MODELS": "base ep1 ep2", "OUT_ROOT": str(tmp_path / "o")})
    assert r.returncode == 0, r.stderr
    o = r.stdout
    assert "snapshot_download" not in o
    assert f"ep1={ck}/checkpoint-47" in o and f"ep2={ck}/checkpoint-94" in o
    assert o.count("--splits modelzoo") == 6 and o.count("editor.wsp_py.compare_summaries") == 2
    r = _dry({"MODELS": "base", "CKPT_DIR": str(tmp_path / "none")})
    assert "--enable-lora" not in r.stdout and "snapshot_download" not in r.stdout and r.stdout.count("--splits modelzoo") == 1


def test_script_rejects_bad_model_or_mode():
    assert _dry({"MODELS": "ep3"}).returncode == 2
    assert _dry({"MODES": "think"}).returncode == 2
