"""Thread-safe, subprocess-isolated Python sandbox for GRPO rollouts.

Halo's rollout actors step many episodes concurrently on worker threads (``EpisodeDispatcher`` offloads each env call
to a thread pool), so the in-process ``sandbox.Sandbox`` (SIGALRM + process-wide ``redirect_stdout``) is unsafe there:
signals only reach the main thread and stdout redirection is global. Here every episode gets its OWN worker process:

* the parent (:class:`SubprocessSandbox`) talks to it over a private stdin/stdout pipe pair, JSON lines, with a
  ``select``-based deadline, so it is safe to call from any thread and never touches signals or ``sys.stdout``;
* the worker (``python -m editor.wsp_py.grpo_sandbox``) holds the live ``model`` / ``state_dict`` / ``probe_x`` /
  ``probe_y`` / ``task_meta`` namespace, so edits persist across ``run_python`` calls exactly like the eval sandbox;
* soft timeout: a watchdog thread inside the worker interrupts the running cell after ``timeout_s`` (the cell sees
  ``TimeoutError: code exceeded 5s limit``, state survives); hard timeout: if the worker is still silent after
  ``timeout_s + grace_s`` (a long C call holding the GIL) the parent kills the worker's whole process group, starts a
  fresh one from the pristine task bundle, and tells the model its ``model`` was reset;
* every cell runs under ``torch.no_grad()`` (autograd off), with one torch thread, in its own session/process group.

The worker only ever receives :func:`grpo_tasks.public_bundle` (weights, probe batch, meta): never the hidden test
split, the grader or the ground truth.
"""
from __future__ import annotations

import io
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

MAX_OUTPUT_CHARS = 4000
DEFAULT_TIMEOUT_S = 5
DEFAULT_GRACE_S = 3.0
STARTUP_TIMEOUT_S = 120.0
REPO_ROOT = Path(__file__).resolve().parents[2]


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit - 80]
    return head + f"\n...[truncated {len(text) - (limit - 80)} chars]"


class SandboxDied(RuntimeError):
    pass


# ============================================================================= parent side
class SubprocessSandbox:
    """One worker process per episode. Methods are serialized by a lock, so a handler may be called from any thread."""

    def __init__(self, bundle_path: str, timeout_s: int = DEFAULT_TIMEOUT_S, grace_s: float = DEFAULT_GRACE_S,
                 python: str | None = None):
        self.bundle_path = bundle_path
        self.timeout_s = int(timeout_s)
        self.grace_s = float(grace_s)
        self.python = python or sys.executable
        self.restarts = 0
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._buf = b""
        self._start()

    # ---- process management
    def _start(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[k] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""          # the sandbox never touches a GPU
        env.pop("HF_TOKEN", None)                 # nor any secret of the trainer
        env.pop("WANDB_API_KEY", None)
        self._proc = subprocess.Popen(
            [self.python, "-u", "-m", "editor.wsp_py.grpo_sandbox"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=str(REPO_ROOT), env=env, start_new_session=True, close_fds=True,
        )
        self._buf = b""
        reply = self._request({"op": "load", "path": self.bundle_path}, deadline=STARTUP_TIMEOUT_S)
        if not reply.get("ok"):
            self.close()
            raise SandboxDied(f"sandbox failed to load the task: {reply.get('error')}")

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for f in (proc.stdin, proc.stdout):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            self._kill()

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    # ---- wire
    def _request(self, msg: dict, deadline: float) -> dict:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise SandboxDied("sandbox process is not running")
        try:
            proc.stdin.write((json.dumps(msg) + "\n").encode())
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise SandboxDied(f"sandbox pipe closed: {e}") from None
        end = time.monotonic() + deadline
        fd = proc.stdout.fileno()
        while b"\n" not in self._buf:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError("sandbox did not answer in time")
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                continue
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                raise SandboxDied("sandbox process exited")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode())

    def _restart(self, why: str) -> str:
        self._kill()
        self.restarts += 1
        self._start()
        return f"\n[sandbox] {why}; the sandbox was restarted and `model` was reset to its original weights."

    # ---- API
    def run(self, code: str) -> str:
        """Run one cell. Returns the eval-format text: stdout, then ``[stderr]`` + traceback on any error."""
        with self._lock:
            try:
                reply = self._request({"op": "run", "code": code, "timeout": self.timeout_s},
                                      deadline=self.timeout_s + self.grace_s)
                return reply["out"]
            except TimeoutError:
                note = self._restart("the cell did not stop at its time limit")
                return truncate(f"[stderr]\nTimeoutError: code exceeded {self.timeout_s}s limit{note}")
            except SandboxDied as e:
                note = self._restart(f"the sandbox process died ({e})")
                return truncate(f"[stderr]\nRuntimeError: your code killed the sandbox process{note}")

    def export_state(self, path: str) -> bool:
        """``torch.save`` the ORIGINAL model object's state_dict (what the eval grades) to ``path``."""
        with self._lock:
            try:
                return bool(self._request({"op": "export", "path": path}, deadline=60.0).get("ok"))
            except (TimeoutError, SandboxDied):
                return False


# ============================================================================= worker side
class _CellTimeout(Exception):
    pass


def _worker_main() -> int:  # pragma: no cover - exercised through SubprocessSandbox in tests
    import _thread
    import math

    import numpy as np
    import torch

    torch.set_num_threads(1)
    # Protocol channel = a private dup of fd 1; fd 1 itself is pointed at stderr (/dev/null) so C-level prints from
    # user code can never corrupt the protocol.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = io.TextIOWrapper(os.fdopen(os.dup(2), "wb"), write_through=True)
    rd = os.fdopen(os.dup(0), "r")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)               # user code reading stdin can never eat protocol messages
    sys.stdin = open(os.devnull)

    ns: dict[str, Any] = {}
    model_obj = None

    def reply(obj: dict) -> None:
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    for raw in rd:
        if not raw.strip():
            continue
        msg = json.loads(raw)
        op = msg.get("op")
        if op == "load":
            try:
                from editor.wsp_py import grpo_tasks as GT

                bundle = torch.load(msg["path"], weights_only=False)
                model_obj = GT.model_from_bundle(bundle)
                ns = {"torch": torch, "np": np, "numpy": np, "math": math, "__builtins__": __builtins__,
                      "model": model_obj, "state_dict": model_obj.state_dict(), "probe_x": bundle["probe_x"],
                      "probe_y": bundle["probe_y"], "task_meta": bundle["meta"]}
                reply({"ok": True})
            except Exception as e:  # noqa: BLE001
                reply({"ok": False, "error": f"{type(e).__name__}: {e}"})
        elif op == "run":
            out, err = io.StringIO(), io.StringIO()
            timeout = int(msg.get("timeout", DEFAULT_TIMEOUT_S))
            fired = threading.Event()
            done = threading.Event()

            def watchdog():
                if not done.wait(timeout):
                    fired.set()
                    _thread.interrupt_main()

            wd = threading.Thread(target=watchdog, daemon=True)
            wd.start()
            try:
                try:
                    with redirect_stdout(out), redirect_stderr(err), torch.no_grad():
                        exec(msg["code"], ns)  # noqa: S102 - isolated worker process
                finally:
                    done.set()
            except KeyboardInterrupt:
                if fired.is_set():
                    err.write(f"\nTimeoutError: code exceeded {timeout}s limit")
                else:
                    err.write(traceback.format_exc())
            except (Exception, SystemExit):  # noqa: BLE001 - surface any error (incl. sys.exit) as stderr text
                err.write(traceback.format_exc())
            wd.join(timeout=0.1)
            combined = out.getvalue()
            e = err.getvalue()
            if e.strip():
                combined += ("\n" if combined else "") + "[stderr]\n" + e
            reply({"out": truncate(combined.rstrip("\n")) or "(no output)"})
        elif op == "export":
            try:
                torch.save({k: v.detach().clone() for k, v in model_obj.state_dict().items()}, msg["path"])
                reply({"ok": True})
            except Exception as e:  # noqa: BLE001
                reply({"ok": False, "error": f"{type(e).__name__}: {e}"})
        else:
            reply({"ok": False, "error": f"unknown op {op!r}"})
    return 0


def write_bundle(bundle: dict, directory: str | None = None) -> str:
    import torch

    fd, path = tempfile.mkstemp(prefix="wsp_grpo_bundle_", suffix=".pt", dir=directory)
    os.close(fd)
    torch.save(bundle, path)
    return path


if __name__ == "__main__":
    raise SystemExit(_worker_main())
