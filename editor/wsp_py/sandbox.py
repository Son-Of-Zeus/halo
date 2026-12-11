"""An in-process Python sandbox: a persistent namespace, a timeout, and truncated output.

State (edits to ``model``) persists across ``run`` calls within one episode. A SIGALRM
timeout guards each call on Linux; stdout/stderr are captured and truncated.
"""
from __future__ import annotations

import io
import math
import signal
import traceback
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

import numpy as np
import torch

MAX_OUTPUT_CHARS = 4000
DEFAULT_TIMEOUT_S = 5


class _Timeout(Exception):
    pass


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit - 80]
    return head + f"\n...[truncated {len(text) - (limit - 80)} chars]"


class Sandbox:
    """A persistent execution namespace for one episode."""

    def __init__(self, env: dict[str, Any], timeout_s: int = DEFAULT_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.ns: dict[str, Any] = {
            "torch": torch,
            "np": np,
            "numpy": np,
            "math": math,
            "__builtins__": __builtins__,
        }
        self.ns.update(env)

    def run(self, code: str) -> str:
        out = io.StringIO()
        err = io.StringIO()
        prev = None
        grad_was_enabled = torch.is_grad_enabled()
        use_alarm = hasattr(signal, "SIGALRM")
        if use_alarm:
            def _handler(signum, frame):  # noqa: ANN001
                raise _Timeout()

            prev = signal.signal(signal.SIGALRM, _handler)
            signal.alarm(self.timeout_s)
        try:
            with redirect_stdout(out), redirect_stderr(err):
                exec(code, self.ns)  # noqa: S102 - sandboxed scripted traces
        except _Timeout:
            err.write(f"\nTimeoutError: code exceeded {self.timeout_s}s limit")
        except (Exception, SystemExit):  # noqa: BLE001 - surface any error (incl. sys.exit) as stderr text
            err.write(traceback.format_exc())
        finally:
            if use_alarm:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev)
            # isolate autograd state: user code must never leak a disabled-grad state to the host
            torch.set_grad_enabled(grad_was_enabled)
        combined = out.getvalue()
        e = err.getvalue()
        if e.strip():
            combined += ("\n" if combined else "") + "[stderr]\n" + e
        return _truncate(combined.rstrip("\n")) or "(no output)"
