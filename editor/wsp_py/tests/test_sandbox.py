import torch

from editor.wsp_py.sandbox import MAX_OUTPUT_CHARS, Sandbox


def test_persistence_across_calls():
    sb = Sandbox({"model": torch.nn.Linear(3, 2)})
    sb.run("x = 41")
    out = sb.run("print(x + 1)")
    assert "42" in out


def test_edit_to_model_persists():
    m = torch.nn.Linear(3, 2)
    sb = Sandbox({"model": m})
    sb.run("import torch\nwith torch.no_grad():\n    model.weight.zero_()")
    assert float(m.weight.abs().sum()) == 0.0


def test_timeout():
    sb = Sandbox({}, timeout_s=1)
    out = sb.run("while True:\n    pass")
    assert "Timeout" in out


def test_output_truncation():
    sb = Sandbox({})
    out = sb.run("print('a' * 20000)")
    assert len(out) <= MAX_OUTPUT_CHARS + 120
    assert "truncated" in out


def test_error_is_captured_not_raised():
    sb = Sandbox({})
    out = sb.run("raise ValueError('boom')")
    assert "ValueError" in out and "boom" in out


def test_isolation_namespaces():
    a = Sandbox({})
    b = Sandbox({})
    a.run("secret = 123")
    out = b.run("print('secret' in dir())")
    assert "False" in out
