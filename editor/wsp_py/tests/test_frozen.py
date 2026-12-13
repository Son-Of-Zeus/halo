"""Frozen task loading is scoped to an archived episode."""

import io
import zipfile

import numpy as np
import pytest
import torch

from editor.wsp_py import eval_runner, frozen, networks


def test_frozen_weights_and_fresh_generation(tmp_path, monkeypatch):
    row = {"family": "construct_logic", "split": "test_hard", "task_id": "example", "seed": 30000}
    original = eval_runner.build_task("hard", row)
    initial_hash = original.weight_hash()
    with torch.no_grad():
        next(original.model.parameters()).add_(1)
    expected = {("hard", "example"): original.weight_hash()}
    monkeypatch.setattr(frozen, "reference_hashes", lambda: expected)
    state = {"initial/" + k: v.numpy() for k, v in original.model.state_dict().items()}
    data = io.BytesIO()
    np.savez(data, **state, **{"probe/x": original.probe_x.numpy(), "probe/y": original.probe_y.numpy()})
    path = tmp_path / "weights.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("example.npz", data.getvalue())
    restored = frozen.build_frozen_task("hard", row, path)
    assert restored.weight_hash() == original.weight_hash() != initial_hash
    expected["hard", "example"] = "invalid"
    with pytest.raises(ValueError, match="hash mismatch"):
        frozen.build_frozen_task("hard", row, path)
    assert networks.frozen_states.get() is None
    assert eval_runner.build_task("hard", row).weight_hash() == initial_hash
    fresh = eval_runner.build_task("hard", dict(row, seed=30077, task_id="unseen"))
    assert fresh.weight_hash() != initial_hash
