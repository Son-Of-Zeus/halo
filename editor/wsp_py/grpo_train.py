"""Halo 1.3.0 environmental-GRPO entry point with the ``wsp_py`` environment registered.

Halo resolves ``environment_type`` against the factories registered in the TRAINING process and ships the factory to
its Ray actors, which import ``editor.wsp_py.grpo_env`` by module path (agent-docs/.../environments/custom.md
"Register it"). So: import our module (registers ``wsp_py``), then run Halo's stock script unchanged.

    PYTHONPATH=/bundle:/workspace torchrun --nproc_per_node=1 /bundle/editor/wsp_py/grpo_train.py <config.yaml> [--k=v]
"""
import os

# Environmental GRPO has no YAML ``dataset_num_proc`` (EnvironmentalGRPOScriptArguments does not declare it), so its
# dataset map/filter use Halo's default: 3/4 of the CPUs (17 workers on h200), which died with "One of the
# subprocesses has abruptly died during map operation" in the 12 Dec smoke. HALO_DATASET_NUM_PROC=1 makes Halo pass
# num_proc=None to ``datasets`` (in-process; HF would still spawn a subprocess at num_proc=1). Read at import of
# halo.data.pipeline.coordinated_map, so it is set before any Halo import. An explicit value is respected.
os.environ.setdefault("HALO_DATASET_NUM_PROC", "1")

import editor.wsp_py.grpo_env  # noqa: F401  registers environment_type "wsp_py"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
