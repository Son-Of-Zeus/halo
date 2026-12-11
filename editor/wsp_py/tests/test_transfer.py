import time

import torch

from editor.wsp_py import transfer_eval as TE
from editor.wsp_py import tasks as T
from editor.wsp_py.env import Episode


def test_real_cnn_is_different_architecture_and_trains():
    m = TE._train_cnn(40000)
    kinds = {type(l).__name__ for l in m.net}
    assert "Conv2d" in kinds and "BatchNorm2d" in kinds and "MaxPool2d" in kinds
    from editor.wsp_py import networks as N

    d = TE._digits()
    assert N.accuracy(m, *d["test"]) >= 0.9  # real digits, real accuracy


def test_transfer_seed_range_disjoint_from_train():
    assert T.HARD_SEEDS[1] < TE.TRANSFER_SEEDS[0]


def test_transfer_families_solvable_and_fast():
    import pytest

    for fam in TE.TRANSFER_FAMILIES:
        seed = TE.TRANSFER_SEEDS[0] + 7
        task = TE.make_transfer_task(fam, seed)
        reward, _ = TE.oracle_solve(task)
        assert reward >= 0.95, (fam, reward)
        # grading time
        task2 = TE.make_transfer_task(fam, seed)
        ep = Episode(task2)
        t0 = time.perf_counter()
        ep.submit()
        assert time.perf_counter() - t0 < 2.0


def test_transfer_noop_below_solved():
    for fam in TE.TRANSFER_FAMILIES:
        seed = TE.TRANSFER_SEEDS[0] + 3
        ep = Episode(TE.make_transfer_task(fam, seed))
        noop = ep.submit().get("score", 0.0)
        solved, _ = TE.oracle_solve(TE.make_transfer_task(fam, seed))
        assert noop <= solved
        assert solved >= 0.95


def test_transfer_deterministic():
    a = TE.make_transfer_task("repair_unit", 40100)
    b = TE.make_transfer_task("repair_unit", 40100)
    assert a.weight_hash() == b.weight_hash()


def test_transfer_disjoint_weight_hashes_from_synthetic():
    xf = {TE.make_transfer_task("repair_unit", TE.TRANSFER_SEEDS[0] + i).weight_hash() for i in range(4)}
    tr = {T.make_task("repair_unit", T.TRAIN_SEEDS[0] + i, "train").weight_hash() for i in range(4)}
    assert not (xf & tr)
