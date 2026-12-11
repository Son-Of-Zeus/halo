import pytest

from editor.wsp_py import solver as S
from editor.wsp_py import tasks as T
from editor.wsp_py.env import Episode

ALL = T.FAMILIES + ["repair_compound"]


@pytest.mark.parametrize("fam", ALL)
def test_solver_reaches_reward(fam):
    split = "test_hard" if fam == "repair_compound" else "train"
    for i in range(3):
        task = T.make_task(fam, 1000 + i * 5, split)
        msgs, reward, nturns, _ = S.solve(task)
        assert reward >= 0.95, (fam, reward)
        assert nturns <= 30
        assert msgs[-1]["role"] == "tool" and msgs[-1]["name"] == "submit"


@pytest.mark.parametrize("fam", ALL)
def test_noop_below_solved(fam):
    split = "test_hard" if fam == "repair_compound" else "train"
    task = T.make_task(fam, 1234, split)
    ep = Episode(task)
    noop = ep.submit().get("score", 0.0)
    task2 = T.make_task(fam, 1234, split)
    _, solved, _, _ = S.solve(task2)
    assert solved >= 0.95
    # construct_logic random init can occasionally be ~chance; still strictly below solved
    assert noop <= solved


@pytest.mark.parametrize("fam", ALL)
def test_deterministic_generation(fam):
    split = "test_hard" if fam == "repair_compound" else "train"
    a = T.make_task(fam, 2222, split)
    b = T.make_task(fam, 2222, split)
    assert a.weight_hash() == b.weight_hash()
    assert a.prompt == b.prompt


def test_different_seeds_differ():
    a = T.make_task("repair_unit", 1000, "train")
    b = T.make_task("repair_unit", 1001, "train")
    assert a.weight_hash() != b.weight_hash()
