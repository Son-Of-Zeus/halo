from editor.wsp_py import tasks as T


def test_seed_ranges_disjoint():
    assert T.TRAIN_SEEDS[1] < T.TEST_SEEDS[0]
    assert T.TEST_SEEDS[1] < T.HARD_SEEDS[0]


def test_no_weight_hash_overlap_sample():
    fam = "repair_unit"
    train_h = {T.make_task(fam, T.TRAIN_SEEDS[0] + i, "train").weight_hash() for i in range(8)}
    test_h = {T.make_task(fam, T.TEST_SEEDS[0] + i, "test").weight_hash() for i in range(8)}
    hard_h = {T.make_task(fam, T.HARD_SEEDS[0] + i, "test_hard").weight_hash() for i in range(8)}
    assert not (train_h & test_h)
    assert not (train_h & hard_h)
    assert not (test_h & hard_h)
