from src.bom.fusion import fuse_bom_max


def test_fuse_bom_max_counts_each_class_separately() -> None:
    top = {0: 2, 1: 0, 2: 1}
    side = {0: 1, 1: 3, 2: 1}
    assert fuse_bom_max(top, side) == {0: 2, 1: 3, 2: 1}


def test_fuse_bom_max_accepts_string_class_keys() -> None:
    top = {"0": 1, "1": 1, "2": 0}
    side = {"0": 1, "1": 0, "2": 2}
    assert fuse_bom_max(top, side) == {0: 1, 1: 1, 2: 2}
