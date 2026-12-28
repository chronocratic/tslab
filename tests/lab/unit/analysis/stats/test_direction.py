from tslab.lab.analysis.stats.direction import Direction


def test_direction_sign() -> None:
    assert Direction.HIGHER_IS_BETTER.sign == 1
    assert Direction.LOWER_IS_BETTER.sign == -1
