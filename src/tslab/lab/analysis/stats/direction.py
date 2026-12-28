"""Which end of a metric scale is best."""

from collections.abc import Mapping
from enum import StrEnum

__all__ = ['Direction']


class Direction(StrEnum):
    """Whether a larger metric value is better or worse."""

    HIGHER_IS_BETTER = 'higher_is_better'
    LOWER_IS_BETTER = 'lower_is_better'

    @property
    def sign(self) -> int:
        """Return +1 when larger is better and -1 when smaller is better."""
        return _SIGNS[self]


_SIGNS: Mapping[Direction, int] = {Direction.HIGHER_IS_BETTER: 1, Direction.LOWER_IS_BETTER: -1}
