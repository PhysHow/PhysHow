"""Wall-clock deadline of a run."""

from time import monotonic


class BudgetExceeded(Exception):
    """The deadline passed."""


def check_deadline(deadline):
    """Return the seconds left, or raise BudgetExceeded."""
    remaining = deadline - monotonic()
    if remaining <= 0.0:
        raise BudgetExceeded("time budget exhausted")
    return remaining
