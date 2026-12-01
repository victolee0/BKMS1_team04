"""Default unlimited budget and explicit limit enforcement."""
import pytest
from jobsem.llm import CallBudget


def test_default_budget_unlimited():
    budget = CallBudget()
    for _ in range(1000):
        budget.reserve()
    assert budget.max_calls is None
    assert budget.used == 1000


def test_explicit_budget_limit():
    budget = CallBudget(max_calls=2)
    budget.reserve()
    budget.reserve()
    with pytest.raises(RuntimeError):
        budget.reserve()
    assert budget.used == 2
