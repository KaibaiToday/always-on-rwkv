"""Unit tests for hourly BudgetController (§5.3)."""

from always_on.runtime.budget import BudgetController


def test_budget_controller_throttles_and_recovers_after_one_hour() -> None:
    bc = BudgetController(
        max_gen_tokens_per_hour=1000,
        max_inject_tokens_per_hour=2000,
        low_power_think_hz=2.0,
    )
    bc.record_generated(600, now=10.0)
    bc.record_injected(500, now=10.0)
    st1 = bc.status(now=10.0)
    assert st1.gen_budget_low is False
    assert st1.recommended_think_hz is None

    bc.record_generated(500, now=20.0)
    st2 = bc.status(now=20.0)
    assert st2.gen_budget_low is True
    assert st2.recommended_think_hz == 2.0
    assert st2.recommended_env_budget == "low"

    # After 1 hour passes from t=10.0, t=10.0 events expire
    st3 = bc.status(now=3615.0)
    assert st3.gen_tokens_1h == 500
    assert st3.gen_budget_low is False
