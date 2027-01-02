from typing import Any

import pytest

from futures_research import final_check


def report(**changes: float) -> dict[str, Any]:
    strategy = {"annual_return": 0.16, "max_drawdown": 0.3, "sharpe": 1.0, "sharpe_double_cost": 0.9}
    return {"strategy": {**strategy, **changes}, "hold": {"sharpe": 0.9}, "control": {"p_value": 0.01}}


def test_passes_only_when_every_condition_holds() -> None:
    assert all(final_check.final_verdict(report()).values())


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"annual_return": 0.149}, "reaches_goal"),
        ({"max_drawdown": 0.36}, "drawdown_within_limit"),
        ({"sharpe": 0.89}, "matches_hold"),
        ({"sharpe_double_cost": 0.79}, "survives_double_cost"),
    ],
)
def test_names_the_condition_that_failed(changes: dict[str, float], failed: str) -> None:
    verdict = final_check.final_verdict(report(**changes))
    assert [name for name, ok in verdict.items() if not ok] == [failed]


def test_luck_fails_the_check() -> None:
    lucky = {**report(), "control": {"p_value": 0.05}}
    assert not final_check.final_verdict(lucky)["beats_shifted_signals"]


def test_refuses_to_run_while_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNLOCK_FINAL_TEST", raising=False)
    monkeypatch.setattr("sys.argv", ["final_check", "final_test"])
    with pytest.raises(SystemExit, match="locked"):
        final_check.main()
