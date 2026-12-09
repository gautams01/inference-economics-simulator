import math

import pandas as pd
import pytest

from inference_econ.model import (
    MissingThroughputError,
    build_cost_table,
    cost_per_million_tokens,
    crossover_move_pct,
    rebalance,
    sensitivity,
)


def _costs(rows):
    """rows: list of (date, chip, usd_per_million_tokens)."""
    return pd.DataFrame(rows, columns=["date", "chip", "usd_per_million_tokens"])


def test_cost_formula_hand_example():
    # $2.00/hr at 1,000 tok/s -> 3.6M tokens/hr -> $0.5556 per M tokens
    assert cost_per_million_tokens(2.00, 1000) == pytest.approx(0.5556, abs=1e-4)


def test_higher_price_means_higher_cost():
    assert cost_per_million_tokens(3.0, 1000) > cost_per_million_tokens(2.0, 1000)


def test_cost_rejects_missing_throughput():
    with pytest.raises(ValueError):
        cost_per_million_tokens(2.0, float("nan"))
    with pytest.raises(ValueError):
        cost_per_million_tokens(2.0, 0)


def test_missing_throughput_names_the_chip():
    prices = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-01"],
            "chip": ["H100_SXM", "MI300X"],
            "price_type": ["ondemand", "ondemand"],
            "usd_per_gpu_hour": [2.0, 1.8],
        }
    )
    with pytest.raises(MissingThroughputError, match="MI300X") as exc:
        build_cost_table(prices, {"H100_SXM": 1000.0, "MI300X": None}, {"H100_SXM": 1, "MI300X": 1})
    assert exc.value.chips == ["MI300X"]


def test_rebalance_never_switches_below_threshold():
    # B cheaper than A by 5% every day; threshold 10% -> never move.
    rows = []
    for d in pd.date_range("2026-11-01", periods=10):
        rows += [(d, "A", 1.00), (d, "B", 0.95)]
    out = rebalance(_costs(rows), 1e9, "A", threshold_pct=10, switching_cost_usd=100)
    assert not out["switched"].any()
    assert (out["chip_held"] == "A").all()
    assert out["cumulative_net_savings"].iloc[-1] == pytest.approx(0.0)


def test_switching_cost_deducted_each_switch():
    # Leader flips A -> B -> A with a 50% spread; threshold 10%.
    days = pd.date_range("2026-11-01", periods=3)
    rows = [
        (days[0], "A", 1.0), (days[0], "B", 2.0),
        (days[1], "A", 2.0), (days[1], "B", 1.0),
        (days[2], "A", 1.0), (days[2], "B", 2.0),
    ]
    tokens = 1e6  # 1M tokens/day so daily cost == cost per M
    fee = 0.25
    out = rebalance(_costs(rows), tokens, "A", threshold_pct=10, switching_cost_usd=fee)
    assert out["switched"].tolist() == [False, True, True]
    assert out["chip_held"].tolist() == ["A", "B", "A"]
    assert out["daily_cost"].tolist() == pytest.approx([1.0, 1.0 + fee, 1.0 + fee])
    # Baseline pays 1+2+1 = 4; strategy pays 3 + 2 fees.
    assert out["cumulative_net_savings"].iloc[-1] == pytest.approx(4.0 - (3.0 + 2 * fee))


def test_crossover_is_exact():
    base = {"A": 1.0, "B": 1.2}
    move, new = crossover_move_pct(base, "A")
    assert move == pytest.approx(20.0) and new == "B"
    move, new = crossover_move_pct(base, "B")
    assert move == pytest.approx((1.0 / 1.2 - 1) * 100) and new == "B"


def test_sensitivity_out_of_range_reports_none():
    base = {"A": 1.0, "B": 2.0}  # A must rise 100% to lose the lead
    curve, cross = sensitivity(base, range(-20, 25, 5), (-20, 20))
    row = cross.set_index("chip").loc["A"]
    assert not row["within_range"]
    assert row["crossover_label"] == "none within range"
    assert len(curve) == 2 * 9
    assert math.isclose(curve.query("chip_moved == 'A' and move_pct == 20")["usd_per_million_tokens"].iloc[0], 1.2)
