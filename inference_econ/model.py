"""Pure computation for Inference Economics Simulator: cost per token, sensitivity, rebalancing.

No file I/O lives here. Every function takes plain values or DataFrames and
returns new values or DataFrames, so it can be tested in isolation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import pandas as pd

SECONDS_PER_HOUR = 3600
TOKENS_PER_MILLION = 1_000_000


class MissingThroughputError(ValueError):
    """Raised when cost is requested for a chip that has no published throughput."""

    def __init__(self, chips: Iterable[str]):
        self.chips = sorted(set(chips))
        super().__init__(
            "Cannot compute cost: no published throughput for chip(s) "
            f"{', '.join(self.chips)}. Fill data/throughput.csv with a published "
            "figure and source URL (values are never estimated)."
        )


def _is_missing(value: float | None) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def cost_per_million_tokens(price_per_gpu_hour: float, tokens_per_sec_per_gpu: float) -> float:
    """Return USD per million output tokens for one accelerator.

    cost = price_per_gpu_hour / (tokens_per_sec_per_gpu * 3600 / 1e6)

    Both inputs are per GPU, so the number of GPUs in a replica cancels out:
    a 2-GPU replica costs twice as much per hour and produces twice as many
    tokens per hour. gpus_per_replica is only needed for replica-level cost
    reporting (see replica_cost_per_hour).

    Raises ValueError if throughput is missing or non-positive, or price is negative.
    """
    if _is_missing(tokens_per_sec_per_gpu) or tokens_per_sec_per_gpu <= 0:
        raise ValueError(f"tokens_per_sec_per_gpu must be a positive number, got {tokens_per_sec_per_gpu!r}")
    if _is_missing(price_per_gpu_hour) or price_per_gpu_hour < 0:
        raise ValueError(f"price_per_gpu_hour must be a non-negative number, got {price_per_gpu_hour!r}")
    million_tokens_per_hour = tokens_per_sec_per_gpu * SECONDS_PER_HOUR / TOKENS_PER_MILLION
    return price_per_gpu_hour / million_tokens_per_hour


def replica_cost_per_hour(price_per_gpu_hour: float, gpus_per_replica: int) -> float:
    """Return the hourly cost of one model replica (price per GPU x GPUs per replica)."""
    return price_per_gpu_hour * gpus_per_replica


def split_by_throughput(throughput: Mapping[str, float | None]) -> tuple[dict[str, float], list[str]]:
    """Split a chip->throughput mapping into (available, missing chip names)."""
    available = {c: float(v) for c, v in throughput.items() if not _is_missing(v) and v > 0}
    missing = sorted(c for c in throughput if c not in available)
    return available, missing


def build_cost_table(
    prices: pd.DataFrame,
    throughput: Mapping[str, float | None],
    gpus_per_replica: Mapping[str, int],
) -> pd.DataFrame:
    """Compute cost per million tokens for every chip x date x price_type.

    prices: columns date, chip, price_type, usd_per_gpu_hour.
    throughput: chip -> output tokens/sec/GPU (None/NaN means missing).
    gpus_per_replica: chip -> GPUs needed to host one replica.

    Raises MissingThroughputError naming every chip in `prices` that lacks
    throughput. Filter those chips out before calling if you want a partial table.
    """
    chips = prices["chip"].unique()
    missing = [c for c in chips if _is_missing(throughput.get(c))]
    if missing:
        raise MissingThroughputError(missing)

    out = prices[["date", "chip", "price_type", "usd_per_gpu_hour"]].copy()
    out["output_tokens_per_sec_per_gpu"] = out["chip"].map(throughput).astype(float)
    out["usd_per_million_tokens"] = [
        cost_per_million_tokens(p, t)
        for p, t in zip(out["usd_per_gpu_hour"], out["output_tokens_per_sec_per_gpu"])
    ]
    out["gpus_per_replica"] = out["chip"].map(gpus_per_replica)
    out["usd_per_replica_hour"] = out["usd_per_gpu_hour"] * out["gpus_per_replica"]
    return out.sort_values(["price_type", "date", "usd_per_million_tokens"]).reset_index(drop=True)


def cheapest_chip(costs: Mapping[str, float]) -> str:
    """Return the chip with the lowest cost (ties broken alphabetically)."""
    return min(sorted(costs), key=lambda c: costs[c])


def crossover_move_pct(base_costs: Mapping[str, float], chip: str) -> tuple[float | None, str | None]:
    """Exact % price move for `chip` at which the cheapest chip changes.

    Cost per token is linear in price, so the crossover is closed-form:
    - If `chip` is currently cheapest, it loses the lead when its cost rises to
      the runner-up's cost: move = runner_up / cost - 1 (positive).
    - Otherwise it takes the lead when its cost falls to the current leader's:
      move = leader / cost - 1 (negative).

    Returns (move_pct, new_cheapest_chip), or (None, None) with fewer than two chips.
    """
    if chip not in base_costs or len(base_costs) < 2:
        return None, None
    own = base_costs[chip]
    others = {c: v for c, v in base_costs.items() if c != chip}
    leader = cheapest_chip(base_costs)
    if leader == chip:
        runner_up = cheapest_chip(others)
        return (others[runner_up] / own - 1) * 100, runner_up
    return (base_costs[leader] / own - 1) * 100, chip


def sensitivity(
    base_costs: Mapping[str, float],
    moves_pct: Iterable[float],
    range_pct: tuple[float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scale each chip's price across `moves_pct`, holding the others fixed.

    base_costs: chip -> USD per million tokens at the base price.
    moves_pct: grid of price moves in percent, e.g. [-20, -15, ..., 20].
    range_pct: (min, max) used to decide whether a crossover is "within range".

    Returns (curve, crossovers):
    - curve: chip_moved, move_pct, usd_per_million_tokens, cheapest_chip
    - crossovers: chip, base_usd_per_million_tokens, is_cheapest_at_base,
      crossover_move_pct (exact), new_cheapest_chip, within_range, crossover_label
    """
    moves = list(moves_pct)
    curve_rows = []
    for chip in sorted(base_costs):
        for m in moves:
            scaled = dict(base_costs)
            scaled[chip] = base_costs[chip] * (1 + m / 100)
            curve_rows.append(
                {
                    "chip_moved": chip,
                    "move_pct": m,
                    "usd_per_million_tokens": scaled[chip],
                    "cheapest_chip": cheapest_chip(scaled),
                }
            )
    curve = pd.DataFrame(curve_rows, columns=["chip_moved", "move_pct", "usd_per_million_tokens", "cheapest_chip"])

    lo, hi = range_pct
    leader = cheapest_chip(base_costs) if base_costs else None
    cross_rows = []
    for chip in sorted(base_costs):
        move, new_leader = crossover_move_pct(base_costs, chip)
        within = move is not None and lo <= move <= hi
        if move is None:
            label = "none (only one chip with data)"
        elif within:
            label = f"{move:+.1f}% -> {new_leader} cheapest"
        else:
            label = "none within range"
        cross_rows.append(
            {
                "chip": chip,
                "base_usd_per_million_tokens": base_costs[chip],
                "is_cheapest_at_base": chip == leader,
                "crossover_move_pct": move,
                "new_cheapest_chip": new_leader,
                "within_range": within,
                "crossover_label": label,
            }
        )
    return curve, pd.DataFrame(cross_rows)


def rebalance(
    costs: pd.DataFrame,
    daily_output_tokens: float,
    baseline_chip: str,
    threshold_pct: float,
    switching_cost_usd: float,
) -> pd.DataFrame:
    """Simulate a threshold rebalancing rule against staying on `baseline_chip`.

    costs: columns date, chip, usd_per_million_tokens (one price type only).
    Prices are forward-filled per chip between observations; a chip is not
    eligible before its first observation.

    Rule: start on baseline_chip. Each date, if the cheapest chip's cost is
    more than threshold_pct below the held chip's cost, move to it and charge
    switching_cost_usd that day. Decisions use the same day's prices.

    Returns date, chip_held, switched, daily_cost, baseline_cost,
    cumulative_net_savings (baseline cost minus strategy cost, cumulative).
    """
    wide = (
        costs.pivot_table(index="date", columns="chip", values="usd_per_million_tokens", aggfunc="mean")
        .sort_index()
        .ffill()
    )
    if baseline_chip not in wide.columns:
        raise ValueError(f"baseline_chip {baseline_chip!r} has no cost data")
    if pd.isna(wide[baseline_chip].iloc[0]):
        raise ValueError(f"baseline_chip {baseline_chip!r} has no price on the first date {wide.index[0]}")

    m_tokens = daily_output_tokens / TOKENS_PER_MILLION
    held = baseline_chip
    cumulative = 0.0
    rows = []
    for date, day in wide.iterrows():
        day_costs = day.dropna().to_dict()
        best = cheapest_chip(day_costs)
        switched = False
        if best != held:
            advantage_pct = (day_costs[held] - day_costs[best]) / day_costs[held] * 100
            if advantage_pct > threshold_pct:
                held = best
                switched = True
        daily_cost = day_costs[held] * m_tokens + (switching_cost_usd if switched else 0.0)
        baseline_cost = day_costs[baseline_chip] * m_tokens
        cumulative += baseline_cost - daily_cost
        rows.append(
            {
                "date": date,
                "chip_held": held,
                "switched": switched,
                "daily_cost": daily_cost,
                "baseline_cost": baseline_cost,
                "cumulative_net_savings": cumulative,
            }
        )
    return pd.DataFrame(rows)
