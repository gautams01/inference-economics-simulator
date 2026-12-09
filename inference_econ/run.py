"""CLI entry point: python -m inference_econ.run

Loads inputs, runs cost / sensitivity / rebalance for each price type, and
writes outputs/ plus web/src/data.json for the React dashboard (web/), whose
JS engine is parity-tested against model.py (tests/test_web_parity.py).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from inference_econ import load, model  # noqa: E402

# Fixed per-chip colors (validated categorical slots 1-3); color follows the chip.
CHIP_COLORS = {"H100_SXM": "#2a78d6", "B200": "#eb6834", "MI300X": "#1baf7a"}
CHIP_MARKERS = {"H100_SXM": "o", "B200": "s", "MI300X": "^"}
FALLBACK_COLOR = "#6b6a63"


@dataclass
class Results:
    cost_table: pd.DataFrame
    base_costs: dict[str, dict[str, float]]          # price_type -> chip -> latest $/M tokens
    base_dates: dict[str, dict[str, str]]            # price_type -> chip -> date of that price
    sensitivity_curve: pd.DataFrame
    crossovers: pd.DataFrame
    rebalance: pd.DataFrame
    excluded_chips: list[str]                        # chips refused for missing throughput
    notes: list[str] = field(default_factory=list)   # per-run caveats (e.g. baseline unavailable)


def sensitivity_moves(cfg: dict) -> list[float]:
    s = cfg["sensitivity"]
    lo, hi, step = s["range_pct_min"], s["range_pct_max"], s["step_pct"]
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


def run_analysis(
    inputs: load.Inputs,
    threshold_pct: float | None = None,
    switching_cost_usd: float | None = None,
    daily_output_tokens: float | None = None,
) -> Results:
    """Run the full v1 analysis. Optional args override config values."""
    cfg = inputs.config
    reb = cfg["rebalance"]
    threshold_pct = reb["rebalance_threshold_pct"] if threshold_pct is None else threshold_pct
    switching_cost_usd = reb["switching_cost_usd"] if switching_cost_usd is None else switching_cost_usd
    daily_output_tokens = cfg["workload"]["daily_output_tokens"] if daily_output_tokens is None else daily_output_tokens
    baseline = reb["baseline_chip"]

    available, excluded = model.split_by_throughput(inputs.throughput)
    prices = inputs.usable_prices()
    prices = prices[prices["chip"].isin(available)]
    cost_table = model.build_cost_table(prices, available, inputs.gpus_per_replica)

    s = cfg["sensitivity"]
    rng = (s["range_pct_min"], s["range_pct_max"])
    moves = sensitivity_moves(cfg)
    base_costs: dict[str, dict[str, float]] = {}
    base_dates: dict[str, dict[str, str]] = {}
    curves, crosses, rebs, notes = [], [], [], []
    for ptype in load.PRICE_TYPES:
        ct = cost_table[cost_table["price_type"] == ptype]
        if ct.empty:
            notes.append(f"{ptype}: no chip has both a real price and throughput; skipped.")
            continue
        latest = ct.sort_values("date").groupby("chip").tail(1)
        base_costs[ptype] = dict(zip(latest["chip"], latest["usd_per_million_tokens"]))
        base_dates[ptype] = {c: d.date().isoformat() for c, d in zip(latest["chip"], latest["date"])}

        curve, cross = model.sensitivity(base_costs[ptype], moves, rng)
        curves.append(curve.assign(price_type=ptype))
        crosses.append(cross.assign(price_type=ptype))

        if baseline not in base_costs[ptype]:
            notes.append(f"{ptype}: baseline chip {baseline} has no cost data; rebalance skipped.")
            continue
        r = model.rebalance(ct, daily_output_tokens, baseline, threshold_pct, switching_cost_usd)
        rebs.append(r.assign(price_type=ptype))

    def _cat(frames: list[pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    curve_df = _cat(curves)
    cross_df = _cat(crosses)
    reb_df = _cat(rebs)
    if not reb_df.empty:
        reb_df = reb_df[["price_type", "date", "chip_held", "switched", "daily_cost", "baseline_cost",
                         "cumulative_net_savings"]]
    return Results(cost_table, base_costs, base_dates, curve_df, cross_df, reb_df, excluded, notes)


def sensitivity_figure(res: Results, cfg: dict) -> plt.Figure:
    """One panel per price type; one line per chip (cost per M tokens vs its own price move)."""
    ptypes = [p for p in load.PRICE_TYPES if p in res.base_costs]
    fig, axes = plt.subplots(1, max(len(ptypes), 1), figsize=(5.5 * max(len(ptypes), 1), 4), squeeze=False)
    for ax, ptype in zip(axes[0], ptypes):
        sub = res.sensitivity_curve[res.sensitivity_curve["price_type"] == ptype]
        for chip, g in sub.groupby("chip_moved"):
            color = CHIP_COLORS.get(chip, FALLBACK_COLOR)
            ax.plot(g["move_pct"], g["usd_per_million_tokens"], color=color, lw=2,
                    marker=CHIP_MARKERS.get(chip, "o"), ms=6, markeredgecolor="white", markeredgewidth=1)
            last = g.iloc[-1]
            ax.annotate(chip, (last["move_pct"], last["usd_per_million_tokens"]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color="#1f1f1d")
        ax.axvline(0, color="#bdbcb5", lw=1, zorder=0)
        ax.set_title(f"{load.PRICE_TYPE_LABELS[ptype]} price", fontsize=11, loc="left")
        ax.set_xlabel("Price move for that chip (%)")
        ax.set_ylabel("USD per million output tokens")
        ax.grid(axis="y", color="#e6e5df", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(x=0.15)
    if res.excluded_chips:
        fig.text(0.01, -0.04, "Not shown (missing throughput): " + ", ".join(res.excluded_chips),
                 fontsize=9, color="#6b6a63")
    fig.suptitle(f"Cost sensitivity: {cfg['model']['name']} {cfg['model']['precision']}", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def _fmt_money(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def build_summary(res: Results, inputs: load.Inputs) -> str:
    cfg = inputs.config
    m, reb = cfg["model"], cfg["rebalance"]
    lines = [
        "# Inference Economics Simulator v1 summary",
        "",
        f"Workload: {m['name']} {m['precision']}, ISL/OSL {m['input_len']}/{m['output_len']}, "
        f"batch {m['batch_size']}, {cfg['workload']['daily_output_tokens']:,} output tokens/day.",
        "",
    ]
    comparable = {p: c for p, c in res.base_costs.items() if len(c) >= 2}
    if res.excluded_chips:
        lines += [
            f"> **No cross-vendor result yet.** Cost was refused for {', '.join(res.excluded_chips)} "
            "(no published throughput for this workload). Figures below cover only chips with data.",
            "",
        ]

    lines += ["## Cheapest chip by price type", "", "| Price type | Cheapest | $/M output tokens | Price date | Chips compared |",
              "|---|---|---|---|---|"]
    for ptype in load.PRICE_TYPES:
        costs = res.base_costs.get(ptype)
        if not costs:
            lines.append(f"| {ptype} | n/a | n/a | n/a | 0 |")
            continue
        best = model.cheapest_chip(costs)
        flag = "" if ptype in comparable else " (only chip with data)"
        lines.append(f"| {ptype} | {best}{flag} | {costs[best]:.4f} | {res.base_dates[ptype][best]} | {len(costs)} |")

    lines += ["", "## Crossover points", "",
              f"Price move for each chip, others held fixed, range {cfg['sensitivity']['range_pct_min']}% to "
              f"{cfg['sensitivity']['range_pct_max']}%.", "",
              "| Price type | Chip | Base $/M | Crossover |", "|---|---|---|---|"]
    for r in res.crossovers.itertuples():
        lines.append(f"| {r.price_type} | {r.chip} | {r.base_usd_per_million_tokens:.4f} | {r.crossover_label} |")

    lines += ["", "## Rebalancing", "",
              f"Rule: move when cheapest chip is > {reb['rebalance_threshold_pct']}% cheaper than held chip; "
              f"${reb['switching_cost_usd']:,} per move; baseline {reb['baseline_chip']}.", "",
              "| Price type | Period | Switches | Total net savings vs baseline |", "|---|---|---|---|"]
    for ptype, g in (res.rebalance.groupby("price_type") if not res.rebalance.empty else []):
        period = f"{g['date'].min().date()} to {g['date'].max().date()}"
        lines.append(f"| {ptype} | {period} | {int(g['switched'].sum())} | "
                     f"{_fmt_money(g['cumulative_net_savings'].iloc[-1])} |")
    if res.rebalance.empty:
        lines.append("| n/a | n/a | n/a | n/a |")
    if not comparable:
        lines += ["", "Only one chip has data, so rebalancing cannot switch and savings are zero by construction."]

    lines += ["", "## Missing or placeholder data", ""]
    lines += [f"- {i}" for i in inputs.issues] or ["- None"]
    lines += [f"- {n}" for n in res.notes]
    return "\n".join(lines) + "\n"


def web_payload(inputs: load.Inputs, res: Results) -> dict:
    """Everything the web dashboard needs, plus this run's results as a parity reference.

    The dashboard recomputes interactively in JS; `reference` lets
    web/scripts/parity.mjs confirm the JS engine reproduces model.py.
    """
    cfg = inputs.config
    prices: dict[str, dict[str, list]] = {}
    sources = []
    for ptype, df in inputs.prices.items():
        real = df[~df["is_placeholder"] & df["usd_per_gpu_hour"].notna()].sort_values("date")
        prices[ptype] = {
            chip: [[d.date().isoformat(), float(p)] for d, p in zip(g["date"], g["usd_per_gpu_hour"])]
            for chip, g in real.groupby("chip")
        }
        for (chip, source, url), g in df.groupby(["chip", "source", "source_url"], dropna=False):
            sources.append({
                "tier": ptype, "chip": chip, "source": source,
                "source_url": "" if pd.isna(url) else url,
                "pulled_on": str(g["pulled_on"].max()),
                "rows": int(len(g)), "first": g["date"].min().date().isoformat(),
                "last": g["date"].max().date().isoformat(),
                "placeholder": bool(g["is_placeholder"].all()),
            })
    tp = inputs.throughput_raw.copy()
    throughput_rows = [
        {
            "chip": r.chip, "model": r.model, "precision": r.precision, "batch_size": r.batch_size,
            "input_len": r.input_len, "output_len": r.output_len,
            "value": None if pd.isna(r.output_tokens_per_sec_per_gpu) else float(r.output_tokens_per_sec_per_gpu),
            "status": r.measured_or_published, "source_url": r.source_url,
            "notes": getattr(r, "notes", ""),
        }
        for r in tp.itertuples()
    ]
    reference = {
        "base_costs": res.base_costs,
        "crossovers": [
            {"tier": r.price_type, "chip": r.chip, "move_pct": r.crossover_move_pct, "new_leader": r.new_cheapest_chip}
            for r in res.crossovers.itertuples()
        ] if not res.crossovers.empty else [],
        "rebalance": {
            ptype: {"switches": int(g["switched"].sum()),
                    "net_savings": float(g["cumulative_net_savings"].iloc[-1]),
                    "final_chip": g["chip_held"].iloc[-1], "days": int(len(g))}
            for ptype, g in (res.rebalance.groupby("price_type") if not res.rebalance.empty else [])
        },
    }
    return {
        "generated_on": pd.Timestamp.now().date().isoformat(),
        "config": {k: cfg[k] for k in ("model", "chips", "workload", "rebalance", "sensitivity")},
        "prices": prices,
        "price_sources": sources,
        "throughput": throughput_rows,
        "throughput_used": inputs.throughput,
        "issues": inputs.issues,
        "offers": load.load_market_offers(cfg).fillna("").to_dict(orient="records"),
        "reference": reference,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Inference Economics Simulator v1 and write outputs/")
    parser.add_argument("--config", default=str(load.DEFAULT_CONFIG))
    args = parser.parse_args()

    inputs = load.load_inputs(args.config)
    res = run_analysis(inputs)

    load.write_csv(res.cost_table, "cost_table.csv")
    load.write_csv(res.sensitivity_curve.merge(
        res.crossovers[["price_type", "chip", "crossover_move_pct", "new_cheapest_chip", "crossover_label"]],
        left_on=["price_type", "chip_moved"], right_on=["price_type", "chip"], how="left",
    ).drop(columns="chip") if not res.sensitivity_curve.empty else res.sensitivity_curve, "sensitivity.csv")
    load.write_csv(res.rebalance, "rebalance.csv")
    fig = sensitivity_figure(res, inputs.config)
    load.save_figure(fig, "sensitivity.png")
    plt.close(fig)
    summary = build_summary(res, inputs)
    load.write_text(summary, "summary.md")
    load.write_json(web_payload(inputs, res), load.WEB_DATA)

    print(summary)
    print(f"Outputs written to {load.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
