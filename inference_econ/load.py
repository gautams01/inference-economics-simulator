"""All file I/O and input validation for Inference Economics Simulator.

Reading config and data files, flagging placeholder/missing inputs, writing
outputs, and (optionally) refreshing the price CSVs from their public sources.

Refresh prices:  python -m inference_econ.load --refresh
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WEB_DATA = PROJECT_ROOT / "web" / "src" / "data.json"   # consumed by the React dashboard

PRICE_TYPES = ("ondemand", "reserved")
PRICE_TYPE_LABELS = {"ondemand": "On-demand", "reserved": "Reserved (1-year)"}
PRICE_COLUMNS = ["date", "chip", "usd_per_gpu_hour", "source", "source_url", "pulled_on"]
THROUGHPUT_COLUMNS = [
    "chip", "model", "precision", "batch_size", "input_len", "output_len",
    "output_tokens_per_sec_per_gpu", "measured_or_published", "source_url",
]
PLACEHOLDER_PREFIX = "PLACEHOLDER"
MISSING = "MISSING"

# Public sources used by --refresh.
GPI_INDEX_CSV = "https://raw.githubusercontent.com/ewyluda/gpu-price-index/main/site/data/index-history.csv"
GPI_SOURCE_URL = "https://github.com/ewyluda/gpu-price-index/blob/main/site/data/index-history.csv"
GPI_SOURCE = "ewyluda/gpu-price-index (on-demand index, two-stage median of public list prices)"
COMPUTEDESK_API = "https://data-api.compute-index.com/public/indices"
COMPUTEDESK_SOURCE = "Compute Desk index (US 1-year reserved rental)"


@dataclass
class Inputs:
    """Everything the model needs, already validated."""

    config: dict[str, Any]
    prices: dict[str, pd.DataFrame]                 # price_type -> raw rows (incl. placeholders)
    throughput_raw: pd.DataFrame
    throughput: dict[str, float | None]             # chip -> tok/s/GPU for the configured workload
    issues: list[str] = field(default_factory=list)  # placeholder / missing data notes

    @property
    def chips(self) -> list[str]:
        return list(self.config["chips"])

    @property
    def gpus_per_replica(self) -> dict[str, int]:
        return {c: int(v["gpus_per_replica"]) for c, v in self.config["chips"].items()}

    @property
    def has_gaps(self) -> bool:
        return bool(self.issues)

    def usable_prices(self) -> pd.DataFrame:
        """Real (non-placeholder, non-blank) prices for configured chips, all price types stacked."""
        frames = []
        for ptype, df in self.prices.items():
            ok = df[~df["is_placeholder"] & df["usd_per_gpu_hour"].notna() & df["chip"].isin(self.chips)]
            frames.append(ok.assign(price_type=ptype))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def resolve(path: str | Path) -> Path:
    """Resolve a config-relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read config.yaml and check the keys the model depends on."""
    with resolve(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("model", "chips", "workload", "rebalance", "sensitivity", "data"):
        if key not in cfg:
            raise ValueError(f"config.yaml is missing the '{key}' section")
    baseline = cfg["rebalance"]["baseline_chip"]
    if baseline not in cfg["chips"]:
        raise ValueError(f"baseline_chip {baseline!r} is not in config chips {list(cfg['chips'])}")
    return cfg


def load_prices(path: str | Path) -> pd.DataFrame:
    """Read a price CSV; blank prices become NaN and placeholder rows are flagged."""
    df = pd.read_csv(resolve(path), dtype={"source": str, "source_url": str}, keep_default_na=True)
    missing_cols = set(PRICE_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"{path}: missing columns {sorted(missing_cols)}")
    df["date"] = pd.to_datetime(df["date"])
    df["usd_per_gpu_hour"] = pd.to_numeric(df["usd_per_gpu_hour"], errors="coerce")
    df["source"] = df["source"].fillna("")
    df["is_placeholder"] = df["source"].str.upper().str.startswith(PLACEHOLDER_PREFIX)
    bad = df[~df["is_placeholder"] & df["usd_per_gpu_hour"].isna()]
    if not bad.empty:
        raise ValueError(f"{path}: rows without a price must be marked PLACEHOLDER: {bad.index.tolist()}")
    if (df["usd_per_gpu_hour"] < 0).any():
        raise ValueError(f"{path}: negative prices found")
    return df


def load_throughput(path: str | Path) -> pd.DataFrame:
    """Read throughput.csv. Values are never filled in or estimated here."""
    df = pd.read_csv(resolve(path), dtype=str, keep_default_na=False)
    missing_cols = set(THROUGHPUT_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"{path}: missing columns {sorted(missing_cols)}")
    df["output_tokens_per_sec_per_gpu"] = pd.to_numeric(df["output_tokens_per_sec_per_gpu"], errors="coerce")
    has_value = df["output_tokens_per_sec_per_gpu"].notna()
    is_missing = df["measured_or_published"].str.upper() == MISSING
    if (has_value & is_missing).any() or (~has_value & ~is_missing).any():
        raise ValueError(f"{path}: rows must have a value XOR measured_or_published=MISSING")
    if (has_value & (df["source_url"].str.strip() == "")).any():
        raise ValueError(f"{path}: every throughput value needs a source_url")
    return df


def select_throughput(df: pd.DataFrame, config: dict[str, Any]) -> tuple[dict[str, float | None], list[str]]:
    """Pick, per configured chip, the throughput row matching the configured workload exactly.

    Returns (chip -> value or None, issues). A row for a different model,
    precision or sequence shape is not used; it is reported instead.
    """
    m = config["model"]
    want = {
        "model": str(m["name"]),
        "precision": str(m["precision"]),
        "batch_size": str(m["batch_size"]),
        "input_len": str(m["input_len"]),
        "output_len": str(m["output_len"]),
    }
    result: dict[str, float | None] = {}
    issues: list[str] = []
    for chip in config["chips"]:
        rows = df[df["chip"] == chip]
        match = rows
        for col, val in want.items():
            match = match[match[col].str.strip() == val]
        valued = match[match["output_tokens_per_sec_per_gpu"].notna()]
        if len(valued) > 1:
            raise ValueError(f"throughput.csv: {len(valued)} matching rows for {chip}; keep exactly one")
        if len(valued) == 1:
            result[chip] = float(valued["output_tokens_per_sec_per_gpu"].iloc[0])
        else:
            result[chip] = None
            if rows.empty:
                issues.append(f"MISSING throughput: {chip} has no row in throughput.csv")
            elif match.empty:
                issues.append(f"MISSING throughput: {chip} has rows but none match the configured workload {want}")
            else:
                issues.append(f"MISSING throughput: {chip} ({want['model']} {want['precision']}, "
                              f"ISL/OSL {want['input_len']}/{want['output_len']}); no published figure")
    return result, issues


def price_issues(prices: dict[str, pd.DataFrame], chips: list[str]) -> list[str]:
    """List placeholder rows and configured chips with no real price, per price type."""
    issues = []
    for ptype, df in prices.items():
        for chip in chips:
            rows = df[df["chip"] == chip]
            real = rows[~rows["is_placeholder"]]
            if real.empty:
                n_ph = int(rows["is_placeholder"].sum())
                issues.append(
                    f"PLACEHOLDER price: {chip} {ptype} has no real price"
                    + (f" ({n_ph} placeholder row(s))" if n_ph else " (no rows)")
                )
            elif rows["is_placeholder"].any():
                issues.append(f"PLACEHOLDER price: {chip} {ptype} has {int(rows['is_placeholder'].sum())} placeholder row(s)")
    return issues


def load_inputs(config_path: str | Path = DEFAULT_CONFIG) -> Inputs:
    """Load and validate config + all data files."""
    cfg = load_config(config_path)
    prices = {
        "ondemand": load_prices(cfg["data"]["prices_ondemand"]),
        "reserved": load_prices(cfg["data"]["prices_reserved"]),
    }
    tp_raw = load_throughput(cfg["data"]["throughput"])
    tp, tp_issues = select_throughput(tp_raw, cfg)
    issues = tp_issues + price_issues(prices, list(cfg["chips"]))
    return Inputs(config=cfg, prices=prices, throughput_raw=tp_raw, throughput=tp, issues=issues)


# ---------------------------------------------------------------- outputs

def write_csv(df: pd.DataFrame, name: str, out_dir: Path = OUTPUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def write_text(text: str, name: str, out_dir: Path = OUTPUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(text, encoding="utf-8")
    return path


def write_json(payload: Any, path: Path) -> Path:
    """Write JSON (NaN -> null) for the web dashboard."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(o: Any) -> Any:
        if isinstance(o, float) and o != o:
            return None
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    path.write_text(json.dumps(clean(payload), indent=1), encoding="utf-8")
    return path


def save_figure(fig: Any, name: str, out_dir: Path = OUTPUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ---------------------------------------------------------------- refresh

def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "inference-economics-sim/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _write_price_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PRICE_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def _placeholder_row(chip: str, today: str) -> dict[str, Any]:
    return {"date": today, "chip": chip, "usd_per_gpu_hour": "",
            "source": "PLACEHOLDER - replace", "source_url": "", "pulled_on": today}


def refresh_prices(config_path: str | Path = DEFAULT_CONFIG) -> None:
    """Re-pull both price CSVs from their public sources.

    Chips without a source id get a single PLACEHOLDER row with a blank price.
    """
    cfg = load_config(config_path)
    today = date.today().isoformat()

    gpi = pd.read_csv(io.BytesIO(_get(GPI_INDEX_CSV)))
    gpi = gpi[gpi["series"] == "index"]
    od_rows = []
    for chip, spec in cfg["chips"].items():
        gid = (spec.get("price_ids") or {}).get("ondemand_gpi")
        sub = gpi[gpi["gpu_model"] == gid] if gid else gpi.iloc[0:0]
        if sub.empty:
            od_rows.append(_placeholder_row(chip, today))
        for r in sub.itertuples():
            od_rows.append({"date": r.date, "chip": chip, "usd_per_gpu_hour": r.usd_per_gpu_hour,
                            "source": f"{GPI_SOURCE} [{gid}]", "source_url": GPI_SOURCE_URL, "pulled_on": today})
    _write_price_csv(od_rows, resolve(cfg["data"]["prices_ondemand"]))

    cd = {i["alias"]: i["history"] for i in json.loads(_get(COMPUTEDESK_API))["indices"]}
    res_rows = []
    for chip, spec in cfg["chips"].items():
        alias = (spec.get("price_ids") or {}).get("reserved_computedesk")
        hist = cd.get(alias, []) if alias else []
        if not hist:
            res_rows.append(_placeholder_row(chip, today))
        for h in hist:
            res_rows.append({"date": h["date"], "chip": chip, "usd_per_gpu_hour": h["value"],
                             "source": f"{COMPUTEDESK_SOURCE} [{alias}]", "source_url": COMPUTEDESK_API,
                             "pulled_on": today})
    _write_price_csv(res_rows, resolve(cfg["data"]["prices_reserved"]))
    print(f"Wrote {len(od_rows)} on-demand and {len(res_rows)} reserved rows (pulled {today}).")
    refresh_market_offers(cfg, gpi["date"].max(), today)


MARKET_OFFER_COLUMNS = ["date", "provider", "segment", "chip", "usd_per_gpu_hour", "skus", "listings", "geos",
                        "source", "source_url", "pulled_on"]


def refresh_market_offers(cfg: dict[str, Any], obs_date: str, today: str) -> None:
    """Snapshot each provider's on-demand price per chip from the index's raw daily observations.

    One row per provider × chip: the median per-GPU price across that provider's SKUs and
    regions. `listings` is the marketplace offer count where the source reports one.
    """
    url = f"https://raw.githubusercontent.com/ewyluda/gpu-price-index/main/data/observations/{obs_date[:4]}/{obs_date}.csv"
    obs = pd.read_csv(io.BytesIO(_get(url)))
    gid_to_chip = {(spec.get("price_ids") or {}).get("ondemand_gpi"): chip for chip, spec in cfg["chips"].items()}
    obs = obs[(obs["pricing"] == "on_demand") & obs["gpu_model"].isin(gid_to_chip)].copy()
    obs["geo"] = obs["geo"].fillna("—").astype(str)
    rows = []
    for (prov, seg, gid), g in obs.groupby(["provider", "segment", "gpu_model"]):
        rows.append({"date": obs_date, "provider": prov, "segment": seg, "chip": gid_to_chip[gid],
                     "usd_per_gpu_hour": round(float(g["usd_per_gpu_hour"].median()), 4), "skus": len(g),
                     "listings": int(g["sample_size"].sum()), "geos": ",".join(sorted(set(g["geo"]) - {"—"})) or "—",
                     "source": GPI_SOURCE.split(" (")[0] + " raw observations",
                     "source_url": url.replace("raw.githubusercontent.com/ewyluda/gpu-price-index/main", "github.com/ewyluda/gpu-price-index/blob/main"),
                     "pulled_on": today})
    path = resolve(cfg["data"].get("market_offers", "data/market_offers.csv"))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MARKET_OFFER_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} provider offers from {obs_date} observations.")


def load_market_offers(cfg: dict[str, Any]) -> pd.DataFrame:
    """Provider × chip on-demand snapshot (empty if never refreshed)."""
    path = resolve(cfg["data"].get("market_offers", "data/market_offers.csv"))
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=MARKET_OFFER_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference Economics Simulator data utilities")
    parser.add_argument("--refresh", action="store_true", help="re-pull price CSVs from public sources")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    if args.refresh:
        refresh_prices(args.config)
    inputs = load_inputs(args.config)
    print("Throughput used:", inputs.throughput)
    print("\n".join(inputs.issues) or "No data gaps.")


if __name__ == "__main__":
    main()
