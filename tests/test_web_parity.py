"""Check that the dashboard's JS engine (web/src/engine.js) reproduces model.py.

Uses real price series with SYNTHETIC throughputs (a test fixture only, never
written to data/) so the multi-chip paths (crossovers, switching) are exercised.
Skipped if Node.js is not installed.
"""

import json
import shutil
import subprocess

import pytest

from inference_econ import load, model

FIXTURE_TPS = {"H100_SXM": 2209.0, "H200": 2587.0, "B200": 5000.0, "MI300X": 2300.0}  # B200/MI300X synthetic, test-only
PARITY_JS = load.PROJECT_ROOT / "web" / "scripts" / "parity.mjs"


def _python_results(tmp_fixture):
    inputs = load.load_inputs()
    prices = inputs.usable_prices()
    cases = []
    for ptype in load.PRICE_TYPES:
        p = prices[prices["price_type"] == ptype]
        tps = {c: v for c, v in FIXTURE_TPS.items() if c in set(p["chip"])}
        ct = model.build_cost_table(p[p["chip"].isin(tps)], tps, inputs.gpus_per_replica)
        latest = ct.sort_values("date").groupby("chip").tail(1)
        base = dict(zip(latest["chip"], latest["usd_per_million_tokens"]))
        cross = {c: model.crossover_move_pct(base, c) for c in base}
        for thr, fee in [(0, 0), (2, 1000), (10, 5000), (25, 0)]:
            r = model.rebalance(ct, 5e9, "H100_SXM", thr, fee)
            cases.append({
                "tier": ptype, "threshold": thr, "fee": fee,
                "switches": int(r["switched"].sum()), "net": float(r["cumulative_net_savings"].iloc[-1]),
                "held": r["chip_held"].tolist(),
            })
        tmp_fixture.setdefault("tiers", {})[ptype] = {
            "tps": tps,
            "series": {c: [[d.date().isoformat(), float(v)] for d, v in zip(g["date"], g["usd_per_gpu_hour"])]
                       for c, g in p[p["chip"].isin(tps)].sort_values("date").groupby("chip")},
            "base": base,
            "cross": {c: {"move": m, "newLeader": n} for c, (m, n) in cross.items()},
        }
    tmp_fixture["cases"] = cases
    return tmp_fixture


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_js_engine_matches_python(tmp_path):
    fixture = _python_results({})
    path = tmp_path / "parity_fixture.json"
    path.write_text(json.dumps(fixture), encoding="utf-8")
    out = subprocess.run(["node", str(PARITY_JS), str(path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "PARITY OK" in out.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_js_optimizer_invariants():
    """Optimizer never exceeds availability, budget or vendor caps; weekly shapes average 1."""
    script = load.PROJECT_ROOT / "web" / "scripts" / "engine-check.mjs"
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, cwd=script.parent.parent)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ENGINE OK" in out.stdout
