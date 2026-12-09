# Inference Economics Simulator

Follow the link below to view the interactive dashboard:

[View Interactive Dashboard](https://gautams01.github.io/inference-economics-simulator/)

An hour-by-hour simulation of running an LLM inference business: matching fluctuating customer demand to a
mixed fleet of GPUs and accelerators, choosing how each workload is served, and deciding what capacity to
reserve versus rent on demand, all to maximize profit.

## Dashboard sections

**Compute Demand.** What customers ask for (by speed tier, use case, region and LLM) and how much of it gets served.

**Compute Supply.** Which accelerators run the work, where each workload sits on the interactivity × throughput
curve, and what reserved capacity is under contract.

**Economics.** Revenue, cost and profit over time, unit economics per token, profitability by segment, and a profit
bridge from "all demand served" to actual profit.

**Algorithm.** How the matching works each hour and how reserved capacity is chosen.

**Scenario.** Change the inputs (demand growth, capacity mix, starting capital, contract terms, market prices,
token prices) and see the impact.

## How it works

- **Hourly matching.** Each hour, demand is placed on the cheapest hardware that can run the LLM at its tier's speed,
  keeping running replicas where possible, filling reserved capacity before renting, and merging small workloads
  onto shared replicas.
- **Operating points.** Every LLM × accelerator pairing has a roofline-modeled curve trading speed per user against
  tokens per accelerator. Tier prices are fixed, so work runs at the most efficient point that still meets its speed floor.
- **Reserved vs. on-demand.** Commitments are sized in layers against demand scenarios. Each layer takes the 1, 3
  or 5-year term with the best expected return, given term discounts, expected use, market price trends, prepayment
  and available cash.

All demand, fleet and price inputs are hypothetical, built to show the mechanics.

## Run locally

```bash
cd web
npm install
npm run dev        # open http://localhost:5173/v4.html
```

`web/src/v4/` holds the current dashboard; `v2`, `v3` and `web/src/App.jsx` are earlier versions. `inference_econ/`
is the original Python cost model (published throughput only; `pip install -r requirements.txt`, then
`python -m inference_econ.run`).
