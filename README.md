# Inference Economics Simulator

Plans inference capacity for open-weights LLM workloads across a mixed fleet of GPUs and ASICs
(NVIDIA, AMD, Trainium, TPU, Positron). The dashboard answers five questions, in order:

1. How much do customers need, when, on which models and at which speed tier? (**Workload**)
2. What do we already hold, and what can it serve? (**Fleet**)
3. What does each chip earn per tier, and which fleet should run each month? (**Economics & plan**)
4. Is the next dollar of margin in compiling models for hardware we can reach, or in buying more? (**Compile or buy**)
5. How do margin and the fleet change if the workload shifts, and how exposed are we to GPU-hour prices? (**Risk**)

The Python pipeline covers the original reference workload (Llama 3.3 70B, FP8, 1000 input /
1000 output tokens).

Two layers, kept distinct:

- **Python pipeline (strict).** It pulls real prices, validates the data, and computes cost,
  crossovers, and rebalancing using **published throughput only**. Chips without a published figure
  are refused. Today H100 (2,209) and H200 (2,587 tok/s/GPU) are published.
- **Dashboard (`web/`).** It adds a company view: a **sample** fleet and **sample** customer
  workload, plus a **calibrated roofline estimate** of throughput for chips with no published
  figure. Sample inputs are labeled as such on the Instructions tab.

## Setup (PowerShell)

```powershell
git clone https://github.com/gautams01/inference-economics-simulator.git
cd inference-economics-simulator
py -3.11 -m venv .venv          # or: python -m venv .venv  (any Python 3.11+)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
This machine has no Python 3.11, so the `.venv` here was built with Python 3.14.3.

## Run

**Dashboard:** double-click **`Launch Dashboard.bat`**. It refreshes the dashboard data from
`data/*.csv`, installs web dependencies on first run (needs Node.js 18+), and opens
http://localhost:5173. Close its window to stop. The manual equivalent is:

```powershell
python -m inference_econ.run              # writes outputs/ and web/src/data.json
cd web; npm install; npm run dev         # dashboard at http://localhost:5173
```

Other commands:

```powershell
python -m pytest                         # model tests + JS/Python engine parity
python -m inference_econ.load --refresh   # re-pull both price CSVs
cd web; npm run build                    # static build in web/dist (deployable like the Inference Cost Modeler)
node web/scripts/render-check.mjs        # renders every dashboard tab to catch runtime errors
node web/scripts/render-check-v2.mjs     # renders the v2 page at several hours
node web/scripts/sim-check.mjs           # v2 month totals and timings, regret vs baseline matcher
```

**v2** (one page, hourly simulation) runs on the same dev server at http://localhost:5173/v2.html.

Outputs (`outputs/`): `cost_table.csv`, `sensitivity.csv`, `sensitivity.png`,
`rebalance.csv`, `summary.md`. The PNG is gitignored. Re-run to regenerate it.

## Dashboard

Laid out like the [Compute Management Dashboard](https://gpu-compute-management-engine.vercel.app/)
and styled with the Compute Financing Guide palette. It opens on **Instructions**. Every other tab
reads top to bottom: the question and how it works, **Result**, lettered panels with a
how-to-read note, **Inputs**, and a collapsible **Derivation** of the math. **Each input lives on
exactly one tab.** Other tabs show a "Using: …" line that links back to it.

| Tab | Question | Inputs it owns |
|---|---|---|
| **Instructions** | The flow step by step, data sources and the $/GPU-hr rate check | none |
| **1. Workload** | How many tokens, when during the week, on which LLMs and at which speed tier? Demand forecast (1-year history and forecast, typical week, load-duration curve), then layered inputs: profiles → regions → LLMs → workload specs | Volume, growth, tier mix, weekly pattern; region shares; LLM shares with input, cached-input, output tokens and burst; growth scenario |
| **2. Fleet** | What do we hold, from which provider, at what price, and what capacity? Summary KPIs, composition, positions by accelerator → region → provider, $-efficiency vs. H100, chip × model throughput | **Procurement mode** (on-demand only by default), quantities, contract terms, utilization |
| **3. Economics & plan** | What does each chip earn at each speed tier, and which capacity should serve each profile × region × tier each month? Unit economics (throughput-vs-speed frontier); matching engine (stage-by-stage explainer, flow diagram of workloads → accelerators/providers/regions, matching detail); financials (monthly P&L, spend vs. budget, month-by-month plan) | Price card, budget, vendor share cap, prepayment cap and safe-commit gate (contract mode), serve-only-at-a-profit, month to inspect |
| **4. Compile or buy** | Is the next dollar of margin in compiling models onto hardware we can already reach, or in renting more accelerators? Throughput vs interactivity for chosen model × chip pairs (compiled, or estimated if compiled) with the throughput each candidate must reach to pay back or beat buying (per accelerator or per dollar), cost parity with our current fleet per LLM and speed tier, gain-vs-throughput curves, value of more capacity and the most each chip is worth per hour, supply curve, compile matrix, vendor offers, prefill/decode split | Compiled pairs, compile cost, payback target, vendor segments, availability, tightness, supply growth, buy size |
| **5. Risk** | What happens to margin and the fleet if the workload changes? Preset scenarios, a sensitivity tornado and a build-your-own scenario (each re-plans the full year); then GPU-price risk: Monte Carlo cost fan, hedge frontier, switching backtest | Custom scenario, volatility, forward premium, resale recovery, risk aversion, switching rule |

**Procurement mode.** In **on-demand only** (the default), every position is rented hourly at the
provider's real published price and can be released any month. Nothing is reserved anywhere in the
model. **Allow contracts** restores contract rates and end dates: committed positions are paid
until they end, and the optimizer may also buy 1-year reserved capacity, priced at the vendor's
on-demand rate × the index's reserved/on-demand ratio.

**Workload.** Inputs are layered. A **profile** has a volume (customers × tokens/day, monthly growth),
a speed-tier mix and a weekly pattern in local time (peak hour, spread, night floor, weekend level).
It splits into **regions**, and each region's time zone shifts the pattern into US Eastern, so EU and APAC
traffic flattens the combined peak. Each region splits into **LLMs**, each with workload specs:
input tokens, cached-input share, output tokens and **burst**. Burst is capacity headroom for spikes
within an hour, applied as throughput ÷ burst. Every profile × region × LLM becomes one serving unit,
and the optimizer plans each unit × tier from its own load-duration curve. Its bottom band runs all
week; upper bands run only the hours demand reaches them.

**Economics & plan.** The planner fills demand cheapest-first within supply and budget.
- **Region-aware matching.** Each serving unit has a region (US / EU / APAC); our positions sit at
  their site, and vendor capacity is split by a **sample** per-provider regional footprint
  (`PROVIDER_REGIONS` in `chips.js`; the price feed mostly reports "Global"). EU demand stays in
  the EU (residency) and the Fast tier is served only in-region (latency); other demand may cross
  regions but loses a set share of that token's revenue (default 10%), which also steers the merit
  order toward local supply. All three rules are toggles under Inputs.
- Profiles with the largest models go first, since few chips can host them.
- Within a profile, the bands that run the most hours go first.
- Each band is filled from the cheapest sources (our positions plus vendor offers) per token of
  *that* model, billed only for the band's hours when bought on demand.
- Each fill respects vendor availability, a **max share per vendor** and, in contract mode, a
  **prepayment cap**. Contract mode also applies a **safe-commit gate**: a band is reserved only if
  the reservation still beats on-demand at the hours that band would run under the low-growth scenario.
- Demand is split into classes (profile × speed tier). Each class has a speed floor and a revenue per token.
- With **serve only at a profit** on (the default), a source is skipped when its cost per token exceeds the class's revenue.
- If the month's cost exceeds the **monthly budget**, the least profitable tokens are dropped first.
- Unserved demand is reported in two parts: **no supply** and **over budget**.

**Speed tiers (Economics).** A chip's throughput depends on how fast each user must be served:
bigger batches raise tokens/s per accelerator but slow every user. The frontier enumerates
(parallel width, batch) configurations, including wide expert parallelism up to 64 accelerators for
MoE models (×0.85 for cross-node traffic). Each tier (fast 350, standard 100, economy 40 tok/s per
user, after Luminal's public price card) uses the best point that meets its speed floor. Revenue
per token = card price × model-size multiplier, blending cached and uncached input. Prompt-cache
hits skip prefill compute. **Disaggregation** prices prompt processing on the cheapest
compute-rich chip and generation on the cheapest bandwidth-rich chip, then compares that with
running both on one chip.

**Compile or buy.** A chip can serve a model only once that model × chip pair is compiled, and
nobody knows how fast it will run before it's built. So instead of assuming a kernel efficiency, each
pair not yet compiled is valued at efficiencies from 30% to 120% of the calibrated estimate
(100% = NVIDIA-production level), by re-running the inspected month's plan, and the tab reports the
**efficiency the kernels must reach** to (a) pay back the compile cost within a target number of
months and (b) beat the best capacity buy — a target a compiler team can judge, instead of a guessed
input. A **buy** adds N more of a chip at its cheapest vendor price; the tab also finds the highest
$/hr at which that block still adds margin — a ceiling for negotiation, since a chip that looks poor
at today's price can be a good buy at a lower one. Levers aren't additive, so re-rank after each
compile.

**Risk: workload scenarios.** A scenario edits the profiles (volume, growth, prompt length, Fast-tier
share, cache hit rate, model) or the price card, then re-runs the full 12-month plan with supply,
compiled pairs, budget and limits unchanged. The presets are: agent boom, longer prompts, users want speed,
shift to frontier MoE, largest segment halves, price war and better caching. The tornado moves
one driver at a time both ways. Two results run against intuition, and both follow from the price
card. Better caching *lowers* margin because cached input is billed at ~2% of the input price.
Prompt length is not monotonic: longer prompts bill more input but can push a workload off the
chips it fit on.

**Risk: price.** Demand and price follow correlated lognormal monthly walks. Price volatility is measured
from the Compute Desk reserved series. Each path scales the base plan rather than re-optimizing it.
A hedge locks share *h* of base GPU-hours at the forward price; unused locked hours are resold at
spot × recovery. The recommended *h* minimizes mean + risk aversion × (CVaR95 − mean). The backtest
runs four policies on real daily prices: stay put, threshold switch, 7-day-trend forecast and a
hindsight oracle (an upper bound on savings).

These budget and risk controls are a simplified take on the Compute Management Dashboard's supply
filling engine: its prepaid and total-spend caps, vendor concentration limit, and weak-case gate.

**Throughput estimate.** The roofline covers any chip × model × request shape. Generation runs
at the slower of memory bandwidth (weights read, which for MoE is only the active experts up to
all of them, plus the KV cache) and 8-bit compute. Prompt processing time is added on top.

Two efficiency factors calibrate it:
- **Dense models:** η is set on H100 running Llama 3.3 70B.
- **MoE models:** η is set on H200 running GPT-OSS 120B.

All other published figures serve as out-of-sample checks:

| Check | Error |
|---|---|
| H200, Llama 70B | −2% |
| H100, GPT-OSS | +6% |
| H200, GPT-OSS long-input (8192/1024) | +18% |
| H100, GPT-OSS long-input (8192/1024) | +42% |
| H100, Llama 8B | −17% |

Treat long-input MoE estimates with care.

## v2: one month, hour by hour

`web/v2.html` is a single-page version built on an hourly simulation of a generic 30-day month
(720 hours; day 1 is a Monday, only weekdays and hours matter):

- **Regions**: seven cloud-style regions in three geographies — US-East, US-Central, US-West,
  EU-West, EU-Central, APAC-NE, APAC-SE — each on its own clock. Demand and provider capacity are
  split across regions with sample shares; fleet sites map to their region.
- **Demand** (`buildDemand`): one stream per use case × region × LLM × speed tier, from the sample
  profiles. Each hour = base volume × the use case's weekly shape in that region's local time
  × a year-end holiday week (days 24–30) × growth (default 20% a month overall, each use case in
  proportion to its own rate) × autocorrelated noise × spikes. Batch work
  arrives as discrete jobs. Volume slider: 1× = the v1 sample profiles; default 2.5×.
- **Supply** (`buildSupply`): one pool per reserved position (contract $/hr, minus node failures,
  a maintenance window, plus a day-15 B200 delivery) and per on-demand offer × region
  (real list prices scaled to transacted rates; sample availability that drops in local business
  hours, drifts, and stocks out; ×3 by default for illustration). Scenario → Capacity picks Both
  (default), Reserved only or On-demand only (the reserved positions rented at on-demand rates).
- **Prices**: an editable table of $ per 1M input and output tokens for each LLM × speed tier
  (Scenario → Token prices; default = the speed-tier price card × an LLM size multiplier, cached input
  at the tier's discount). Revenue = tokens served × these prices, from each workload's request shape.
- **Clusters**: each reserved position is one or more networked clusters (sample layout, e.g.
  CoreWeave H100 384 = 256 + 128); on-demand offers are standalone 8-accelerator nodes (16 for
  Trainium). A replica must fit inside one cluster or node, so wide replicas (DeepSeek-V3 runs 64-wide
  expert-parallel) need a large reserved cluster, and free capacity can be fragmented.
- **Capital** (optional, on by default): starting capital prepays the month's reserved capacity —
  if it falls short, every reserved position is cut by the same share — and what is left, plus
  revenue as it comes in, is the only money for on-demand rentals. When cash runs short the matcher
  is offered less on-demand capacity that hour, and the demand turned away is reported as such.
- **Matcher** (`simulate`, every hour): demand is pooled by region × LLM × tier (use cases share
  replicas); each feasible group × pool pair is priced per 1M output tokens (compiled, reaches the
  tier's per-user speed, replica fits, region rule: any region that keeps the customer's commitment —
  EU work stays in the EU for data residency, Fast work stays in its geography for latency; no $ penalty).
  The hour is planned three ways — regret order (Vogel's approximation), tier order, and reserved
  first — each with backfill onto idle reserved capacity, Economy deferral and idle-reserved steps;
  the plan with the most revenue minus on-demand spend is kept. A tier-order baseline without
  backfill runs alongside for comparison.
- **Replica continuity**: a replica (an LLM loaded on a set of accelerators) can't hand off a request
  mid-generation and serves nothing while its weights load. Each hour, last hour's replicas are offered
  back to their groups at full capacity (up to the accelerators they had); any new replica — including
  one that moves work — loses the start-up time (default 10 min) from its first hour. Work stays put
  unless moving pays for the start-up; higher-priority work can still claim running accelerators.
- **Page**: a one-row player; Overview (summary cards, A matching results Sankey); Compute Demand
  (B month chart, C this hour grouped like B); Compute Supply (D accelerators in use, E supply
  details grouped like D); Economics (F revenue and cost, profit, and cash on hand per hour / day /
  cumulative; G profit bridge, every step a cause; H profitability by segment — a day-by-day heatmap
  colored by revenue, cost, profit or margin, with sub-segments — or a summary; I unit economics per
  1M tokens, price against a cost stack; J profit matrix, any two attributes, incl. hour of day;
  K where to act); Algorithm (L how it works, M this hour's placements); Scenario inputs
  (demand, supply, financial constraints, algorithm, token prices).

## v3: v2 plus reserved-commitment planning (1, 3 or 5-year terms)

`web/v3.html` (`web/src/v3/`) is v2 with a reserved-commitment planner; v2 is kept unchanged. v3 is frozen.

- **Demand scenarios**: Down / Base / Up, each a monthly growth rate for year 1 and a probability (default
  0% / 10% / 20% a month at 25 / 50 / 25%). After month 12 each keeps growing at half its rate in year 2, a
  quarter in year 3, and so on. The hourly month runs the selected one; the plan weighs all three.
- **Need** (`planCommitments`): from the simulated month, accelerators needed each hour in every
  accelerator × region × cluster-size bucket (standalone nodes, clusters of 16–32, clusters of 64+) — what
  the matcher ran there plus demand turned away for lack of capacity, sized at its best profitable option.
  Each future month repeats that hourly shape (sampled every 5 hours) scaled by each scenario's growth.
- **Terms**: 1, 3 or 5 years at a discount to on-demand (default 20 / 35 / 45%), starting after the lead time
  (default 2 months). Market prices change a set % over the next 12 months (default +10%) and a set % a year
  after that (default −15%), either way: the on-demand price a used hour avoids, the revenue it earns and its
  resale value move with them; the contract rate does not. Rising prices favor long terms, falling ones short.
- **Newsvendor, hour by hour**: overflow beyond reserved capacity goes first to on-demand (standalone-node
  work only, up to what vendors offered that hour, at the price the simulated month paid) and the rest is
  lost. Each bucket adds reserved capacity one cluster step at a time from the bottom up; each step takes the
  term with the highest expected gain per contract hour (value when used or resold − rate), and stops when
  none is positive. A step never takes a longer term than the one below it. Widest clusters are planned
  first; their spare capacity can run narrower work.
- **Prepayment**: vendors take a share of the contract value at signing (default 25%), paid from cash at the
  end of the simulated month (unused capital plus earnings). If the plan needs more, cash gets a shadow price
  (bisection on λ): each step must also earn λ × its prepayment, so the steps with the least gain per prepaid
  dollar are dropped first. Default: $3.9M prepaid of $4.0M cash; unconstrained the plan would prepay $79M.
- **Vendor**: each commitment extends an existing reservation of that accelerator in that region (1-yr at its
  rate, longer terms at the extra discount), or else goes to the vendor with the cheapest on-demand offer.
- **Background work**: the page simulates this month only. The commitment plan and the baseline comparison
  run in a background worker (`plan.worker.js`, `backgroundPlan` in sim.js). Check: `node web/scripts/plan-check.mjs`.
- **Scenario section** keeps the key drivers only: demand scenarios, capacity mode, market
  availability, starting capital, serving policy (profit-only, Economy wait), commitment terms, price
  path, prepayment, lead time, resale, token prices. Demand volume (2.5× the sample profiles), noise, demand spikes, node failures, stockouts, the mid-month
  delivery, routing rules and replica start-up (10 min) are fixed; there is no holiday week.
- **Speed**: the matcher plans each hour two ways (tier order, reserved first) and keeps the more profitable.
- **Page**: F "Reserved contracts details" in Compute Supply — commitments by accelerator × region × vendor ×
  term, each with its probability-of-use curve; with Capacity on on-demand only it shows zeros (no contracts signed). Every lettered
  box collapses; M (placements) starts collapsed.
  Check: `node web/scripts/render-check-v3.mjs`.

## v4: working copy for new features

`web/v4.html` (`web/src/v4/`: `sim.js`, `V4.jsx`, `main.jsx`, `plan.worker.js`) starts as an exact copy of v3,
which is now frozen (git tag `v3-final`). New substantial features go into v4.
Check: `node web/scripts/render-check-v4.mjs`; `node web/scripts/plan-check.mjs` now runs v4's planner.

- **E Operating points** (Compute Supply, under D): pick an LLM and accelerator (default GPT-OSS 120B on H100), and
  group points by speed tier, use case (default) or customer region. Curves: the roofline engine's batch sizes for
  the request mix served, one per replica size in use; both axes log scale. Points: where each group actually ran
  every hour — a part-full replica runs a smaller batch, so users get more speed than the floor and each accelerator
  makes fewer tokens (`widthCurve`, `speedAt`). Large dots = the player's hour (size = tokens), small dots = every hour.
- **Defaults**: Capacity on-demand only (G collapses and shows zeros), random draw #1, Economics period month to
  date, H per hour, I (unit economics) by LLM. "tok/s total" marks volumes; speeds say "per user".
- **Overview as a guide**: one card per section (Compute Demand, Compute Supply, Economics with this hour and month
  to date side by side), each in its section's color with a one-line description; click to jump. Every section
  header carries the same one-line description.
- **Economics order**: H revenue/cost/profit (profit and cash on hand in one chart, cash on the right axis with
  zero aligned), I unit economics, J profitability by segment, K two-way matrix, L profit bridge.
- **M How it works**: general logic only, in three groups: what a token costs (demand pooling, operating point,
  pricing), where work runs every hour (keep, two plans, backfill, shared replicas, defer and fill) and what to
  reserve (layered terms, cash limit). The matcher-vs-baseline table and its background baseline run are removed.
- **Shared replicas** (`opt.share`, on): after placement, each pool × LLM × tier's placements (any customer region)
  are re-sized as one set of replicas at the width needing the fewest accelerators that fits the free clusters; freed
  accelerators go to waiting work. Month profit $533K → $680K, demand served 75.7% → 78.3%, accelerators running
  work 2,069 → 1,779. Check: `node web/scripts/share-check.mjs`.
- **Matcher fix**: the throughput frontier is now formed after dropping replica widths a pool can't host
  (`frontierUpTo`). Before, a 64-wide point could hide an 8-wide large-batch point, so MoE LLMs on standalone nodes
  ran at batch 1 (e.g. GPT-OSS 120B Economy on H100: 334 → 3.2K tokens/s per accelerator). Month profit $517K → $535K.

## Layout

| Path | Role |
|---|---|
| `config.yaml` | Workload shape, market chips (price IDs, `gpus_per_replica`), Python-side rule defaults |
| `inference_econ/model.py` | Pure functions: cost formula, cost table, sensitivity and crossover, rebalance |
| `inference_econ/load.py` | All file I/O, validation, placeholder/missing detection, price refresh |
| `inference_econ/run.py` | CLI; also exports `web/src/data.json` |
| `web/src/App.jsx` | React dashboard (UI) |
| `web/src/v2/sim.js`, `web/src/v2/V2.jsx` | v2: hourly demand/supply simulation and matcher; one-page UI (`web/v2.html`) |
| `web/src/engine.js` | JS mirror of `model.py`, plus roofline and speed frontier, workload forecast, monthly optimizer, Monte Carlo, hedging and backtest policies |
| `web/src/chips.js` | Accelerator catalog, LLM catalog, sample fleet and profiles, availability rule, reference rates, ASIC offers, price card and default compiled pairs |
| `web/scripts/parity.mjs`, `render-check.mjs`, `engine-check.mjs` | Engine parity with Python, all-tab render checks, optimizer invariants |
| `tests/test_model.py`, `tests/test_web_parity.py` | pytest |

## Method

- **Cost:** `usd_per_M_output_tokens = usd_per_gpu_hour / (output_tokens_per_sec_per_gpu × 3600 / 1e6)`.
  Throughput is per GPU, so GPU count cancels out. `gpus_per_replica` is used only for
  replica-hour cost.
- **Sensitivity:** each chip's latest price is scaled from −20% to +20% in 5-point steps, with
  the other chips held fixed. Cost is linear in price, so the crossover move is solved exactly
  (it does not snap to the grid). Moves outside the range are reported as "none within range".
- **Rebalance:** start on `baseline_chip`. On each date, move to the cheapest chip only if it
  is more than `rebalance_threshold_pct` cheaper than the chip currently held. Each move is
  charged `switching_cost_usd`. Prices are forward-filled between a chip's observations.
  Decisions use that same day's prices.
- **Throughput matching:** a row in `throughput.csv` is used only if model, precision,
  batch_size, input_len and output_len all exactly match `config.yaml`. Throughput is never
  estimated, interpolated, or carried over from another model or precision.

## Data sources

| Data | Chips | Status | Source |
|---|---|---|---|
| Vendor on-demand $/GPU-hr | 6 chips × 13 providers (57 offers) | Real snapshot (`data/market_offers.csv`) | Raw daily observations in the same index: median per provider × chip |
| On-demand $/GPU-hr (index) | H100, H200, B200, MI300X, A100 80GB, L40S | Real, daily since 2026-09-29 | [ewyluda/gpu-price-index](https://github.com/ewyluda/gpu-price-index): daily two-stage median of public list prices from 12 providers (MIT) |
| Reserved 1-yr $/GPU-hr | H100, H200, B200 | Real, daily since 2025-12-08 | Compute Desk public API (`CDGXH100`, `CDGXH200`, `CDGXB200`) |
| Reserved 1-yr $/GPU-hr | MI300X, A100, L40S | **Placeholder** | No public index |
| Throughput | H100 (2,209), H200 (2,587) | Published | [NVIDIA TensorRT-LLM perf overview @ 8a9c66c](https://github.com/NVIDIA/TensorRT-LLM/blob/8a9c66ce086594054d3722307cfed2d658d25e60/docs/source/developer-guide/perf-overview.md), Llama 3.3 70B FP8, 1000/1000, output tok/s per GPU |
| Throughput | B200, MI300X, A100, L40S, MI325X, Gaudi 3, TPU v6e, Trainium2 | **Estimate** (dashboard only) | Calibrated roofline, see above. NVIDIA publishes B200 only at FP4 (6,920). AMD publishes Llama 3.1 70B, not 3.3 |
| Specs | All 10 chips | Datasheet | Vendor pages linked in `web/src/chips.js` |
| Fleet, workload, vendor availability | All | **Sample** | Illustrative values in `web/src/chips.js` (availability uses a segment × scarcity rule), editable on their tabs |

The on-demand index comes from a young, single-maintainer open project. It is transparent (the raw
daily observations are in git) but has only about 68 days of history.

## Data to fill in

1. **Real fleet, workload and vendor availability.** Replace `SAMPLE_FLEET`, `SAMPLE_PROFILES` and the availability rule in `web/src/chips.js`,
   or edit them in the dashboard. Dashboard edits are not saved.
2. **Published or measured throughput** for B200, MI300X, and the other estimated chips at
   Llama 3.3 70B FP8, 1000/1000. Add each to `data/throughput.csv` with a source URL. Published
   figures replace estimates automatically, in both the Python pipeline and the dashboard.
3. **Reserved price series** for MI300X, A100, and L40S. Each has a `PLACEHOLDER - replace` row.
4. **ASIC assumptions.** Positron Asimov 8-bit compute (1,000 TFLOPS) and its $2.20/hr price are
   illustrative; the Trainium3 price ($2.97/hr) is a third-party estimate. The speed-tier price card
   is Luminal's public DeepSeek card scaled by model size; the standard tier's 100 tok/s is assumed.
5. **Compiled pairs and compile cost** on the Compile or buy tab are sample values (kernel efficiency is not an input: the tab solves for the efficiency each new compile needs).

After editing data files, re-run `python -m inference_econ.run`, or just relaunch
`Launch Dashboard.bat`, which runs it for you.
