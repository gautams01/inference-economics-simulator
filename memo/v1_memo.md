# Inference Economics Simulator v1: Cross-vendor cost per token and rebalancing

*Prepared 2026-12-06 · inputs pulled 2026-12-05*

## Question

For a fixed Llama 3.3 70B FP8 inference workload: (1) which of H100 SXM, B200 or MI300X
has the lowest cost per million output tokens; (2) how far each chip's price must move
before the cheapest chip changes; (3) what a threshold rebalancing rule saves, net of
switching costs, versus staying on one chip. On-demand and 1-year reserved prices are
analyzed separately.

## Method

Cost per million output tokens = $/GPU-hour ÷ (output tok/s/GPU × 3600 / 10⁶). Sensitivity
scales one chip's latest price from −20% to +20% with the others held fixed, and solves the
crossover exactly. Rebalancing starts on H100, moves to the cheapest chip only when it is
more than 10% cheaper, and charges $5,000 per move at 5B output tokens per day.

## Data sources

| Input | Source | Pulled |
|---|---|---|
| On-demand $/GPU-hr (all 3 chips, 2026-09-29 to 2026-12-05) | [ewyluda/gpu-price-index](https://github.com/ewyluda/gpu-price-index), daily median of public list prices | 2026-12-05 |
| Reserved 1-yr $/GPU-hr (H100, B200, 2025-12-08 to 2026-12-04) | Compute Desk API, https://data-api.compute-index.com/public/indices | 2026-12-05 |
| H100 throughput: 2,209 output tok/s/GPU (TP2, FP8, 1000/1000) | [NVIDIA TensorRT-LLM perf overview](https://github.com/NVIDIA/TensorRT-LLM/blob/8a9c66ce086594054d3722307cfed2d658d25e60/docs/source/developer-guide/perf-overview.md) | 2026-12-05 |
| B200 and MI300X throughput | **MISSING**: no published Llama 3.3 70B FP8 figure at this shape | n/a |
| MI300X reserved price | **PLACEHOLDER**: no public index | n/a |

## Headline result

**There is no cross-vendor result yet.** Published FP8 throughput for this workload exists
only for H100. The model refuses to price B200 and MI300X, so none of the three questions
can be answered across vendors. The only valid figures are for H100 alone: **$0.581 per
million output tokens on-demand** ($4.62/hr) and **$0.380 reserved** ($3.02/hr). With one
chip there is no crossover, and rebalancing makes no switches and saves $0 by construction.

## Assumptions

1. Throughput is per GPU and is the same on rented hardware as in the vendor benchmark (offline, maximum load, `max_load` batching).
2. GPU count cancels out of cost per token. `gpus_per_replica` (H100 = 2, B200 = 1, MI300X = 1) affects only replica-hour cost.
3. Prices are compute-only list or index prices: no storage, networking, egress, or discounts.
4. Index medians stand in for the price a buyer would actually get.
5. Prices are forward-filled between observations. Rebalancing decisions use same-day prices.
6. A switch costs a flat $5,000, with no downtime and no capacity limits.
7. The 1000/1000 input/output shape represents the production traffic mix.

## Limitations

- Two of the three chips cannot be priced, so the core comparison is blocked.
- Vendor benchmarks are tuned best cases and use different software stacks (TensorRT-LLM vs. vLLM/ROCm).
- The on-demand index is a young (67-day), single-maintainer project. The reserved series has no MI300X.
- 100% utilization is assumed. Real fleets run below peak, which raises cost per token on every chip.
- Rebalancing ignores capacity availability, contract lock-in (reserved), and migration risk.

## Next steps

1. **Real benchmark runs:** B200 FP8 (`trtllm-bench`) and MI300X FP8 (ROCm vLLM/MAD) at 1000/1000 on rented nodes, recorded as `measured`.
2. **More chips:** H200, MI325X/MI355X, AWS Trainium2, Google TPU v6e.
3. **Utilization and batching effects:** cost curves across a throughput-vs-latency frontier instead of a single max-load point.
4. **Reserved vs. spot mix:** model a blended fleet and test rebalancing within a reserved commitment.
