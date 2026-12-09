# Inference Economics Simulator v1 summary

Workload: Llama-3.3-70B-Instruct FP8, ISL/OSL 1000/1000, batch max_load, 5,000,000,000 output tokens/day.

> **No cross-vendor result yet.** Cost was refused for A100_80GB, B200, L40S, MI300X (no published throughput for this workload). Figures below cover only chips with data.

## Cheapest chip by price type

| Price type | Cheapest | $/M output tokens | Price date | Chips compared |
|---|---|---|---|---|
| ondemand | H200 | 0.5798 | 2026-12-06 | 2 |
| reserved | H100_SXM | 0.3798 | 2026-12-04 | 2 |

## Crossover points

Price move for each chip, others held fixed, range -20% to 20%.

| Price type | Chip | Base $/M | Crossover |
|---|---|---|---|
| ondemand | H100_SXM | 0.5810 | -0.2% -> H100_SXM cheapest |
| ondemand | H200 | 0.5798 | +0.2% -> H100_SXM cheapest |
| reserved | H100_SXM | 0.3798 | +4.9% -> H200 cheapest |
| reserved | H200 | 0.3984 | -4.7% -> H200 cheapest |

## Rebalancing

Rule: move when cheapest chip is > 10% cheaper than held chip; $5,000 per move; baseline H100_SXM.

| Price type | Period | Switches | Total net savings vs baseline |
|---|---|---|---|
| ondemand | 2026-09-29 to 2026-12-06 | 0 | $0 |
| reserved | 2025-12-08 to 2026-12-04 | 2 | -$10,702 |

## Missing or placeholder data

- MISSING throughput: B200 (Llama-3.3-70B-Instruct FP8, ISL/OSL 1000/1000); no published figure
- MISSING throughput: MI300X (Llama-3.3-70B-Instruct FP8, ISL/OSL 1000/1000); no published figure
- MISSING throughput: A100_80GB (Llama-3.3-70B-Instruct FP8, ISL/OSL 1000/1000); no published figure
- MISSING throughput: L40S (Llama-3.3-70B-Instruct FP8, ISL/OSL 1000/1000); no published figure
- PLACEHOLDER price: MI300X reserved has no real price (1 placeholder row(s))
- PLACEHOLDER price: A100_80GB reserved has no real price (1 placeholder row(s))
- PLACEHOLDER price: L40S reserved has no real price (1 placeholder row(s))
