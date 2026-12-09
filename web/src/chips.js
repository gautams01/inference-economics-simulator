// ═════════════════════════════════════════════════════════════════════════════
// Accelerator catalog (datasheet specs) + the SAMPLE fleet the company holds.
//
// Specs are public vendor datasheet values (per accelerator, dense, no sparsity).
// `eight_bit_tflops` is the dense 8-bit tensor throughput the model can use for this
// FP8 workload; where a chip has no FP8 units the note says what is used instead.
// The fleet (quantities, cost basis, contract terms) is ILLUSTRATIVE SAMPLE DATA —
// every value is editable on the Fleet tab and is flagged SAMPLE in the UI.
// ═════════════════════════════════════════════════════════════════════════════

export const CATALOG = {
  H100_SXM: { label: "NVIDIA H100 SXM", short: "H100", vendor: "NVIDIA", kind: "GPU", memory_gb: 80, mem_bw_tbs: 3.35, eight_bit_tflops: 1979,
    url: "https://www.nvidia.com/en-us/data-center/h100/" },
  H200: { label: "NVIDIA H200", short: "H200", vendor: "NVIDIA", kind: "GPU", memory_gb: 141, mem_bw_tbs: 4.8, eight_bit_tflops: 1979,
    url: "https://www.nvidia.com/en-us/data-center/h200/" },
  B200: { label: "NVIDIA B200", short: "B200", vendor: "NVIDIA", kind: "GPU", memory_gb: 180, mem_bw_tbs: 8.0, eight_bit_tflops: 4500,
    url: "https://www.nvidia.com/en-us/data-center/hgx/" },
  A100_80GB: { label: "NVIDIA A100 80GB SXM", short: "A100", vendor: "NVIDIA", kind: "GPU", memory_gb: 80, mem_bw_tbs: 2.039, eight_bit_tflops: 312,
    note: "No FP8 tensor cores: FP8 weights, FP16 compute (312 TFLOPS).", url: "https://www.nvidia.com/en-us/data-center/a100/" },
  L40S: { label: "NVIDIA L40S", short: "L40S", vendor: "NVIDIA", kind: "GPU", memory_gb: 48, mem_bw_tbs: 0.864, eight_bit_tflops: 733,
    url: "https://www.nvidia.com/en-us/data-center/l40s/" },
  MI300X: { label: "AMD Instinct MI300X", short: "MI300X", vendor: "AMD", kind: "GPU", memory_gb: 192, mem_bw_tbs: 5.3, eight_bit_tflops: 2615,
    url: "https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html" },
  MI325X: { label: "AMD Instinct MI325X", short: "MI325X", vendor: "AMD", kind: "GPU", memory_gb: 256, mem_bw_tbs: 6.0, eight_bit_tflops: 2615,
    url: "https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html" },
  GAUDI3: { label: "Intel Gaudi 3", short: "Gaudi 3", vendor: "Intel", kind: "ASIC", memory_gb: 128, mem_bw_tbs: 3.7, eight_bit_tflops: 1835,
    url: "https://www.intel.com/content/www/us/en/products/details/processors/ai-accelerators/gaudi.html" },
  TPU_V6E: { label: "Google TPU v6e (Trillium)", short: "TPU v6e", vendor: "Google", kind: "ASIC", memory_gb: 32, mem_bw_tbs: 1.64, eight_bit_tflops: 1836,
    note: "No FP8: INT8 weights and compute (1,836 TOPS).", url: "https://cloud.google.com/tpu/docs/v6e" },
  TRN2: { label: "AWS Trainium2", short: "Trainium2", vendor: "AWS", kind: "ASIC", memory_gb: 96, mem_bw_tbs: 2.9, eight_bit_tflops: 1299,
    url: "https://aws.amazon.com/ai/machine-learning/trainium/" },
  TRN3: { label: "AWS Trainium3", short: "Trainium3", vendor: "AWS", kind: "ASIC", memory_gb: 144, mem_bw_tbs: 4.9, eight_bit_tflops: 2520,
    url: "https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/" },
  POSITRON: { label: "Positron Asimov", short: "Positron", vendor: "Positron", kind: "ASIC", memory_gb: 288, mem_bw_tbs: 2.76, eight_bit_tflops: 1000,
    note: "LPDDR5X instead of HBM: large memory, modest bandwidth. 8-bit compute not published — 1,000 TFLOPS assumed.", url: "https://www.positron.ai/asimov" },
};

// SAMPLE fleet — what we rent today, by provider. Two cost views per line:
//   On-demand mode (default): the provider's real on-demand $/GPU-hr from the market snapshot
//     (odFallback is used only where that provider/chip has no public price — SAMPLE).
//   Contract mode: `contract`, `costHr` (contracted $/hr) and `endsMonth` (months until it ends).
export const SAMPLE_FLEET = [
  { id: "h100-cw", chip: "H100_SXM", provider: "CoreWeave", region: "US-East", qty: 384, contract: "Reserved 3-yr", costHr: 2.10, endsMonth: 20 },
  { id: "h100-lambda", chip: "H100_SXM", provider: "Lambda", region: "US-West", qty: 128, contract: "Reserved 1-yr", costHr: 2.40, endsMonth: 7 },
  { id: "h200-nebius", chip: "H200", provider: "Nebius", region: "EU", qty: 256, contract: "Reserved 1-yr", costHr: 3.05, endsMonth: 9 },
  { id: "b200-crusoe", chip: "B200", provider: "Crusoe", region: "US-Central", qty: 128, contract: "Reserved 2-yr", costHr: 4.90, endsMonth: 18 },
  { id: "a100-lambda", chip: "A100_80GB", provider: "Lambda", region: "US-West", qty: 384, contract: "Reserved 1-yr", costHr: 0.95, endsMonth: 4 },
  { id: "l40s-crusoe", chip: "L40S", provider: "Crusoe", region: "US-Central", qty: 96, contract: "Reserved 1-yr", costHr: 0.70, endsMonth: 8 },
  { id: "mi300x-crusoe", chip: "MI300X", provider: "Crusoe", region: "US-Central", qty: 128, contract: "Lease", costHr: 2.30, endsMonth: 6 },
  { id: "mi325x-vultr", chip: "MI325X", provider: "Vultr", region: "US-East", qty: 64, contract: "Lease", costHr: 2.80, endsMonth: 15, odFallback: 3.60 },
  { id: "gaudi3-intel", chip: "GAUDI3", provider: "Intel Tiber AI Cloud", region: "US-West", qty: 32, contract: "Committed use", costHr: 1.60, endsMonth: 12, odFallback: 1.90 },
  { id: "tpu-gcp", chip: "TPU_V6E", provider: "Google Cloud", region: "US-Central", qty: 256, contract: "Committed use", costHr: 1.38, endsMonth: 12, odFallback: 2.70 },
  { id: "trn2-aws", chip: "TRN2", provider: "AWS", region: "US-East", qty: 128, contract: "Committed use", costHr: 1.95, endsMonth: 10, odFallback: 2.24 },
  { id: "positron-oci", chip: "POSITRON", provider: "Oracle Cloud", region: "US-East", qty: 64, contract: "Committed use", costHr: 1.90, endsMonth: 12, odFallback: 2.20 },
];

// SAMPLE regional footprint: share of each provider's rentable capacity by demand region.
// The price feed only says "Global" for most offers, so this stands in for real per-region
// quotes (rough public data-center footprints). Unlisted providers are treated as US-only.
export const PROVIDER_REGIONS = {
  "AWS": { US: 55, EU: 25, APAC: 20 }, "Microsoft Azure": { US: 55, EU: 25, APAC: 20 },
  "Google Cloud": { US: 55, EU: 25, APAC: 20 }, "Oracle Cloud": { US: 60, EU: 25, APAC: 15 },
  "CoreWeave": { US: 80, EU: 20 }, "Lambda": { US: 100 }, "Crusoe": { US: 75, EU: 25 },
  "Nebius": { US: 40, EU: 60 }, "Hyperstack": { US: 40, EU: 60 }, "Vultr": { US: 60, EU: 25, APAC: 15 },
  "RunPod Secure Cloud": { US: 60, EU: 30, APAC: 10 }, "RunPod Community Cloud": { US: 50, EU: 30, APAC: 20 },
  "Vast.ai": { US: 45, EU: 30, APAC: 25 }, "Lium": { US: 50, EU: 40, APAC: 10 }, "Intel Tiber AI Cloud": { US: 100 },
};
// Fleet position sites → demand region.
export const SITE_REGION = { "US-East": "US", "US-Central": "US", "US-West": "US", "EU": "EU", "APAC": "APAC" };

// SAMPLE market availability: accelerators a provider can rent us this month. Not public —
// a simple rule (segment depth × chip scarcity) stands in for real quotes; every value is
// editable on the Market tab. Marketplaces scale with their live listing count.
export const SEGMENT_DEPTH = { hyperscaler: 48, neocloud: 64, marketplace: 2 };
export const CHIP_SCARCITY = { H100_SXM: 1.0, A100_80GB: 0.8, L40S: 0.6, H200: 0.6, MI300X: 0.4, B200: 0.25 };
export function sampleAvailability(offer) {
  const base = offer.segment === "marketplace" ? SEGMENT_DEPTH.marketplace * Math.max(1, offer.listings) : SEGMENT_DEPTH[offer.segment] ?? 128;
  return Math.max(8, Math.round(base * (CHIP_SCARCITY[offer.chip] ?? 0.5) / 8) * 8);
}

// Open-weights LLMs customers run. Architecture values from each model's public config
// (Hugging Face). `kvBytesPerTok` overrides the KV size for DeepSeek's compressed MLA cache.
// `pubName` matches the `model` column of data/throughput.csv for published figures.
export const MODELS = {
  llama31_8b: { label: "Llama 3.1 8B", params: 8.03e9, active: 8.03e9, layers: 32, kvHeads: 8, headDim: 128, weightBytes: 1, kvBytes: 1, moe: false, precision: "FP8", pubName: "Llama-3.1-8B-Instruct" },
  mistral_24b: { label: "Mistral Small 3 24B", params: 23.6e9, active: 23.6e9, layers: 40, kvHeads: 8, headDim: 128, weightBytes: 1, kvBytes: 1, moe: false, precision: "FP8" },
  llama33_70b: { label: "Llama 3.3 70B", params: 70.6e9, active: 70.6e9, layers: 80, kvHeads: 8, headDim: 128, weightBytes: 1, kvBytes: 1, moe: false, precision: "FP8", pubName: "Llama-3.3-70B-Instruct" },
  qwen25_72b: { label: "Qwen 2.5 72B", params: 72.7e9, active: 72.7e9, layers: 80, kvHeads: 8, headDim: 128, weightBytes: 1, kvBytes: 1, moe: false, precision: "FP8" },
  gptoss_120b: { label: "GPT-OSS 120B (MoE)", params: 116.8e9, active: 5.1e9, layers: 36, kvHeads: 8, headDim: 64, weightBytes: 0.53, kvBytes: 1, moe: true, precision: "MXFP4", pubName: "gpt-oss-120b" },
  deepseek_v3: { label: "DeepSeek-V3 671B (MoE)", params: 671e9, active: 37e9, layers: 61, kvBytesPerTok: 35136, weightBytes: 1, kvBytes: 1, moe: true, precision: "FP8" },
};

// Reference market rates, $/GPU-hr, early December 2026. On-demand = average of the two
// transacted-price indices (Ornn OCPI, Silicon Data neocloud); reserved = Compute Desk 1-year index.
// The dashboard prices our positions at these rates, and scales vendor list prices so each chip's
// neocloud median matches them (list prices run well above what actually transacts).
export const REF_RATES = {
  H100_SXM: { od: 3.02, ornn: 2.84, silicon: 3.19, computeDesk1y: 3.02, semianalysis: "2.20–3.00 (Jan '26)" },
  H200: { od: 4.86, ornn: 5.97, silicon: 3.75, computeDesk1y: 3.71 },
  B200: { od: 8.14, ornn: 8.63, silicon: 7.65, computeDesk1y: 6.38 },
  A100_80GB: { od: 1.36, ornn: 0.97, silicon: 1.75 },
  MI300X: { od: 3.13, silicon: 3.13 },
};

// SAMPLE inference demand, modeled in layers — weighted toward enterprise and agentic work.
//   1. Profile: volume (customers × output tokens/day per customer, monthly growth), speed-tier mix and
//      weekly pattern — peak hour (LOCAL time), spread (hours), night floor (% of peak), weekend level.
//   2. Region (share of the profile): shifts the pattern by its time zone (EU/APAC peak earlier in US Eastern).
//   3. LLM (share of the region) with its workload specs: input tokens, prompt-cache hit rate, output tokens,
//      and burst = capacity headroom for spikes within an hour (1.2 = provision 20% above the hourly average).
export const SAMPLE_PROFILES = [
  { key: "enterprise", label: "Enterprise copilots & RAG", customers: 120, perCustomerM: 90, growthPct: 6, noise: 0.04,
    peakHour: 13, spread: 3, floorPct: 10, weekendPct: 25, tiers: { fast: 15, standard: 70, economy: 15 },
    regions: [
      { region: "US", share: 65, workloads: [{ model: "qwen25_72b", share: 60, isl: 6000, cacheHit: 0.5, osl: 600, burst: 1.1 }, { model: "llama33_70b", share: 40, isl: 3000, cacheHit: 0.4, osl: 500, burst: 1.1 }] },
      { region: "EU", share: 35, workloads: [{ model: "qwen25_72b", share: 100, isl: 6000, cacheHit: 0.5, osl: 600, burst: 1.1 }] } ] },
  { key: "coding", label: "Coding agents", customers: 600, perCustomerM: 18, growthPct: 9, noise: 0.07,
    peakHour: 15, spread: 5, floorPct: 25, weekendPct: 45, tiers: { fast: 15, standard: 70, economy: 15 },
    regions: [
      { region: "US", share: 70, workloads: [{ model: "deepseek_v3", share: 80, isl: 8000, cacheHit: 0.7, osl: 1000, burst: 1.2 }, { model: "gptoss_120b", share: 20, isl: 4000, cacheHit: 0.6, osl: 500, burst: 1.2 }] },
      { region: "EU", share: 30, workloads: [{ model: "deepseek_v3", share: 100, isl: 8000, cacheHit: 0.7, osl: 1000, burst: 1.2 }] } ] },
  { key: "agents", label: "Agentic workflows (tool use)", customers: 200, perCustomerM: 40, growthPct: 10, noise: 0.06,
    peakHour: 12, spread: 6, floorPct: 40, weekendPct: 60, tiers: { fast: 20, standard: 50, economy: 30 },
    regions: [
      { region: "US", share: 75, workloads: [{ model: "gptoss_120b", share: 70, isl: 3000, cacheHit: 0.5, osl: 400, burst: 1.3 }, { model: "deepseek_v3", share: 30, isl: 6000, cacheHit: 0.6, osl: 600, burst: 1.3 }] },
      { region: "EU", share: 25, workloads: [{ model: "gptoss_120b", share: 100, isl: 3000, cacheHit: 0.5, osl: 400, burst: 1.3 }] } ] },
  { key: "consumer", label: "Consumer chat app", customers: 1, perCustomerM: 9000, growthPct: 3, noise: 0.05,
    peakHour: 21, spread: 3.5, floorPct: 25, weekendPct: 115, tiers: { fast: 10, standard: 80, economy: 10 },
    regions: [
      { region: "US", share: 60, workloads: [{ model: "llama33_70b", share: 100, isl: 1000, cacheHit: 0.2, osl: 1000, burst: 1.15 }] },
      { region: "EU", share: 25, workloads: [{ model: "llama33_70b", share: 100, isl: 1000, cacheHit: 0.2, osl: 1000, burst: 1.15 }] },
      { region: "APAC", share: 15, workloads: [{ model: "llama33_70b", share: 100, isl: 1000, cacheHit: 0.2, osl: 1000, burst: 1.15 }] } ] },
  { key: "batch", label: "Batch document processing", customers: 20, perCustomerM: 250, growthPct: 3, noise: 0.08,
    peakHour: 3, spread: 4, floorPct: 45, weekendPct: 100, tiers: { fast: 0, standard: 0, economy: 100 },
    regions: [
      { region: "US", share: 100, workloads: [{ model: "llama31_8b", share: 100, isl: 4000, cacheHit: 0.1, osl: 300, burst: 1.0 }] } ] },
  { key: "api", label: "API developers (long tail)", customers: 5000, perCustomerM: 0.5, growthPct: 5, noise: 0.06,
    peakHour: 14, spread: 6, floorPct: 50, weekendPct: 80, tiers: { fast: 10, standard: 60, economy: 30 },
    regions: [
      { region: "US", share: 50, workloads: [{ model: "mistral_24b", share: 60, isl: 1500, cacheHit: 0.3, osl: 500, burst: 1.25 }, { model: "llama31_8b", share: 40, isl: 1000, cacheHit: 0.3, osl: 400, burst: 1.25 }] },
      { region: "EU", share: 30, workloads: [{ model: "mistral_24b", share: 100, isl: 1500, cacheHit: 0.3, osl: 500, burst: 1.25 }] },
      { region: "APAC", share: 20, workloads: [{ model: "mistral_24b", share: 100, isl: 1500, cacheHit: 0.3, osl: 500, burst: 1.25 }] } ] },
];

// ASIC capacity not in the public GPU indices. Prices: Trainium2 = AWS Capacity Blocks rate
// ($35.76/hr ÷ 16 chips); Trainium3 = third-party estimate; TPU v6e = Google list price;
// Positron = illustrative (not published). Availability is illustrative, like all offers.
export const ASIC_OFFERS = [
  { provider: "AWS", segment: "hyperscaler", chip: "TRN2", usd_per_gpu_hour: 2.24, listings: 0, geos: "US", avail: 256 },
  { provider: "AWS", segment: "hyperscaler", chip: "TRN3", usd_per_gpu_hour: 2.97, listings: 0, geos: "US", avail: 128 },
  { provider: "Google Cloud", segment: "hyperscaler", chip: "TPU_V6E", usd_per_gpu_hour: 2.70, listings: 0, geos: "US", avail: 256 },
  { provider: "Oracle Cloud", segment: "hyperscaler", chip: "POSITRON", usd_per_gpu_hour: 2.20, listings: 0, geos: "US", avail: 96 },
];


// Which (model, chip) pairs have been compiled and validated. A chip can only serve a model once
// the pair is compiled. Editable on the Compiler tab.
const NV = ["H100_SXM", "H200", "B200", "A100_80GB", "L40S"], AMD_ = ["MI300X", "MI325X"];
export const DEFAULT_PORTS = {        // newest silicon (Trainium3, Positron) and AMD for the big MoE models not yet compiled
  llama31_8b: [...NV, ...AMD_, "TPU_V6E", "POSITRON", "GAUDI3"],
  mistral_24b: [...NV, ...AMD_, "TPU_V6E"],
  llama33_70b: [...NV, ...AMD_, "TRN2", "TPU_V6E", "GAUDI3"],
  qwen25_72b: [...NV, ...AMD_],
  gptoss_120b: [...NV, "MI300X", "TRN2"],
  deepseek_v3: [...NV, "TRN2"],
};

// Speed tiers and their price card ($ per 1M tokens). Defaults are Luminal's published card for
// DeepSeek V4.1 Flash (fast ~350 tok/s per user, slow ~40); the standard tier's speed is assumed.
export const TIERS3 = ["fast", "standard", "economy"];
export const TIER_NAME = { fast: "Fast", standard: "Standard", economy: "Economy" };
export const PRICE_CARD = {
  fast: { speed: 350, input: 0.4275, cached: 0.0087, output: 1.71 },
  standard: { speed: 100, input: 0.1425, cached: 0.0029, output: 0.57 },
  economy: { speed: 40, input: 0.07, cached: 0.0014, output: 0.14 },
};
// Price relative to the card (a Flash-class model): smaller models sell for less, large dense and frontier MoE for more.
export const MODEL_PRICE_MULT = { llama31_8b: 0.5, mistral_24b: 0.8, llama33_70b: 1.5, qwen25_72b: 1.5, gptoss_120b: 1.0, deepseek_v3: 2.5 };
