// ═════════════════════════════════════════════════════════════════════════════
// INFERENCE ECONOMICS SIMULATOR — JS engine
// Mirrors inference_econ/model.py so the dashboard can recompute interactively.
// web/scripts/parity.mjs checks these functions against Python's output.
// Cost/sensitivity/rebalance functions take throughput as given. Labeled roofline
// ESTIMATES (below) exist only for chips with no published figure.
// ═════════════════════════════════════════════════════════════════════════════

export const SECONDS_PER_HOUR = 3600;
export const HOURS_PER_MONTH = 730;

// $/1M output tokens. Throughput is per GPU, so GPU count cancels out.
// `util` < 1 spreads the same hourly cost over fewer tokens (paying for idle).
export function costPerM(pricePerGpuHr, tokPerSecPerGpu, util = 1) {
  if (!(tokPerSecPerGpu > 0)) throw new Error(`throughput must be positive, got ${tokPerSecPerGpu}`);
  if (!(pricePerGpuHr >= 0)) throw new Error(`price must be non-negative, got ${pricePerGpuHr}`);
  if (!(util > 0 && util <= 1)) throw new Error(`utilization must be in (0, 1], got ${util}`);
  return pricePerGpuHr / ((tokPerSecPerGpu * util * SECONDS_PER_HOUR) / 1e6);
}

// Lowest-cost chip; ties broken alphabetically (matches Python's min(sorted(...))).
export function cheapest(costs) {
  let best = null;
  for (const c of Object.keys(costs).sort()) if (best === null || costs[c] < costs[best]) best = c;
  return best;
}

// Exact % price move for `chip` at which the cheapest chip changes (cost is linear in price).
export function crossover(base, chip) {
  const chips = Object.keys(base);
  if (!(chip in base) || chips.length < 2) return { move: null, newLeader: null };
  const others = Object.fromEntries(chips.filter(c => c !== chip).map(c => [c, base[c]]));
  const leader = cheapest(base);
  if (leader === chip) {
    const ru = cheapest(others);
    return { move: (others[ru] / base[chip] - 1) * 100, newLeader: ru };
  }
  return { move: (base[leader] / base[chip] - 1) * 100, newLeader: chip };
}

// Throughput a chip needs to match `refCost` at its own price (break-even, no estimation:
// this is a requirement implied by prices, not a claim about the chip).
export function breakEvenTps(pricePerGpuHr, refCostPerM, util = 1) {
  return (pricePerGpuHr * 1e6) / (refCostPerM * util * SECONDS_PER_HOUR);
}

// Price series helpers. series: [[isoDate, price], ...] sorted ascending.
export function priceAsOf(series, date) {
  if (!series || !series.length) return null;
  let lo = 0, hi = series.length - 1, ans = null;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (series[mid][0] <= date) { ans = mid; lo = mid + 1; } else hi = mid - 1; }
  return ans === null ? null : { date: series[ans][0], price: series[ans][1] };
}

export function pctChange(series, date, days) {
  const now = priceAsOf(series, date);
  if (!now) return null;
  const d = new Date(date + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() - days);
  const then = priceAsOf(series, d.toISOString().slice(0, 10));
  return then && then.date !== now.date ? (now.price / then.price - 1) * 100 : null;
}

// Union of dates across chips' series (sorted).
export function unionDates(seriesByChip) {
  const s = new Set();
  for (const ser of Object.values(seriesByChip)) for (const [d] of ser) s.add(d);
  return [...s].sort();
}

// Cost rows → per-date forward-filled cost map. Mirrors pandas pivot + ffill.
export function costGrid(seriesByChip, tpsByChip, util = 1) {
  const chips = Object.keys(seriesByChip).filter(c => tpsByChip[c] > 0);
  const dates = unionDates(Object.fromEntries(chips.map(c => [c, seriesByChip[c]])));
  const idx = Object.fromEntries(chips.map(c => [c, 0]));
  const last = {};
  return dates.map(d => {
    for (const c of chips) {
      const ser = seriesByChip[c];
      while (idx[c] < ser.length && ser[idx[c]][0] <= d) { last[c] = ser[idx[c]][1]; idx[c]++; }
    }
    const costs = {};
    for (const c of chips) if (last[c] != null) costs[c] = costPerM(last[c], tpsByChip[c], util);
    return { date: d, costs };
  });
}

// Threshold rebalancing vs staying on baseline. Mirrors model.rebalance.
export function rebalance(grid, dailyTokens, baseline, thresholdPct, switchCost) {
  if (!grid.length) return [];
  if (!(baseline in grid[0].costs)) throw new Error(`baseline ${baseline} has no price on the first date ${grid[0].date}`);
  const mTok = dailyTokens / 1e6;
  let held = baseline, cum = 0;
  return grid.map(({ date, costs }) => {
    const best = cheapest(costs);
    let switched = false, advantage = 0;
    if (best !== held) {
      advantage = (costs[held] - costs[best]) / costs[held] * 100;
      if (advantage > thresholdPct) { held = best; switched = true; }
    }
    const daily = costs[held] * mTok + (switched ? switchCost : 0);
    const base = costs[baseline] * mTok;
    cum += base - daily;
    return { date, held, switched, daily, base, cum, best, advantage };
  });
}

export function rebalanceSummary(rows, switchCost) {
  if (!rows.length) return null;
  const switches = rows.filter(r => r.switched).length;
  const daysOn = {};
  for (const r of rows) daysOn[r.held] = (daysOn[r.held] || 0) + 1;
  const net = rows[rows.length - 1].cum;
  return { switches, net, gross: net + switches * switchCost, fees: switches * switchCost, daysOn,
           finalChip: rows[rows.length - 1].held, days: rows.length,
           baselineTotal: rows.reduce((s, r) => s + r.base, 0), strategyTotal: rows.reduce((s, r) => s + r.daily, 0) };
}

// Fleet sizing at a daily token volume. Integer replicas; you pay for whole GPUs 24h.
export function fleetSize(dailyTokens, tps, gpusPerReplica, util, pricePerGpuHr) {
  const gpuSecondsNeeded = dailyTokens / (tps * util);
  const gpusRaw = gpuSecondsNeeded / 86400;
  const replicas = Math.max(Math.ceil(gpusRaw / gpusPerReplica), 1);
  const gpus = replicas * gpusPerReplica;
  const monthly = gpus * pricePerGpuHr * HOURS_PER_MONTH;
  return { gpusRaw, replicas, gpus, monthly, daily: gpus * pricePerGpuHr * 24,
           realizedUtil: (dailyTokens / 86400) / (gpus * tps) };
}

// ═════════════════════════════════════════════════════════════════════════════
// Throughput ESTIMATES (roofline, calibrated) — used only where no published
// figure exists. Decode at max load is limited by either memory bandwidth
// (weights + KV cache read per step) or compute (prefill + decode FLOPs).
// One efficiency factor η is calibrated so the H100 estimate equals its published
// figure; H200's published figure is the out-of-sample check.
// ═════════════════════════════════════════════════════════════════════════════
export const LLAMA70B = { params: 70.6e9, active: 70.6e9, layers: 80, kvHeads: 8, headDim: 128, weightBytes: 1, kvBytes: 1, moe: false };

export function workloadShape(model, isl, osl, cacheHit = 0) {
  const kvPerTok = (model.kvBytesPerTok ?? 2 * model.layers * model.kvHeads * model.headDim * model.kvBytes) / 1e9;   // GB per token of context
  const active = model.active ?? model.params;
  return {
    moe: !!model.moe,
    weightsGB: model.params * model.weightBytes / 1e9,       // must fit in memory
    activeGB: active * model.weightBytes / 1e9,              // read per token by one request (MoE: active experts)
    kvFullGB: kvPerTok * (isl + osl),                        // KV held per sequence at end of generation
    kvAvgGB: kvPerTok * (isl + osl / 2),                     // KV read per decode step, averaged over generation
    decodeFlops: 2 * active,                                 // FLOPs per generated token
    prefillFlopsPerOut: 2 * active * isl * (1 - cacheHit) / osl,   // prompt FLOPs per output token (cached prefix skipped)
    flopsPerOutTok: 2 * active * (1 + isl / osl),
  };
}

// Raw (eta = 1) tokens/s per accelerator at tensor-parallel width `tp`, or null if it does not fit.
// MoE: a batch of B requests reads min(all experts, B x active experts) of weight per step.
export function rooflineRaw(spec, shape, tp, maxBatch = 512) {
  const freeGB = spec.memory_gb * tp * 0.9 - shape.weightsGB;
  if (freeGB < shape.kvFullGB) return null;
  const batch = Math.min(Math.floor(freeGB / shape.kvFullGB), maxBatch);
  const weightRead = moeRead(shape, batch);
  const flops = spec.eight_bit_tflops * 1e12 * tp;
  const memRate = spec.mem_bw_tbs * 1000 * tp / (weightRead / batch + shape.kvAvgGB);   // decode tokens/s per replica
  const decodeRate = Math.min(memRate, flops / shape.decodeFlops);
  const prefillSec = shape.prefillFlopsPerOut / flops;     // prompt processing time per output token (not overlapped)
  const perReplica = 1 / (1 / decodeRate + prefillSec);
  const prefillShare = prefillSec * perReplica;
  return { tp, batch, perAccel: perReplica / tp, prefillShare,
           bound: prefillShare > 0.5 ? "prefill" : memRate < flops / shape.decodeFlops ? "memory" : "compute" };
}

// Deployment rule: the smallest TP (1/2/4/8) that fits the weights with room for at least minSeqs
// concurrent requests (64 dense; 256 MoE, which needs big batches to amortise expert reads). If none
// reaches that, the widest TP that fits at least 16 requests; otherwise the chip cannot serve the model.
export function pickTp(spec, shape, minSeqs = shape.moe ? 256 : 64) {
  let fallback = null;
  for (const tp of [1, 2, 4, 8]) {
    const r = rooflineRaw(spec, shape, tp);
    if (r && r.batch >= minSeqs) return r;
    if (r && r.batch >= 16) fallback = r;
  }
  return fallback;
}

export function calibrateEta(spec, shape, tp, published) {
  const r = rooflineRaw(spec, shape, tp);
  return published / r.perAccel;
}

// ═════════════════════════════════════════════════════════════════════════════
// Weekly demand pattern (168 hours, Monday 00:00 first). Each profile peaks at
// `peakHour` with a Gaussian of width `spread`, never below `floorPct` of its peak,
// and weekends scaled by `weekendPct`. Normalised so the weekly mean is 1.
// ═════════════════════════════════════════════════════════════════════════════
export function weekShape(p) {
  const out = [];
  for (let d = 0; d < 7; d++) for (let h = 0; h < 24; h++) {
    const dist = Math.min(Math.abs(h - p.peakHour), 24 - Math.abs(h - p.peakHour));
    const f = p.floorPct / 100;
    out.push((f + (1 - f) * Math.exp(-dist * dist / (2 * p.spread * p.spread))) * (d >= 5 ? p.weekendPct / 100 : 1));
  }
  const mean = out.reduce((x, y) => x + y, 0) / out.length;
  return out.map(v => v / mean);
}

// Load-duration bands: slice an hourly demand curve into horizontal layers. The bottom layer (up to
// the weekly minimum) runs all 168 h; each higher layer runs only the hours demand exceeds its middle.
export function ldcBands(rates, k = 8) {
  const lo = Math.min(...rates), hi = Math.max(...rates);
  const bands = [{ lo: 0, hi: lo, hours: rates.length }];
  for (let i = 0; i < k; i++) {
    const a = lo + (hi - lo) * i / k, b = lo + (hi - lo) * (i + 1) / k, mid = (a + b) / 2;
    bands.push({ lo: a, hi: b, hours: rates.filter(r => r > mid).length });
  }
  return bands.filter(x => x.hi - x.lo > 1e-9 && x.hours > 0).map(x => ({ ...x, rate: x.hi - x.lo }));
}

// ═════════════════════════════════════════════════════════════════════════════
// Workload: monthly history + forecast per customer profile (sample data).
// ═════════════════════════════════════════════════════════════════════════════
// Deterministic pseudo-noise so the sample history is stable between reloads.
const wobble = (i, k) => Math.sin(i * 12.9898 + k * 78.233) * 0.5 + Math.sin(i * 4.1 + k * 1.7) * 0.5;

export function workloadSeries(profiles, histMonths, fcMonths, growthMult = 1) {
  const months = [];
  for (let m = -histMonths + 1; m <= fcMonths; m++) {
    const by = {};
    profiles.forEach((p, k) => {
      const today = p.customers * p.perCustomerM * 1e6;                      // tokens/day now
      const g = (p.growthPct / 100) * (m > 0 ? growthMult : 1);
      const trend = today * Math.pow(1 + g, m);
      by[p.key] = m <= 0 ? trend * (1 + p.noise * wobble(m, k)) : trend;
    });
    const avg = Object.values(by).reduce((a, b) => a + b, 0);
    months.push({ m, by, avg, forecast: m > 0 });
  }
  return months;
}


// ═════════════════════════════════════════════════════════════════════════════
// Optimizer: cover one month's demand from limited supply, within a budget.
//
// Demand comes as workload classes (one per customer profile: its own model, request shape
// and weekly pattern), each sliced into load-duration bands {rate tokens/s, hours/week}.
// Sources = our positions + vendor offers, each with limited accelerators ("pools").
//  1. Classes whose model is hardest to place (largest) go first.
//  2. Within a class, bands that run the most hours go first.
//  3. For each band, price every source that can host the model per unit of throughput:
//       committed position (contract mode) -> 0 extra (already paid)
//       on-demand                          -> $/hr x the band's hours
//       reserved (contract mode)           -> $/hr x 730; only if it still beats on-demand at the
//                                             band's hours in the LOW-growth scenario (safe-commit
//                                             gate) and the prepayment cap allows it.
//     Fill cheapest-first in whole replicas, within pool, vendor-share and prepay limits.
//     Region (regionFit): a source in another region than the demand is either barred (null) or
//     allowed with a penalty p = share of that token's revenue lost (SLA credits, latency churn);
//     the merit order compares unit cost + p x revenue, so local supply wins ties.
//  4. If the month's spend exceeds the budget, drop the most expensive tokens first.
//  5. Whatever is left is unserved.
// ═════════════════════════════════════════════════════════════════════════════
export function planSupply({ month, classes, sources, tpsOf, util, sunkCost = 0, budget = Infinity,
                             prepayPct = 0, prepayCap = Infinity, provCap = null, safeCommit = true, profitableOnly = false, regionFit = null }) {
  const wk = HOURS_PER_MONTH / 168;                        // weeks per month
  const left = {}, provLeft = {};
  for (const s of sources) left[s.pool] = Math.max(left[s.pool] ?? 0, s.avail);
  if (provCap != null) for (const s of sources) provLeft[s.provider] = provCap;
  let prepayLeft = prepayCap;
  const odPrice = {};
  for (const s of sources) if (s.tier === "ondemand") odPrice[s.pool] = s.price;
  const allocs = [], unmet = {};
  for (const c of [...classes].sort((x, y) => y.sizeGB - x.sizeGB)) {
    unmet[c.key] = 0;
    // Throughput and region penalty don't change across a class's bands: look them up once.
    const tc = {}, elig = [];
    for (const s of sources) {
      if (!(s.avail > 0)) continue;
      const t = s.chip in tc ? tc[s.chip] : (tc[s.chip] = tpsOf(s.chip, c.key));
      if (!t || !(t.tps > 0)) continue;
      const pen = regionFit ? regionFit(s, c) : 0;
      if (pen != null) elig.push({ s, t, pen });
    }
    for (const band of [...c.bands].sort((x, y) => y.hours - x.hours)) {
      const hours = band.hours * wk, hoursLow = (band.hoursLow ?? band.hours) * wk;
      let rate = band.rate;
      const opts = [];
      for (const { s, t, pen } of elig) {
        const billed = s.sunk ? 0 : s.tier === "reserved" ? HOURS_PER_MONTH : hours;
        if (s.tier === "reserved" && safeCommit && odPrice[s.pool] != null && s.price * HOURS_PER_MONTH > odPrice[s.pool] * hoursLow) continue;
        const rev = c.revPerTok ?? 0;
        if (profitableOnly && c.revPerTok != null && s.price * billed / (t.tps * util * hours * 3600) > rev * (1 - pen)) continue;
        const unit = s.price * billed / (t.tps * util);
        opts.push({ s, t, billed, unit, pen, eff: unit + pen * rev * hours * 3600 });
      }
      opts.sort((x, y) => x.eff - y.eff);
      for (const { s, t, billed, unit, pen } of opts) {
        if (rate <= 1e-9) break;
        let room = left[s.pool] || 0;
        if (provCap != null && !s.sunk) room = Math.min(room, provLeft[s.provider] ?? 0);
        if (s.tier === "reserved" && prepayPct > 0) room = Math.min(room, Math.floor(prepayLeft / (s.price * HOURS_PER_MONTH * 12 * prepayPct)));
        room = Math.floor(room);   // whole accelerators (replicas are shared across a class's bands over the week)
        if (room <= 0) continue;
        const gpus = Math.min(Math.ceil(rate / (t.tps * util)), room);
        left[s.pool] -= gpus;
        if (provCap != null && !s.sunk) provLeft[s.provider] -= gpus;
        const prepay = s.tier === "reserved" ? gpus * s.price * HOURS_PER_MONTH * 12 * prepayPct : 0;
        prepayLeft -= prepay;
        const served = Math.min(rate, gpus * t.tps * util);
        rate -= gpus * t.tps * util;
        allocs.push({ ...s, cls: c.key, model: c.model, tier: s.tier, svcTier: c.tier, region: c.region, gpus, tps: t.tps, tpr: t.tpr, hours: billed, bandHours: hours,
                      cost: gpus * s.price * billed, prepay, servedRate: served, unit, tokens: served * hours * 3600,
                      cross: pen > 0 || (c.region != null && s.geo != null && s.geo !== c.region), pen, penalty: pen * (c.revPerTok ?? 0) * served * hours * 3600 });
      }
      unmet[c.key] += Math.max(0, rate) * hours * 3600;
    }
  }
  // Budget: trim the most expensive tokens (highest $ per token served) until spend fits.
  let buyCost = allocs.reduce((t, x) => t + x.cost, 0), budgetCut = 0;
  if (sunkCost + buyCost > budget) {
    const rev = Object.fromEntries(classes.map(c => [c.key, c.revPerTok ?? 0]));
    // Least profitable tokens go first (cost per token minus revenue per token, highest first).
    for (const x of [...allocs].filter(q => q.cost > 0 && q.tokens > 0).sort((p, q) => (q.cost / q.tokens - rev[q.cls]) - (p.cost / p.tokens - rev[p.cls]))) {
      const over = sunkCost + buyCost - budget;
      if (over <= 0) break;
      const perGpu = x.cost / x.gpus;
      const drop = Math.min(x.gpus, Math.ceil(over / perGpu));
      const frac = drop / x.gpus, cutTok = x.tokens * frac;
      buyCost -= x.cost * frac; budgetCut += cutTok; unmet[x.cls] += cutTok;
      x.cost -= x.cost * frac; x.penalty -= x.penalty * frac; x.tokens -= cutTok; x.servedRate *= 1 - frac; x.prepay *= 1 - frac; x.gpus -= drop;
    }
  }
  const kept = allocs.filter(x => x.gpus > 0);
  const tokensMonth = classes.reduce((t, c) => t + c.avgTokDay, 0) * HOURS_PER_MONTH / 24;
  const unservedTok = Object.values(unmet).reduce((x, y) => x + y, 0);
  const total = sunkCost + buyCost;
  const penalty = kept.reduce((t, x) => t + x.penalty, 0);
  const revenue = classes.reduce((t, c) => t + (c.revPerTok ?? 0) * Math.max(0, c.avgTokDay * HOURS_PER_MONTH / 24 - unmet[c.key]), 0) - penalty;
  return { month, allocs: kept, sunkCost, buyCost, total, budgetCut, unmet, unservedTok, revenue, penalty, margin: revenue - total,
           unservedTokDay: unservedTok / (HOURS_PER_MONTH / 24), servedShare: tokensMonth ? 1 - unservedTok / tokensMonth : 1,
           gpus: kept.reduce((t, x) => t + x.gpus, 0), prepay: kept.reduce((t, x) => t + x.prepay, 0),
           perM: tokensMonth > unservedTok ? total / (tokensMonth - unservedTok) * 1e6 : null };
}

// ═════════════════════════════════════════════════════════════════════════════
// Throughput vs per-user speed. Bigger batches raise tokens/sec per accelerator but
// slow every user down; wider tensor parallelism speeds users up. Each point is one
// (TP, batch) configuration; perUser = generation speed one user sees (tokens/s),
// perAccel = output tokens/s per accelerator including prompt processing.
// decodeOnly = no prompt work on this chip (used for prefill/decode disaggregation).
// ═════════════════════════════════════════════════════════════════════════════
export const BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
// Parallel widths. Dense models stay inside one 8-accelerator node (tensor parallel). MoE models can
// also spread experts across nodes (wide expert parallelism, 16–64 accelerators): each accelerator
// holds and reads only its share of the experts, and the replica runs a much larger batch.
export const WIDTHS_DENSE = [1, 2, 4, 8], WIDTHS_MOE = [1, 2, 4, 8, 16, 32, 64];
export const CROSS_NODE_EFF = 0.85;          // all-to-all communication overhead beyond one node
export const batchesFor = tp => (tp > 8 ? [...BATCHES, 1024, 2048, 4096] : BATCHES);
export function frontierPoint(spec, shape, tp, batch, eta, decodeOnly = false) {
  const freeGB = spec.memory_gb * tp * 0.9 - shape.weightsGB;
  if (freeGB < batch * shape.kvFullGB) return null;
  const flops = spec.eight_bit_tflops * 1e12 * tp;
  const weightRead = moeRead(shape, batch);
  const stepMem = (weightRead + batch * shape.kvAvgGB) / (spec.mem_bw_tbs * 1000 * tp);
  const stepCmp = batch * shape.decodeFlops / flops;
  const step = Math.max(stepMem, stepCmp);
  const prefill = decodeOnly ? 0 : shape.prefillFlopsPerOut / flops;
  const e = tp > 8 ? eta * CROSS_NODE_EFF : eta;
  const replica = e / (step / batch + prefill);
  return { tp, batch, perUser: e / step, perAccel: replica / tp, bound: stepMem > stepCmp ? "memory" : "compute" };
}
export function frontier(spec, shape, eta, decodeOnly = false) {
  const pts = [];
  for (const tp of (shape.moe ? WIDTHS_MOE : WIDTHS_DENSE)) for (const b of batchesFor(tp)) { const x = frontierPoint(spec, shape, tp, b, eta, decodeOnly); if (x) pts.push(x); }
  // Keep the efficient set: no other point is both faster per user and higher per accelerator.
  pts.sort((a, b) => b.perUser - a.perUser);
  const out = []; let best = -1;
  for (const x of pts) if (x.perAccel > best) { out.push(x); best = x.perAccel; }
  return out;
}
// Highest tokens/sec per accelerator that still gives every user at least `minSpeed` tokens/s.
export function tpsAtSpeed(spec, shape, eta, minSpeed, decodeOnly = false) {
  let best = null;
  for (const x of frontier(spec, shape, eta, decodeOnly)) if (x.perUser >= minSpeed && (!best || x.perAccel > best.perAccel)) best = x;
  return best && { tps: best.perAccel, tpr: best.tp, batch: best.batch, perUser: best.perUser, bound: best.bound };
}
// Prompt processing only: seconds of one accelerator per output token (compute-bound), if the model fits.
export function prefillSecPerOut(spec, shape, eta) {
  const fits = (shape.moe ? WIDTHS_MOE : WIDTHS_DENSE).some(tp => spec.memory_gb * tp * 0.9 - shape.weightsGB >= shape.kvFullGB);
  return fits ? shape.prefillFlopsPerOut / (spec.eight_bit_tflops * 1e12 * eta) : null;
}

// ═════════════════════════════════════════════════════════════════════════════
// Monte Carlo: correlated demand and price paths (monthly), as multipliers on the base plan.
// ═════════════════════════════════════════════════════════════════════════════
export function rng(seed) {                      // mulberry32: small, fast, reproducible
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export function gauss(r) { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
// Demand multiplier D_m and price multiplier P_m follow correlated log random walks with drift.
export function simulatePaths({ n = 400, months = 12, demandVol, priceVol, priceDrift = 0, corr = 0, seed = 7 }) {
  const r = rng(seed), out = [];
  for (let i = 0; i < n; i++) {
    let d = 0, p = 0; const D = [], P = [];
    for (let m = 0; m < months; m++) {
      const z1 = gauss(r), z2 = corr * z1 + Math.sqrt(1 - corr * corr) * gauss(r);
      d += demandVol * z1 - demandVol * demandVol / 2;
      p += priceDrift + priceVol * z2 - priceVol * priceVol / 2;
      D.push(Math.exp(d)); P.push(Math.exp(p));
    }
    out.push({ D, P });
  }
  return out;
}
// One path's total cost when a share h of the base GPU-hours is locked in at forward price F
// (relative to today = 1). Unused locked hours are resold at spot × recovery.
export function hedgedCost(base, path, h, F, recovery) {
  let t = 0;
  base.forEach((b, m) => { const D = path.D[m], P = path.P[m];
    t += b * (h * F + Math.max(D - h, 0) * P - Math.max(h - D, 0) * P * recovery); });
  return t;
}
export function distStats(xs) {
  const a = [...xs].sort((x, y) => x - y), n = a.length, q = f => a[Math.min(n - 1, Math.max(0, Math.round(f * (n - 1))))];
  const tail = a.slice(Math.floor(0.95 * n));
  return { mean: a.reduce((x, y) => x + y, 0) / n, p5: q(0.05), p50: q(0.5), p95: q(0.95), cvar95: tail.reduce((x, y) => x + y, 0) / tail.length };
}

// ═════════════════════════════════════════════════════════════════════════════
// Backtest policies on a daily cost grid ({date, costs: chip → $/1M}).
// ═════════════════════════════════════════════════════════════════════════════
// Forecast-driven: project each chip's cost `ahead` days out from its trend over the last `look`
// days; move when the projected saving on the held chip beats the threshold.
export function rebalanceForecast(grid, dailyTokens, baseline, thresholdPct, switchCost, look = 7, ahead = 7) {
  const mTok = dailyTokens / 1e6; let held = baseline, cum = 0;
  return grid.map(({ date, costs }, i) => {
    const prev = grid[Math.max(0, i - look)].costs;
    const proj = Object.fromEntries(Object.entries(costs).map(([c, v]) => [c, prev[c] ? v * Math.pow(v / prev[c], ahead / Math.max(1, Math.min(look, i))) : v]));
    const best = cheapest(proj);
    let switched = false;
    if (best !== held && proj[held] != null && (proj[held] - proj[best]) / proj[held] * 100 > thresholdPct) { held = best; switched = true; }
    const daily = costs[held] * mTok + (switched ? switchCost : 0), base = costs[baseline] * mTok;
    cum += base - daily;
    return { date, held, switched, daily, base, cum };
  });
}
// Hindsight: always on the cheapest chip, no switching cost. A lower bound no real policy can beat.
export function oracle(grid, dailyTokens, baseline) {
  const mTok = dailyTokens / 1e6; let cum = 0;
  return grid.map(({ date, costs }) => { const held = cheapest(costs), daily = costs[held] * mTok, base = costs[baseline] * mTok; cum += base - daily; return { date, held, switched: false, daily, base, cum }; });
}

// Weight bytes read per decode step. Dense: all weights. MoE: each request touches the active
// share of experts; across a batch the expected share of distinct experts read is
// 1 − (1 − active/total)^B — equal to the active weights at B = 1, approaching all experts as B grows.
export function moeRead(shape, batch) {
  if (!shape.moe) return shape.weightsGB;
  const f = shape.activeGB / shape.weightsGB;
  return shape.weightsGB * (1 - Math.pow(1 - f, batch));
}
