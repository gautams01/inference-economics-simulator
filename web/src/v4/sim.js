// ═════════════════════════════════════════════════════════════════════════════
// INFERENCE ECONOMICS SIMULATOR v4 — one month, hour by hour.
//
//   buildDemand()  → hourly output tokens/s for every workload stream
//                    (use case × region × LLM × speed tier), with real weekdays,
//                    time zones, holidays, growth, autocorrelated noise and spikes.
//   buildSupply()  → hourly accelerators available in every supply pool
//                    (our fleet positions + on-demand offers per provider and region),
//                    with node failures, maintenance, deliveries and market stockouts.
//   simulate()     → each hour, match demand to supply at least cost (regret-ordered
//                    placement, see MATCHING), defer Economy work into idle capacity.
//
// Throughput comes from the same calibrated roofline as v1 (engine.js). Prices are the
// real on-demand snapshot from data.json; demand, availability and events are SAMPLE.
// ═════════════════════════════════════════════════════════════════════════════
import DATA from "../data.json";
import * as E from "../engine.js";
import { CATALOG, MODELS, SAMPLE_FLEET, SAMPLE_PROFILES, REF_RATES, sampleAvailability, ASIC_OFFERS, DEFAULT_PORTS, PRICE_CARD, MODEL_PRICE_MULT, PROVIDER_REGIONS } from "../chips.js";

// ── Calendar: a generic 30-day month, hourly, UTC. Day 1 is a Monday; only weekdays and hours matter. ──
export const START = Date.UTC(2026, 10, 30);          // any Monday 00:00 UTC
export const DAYS = 30, HOURS = DAYS * 24;
// Regions (cloud-style) inside three geographies. Demand and supply are split across regions with
// SAMPLE shares; each region runs on its own clock (standard time in December).
export const GEOS = ["US", "EU", "APAC"];
export const REGION_INFO = {
  "US-East": { geo: "US", tz: -5, where: "Virginia / New York" }, "US-Central": { geo: "US", tz: -6, where: "Texas / Iowa" }, "US-West": { geo: "US", tz: -8, where: "Oregon / California" },
  "EU-West": { geo: "EU", tz: 0, where: "Ireland / London" }, "EU-Central": { geo: "EU", tz: 1, where: "Frankfurt / Finland" },
  "APAC-NE": { geo: "APAC", tz: 9, where: "Tokyo / Seoul" }, "APAC-SE": { geo: "APAC", tz: 8, where: "Singapore" },
};
export const REGIONS = Object.keys(REGION_INFO);
export const REGION_TZ = Object.fromEntries(REGIONS.map(r => [r, REGION_INFO[r].tz]));
export const geoOf = r => REGION_INFO[r]?.geo ?? r;
const DEMAND_SPLIT = { US: { "US-East": 45, "US-Central": 20, "US-West": 35 }, EU: { "EU-West": 45, "EU-Central": 55 }, APAC: { "APAC-NE": 55, "APAC-SE": 45 } };
const SUPPLY_SPLIT = { US: { "US-East": 40, "US-Central": 30, "US-West": 30 }, EU: { "EU-West": 50, "EU-Central": 50 }, APAC: { "APAC-NE": 50, "APAC-SE": 50 } };
const FLEET_REGION = site => (REGION_INFO[site] ? site : site === "EU" ? "EU-Central" : site === "APAC" ? "APAC-SE" : "US-East");
const at = (t, tz = 0) => new Date(START + (t + tz) * 3600e3);
export const localHour = (t, region) => at(t, REGION_TZ[region]).getUTCHours();
export const isWeekend = (t, tz = 0) => { const d = at(t, tz).getUTCDay(); return d === 0 || d === 6; };
export const dayOf = (t, tz = 0) => Math.floor((t + tz) / 24) + 1;   // local day number, 1…30
// Year-end holiday week by local day number: [business use cases, consumer use cases].
export const HOLIDAYS = { 24: [0.6, 1.1], 25: [0.3, 1.25], 26: [0.65, 1.15], 28: [0.8, 1.05], 29: [0.8, 1.05], 30: [0.55, 1.15] };
const BUSINESS = p => !["consumer", "batch"].includes(p.key);

// ── Throughput calibration (same as v1): dense η on H100 + Llama 3.3 70B, MoE η on H200 + GPT-OSS 120B ──
const CFG = DATA.config;
const ETA = E.calibrateEta(CATALOG.H100_SXM, E.workloadShape(E.LLAMA70B, CFG.model.input_len, CFG.model.output_len), CFG.chips.H100_SXM.gpus_per_replica, DATA.throughput_used.H100_SXM);
const MOE_REF = DATA.throughput.find(r => r.value && r.chip === "H200" && r.model === MODELS.gptoss_120b.pubName && +r.input_len === 1000 && +r.output_len === 1000);
const ETA_MOE = MOE_REF ? MOE_REF.value / E.pickTp(CATALOG.H200, E.workloadShape(MODELS.gptoss_120b, 1000, 1000)).perAccel : ETA;
export const ETA_OF = m => (MODELS[m].moe ? ETA_MOE : ETA);
export { ETA, ETA_MOE };

// ── On-demand offers: real provider list prices, scaled so each chip's neocloud median matches the transacted rate ──
const median = a => { const b = [...a].sort((x, y) => x - y), n = b.length; return n ? (n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2) : null; };
const RAW = (DATA.offers || []).filter(o => CATALOG[o.chip]).map(o => ({ ...o, listPrice: +o.usd_per_gpu_hour, listings: +o.listings }));
const SCALE = c => { const m = median(RAW.filter(o => o.chip === c && o.segment === "neocloud").map(o => o.listPrice)); return REF_RATES[c] && m ? REF_RATES[c].od / m : 1; };
export const OFFERS = [
  ...RAW.map(o => ({ id: `${o.provider}|${o.chip}`, provider: o.provider, segment: o.segment, chip: o.chip, price: o.listPrice * SCALE(o.chip), base: sampleAvailability(o) })),
  ...ASIC_OFFERS.map(o => ({ id: `${o.provider}|${o.chip}`, provider: o.provider, segment: o.segment, chip: o.chip, price: o.usd_per_gpu_hour, base: o.avail })),
];
export const PRICE_DATE = RAW[0]?.date;
const footprint = prov => { const f = PROVIDER_REGIONS[prov] || { US: 100 }, s = Object.values(f).reduce((x, y) => x + y, 0) || 1; return Object.entries(f).map(([g, v]) => [g, v / s]); };

// SAMPLE fleet events within the month.
export const FLEET_ADDS = [
  { id: "b200-crusoe-2", chip: "B200", provider: "Crusoe", site: "US-Central", qty: 64, costHr: 4.70, contract: "Reserved 2-yr (new)", startH: 14 * 24 + 6, endsMonth: 24 },
];
export const MAINTENANCE = [
  { pool: "fleet:h200-nebius", qty: 128, startH: 11 * 24 + 1, hours: 8, label: "Planned maintenance — H200 Nebius EU (128)" },
];

// SAMPLE cluster layout of each reserved position: networked blocks (InfiniBand / NVLink domains) that a single
// replica can span. "nodes" = standalone servers with no fast network between them. On-demand offers are rented as
// standalone nodes. A replica must fit inside one cluster (or one node).
export const FLEET_CLUSTERS = {
  "h100-cw": [256, 128], "h100-lambda": [64, 64], "h200-nebius": [128, 64, 64], "b200-crusoe": [128], "a100-lambda": [128, 128, 64, 64],
  "l40s-crusoe": "nodes", "mi300x-crusoe": [64, 64], "mi325x-vultr": [32, 32], "gaudi3-intel": [32], "tpu-gcp": [128, 128],
  "trn2-aws": [64, 64], "positron-oci": [32, 32], "b200-crusoe-2": [64],
};
export const NODE_SIZE = c => (c === "TRN2" || c === "TRN3" ? 16 : 8);
const clusterSizes = (f, qty) => { const node = NODE_SIZE(f.chip), spec = f.clusterSpec ?? FLEET_CLUSTERS[f.id];
  if (spec === "nodes" || !spec) return Array(Math.floor(qty / node)).fill(node);
  const tot = spec.reduce((a, b) => a + b, 0); return spec.map(x => Math.floor(x * qty / tot / node) * node).filter(x => x > 0); };

// Small helpers
const poisson = (r, lam) => { let k = 0, p = 1; const L = Math.exp(-lam); do { k++; p *= r(); } while (p > L); return k - 1; };
const ar1 = (r, n, sigma, rho) => { const out = new Float64Array(n); let x = E.gauss(r) * sigma; for (let t = 0; t < n; t++) { x = rho * x + Math.sqrt(1 - rho * rho) * sigma * E.gauss(r); out[t] = x; } return out; };
const sumRate = s => { if (s._w == null) { let w = 0; for (let t = 0; t < HOURS; t++) w += s.rate[t]; s._w = w; } return s._w; };
const round8 = v => Math.max(0, Math.round(v / 8) * 8);

// Token prices, $ per 1M, by LLM and speed tier: { model: { tier: { in, out } } }. Default = the speed-tier price
// card × each LLM's price multiplier. Cached input is billed at the tier's cached/input ratio.
export const DEFAULT_PRICES = Object.fromEntries(Object.keys(MODEL_PRICE_MULT).map(m => [m, Object.fromEntries(Object.entries(PRICE_CARD).map(([t, c]) =>
  [t, { in: +(MODEL_PRICE_MULT[m] * c.input).toFixed(3), out: +(MODEL_PRICE_MULT[m] * c.output).toFixed(3) }]))]));
export const CACHED_RATIO = Object.fromEntries(Object.entries(PRICE_CARD).map(([t, c]) => [t, c.cached / c.input]));
// Revenue per million output tokens (input and cached input folded in by the request shape).
export const revPerM = (model, tier, isl, osl, cacheHit, prices = DEFAULT_PRICES) => {
  const pr = prices[model]?.[tier] ?? DEFAULT_PRICES[model][tier];
  return pr.out + (isl / osl) * pr.in * (cacheHit * CACHED_RATIO[tier] + (1 - cacheHit));
};

// ═════════════════════════════════════════════════════════════════════════════
// DEMAND
// rate(t) = base × weekly shape(local weekday, local hour) × holiday(local day)
//          × growth(t) × exp(AR(1) noise) × spike(t)
// Batch document processing arrives as discrete jobs instead of a smooth curve.
// ═════════════════════════════════════════════════════════════════════════════
// growth: overall demand growth, % per month. Each use case grows in proportion to its sample growth rate
// (agents and coding fastest, consumer and batch slowest), scaled so the average use case grows at this rate.
const MEAN_GROWTH = SAMPLE_PROFILES.reduce((a, p) => a + p.growthPct, 0) / SAMPLE_PROFILES.length;
export function buildDemand({ seed = 7, scale = 1, noise = 1, spikes = true, holidays = true, growth = 20, prices = DEFAULT_PRICES } = {}) {
  const r = E.rng(seed * 7919 + 11);
  const streams = [], events = [];
  for (const p of SAMPLE_PROFILES) {
    const shape = E.weekShape(p), biz = BUSINESS(p);
    for (const reg of p.regions) {
      // Spikes: ~1 per week per use case and region (launches, viral moments, big customer backfills).
      const spike = new Float64Array(HOURS).fill(1);
      if (spikes && p.key !== "batch") for (let s = poisson(r, DAYS / 7 * 1.0); s > 0; s--) {
        const t0 = Math.floor(r() * HOURS), dur = 2 + Math.floor(r() * 7), mag = 1.3 + r() * 0.9;
        for (let k = 0; k < dur && t0 + k < HOURS; k++) spike[t0 + k] *= 1 + (mag - 1) * Math.sin(Math.PI * (k + 0.5) / dur);
        events.push({ t: t0, hours: dur, kind: "spike", label: `${p.label} · ${reg.region}: demand spike ×${mag.toFixed(1)}` });
      }
      for (const [region, rs] of Object.entries(DEMAND_SPLIT[reg.region])) {
      const tz = REGION_TZ[region];
      const nz = ar1(r, HOURS, p.noise * 2 * noise, 0.9);
      // Batch jobs: Poisson arrivals (~4 a day, mostly local evening/night), lognormal sizes, same daily mean.
      let jobs = null;
      if (p.key === "batch") {
        jobs = new Float64Array(HOURS);
        for (let t = 0; t < HOURS; t++) { const h = localHour(t, region), w = h >= 18 || h < 6 ? 0.28 : 0.08; for (let n = poisson(r, w); n > 0; n--) jobs[t] += Math.exp(0.6 * E.gauss(r) - 0.18); }
        const m = jobs.reduce((a, b) => a + b, 0) / HOURS; for (let t = 0; t < HOURS; t++) jobs[t] /= m || 1;
      }
      for (const w of reg.workloads) for (const [tier, tsh] of Object.entries(p.tiers)) {
        if (!tsh) continue;
        const base = p.customers * p.perCustomerM * 1e6 * reg.share / 100 * rs / 100 * w.share / 100 * tsh / 100 / 86400 * scale;
        const rate = new Float64Array(HOURS);
        for (let t = 0; t < HOURS; t++) {
          const d = at(t, tz), dow = (d.getUTCDay() + 6) % 7, hd = HOLIDAYS[dayOf(t, tz)], hol = holidays && hd ? hd[biz ? 0 : 1] : 1;
          const g = Math.pow(1 + growth / 100 * p.growthPct / MEAN_GROWTH, t / HOURS);
          rate[t] = base * (jobs ? jobs[t] : shape[dow * 24 + d.getUTCHours()]) * (p.key === "batch" ? 1 : hol) * g * Math.exp(nz[t] - (p.noise * 2 * noise) ** 2 / 2) * spike[t];
        }
        const cacheHit = w.cacheHit ?? 0;
        streams.push({ key: `${p.key}|${region}|${w.model}|${tier}`, profile: p.key, profileLabel: p.label, region, geo: reg.region, model: w.model, tier,
          isl: w.isl, osl: w.osl, cacheHit, burst: w.burst ?? 1, revPerM: revPerM(w.model, tier, w.isl, w.osl, cacheHit, prices), rate });
      }
      }
    }
  }
  if (holidays) for (const [d, f] of Object.entries(HOLIDAYS)) if (f[0] <= 0.6) events.push({ t: (+d - 1) * 24, hours: 24, kind: "holiday", label: `Holiday (day ${d}): business demand ×${f[0]}, consumer ×${f[1]}` });
  return { streams, events: events.sort((a, b) => a.t - b.t) };
}

// ═════════════════════════════════════════════════════════════════════════════
// SUPPLY
// Fleet: contracted accelerators minus failed nodes (8 per node, ~0.15 failures per node
// per month, 4–24 h to repair) and planned maintenance; one delivery mid-month.
// Market: each offer's sample availability, split over the provider's regions, then hour by
// hour: other tenants take capacity in local business hours, AR(1) drift, and stockouts.
// ═════════════════════════════════════════════════════════════════════════════
// mode: "both" = reserved fleet + on-demand market; "reserved" = fleet only; "ondemand" = no contracts —
// the fleet positions become on-demand capacity at the same providers, billed only for hours used.
export const odRateOf = f => f.odFallback ?? REF_RATES[f.chip]?.od ?? f.costHr;
// capital (optional): the reserved fleet is prepaid for the month out of starting capital. If capital is short,
// every reserved position is cut by the same share (whole 8-accelerator nodes).
export const reservedCommit = fleet => fleet.reduce((a, f) => a + (f.active === false ? 0 : f.qty * f.costHr * (HOURS - f.startH)), 0);
// month: which month is simulated (0 = now). Reserved positions whose contract has ended by then are gone, and
// mid-month deliveries of month 0 are already in place. extra: planned commitments added as reserved positions.
export function buildSupply({ seed = 7, tight = 1, outages = true, stockouts = true, deliveries = true, mode = "both", capital = null, month = 0, extra = [] } = {}) {
  const r = E.rng(seed * 104729 + 3);
  const pools = [], events = [];
  let fleet = [...SAMPLE_FLEET.map(f => ({ ...f, startH: 0 })), ...(deliveries ? FLEET_ADDS.map(f => ({ ...f, region: f.site, startH: month > 0 ? 0 : f.startH })) : [])]
    .map(f => ({ ...f, active: (f.endsMonth ?? 99) >= month })).concat(extra.map(f => ({ ...f, startH: 0, active: month >= (f.startMonth ?? 0) })));
  const fullCommit = mode === "ondemand" ? 0 : reservedCommit(fleet);
  if (capital != null && mode !== "ondemand" && capital < fullCommit) { const k = capital / fullCommit; fleet = fleet.map(f => ({ ...f, qty: Math.floor(f.qty * k / 8) * 8 })); }
  fleet = fleet.map(f => { const clusters = clusterSizes(f, f.qty); return { ...f, clusters, qty: clusters.reduce((a, b) => a + b, 0) }; });
  const commit = mode === "ondemand" ? 0 : reservedCommit(fleet);
  for (const f of fleet) {
    const id = `fleet:${f.id}`, owned = new Int32Array(HOURS), qty = new Int32Array(HOURS), down = new Int32Array(HOURS);
    if (f.active !== false) for (let t = f.startH; t < HOURS; t++) owned[t] = f.qty;
    if (outages && f.active !== false) for (let t = f.startH; t < HOURS; t++) for (let n = poisson(r, f.qty / 8 * 0.15 / HOURS); n > 0; n--) {
      const dur = 4 + Math.floor(r() * 21); for (let k = 0; k < dur && t + k < HOURS; k++) down[t + k] += 8;
      events.push({ t, hours: dur, kind: "outage", pool: id, label: `Node failure — ${CATALOG[f.chip].short} ${f.provider} (8 down, ${dur} h)` });
    }
    for (const m of MAINTENANCE) if (m.pool === id && outages && f.active !== false) { for (let k = 0; k < m.hours; k++) down[m.startH + k] += m.qty; events.push({ t: m.startH, hours: m.hours, kind: "maint", pool: id, label: m.label }); }
    for (let t = 0; t < HOURS; t++) qty[t] = Math.max(0, owned[t] - down[t]);
    if (f.startH > 0 && f.active !== false) events.push({ t: f.startH, hours: 1, kind: "delivery", pool: id, label: `Delivery — ${f.qty} ${CATALOG[f.chip].short} online at ${f.provider} ${f.site}` });
    const cl = { clusters: f.clusters, node: NODE_SIZE(f.chip) };
    if (mode === "ondemand") pools.push({ id, kind: "market", chip: f.chip, provider: f.provider, segment: "our account", region: FLEET_REGION(f.region), geo: geoOf(FLEET_REGION(f.region)), site: f.region, price: odRateOf(f), owned, qty, ...cl });
    else pools.push({ id, kind: "fleet", chip: f.chip, provider: f.provider, region: FLEET_REGION(f.region), geo: geoOf(FLEET_REGION(f.region)), site: f.region, price: f.costHr, contract: f.contract, ends: f.endsMonth ?? 99, owned, qty, ...cl });
  }
  if (mode !== "reserved") for (const o of OFFERS) for (const [geo, w] of footprint(o.provider)) for (const [region, rs] of Object.entries(SUPPLY_SPLIT[geo])) {
    const base = o.base * w * rs / 100; if (base < 4) continue;
    const id = `mkt:${o.id}@${region}`, qty = new Int32Array(HOURS), nz = ar1(r, HOURS, 0.25, 0.97);
    let out = 0;
    for (let t = 0; t < HOURS; t++) {
      if (stockouts && out <= 0 && r() < 1 / (21 * 24)) { out = 6 + Math.floor(r() * 43); events.push({ t, hours: out, kind: "stockout", pool: id, label: `Stockout — ${CATALOG[o.chip].short} at ${o.provider} ${region} (${out} h)` }); }
      const h = localHour(t, region), busy = !isWeekend(t, REGION_TZ[region]) && h >= 9 && h < 19 ? 0.3 : 0;
      const hol = dayOf(t, REGION_TZ[region]) >= 24 ? 1.2 : 1;
      qty[t] = out > 0 ? 0 : round8(base * tight * (1 - busy) * hol * Math.exp(nz[t]));
      out--;
    }
    pools.push({ id, kind: "market", chip: o.chip, provider: o.provider, segment: o.segment, region, geo, site: region, price: o.price, qty, clusters: null, node: NODE_SIZE(o.chip) });
  }
  return { pools, events: events.sort((a, b) => a.t - b.t), commit, fullCommit, cash0: capital == null ? null : capital - commit };
}

// ═════════════════════════════════════════════════════════════════════════════
// MATCHING
// A (stream, pool) pair can serve when the LLM is compiled for the chip, the chip reaches the
// tier's per-user speed with a replica that fits in the pool, and the region rule allows it.
// Capacity per accelerator = best tokens/s at that speed ÷ burst headroom.
// Ranking cost per 1M output tokens = $/hr ÷ (tokens/s × 3,600) × 10⁶ + cross-region penalty
// × the token's revenue. Fleet pools are ranked at their contract rate (what an hour of that
// accelerator is worth), so scarce fleet goes to the work it serves most efficiently.
// Each hour:
//   1. Place: interactive demand (Fast, Standard, and Economy work at its deadline) by regret.
//      Every unplaced stream prices its cheapest and second-cheapest pool with room; the stream
//      that would lose most by waiting (largest gap) is placed first, in whole replicas, on its
//      cheapest pool. Repeat until all is placed or nothing fits. (Vogel's approximation for
//      transportation problems; the "greedy" baseline places by fixed tier order instead.)
//   2. Backfill: rented replicas are moved onto idle fleet that can serve the same work —
//      fleet is already paid for, so every move is pure saving (most expensive rentals first).
//   3. Defer: Economy work that can still wait fills leftover fleet only, oldest first; the
//      rest stays queued until its deadline (then it is placed in step 1, or lost).
//   4. Idle fleet: with "serve only at a profit" on, steps 1–3 skip pairs whose full cost
//      exceeds the token's price. Fleet still idle after that takes such work anyway — it is
//      already paid for, so any revenue beats leaving it idle.
// ═════════════════════════════════════════════════════════════════════════════
const TPS = new Map(), FRONT = new Map();
// Efficient interactivity × throughput points for replicas of at most maxTp accelerators, slowest first. The set is
// formed after dropping wider replicas: a narrow replica's large-batch point can be dominated by a 64-wide one and
// still be the best a standalone node can do.
export function frontierUpTo(chip, s, maxTp = 64) {
  const k = `${chip}|${s.model}|${s.isl}|${s.osl}|${s.cacheHit}|${maxTp}`;
  if (!FRONT.has(k)) {
    const spec = CATALOG[chip], shape = E.workloadShape(MODELS[s.model], s.isl, s.osl, s.cacheHit), eta = ETA_OF(s.model), pts = [];
    for (const tp of (shape.moe ? E.WIDTHS_MOE : E.WIDTHS_DENSE)) if (tp <= maxTp) for (const b of E.batchesFor(tp)) { const x = E.frontierPoint(spec, shape, tp, b, eta); if (x) pts.push(x); }
    pts.sort((a, b) => b.perUser - a.perUser);
    const out = []; let best = -1; for (const x of pts) if (x.perAccel > best) { out.push(x); best = x.perAccel; }
    FRONT.set(k, out.reverse());
  }
  return FRONT.get(k);
}
// Best tokens/s per accelerator at the tier's per-user speed, using replicas of at most maxTp accelerators.
export function tpsAt(chip, s, maxTp = 64) {
  const k = `${chip}|${s.model}|${s.isl}|${s.osl}|${s.cacheHit}|${s.tier}|${maxTp}`;
  if (!TPS.has(k)) {
    const speed = PRICE_CARD[s.tier].speed;
    let best = null; const byW = {};
    for (const x of frontierUpTo(chip, s, maxTp)) {
      if (x.perUser < speed) continue;
      if (!best || x.perAccel > best.perAccel) best = x;
      if (!byW[x.tp] || x.perAccel > byW[x.tp].perAccel) byW[x.tp] = x;
    }
    // Replica options, narrowest first, each faster per accelerator than any narrower one.
    const opts = []; for (const w of Object.keys(byW).map(Number).sort((a, b) => a - b)) if (!opts.length || byW[w].perAccel > opts[opts.length - 1].tps) opts.push({ tp: w, tps: byW[w].perAccel });
    TPS.set(k, best && { tps: best.perAccel, tpr: best.tp, batch: best.batch, perUser: best.perUser, opts });
  }
  return TPS.get(k);
}
const compiled = (m, c) => (DEFAULT_PORTS[m] || []).includes(c);
// Interactivity × throughput for one accelerator and request shape: the efficient points the matcher chooses from
// (tokens/s per user vs tokens/s per accelerator, over batch sizes and replica widths), slowest first, and the point
// it runs a tier at on replicas of width w — the most per accelerator that still meets the tier's speed. The curve is
// for replicas of up to maxTp accelerators; a point on narrower replicas can sit below it.
export function opCurve(chip, s, w, maxTp = 64) {
  const pts = frontierUpTo(chip, s, maxTp);
  const speed = PRICE_CARD[s.tier].speed; let op = null;
  for (const x of frontierUpTo(chip, s, w)) if (x.tp === w && x.perUser >= speed && (!op || x.perAccel > op.perAccel)) op = x;
  return { pts, op };
}
// One replica size's interactivity × throughput curve: batch sizes on replicas of exactly w accelerators, slowest
// first (tokens/s per accelerator falls as tokens/s per user rises).
export function widthCurve(chip, s, w) {
  const k = `w|${chip}|${s.model}|${s.isl}|${s.osl}|${s.cacheHit}|${w}`;
  if (!FRONT.has(k)) {
    const spec = CATALOG[chip], shape = E.workloadShape(MODELS[s.model], s.isl, s.osl, s.cacheHit), eta = ETA_OF(s.model), pts = [];
    for (const b of E.batchesFor(w)) { const x = E.frontierPoint(spec, shape, w, b, eta); if (x) pts.push(x); }
    FRONT.set(k, pts.sort((a, b) => a.perUser - b.perUser));
  }
  return FRONT.get(k);
}
// Speed per user of a replica averaging y tokens/s per accelerator: it runs the batch that makes that much (a part-full
// replica runs a smaller batch, so each user is faster). Interpolated in log speed; at or below batch 1, batch 1's speed.
export function speedAt(curve, y) {
  if (!curve || !curve.length) return null;
  if (y >= curve[0].perAccel) return curve[0].perUser;
  for (let i = 1; i < curve.length; i++) if (curve[i].perAccel <= y) { const a = curve[i - 1], b = curve[i], f = (a.perAccel - y) / (a.perAccel - b.perAccel);
    return Math.exp(Math.log(a.perUser) + f * (Math.log(b.perUser) - Math.log(a.perUser))); }
  return curve[curve.length - 1].perUser;
}
// Largest replica a pool can host most of the month: power of two ≤ its median availability.
// Widest replica a pool can host: its largest networked cluster, or one node for standalone servers.
export const poolMaxTp = p => { const m = p.clusters && p.clusters.length ? Math.max(...p.clusters) : p.node; let w = 1; while (w * 2 <= Math.min(64, m)) w *= 2; return w; };
// Free capacity for one hour, tracked per cluster: fit(p, width) = accelerators usable by replicas of that width;
// take() places replicas best-fit (smallest cluster that holds one) and records where; put() returns them.
function capacity(pools, t, mktScale) {
  const P = pools.length, avail = new Int32Array(P), cfree = new Array(P).fill(null);
  for (let p = 0; p < P; p++) {
    const pl = pools[p];
    avail[p] = pl.kind === "fleet" ? pl.qty[t] : Math.floor(pl.qty[t] * mktScale);
    if (pl.clusters) {                                         // spread failed / maintenance nodes over clusters, largest first
      const c = (pl.owned ? pl.owned[t] : avail[p]) > 0 ? pl.clusters.slice() : pl.clusters.map(() => 0);
      let down = c.reduce((a, b) => a + b, 0) - avail[p];
      while (down > 0) { let k = 0; for (let i = 1; i < c.length; i++) if (c[i] > c[k]) k = i; const m = Math.min(pl.node, down, c[k]); if (m <= 0) break; c[k] -= m; down -= m; }
      cfree[p] = c;
    }
  }
  return {
    avail,
    fit(p, tp) { const c = cfree[p]; if (!c) return tp <= pools[p].node ? Math.floor(avail[p] / tp) * tp : 0; let s = 0; for (const x of c) s += Math.floor(x / tp) * tp; return s; },
    take(p, acc, tp) { avail[p] -= acc; const c = cfree[p]; if (!c) return null; const cl = [];
      for (let r = Math.round(acc / tp); r > 0; r--) { let bk = -1; for (let k = 0; k < c.length; k++) if (c[k] >= tp && (bk < 0 || c[k] < c[bk])) bk = k; if (bk < 0) break; c[bk] -= tp;
        const last = cl[cl.length - 1]; if (last && last[0] === bk) last[1] += tp; else cl.push([bk, tp]); }
      return cl; },
    put(p, a, n) { avail[p] += n; const c = cfree[p]; if (!c || !a.cl) return;
      while (n > 0 && a.cl.length) { const last = a.cl[a.cl.length - 1], m = Math.min(n, last[1]); c[last[0]] += m; last[1] -= m; n -= m; if (!last[1]) a.cl.pop(); } },
    big(p) { const c = cfree[p]; return c ? (c.length ? Math.max(...c) : 0) : Math.min(pools[p].node, avail[p]); },
  };
}

// Returns, per stream, every pool that can serve it, cheapest first; `ok` = full cost ≤ the token's revenue.
// Region rule: same region → no penalty; another region in the same geography → regionPen; another
// geography → barred for EU work (residency) and Fast work (latency), else crossPen.
// Region rule: work may run in any region as long as the customer's commitment holds — EU work stays in the EU (data
// residency) and Fast work stays in its geography (round-trip latency). crossPen / regionPen (share of revenue) are
// optional penalties for serving away from the customer's region; 0 by default.
export function eligibility(streams, pools, { residency = true, fastLocal = true, crossPen = 0, regionPen = 0 } = {}) {
  const fit = (p, s) => p.region === s.region ? 0 : p.geo === s.geo ? regionPen / 100 : (residency && s.geo === "EU") || (fastLocal && s.tier === "fast") ? null : crossPen / 100;
  const maxTp = pools.map(poolMaxTp);
  return streams.map(s => pools.map((p, pi) => {
    if (!compiled(s.model, p.chip)) return null;
    const pen = fit(p, s); if (pen == null) return null;
    const x = tpsAt(p.chip, s, maxTp[pi]); if (!x) return null;
    const cap = x.tps / s.burst, unit = p.price / (cap * 3600) * 1e6, rank = unit + pen * s.revPerM;
    return { pi, cap, tp: x.opts[0].tp, opts: x.opts.map(o => ({ tp: o.tp, cap: o.tps / s.burst })), unit, rank, pen, perUser: x.perUser, fleet: p.kind === "fleet", ok: rank <= s.revPerM };
  }).filter(Boolean).sort((a, b) => a.rank - b.rank || b.fleet - a.fleet));
}

// Fewest accelerators that carry d tokens/s on this pair, in whole replicas of any listed width,
// limited to what the pool has free: { acc, tok, tp }. (e.tp = narrowest width, used as the "has room" test.)
function size(e, d, freeW) {
  let best = null;
  for (const o of e.opts) {
    const reps = Math.min(Math.ceil(d / (o.cap * o.tp) - 1e-9), Math.floor(freeW(o.tp) / o.tp)); if (reps <= 0) continue;
    const acc = reps * o.tp, tok = Math.min(d, acc * o.cap);
    if (!best || tok > best.tok + 1e-6 || (tok >= best.tok - 1e-6 && acc < best.acc)) best = { acc, tok, tp: o.tp, cap: o.cap };
  }
  return best;
}

// guard: never open a rented replica whose actual cost per token (a part-filled last replica costs in
// full) exceeds the token's price.
function place(cls, pairs, cap, algo, onlyFleet, out, step = 1, guard = false) {
  const n = cls.length, ptr = new Int32Array(n);
  // A rented pool is skipped when even its narrowest replica, part-filled with what is left, loses money
  // (stays true as the remaining demand shrinks, so the scan pointer can move past it).
  const loses = (e, c) => { if (!guard || e.fleet) return false; const o = e.opts[0], acc = Math.ceil(c.d / (o.cap * o.tp) - 1e-9) * o.tp;
    return e.unit * acc * o.cap / Math.min(c.d, acc * o.cap) + e.pen * c.rev > c.rev; };
  const freeAt = (e, tp) => { const f = cap.fit(e.pi, tp); return e.inc ? Math.min(f, Math.floor(e.inc.left / tp) * tp) : f; };
  const freeW = e => tp => freeAt(e, tp);
  const free = e => freeAt(e, e.tp);
  const room = (L, i, c) => { for (; i < L.length; i++) { const e = L[i]; if ((!onlyFleet || e.fleet) && free(e) >= e.tp && !(c.ban && c.ban.has(e.pi)) && !loses(e, c)) return i; } return -1; };
  // Each group's best and second-best pool are cached and recomputed only when that group or one of
  // those two pools changes.
  const b1 = new Int32Array(n).fill(-2), b2 = new Int32Array(n).fill(-2), sc = new Float64Array(n);
  const refresh = k => {
    const c = cls[k], L = pairs[c.s];
    if (c.d <= 1e-6) { b1[k] = -1; return; }
    const i1 = room(L, ptr[k], c); b1[k] = i1; if (i1 < 0) return; ptr[k] = i1;
    if (algo === "greedy") { sc[k] = -k; return; }                         // groups arrive in priority order
    const i2 = room(L, i1 + 1, c); b2[k] = i2;
    sc[k] = Math.min(i2 < 0 ? c.lost : L[i2].rank, c.lost) - L[i1].rank;
  };
  let iters = 0;
  for (;;) {
    let bk = -1, bScore = -Infinity;
    for (let k = 0; k < n; k++) {
      if (b1[k] === -2) refresh(k);
      if (b1[k] < 0) continue;
      if (sc[k] > bScore) { bScore = sc[k]; bk = k; }
      if (algo === "greedy") break;
    }
    if (bk < 0) break;
    const c = cls[bk], e = pairs[c.s][b1[bk]], z = size(e, c.d, freeW(e));
    if (guard && !e.fleet && e.unit * z.acc * z.cap / z.tok + e.pen * c.rev > c.rev) { (c.ban = c.ban || new Set()).add(e.pi); b1[bk] = -2; continue; }
    const cl = cap.take(e.pi, z.acc, z.tp); if (e.inc) e.inc.left -= z.acc; c.d -= z.tok; c.served += z.tok; iters++;
    out.push({ s: c.s, p: e.pi, acc: z.acc, tok: z.tok, tp: z.tp, cap: z.cap, pen: e.pen, e, step, kept: !!e.inc, cl });
    b1[bk] = -2;
    for (let k = 0; k < n; k++) if (b1[k] >= 0) { const L = pairs[cls[k].s]; if (L[b1[k]].pi === e.pi || (b2[k] >= 0 && L[b2[k]].pi === e.pi)) b1[k] = -2; }
  }
  return iters;
}

// Move rented work onto idle fleet that can serve it (most expensive rentals first).
function backfill(alloc, pairs, cap, pools) {
  let moved = 0;
  const rented = alloc.filter(a => !a.e.fleet).sort((a, b) => pools[b.p].price * b.acc - pools[a.p].price * a.acc);
  for (const a of rented) for (const f of pairs[a.s]) {
    if (a.tok <= 1e-6) break;
    const freeW = tp => { const x = cap.fit(f.pi, tp); return f.inc ? Math.min(x, Math.floor(f.inc.left / tp) * tp) : x; };
    if (!f.fleet || freeW(f.tp) < f.tp || f.pen > a.pen) continue;
    const z = size(f, a.tok, freeW); if (!z) continue;
    const cl = cap.take(f.pi, z.acc, z.tp); if (f.inc) f.inc.left -= z.acc; a.tok -= z.tok; moved++;
    alloc.push({ s: a.s, p: f.pi, acc: z.acc, tok: z.tok, tp: z.tp, cap: z.cap, pen: f.pen, e: f, step: 2, kept: !!f.inc, cl });
    const keep = a.tok > 1e-6 ? Math.ceil(a.tok / (a.cap * a.tp) - 1e-9) * a.tp : 0;   // rented replicas still needed
    cap.put(a.p, a, a.acc - keep); a.acc = keep;
  }
  for (let i = alloc.length - 1; i >= 0; i--) if (alloc[i].acc <= 0) alloc.splice(i, 1);
  return moved;
}

// Serving classes: demand pooled by region × LLM × tier. One replica of an LLM in a region serves
// every use case's requests in that tier, so use cases share replicas; the class's request shape,
// burst headroom and price are the volume-weighted blend of its member streams.
export function servingClasses(streams) {
  const map = {}, out = [];
  streams.forEach((s, i) => {
    const k = `${s.region}|${s.model}|${s.tier}`;
    let c = map[k];
    if (!c) { c = map[k] = { key: k, region: s.region, geo: s.geo, model: s.model, tier: s.tier, members: [], w: 0, isl: 0, osl: 0, cacheHit: 0, burst: 0, revPerM: 0, rate: new Float64Array(HOURS) }; out.push(c); }
    let w = 0; for (let t = 0; t < HOURS; t++) { c.rate[t] += s.rate[t]; w += s.rate[t]; }
    c.members.push(i); c.w += w; c.isl += w * s.isl; c.osl += w * s.osl; c.cacheHit += w * s.cacheHit; c.burst += w * s.burst; c.revPerM += w * s.revPerM;
  });
  for (const c of out) { const w = c.w || 1; c.isl = Math.round(c.isl / w); c.osl = Math.round(c.osl / w); c.cacheHit = +(c.cacheHit / w).toFixed(2); c.burst = +(c.burst / w).toFixed(2); c.revPerM /= w; }
  return out;
}

// ═════════════════════════════════════════════════════════════════════════════
// COMMITMENT PLANNING — how much reserved capacity to sign now, and for how long (1, 3 or 5 years), by
// accelerator × region × cluster size.
//
// 1. Need: from the simulated month, accelerators needed each hour in every bucket = what the matcher ran there
//    plus demand that went unserved for lack of capacity (sized at its best profitable option). Bucket cluster
//    size = the replica width the work needs: standalone nodes, clusters of 16–32, or clusters of 64+.
// 2. Outlook: each future month repeats that hourly shape (sampled every STRIDE hours), scaled by each scenario's
//    growth. The scenarios set growth for the first 12 months; after that each one keeps growing at half its rate
//    in year 2, a quarter in year 3, and so on (straight-line 10%/mo for five years would be ×300).
//    Market prices change priceY1 % over the next 12 months and priceLater % a year after that: the on-demand
//    price a used reserved hour avoids, the revenue it earns, and its resale value all move with them. The
//    contract rate does not.
// 3. Supply: reserved contracts in place, month by month (they roll off at their end month). New commitments start
//    after the lead time and run for their term.
// 4. Newsvendor per bucket, widest clusters first (their idle capacity can also run narrower work), one cluster
//    step at a time from the bottom up:
//      value if used v = the on-demand price avoided (standalone-node work, when the market offers that chip
//                        there), else the revenue that would otherwise be lost; never more than the revenue
//      value if idle   = resale value
//      each step takes the term with the highest expected gain per contract hour (value − rate), if positive.
//      Vendors take prepayPct of the contract value at signing; prepayments must fit within cash at the end of the
//      simulated month (unused capital plus earnings). When they don't, cash gets a shadow price (lam) and each step
//      must also earn lam × its prepayment — the steps with the least gain per prepaid dollar are dropped first.
//      Lower steps are used in more hours, so they can carry longer terms; a step never takes a longer term than
//      the one below it, so the capacity under a contract is never released before the capacity above it.
// ═════════════════════════════════════════════════════════════════════════════
export const CLUSTER_CLASSES = [
  { key: "large", label: "clusters of 64+", short: "64+", step: 64 },
  { key: "mid", label: "clusters of 16–32", short: "16–32", step: 32 },
  { key: "node", label: "standalone nodes", short: "nodes", step: 8 },
];
export const DEFAULT_TERMS = [{ months: 12, disc: 20 }, { months: 36, disc: 35 }, { months: 60, disc: 45 }];
export const termLabel = m => `${m / 12}-yr`;
const STRIDE = 5;   // hours between samples of a month's hourly need (co-prime with 24, so every hour of the day is seen)
// demand multiple m months out at monthly growth r% in year 1, r/2 % in year 2, r/4 % in year 3, …
export const growthFactor = (r, m) => { let g = 1; for (let i = 1; i <= m; i++) g *= 1 + r / 100 / Math.pow(2, Math.floor((i - 1) / 12)); return g; };
// market price level m months out, relative to today
export const priceLevel = (y1, later, m) => Math.pow(1 + y1 / 100, Math.min(m, 12) / 12) * Math.pow(1 + later / 100, Math.max(0, m - 12) / 12);
const classOfWidth = (tp, node) => (tp <= node ? 2 : tp <= 32 ? 1 : 0);
const classOfCluster = (c, node) => (c >= 64 ? 0 : c > node ? 1 : 2);
export const medianOD = c => median(OFFERS.filter(o => o.chip === c).map(o => o.price)) ?? REF_RATES[c]?.od ?? null;
export function planCommitments(sim, supply, { scenarios, lead = 2, terms = DEFAULT_TERMS, resalePct = 30, priceY1 = 10, priceLater = -15, prepayPct = 25, cash = null, profitableOnly = true } = {}) {
  const { pools } = supply, H = sim.hours, C = sim.classes, N = H.length;
  const TM = terms.map(x => x.months), maxT = Math.max(...TM), horizon = lead + maxT;
  const B = new Map();
  const bucket = (chip, region) => { const k = chip + "|" + region;
    if (!B.has(k)) B.set(k, { key: k, chip, region, node: NODE_SIZE(chip), od: null,
      cls: CLUSTER_CLASSES.map(() => ({ need: new Float64Array(N), rev: 0, accH: 0, odAccH: 0, odCost: 0 })), odCap: new Float64Array(N), res: CLUSTER_CLASSES.map(() => new Float64Array(horizon + 1)) });
    return B.get(k); };
  const why = sim.pairs.map(L => (!L.length ? "noHw" : profitableOnly && !L.some(e => e.ok) ? "unprof" : "cap"));
  for (let t = 0; t < N; t++) {
    const h = H[t];
    for (const a of h.calloc) { const pl = pools[a.p], c = bucket(pl.chip, pl.region).cls[classOfWidth(a.tp, pl.node)];
      c.need[t] += a.acc; c.rev += a.tok * 3600 * C[a.s].revPerM / 1e6 * (1 - a.pen); c.accH += a.acc;
      if (pl.kind !== "fleet") { c.odAccH += a.acc; c.odCost += a.acc * pl.price; } }
    C.forEach((cl, k) => {
      if (why[k] !== "cap") return;
      let lost = 0; for (const i of cl.members) lost += h.lost[i]; if (lost <= 0) return;
      const e = sim.pairs[k].find(x => x.ok); if (!e) return;
      const pl = pools[e.pi], c = bucket(pl.chip, pl.region).cls[classOfWidth(e.tp, pl.node)], acc = lost / e.cap;
      c.need[t] += acc; c.rev += lost * 3600 * cl.revPerM / 1e6; c.accH += acc;
    });
  }
  for (const pl of pools) {
    if (pl.kind === "fleet") { const b = bucket(pl.chip, pl.region);
      for (let m = 0; m <= horizon; m++) if (pl.ends >= m) for (const c of pl.clusters) b.res[classOfCluster(c, pl.node)][m] += c; }
    else if (B.has(pl.chip + "|" + pl.region)) { const b = B.get(pl.chip + "|" + pl.region); b.od = b.od == null ? pl.price : Math.min(b.od, pl.price); for (let t = 0; t < N; t++) b.odCap[t] += pl.qty[t]; }
  }
  const S = scenarios.filter(x => x.p > 0), P = S.reduce((a, x) => a + x.p, 0) || 1;
  // Samples: scenario si × live month mi (month lead+1+mi) × sampled hour j, at index (si·maxT + mi)·ns + j.
  const hrs = []; for (let t = 0; t < N; t += STRIDE) hrs.push(t);
  const ns = hrs.length, hScale = N / ns, n = S.length * maxT * ns;
  const mOf = mi => lead + 1 + mi, price = Array.from({ length: maxT }, (_, mi) => priceLevel(priceY1, priceLater, mOf(mi)));
  const G = S.map(sc => Array.from({ length: maxT }, (_, mi) => growthFactor(sc.growth, mOf(mi))));
  const wS = S.map(sc => sc.p / P / ns), pre = prepayPct / 100;
  // One pass over the buckets. lam = shadow price of cash: each step must also earn lam × its prepayment.
  const solve = lam => {
  const rows = [];
  for (const b of B.values()) {
    // Vendor: extend an existing reservation of this accelerator in this region (1-yr at its current rate, longer
    // terms at the extra discount); otherwise reserve with the vendor that has the cheapest on-demand offer here
    // (or anywhere), at each term's discount.
    const held = pools.filter(q => q.kind === "fleet" && q.chip === b.chip && q.region === b.region && q.provider !== "New commitment").sort((x, y) => x.price - y.price)[0];
    const offer = pools.filter(q => q.kind === "market" && q.chip === b.chip && q.region === b.region && q.segment !== "our account").sort((x, y) => x.price - y.price)[0]
      ?? OFFERS.filter(o => o.chip === b.chip).sort((x, y) => x.price - y.price)[0];
    const vendor = held ? held.provider : offer?.provider ?? "—";
    const rates = terms.map(x => held ? held.price * (1 - x.disc / 100) / (1 - terms[0].disc / 100) : (offer ? offer.price : medianOD(b.chip) ?? 0) * (1 - x.disc / 100));
    const sals = rates.map(r => r * resalePct / 100);
    const basis = ti => held ? (ti === 0 ? "extends current contract at its rate" : `extends current contract at ${terms[ti].disc - terms[0].disc}% below its rate`) : `${terms[ti].disc}% below ${offer ? offer.provider + "'s" : "median"} on-demand`;
    let carry = null;
    for (let ci = 0; ci < CLUSTER_CLASSES.length; ci++) {
      const c = b.cls[ci], res = b.res[ci];
      // Overflow beyond reserved capacity goes first to on-demand (standalone-node work only, up to what vendors
      // offer that hour, at the price the simulated month actually paid), and the rest is lost. A reserved
      // accelerator-hour is therefore worth the on-demand price when on-demand would have covered it, the revenue
      // when the work would otherwise be lost, and the resale value when idle — all at that month's price level.
      const revAcc = c.accH > 0 ? c.rev / c.accH : 0, odOK = ci === 2 && b.od != null;
      const odPaid = Math.min(c.odAccH > 0 ? c.odCost / c.odAccH : b.od ?? revAcc, revAcc);
      const shortCost = (o, cap) => (o <= 0 ? 0 : Math.min(o, cap) * odPaid + Math.max(0, o - cap) * revAcc);   // cost of overflow o
      // residual need beyond existing supply (incl. spare from wider clusters) at every sample
      const xs = new Float64Array(n), cs = new Float64Array(n);
      S.forEach((sc, si) => { for (let mi = 0; mi < maxT; mi++) { const g = G[si][mi], r = res[mOf(mi)], base = (si * maxT + mi) * ns;
        for (let j = 0; j < ns; j++) { const t = hrs[j], i = base + j; xs[i] = c.need[t] * g - r - (carry ? carry[i] : 0); cs[i] = odOK ? b.odCap[t] : 0; } } });
      // per live month: expected value of the accelerator at level k when used (at that month's prices), and its chance of use
      const atLevel = k => { const eu = new Float64Array(maxT), pu = new Float64Array(maxT);
        for (let si = 0; si < S.length; si++) for (let mi = 0; mi < maxT; mi++) { const base = (si * maxT + mi) * ns; let a = 0, u = 0;
          for (let j = 0; j < ns; j++) { const o = xs[base + j] - k; if (o >= 0) { a += o >= cs[base + j] ? revAcc : odPaid; u++; } }
          eu[mi] += wS[si] * a * price[mi]; pu[mi] += wS[si] * u; }
        return { eu, pu }; };
      const gainPerHr = (L, ti) => { const T = TM[ti]; let v = 0; for (let mi = 0; mi < T; mi++) v += L.eu[mi] + (1 - L.pu[mi]) * sals[ti] * price[mi]; return v / T - rates[ti]; };
      const step = ci === 2 ? b.node : CLUSTER_CLASSES[ci].step, hiX = Math.max(0, ...xs), layers = [];
      let k = 0, allowed = TM.length - 1;
      while (k + step <= hiX) {
        const L = atLevel(k + step / 2); let best = -1, bestG = 0;
        for (let ti = 0; ti <= allowed; ti++) { if (rates[ti] <= 0) continue; const g = gainPerHr(L, ti) - lam * pre * rates[ti]; if (g >= bestG) { best = ti; bestG = g; } }
        if (best < 0) break;
        const top = layers[layers.length - 1];
        if (top && top.ti === best) top.Q += step; else layers.push({ ti: best, kb: k, Q: step });
        allowed = best; k += step;
      }
      // Payoff of each layer in each scenario (layers below it serve first; idle capacity is resold), and the spare
      // capacity handed to narrower clusters.
      const spare = new Float32Array(n), qAt = mi => layers.reduce((a, l) => a + (mi < TM[l.ti] ? l.Q : 0), 0);
      for (const l of layers) l.perScen = S.map(sc => ({ key: sc.key, value: 0, used: 0 }));
      S.forEach((sc, si) => { for (let mi = 0; mi < maxT; mi++) { const base = (si * maxT + mi) * ns, qm = qAt(mi);
        for (let j = 0; j < ns; j++) { const i = base + j, x = Math.max(0, xs[i]), cap = cs[i];
          let below = 0;
          for (const l of layers) { if (mi >= TM[l.ti]) continue;
            const o = x - below, used = Math.min(l.Q, Math.max(0, o));
            l.perScen[si].value += (shortCost(o, cap) - shortCost(o - l.Q, cap) + (l.Q - used) * sals[l.ti]) * price[mi] * hScale;
            l.perScen[si].used += used * hScale; below += l.Q; }
          spare[i] = Math.max(0, qm - xs[i]); } } });
      const mean = c.need.reduce((a, x) => a + x, 0) / N, peak = Math.max(0, ...c.need);
      // Probability-of-use curve over a term's months: the share of hours in which the k-th new accelerator has work.
      const curveOver = (T, top) => { const sorted = S.map((sc, si) => xs.slice(si * maxT * ns, (si * maxT + T) * ns).sort());
        const pS = (si, kk) => { const a = sorted[si]; let lo = 0, hi = a.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] < kk) lo = mid + 1; else hi = mid; } return a.length ? (a.length - lo) / a.length : 0; };
        const kMax = Math.max(step * 4, top * 1.6);
        return Array.from({ length: 41 }, (_, jj) => { const kk = kMax * jj / 40, byS = S.map((sc, si) => pS(si, kk)); return { k: kk, p: byS.reduce((a, x, si) => a + x * S[si].p / P, 0), byS }; }); };
      // resAll: reserved capacity that can run this work (this cluster size or larger), for display
      const resAll = Array.from(res, (_, m) => b.res.slice(0, ci + 1).reduce((a, r) => a + r[m], 0));
      const common = { chip: b.chip, region: b.region, vendor, ci, node: b.node, mean, peak, res, resAll, revAcc, od: odOK ? odPaid : null, step };
      const rowOf = (l, ti) => {
        const T = TM[ti], hrsT = T * N, Q = l ? l.Q : 0, kb = l ? l.kb : 0, L = atLevel(kb + Math.max(Q, step) - step / 2);
        let vU = 0, wU = 0, pAvg = 0; for (let mi = 0; mi < T; mi++) { vU += L.eu[mi]; wU += L.pu[mi]; pAvg += price[mi] / T; }
        const v = wU > 0 ? vU / wU : (odOK ? odPaid : revAcc) * pAvg, salAvg = sals[ti] * pAvg, frac = v > salAvg ? Math.min(1, (rates[ti] - salAvg) / (v - salAvg)) : 1;
        const cost = Q * hrsT * rates[ti], perScen = l ? l.perScen.map(x => ({ key: x.key, value: x.value - cost, util: Q ? x.used / (Q * hrsT) : 0 })) : S.map(sc => ({ key: sc.key, value: 0, util: 0 }));
        return { ...common, key: `${b.key}|${CLUSTER_CLASSES[ci].key}|${l ? T : "none"}`, term: l ? T : null, kb, Q, rate: rates[ti], sal: sals[ti], v, frac, rateBasis: basis(ti),
          cost, prepay: cost * pre, perScen, ev: perScen.reduce((a, x, si) => a + x.value * S[si].p / P, 0), curve: curveOver(T, kb + Q) };
      };
      if (layers.length) for (const l of layers) rows.push(rowOf(l, l.ti));
      else if (mean > 0.01 || res.some(x => x > 0)) rows.push(rowOf(null, 0));
      carry = spare;
    }
  }
  return rows;
  };
  // Vendors take prepayPct of the contract value at signing, paid from cash on hand. If the unconstrained plan
  // needs more than that, raise lam (bisection) until it fits: the steps with the least gain per prepaid dollar go first.
  const prepayOf = rs => rs.reduce((a, r) => a + r.cost * pre, 0);
  let rows = solve(0), lam = 0;
  const need0 = prepayOf(rows), limited = cash != null && pre > 0 && need0 > Math.max(0, cash);
  if (limited) {
    // bisect in log space; stop once prepayments use 90–100% of the cash
    let lo = 0.01, hi = 1, best = null; while (hi < 1e4) { const rs = solve(hi), q = prepayOf(rs); if (q <= cash) { best = rs; break; } lo = hi; hi *= 8; }
    for (let it = 0; it < 14 && !(best && prepayOf(best) >= 0.9 * cash); it++) {
      const mid = Math.sqrt(lo * hi), rs = solve(mid); if (prepayOf(rs) > cash) lo = mid; else { hi = mid; best = rs; } }
    lam = hi; rows = best || solve(hi);
  }
  rows.sort((a, b) => b.ev - a.ev || b.Q - a.Q || b.mean - a.mean);
  const tot = { Q: rows.reduce((a, r) => a + r.Q, 0), cost: rows.reduce((a, r) => a + r.cost, 0), ev: rows.reduce((a, r) => a + r.ev, 0),
    perScen: S.map((sc, si) => ({ key: sc.key, value: rows.reduce((a, r) => a + r.perScen[si].value, 0) })),
    byTerm: TM.map(T => ({ months: T, Q: rows.reduce((a, r) => a + (r.term === T ? r.Q : 0), 0) })),
    prepay: prepayOf(rows), prepayUnlimited: need0, cash, limited, lam };
  return { rows, tot, scenarios: S, lead, terms, priceY1, priceLater, prepayPct, horizon };
}
// Planned commitments as reserved positions (for simulating a future month with them in place).
export const commitmentsAsFleet = plan => plan.rows.filter(r => r.Q > 0).map(r => ({
  id: `plan:${r.key}`, chip: r.chip, provider: r.vendor, region: r.region, qty: r.Q, costHr: +r.rate.toFixed(3), contract: `New reserved ${termLabel(r.term)} (planned)`,
  clusterSpec: r.ci === 2 ? "nodes" : Array(Math.max(1, Math.round(r.Q / CLUSTER_CLASSES[r.ci].step))).fill(CLUSTER_CLASSES[r.ci].step), endsMonth: plan.lead + r.term, startMonth: plan.lead + 1 }));

// ═════════════════════════════════════════════════════════════════════════════
// A MONTH'S SIMULATION — month m: demand grown by the scenario, contracts that have ended at zero, planned
// commitments live after the lead time, a fresh draw of noise, spikes, failures and stockouts (seed + 7·month);
// the year-end holiday week falls in month 0 only.
// ═════════════════════════════════════════════════════════════════════════════
export const monthParams = (p, m) => ({
  demand: { seed: p.seed + m * 7, scale: p.scale * Math.pow(1 + p.growth / 100, m), noise: p.noise, spikes: p.spikes, holidays: p.holidays && m === 0, growth: p.growth, prices: p.prices },
  supply: { seed: p.seed + m * 7, tight: p.tight, outages: p.outages, stockouts: p.stockouts, deliveries: p.deliveries, mode: p.mode, capital: m === 0 ? p.capital : null, month: m, extra: p.extra || [] },
});
export function monthRun(p, m) {
  const mp = monthParams(p, m), demand = buildDemand(mp.demand), supply = buildSupply(mp.supply);
  return { demand, supply, sim: simulate(demand, supply, p.opts) };
}
// Background job for the page: this month's simulation → 12-month commitment plan.
export function backgroundPlan({ p, planOpts }) {
  const r = monthRun(p, 0);
  const H = r.sim.hours, cash = H[H.length - 1].cash ?? null;
  return { plan: planCommitments(r.sim, r.supply, { ...planOpts, cash }) };
}

export function simulate(demand, supply, opt = {}) {
  const members = demand.streams, { pools } = supply;
  const streams = servingClasses(members);                   // the matcher works on serving classes
  const { algo = "regret", deferH = 12 } = opt;
  const all = eligibility(streams, pools, opt), pairs = opt.profitableOnly === false ? all : all.map(L => L.filter(e => e.ok));
  // Replica continuity. A replica is an LLM's weights loaded on a set of accelerators; requests finish in seconds to
  // minutes, so work can move between hours, but a new replica serves nothing while its weights load. Running
  // replicas keep their work first each hour (scaled down if demand fell); every new placement — including one that
  // moves work — gets its first-hour capacity cut by the start-up time, so the matcher only moves when it pays.
  const loadMin = opt.loadMin ?? 10, warm = Math.max(0.05, 1 - loadMin / 60);
  const slow = L => L.map(e => ({ ...e, cap: e.cap * warm, opts: e.opts.map(o => ({ ...o, cap: o.cap * warm })), unit: e.unit / warm, rank: e.rank + e.unit * (1 / warm - 1) }))
    .sort((a, b) => a.rank - b.rank || b.fleet - a.fleet);
  const pairsN = pairs.map(slow), allN = all.map(slow);
  const entryOf = all.map(L => new Map(L.map(e => [e.pi, e])));
  // Each hour, every replica group that ran last hour (pool × LLM × tier × width) is offered back at full speed to
  // the classes it served, limited to the accelerators it had. Everything else starts new and pays start-up.
  let running = new Map();
  // Built once per hour; each plan resets the budgets. Incumbents are merged into the (sorted) lists in linear time.
  const withIncumbents = () => {
    const inc = new Map(), budgets = [];
    if (loadMin > 0) for (const { cls, p, tp, acc } of running.values()) {
      const b = { left: acc, acc0: acc }; budgets.push(b);
      for (const si of cls) {
        const e = entryOf[si].get(p), o = e && e.opts.find(x => x.tp === tp); if (!o) continue;
        if (!inc.has(si)) inc.set(si, []);
        inc.get(si).push({ ...e, tp, cap: o.cap, opts: [o], inc: b });
      }
    }
    for (const L of inc.values()) L.sort((a, b) => a.rank - b.rank);
    const mergeL = (A, L) => { const out = []; let i = 0, j = 0;
      while (i < A.length || j < L.length) out.push(j >= L.length || (i < A.length && A[i].rank <= L[j].rank) ? A[i++] : L[j++]); return out; };
    const merge = (base, okOnly) => { const out = base.slice(); for (const [si, A] of inc) { const add = okOnly ? A.filter(e => e.ok) : A; if (add.length) out[si] = mergeL(add, base[si]); } return out; };
    return { P1: merge(pairsN, opt.profitableOnly !== false), PA: merge(allN, false), reset: () => { for (const b of budgets) b.left = b.acc0; } };
  };
  // Shared replicas (opt.share, on by default). A replica of an LLM serves any request of its tier sent to its pool,
  // whichever region it came from, so the matcher's per-class placements on one pool × LLM × tier are merged: release
  // them, then take the fewest accelerators that carry the combined load in whole replicas of one width that fits the
  // pool's free clusters. A small class alone may need narrow replicas; together they can fill wide, efficient ones.
  // Each placement keeps its tokens and gets its share of the group's accelerators (by load); new replicas keep their
  // start-up loss. Returns the accelerators freed.
  const share = opt.share !== false;
  const consolidate = (alloc, cap) => {
    const G = new Map();
    for (const a of alloc) { if (a.tok <= 1e-9) continue; const c = streams[a.s], k = `${a.p}|${c.model}|${c.tier}`; let g = G.get(k); if (!g) G.set(k, (g = [])); g.push(a); }
    let freed = 0;
    for (const A of G.values()) {
      if (A.length < 2) continue;
      const p = A[0].p, held = A.reduce((x, a) => x + a.acc, 0);
      const capOf = (a, w) => { const e = entryOf[a.s].get(p), o = e && e.opts.find(x => x.tp === w); return o ? o.cap * (a.kept ? 1 : warm) : 0; };
      const seen = new Set();
      for (const a of A) { if (a.grp) { if (!seen.has(a.grp)) { seen.add(a.grp); cap.put(p, a.grp, a.grp.acc); } } else cap.put(p, a, a.acc); }
      let best = null;
      for (const w of new Set(A.flatMap(a => (entryOf[a.s].get(p)?.opts || []).map(o => o.tp)))) {
        let need = 0; for (const a of A) { const c = capOf(a, w); if (!c) { need = Infinity; break; } need += a.tok / c; }
        if (!isFinite(need)) continue;
        const acc = Math.ceil(need / w - 1e-9) * w;
        if (acc <= cap.fit(p, w) && (!best || acc < best.acc)) best = { w, acc, need };
      }
      if (!best || best.acc >= held - 1e-9) {                 // no gain: put the placements back as they were
        const done = new Set();
        for (const a of A) { if (a.grp) { if (!done.has(a.grp)) { done.add(a.grp); a.grp.cl = cap.take(p, a.grp.acc, a.grp.tp); } } else a.cl = cap.take(p, a.acc, a.tp); }
        continue;
      }
      const g = { acc: best.acc, tp: best.w, cl: cap.take(p, best.acc, best.w) };
      for (const a of A) { const c = capOf(a, best.w); a.acc = best.acc * (a.tok / c) / best.need; a.tp = best.w; a.cap = c; a.cl = null; a.grp = g; }
      freed += held - best.acc;
    }
    return freed > 1e-6;
  };
  const S = streams.length, P = pools.length;
  const tierRank = { fast: 0, standard: 1, economy: 2 };
  const order = streams.map((s, i) => i).sort((a, b) => tierRank[streams[a].tier] - tierRank[streams[b].tier] || streams[b].revPerM - streams[a].revPerM);
  const queues = streams.map(() => []);                       // economy backlog: [{ tok, born }]
  const hours = [];
  let cash = supply.cash0 ?? null, mktScale = 1;
  for (let t = 0; t < HOURS; t++) {
    const arrive = new Float64Array(S), served = new Float64Array(S), lost = new Float64Array(S);
    const now0 = [], flex0 = [];
    for (const i of order) {
      const s = streams[i], rate = s.rate[t]; arrive[i] = rate;
      const lostCost = s.revPerM * 1.5;                       // a token not served: lost revenue + churn
      if (s.tier === "economy" && deferH > 0) {
        queues[i].push({ tok: rate * 3600, born: t });
        let due = 0, wait = 0; for (const q of queues[i]) (t - q.born >= deferH - 1 ? (due += q.tok) : (wait += q.tok));
        if (due > 0) now0.push({ s: i, d: due / 3600, served: 0, lost: lostCost, rev: s.revPerM });
        if (wait > 0) flex0.push({ s: i, d: wait / 3600, served: 0, lost: lostCost, rev: s.revPerM });
      } else now0.push({ s: i, d: rate, served: 0, lost: lostCost, rev: s.revPerM });
    }
    // One full plan for the hour with a given placement order. Its value = revenue (after penalties)
    // minus rental spend; the fleet is paid either way.
    // fleetFirst: fill reserved capacity before looking at on-demand (reserved is paid either way).
    const plan = (order1, doBackfill, fleetFirst = false) => {
      const cap = capacity(pools, t, mktScale);
      const now = now0.map(c => ({ ...c })), flex = flex0.map(c => ({ ...c })), alloc = [];
      reset();
      if (fleetFirst) place(now, P1, cap, order1, true, alloc, 1);
      let iters = place(now, P1, cap, order1, false, alloc, 1, opt.profitableOnly !== false);
      const moved = doBackfill ? backfill(alloc, P1, cap, pools) : 0;
      // Shared replicas: classes of one LLM and tier on the same pool run on one set of replicas, re-sized together;
      // the accelerators this frees go to work still waiting.
      if (share && consolidate(alloc, cap)) iters += place(now, P1, cap, order1, false, alloc, 1, opt.profitableOnly !== false);
      place(flex, P1, cap, "greedy", true, alloc, 3);
      if (opt.profitableOnly !== false) place([...now, ...flex], PA, cap, "greedy", true, alloc, 4);
      if (share) consolidate(alloc, cap);
      let value = 0; for (const a of alloc) value += a.tok * 3600 * streams[a.s].revPerM / 1e6 * (1 - a.pen) - (pools[a.p].kind === "fleet" ? 0 : a.acc * pools[a.p].price);
      return { now, flex, alloc, iters, moved, value, order: fleetFirst ? "fleet" : order1, cap };
    };
    // Default: plan the hour in regret order and in tier order (both with backfill), keep the more profitable.
    // Baseline: tier order only, no backfill.
    const { P1, PA, reset } = withIncumbents();
    let best, alt = null;
    const run = () => { if (algo === "greedy") { best = plan("greedy", false); alt = null; }
      else { const ps = (opt.plans || ["regret", "greedy", "fleet"]).map(k => (k === "fleet" ? plan("regret", true, true) : plan(k, true))).sort((a, b) => b.value - a.value); [best, alt] = ps; } };
    run();
    // Cash limit: on-demand spend this hour can't exceed cash on hand (unused capital plus earnings so far).
    // Shrink the on-demand capacity offered to the matcher until the plan fits; reserved is already paid.
    let cashBound = false;
    if (cash != null) for (let k = 0; k < 6; k++) {
      const od = best.alloc.reduce((a, x) => a + (pools[x.p].kind === "fleet" ? 0 : x.acc * pools[x.p].price), 0);
      if (od <= Math.max(0, cash) + 1e-6) break;
      cashBound = true; mktScale *= k < 5 ? Math.max(0, cash) / od * 0.95 : 0; run();
    }
    mktScale = 1;
    const { now, flex, alloc, iters, moved } = best;
    for (const c of [...now, ...flex]) served[c.s] += c.served;
    // Settle: interactive misses are lost; economy consumes its queue oldest-first, expired work is lost.
    for (const c of now) if (streams[c.s].tier !== "economy" || deferH <= 0) lost[c.s] += c.d;
    let backlog = 0;
    for (let i = 0; i < S; i++) {
      if (streams[i].tier !== "economy" || deferH <= 0) continue;
      let left = served[i] * 3600; const q = queues[i];
      while (q.length && left > 0) { const take = Math.min(left, q[0].tok); q[0].tok -= take; left -= take; if (q[0].tok <= 1e-6) q.shift(); }
      while (q.length && t - q[0].born >= deferH - 1) { lost[i] += q[0].tok / 3600; q.shift(); }
      backlog += q.reduce((a, x) => a + x.tok, 0);
    }
    // Money for the hour.
    let costFleet = 0, costOD = 0, rev = 0, pen = 0, fleetOwned = 0, fleetUp = 0, fleetUsed = 0, odUsed = 0;
    for (let p = 0; p < P; p++) if (pools[p].kind === "fleet") { costFleet += pools[p].owned[t] * pools[p].price; fleetOwned += pools[p].owned[t]; fleetUp += pools[p].qty[t]; }
    for (const a of alloc) {
      const s = streams[a.s], pl = pools[a.p], r = a.tok * 3600 * s.revPerM / 1e6;
      rev += r; pen += r * a.pen;
      if (pl.kind === "fleet") fleetUsed += a.acc; else { costOD += a.acc * pl.price; odUsed += a.acc; }
    }
    if (cash != null) cash += rev - pen - costOD;
    let kept = 0, started = 0; running = new Map();
    for (const a of alloc) { if (a.kept) kept += a.acc; else started += a.acc; const c = streams[a.s], k = `${a.p}|${c.model}|${c.tier}|${a.tp}`, r = running.get(k);
      if (r) { r.acc += a.acc; r.cls.add(a.s); } else running.set(k, { cls: new Set([a.s]), p: a.p, tp: a.tp, acc: a.acc }); }
    const big = new Int16Array(P); for (let p = 0; p < P; p++) big[p] = best.cap.big(p);
    hours.push({ t, big, arrive, served, lost, alloc, backlog, iters, moved, order: best.order, gain: alt ? best.value - alt.value : 0, costFleet, costOD, rev: rev - pen, pen, fleetOwned, fleetUp, fleetUsed, odUsed, cash, cashBound, kept, started });
  }
  // Back to use-case streams: each class's served / lost / placements split by its members' share of
  // the hour's arrivals (by monthly volume when nothing arrived, e.g. economy backlog).
  const M = members.length;
  for (const h of hours) {
    const arrive = new Float64Array(M), served = new Float64Array(M), lost = new Float64Array(M), share = new Float64Array(M), alloc = [];
    streams.forEach((c, k) => {
      const A = h.arrive[k];
      for (const i of c.members) { arrive[i] = members[i].rate[h.t]; share[i] = A > 0 ? arrive[i] / A : sumRate(members[i]) / (c.w || 1); served[i] = h.served[k] * share[i]; lost[i] = h.lost[k] * share[i]; }
    });
    for (const a of h.alloc) for (const i of streams[a.s].members) if (share[i] > 0) alloc.push({ ...a, s: i, acc: a.acc * share[i], tok: a.tok * share[i] });
    Object.assign(h, { calloc: h.alloc.map(a => ({ ...a, c: a.s })), alloc, arrive, served, lost });
  }
  const sumH = f => hours.reduce((a, h) => a + f(h), 0);
  const tot = { costFleet: sumH(h => h.costFleet), costOD: sumH(h => h.costOD), rev: sumH(h => h.rev), pen: sumH(h => h.pen),
    arrive: sumH(h => h.arrive.reduce((a, b) => a + b, 0)) * 3600, served: sumH(h => h.served.reduce((a, b) => a + b, 0)) * 3600, lost: sumH(h => h.lost.reduce((a, b) => a + b, 0)) * 3600,
    fleetUsedH: sumH(h => h.fleetUsed), fleetUpH: sumH(h => h.fleetUp), odH: sumH(h => h.odUsed), keptH: sumH(h => h.kept), startedH: sumH(h => h.started) };
  tot.cost = tot.costFleet + tot.costOD; tot.margin = tot.rev - tot.cost;
  return { hours, tot, pairs: all, classes: streams };
}
