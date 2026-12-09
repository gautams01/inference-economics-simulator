// Invariants for the optimizer and workload helpers. Usage: node scripts/engine-check.mjs
import * as E from "../src/engine.js";
let fails = 0;
const ok = (cond, msg) => { if (!cond) { fails++; console.log("FAIL:", msg); } };

// Weekly shape averages 1 and peaks at the requested hour.
const shape = E.weekShape({ peakHour: 14, spread: 3, floorPct: 20, weekendPct: 50 });
ok(shape.length === 168 && Math.abs(shape.reduce((a, b) => a + b, 0) / 168 - 1) < 1e-9, "weekShape mean is 1");
ok(shape.indexOf(Math.max(...shape)) % 24 === 14, "weekShape peaks at peakHour");

// Bands stack back up to the peak and the bottom band runs all week.
const rates = shape.map(v => 100 * v), bands = E.ldcBands(rates);
ok(Math.abs(bands.reduce((s, b) => s + b.rate, 0) - Math.max(...rates)) < 1e-6, "bands sum to peak");
ok(bands[0].hours === 168, "bottom band runs 168 h");

const cls = [{ key: "a", model: "m", sizeGB: 70, avgTokDay: 100 * 86400, bands }];
const tpsOf = () => ({ tps: 10, tpr: 1 });
const src = (pool, price, avail, extra = {}) => ({ pool, provider: pool, chip: "x", tier: "ondemand", price, avail, ...extra });

// Never takes more accelerators than a pool has; reports the rest as unserved.
let p = E.planSupply({ classes: cls, sources: [src("cheap", 1, 5), src("dear", 3, 5)], tpsOf, util: 1 });
const used = pool => p.allocs.filter(a => a.pool === pool).reduce((s, a) => s + a.gpus, 0);
ok(used("cheap") <= 5 && used("dear") <= 5, "respects availability");
ok(p.unservedTok > 0, "short supply leaves demand unserved");

// Cheapest source fills the longest-running band first.
p = E.planSupply({ classes: cls, sources: [src("cheap", 1, 1000), src("dear", 3, 1000)], tpsOf, util: 1 });
ok(p.unservedTok < 1e-6 && used("dear") === 0, "cheap supply covers everything when plentiful");

// Budget is never exceeded, and the cut is reported.
const free = E.planSupply({ classes: cls, sources: [src("cheap", 1, 1000)], tpsOf, util: 1 });
p = E.planSupply({ classes: cls, sources: [src("cheap", 1, 1000)], tpsOf, util: 1, budget: free.total * 0.6 });
ok(p.total <= free.total * 0.6 + 1e-6 && p.budgetCut > 0, "budget cap respected and cut reported");

// Vendor cap limits any one provider.
p = E.planSupply({ classes: cls, sources: [src("v1", 1, 1000), src("v2", 2, 1000)], tpsOf, util: 1, provCap: 4 });
ok(used("v1") <= 4 && used("v2") <= 4, "vendor cap respected");

// Safe-commit: reserved is skipped when low-scenario hours are too few to pay for 730 h.
const lowCls = [{ ...cls[0], bands: bands.map(b => ({ ...b, hoursLow: 1 })) }];
p = E.planSupply({ classes: lowCls, sources: [src("v", 2, 1000), src("v", 1.5, 1000, { tier: "reserved" })], tpsOf, util: 1, safeCommit: true });
ok(p.allocs.every(a => a.tier !== "reserved"), "safe-commit blocks risky reservations");

console.log(fails ? `${fails} engine check(s) failed` : "ENGINE OK");
process.exit(fails ? 1 : 0);
