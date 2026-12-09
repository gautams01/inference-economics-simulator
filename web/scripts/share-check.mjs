// Compares the v4 month with and without shared replicas (pool × LLM × tier) and prints totals and timings.
// Usage: node scripts/share-check.mjs
import { createServer } from "vite";
const server = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "error" });
const S = await server.ssrLoadModule("/src/v4/sim.js");
const base = { seed: 1, scale: 2.5, noise: 1, spikes: true, holidays: false, growth: 10, prices: S.DEFAULT_PRICES, tight: 3, outages: true, stockouts: true, deliveries: true, mode: process.env.MODE || "both", capital: 3.5e6, extra: [] };
const M = v => "$" + (v / 1e3).toFixed(0) + "K";
for (const share of [false, true]) {
  const t0 = performance.now();
  const r = S.monthRun({ ...base, opts: { residency: true, fastLocal: true, deferH: 12, profitableOnly: true, loadMin: 10, plans: ["greedy", "fleet"], algo: "regret", share } }, 0), T = r.sim.tot, N = r.sim.hours.length;
  const acc = r.sim.hours.reduce((a, h) => a + h.alloc.reduce((x, y) => x + y.acc, 0), 0) / N;
  const wide = r.sim.hours.reduce((a, h) => a + h.calloc.reduce((x, y) => x + (y.tp > 8 ? y.acc : 0), 0), 0) / N;
  console.log(`share ${share ? "on " : "off"}: ${(performance.now() - t0).toFixed(0)} ms | rev ${M(T.rev)} reserved ${M(T.costFleet)} on-demand ${M(T.costOD)} profit ${M(T.margin)} | served ${(T.served / T.arrive * 100).toFixed(1)}% | accel running ${acc.toFixed(0)} (on replicas >8: ${wide.toFixed(0)}) | reserved util ${(T.fleetUsedH / T.fleetUpH * 100).toFixed(0)}%`);
}
await server.close();
