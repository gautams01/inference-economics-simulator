// Runs the v2 hourly simulation headless and prints month totals and timings.
// Usage: node scripts/sim-check.mjs
import { createServer } from "vite";
const server = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "error" });
const S = await server.ssrLoadModule("/src/v2/sim.js");
let t0 = performance.now();
const d = S.buildDemand({ scale: +(process.env.SCALE || 1) }), s = S.buildSupply({ mode: process.env.MODE || "both", tight: +(process.env.TIGHT || 1), capital: process.env.CAPITAL ? +process.env.CAPITAL : null });
console.log(`reserved commit $${(s.commit / 1e6).toFixed(2)}M of $${(s.fullCommit / 1e6).toFixed(2)}M, cash0 ${s.cash0 == null ? "unlimited" : "$" + (s.cash0 / 1e6).toFixed(2) + "M"}`);
const t1 = performance.now();
const dh = { deferH: process.env.MODE === "ondemand" ? 0 : 12 }; const reg = S.simulate(d, s, dh), t2 = performance.now();
const gr = S.simulate(d, s, { ...dh, algo: "greedy" }), t3 = performance.now();
const M = v => (v / 1e6).toFixed(2) + "M";
console.log(`streams ${d.streams.length}, pools ${s.pools.length}, demand events ${d.events.length}, supply events ${s.events.length}`);
console.log(`build ${(t1 - t0).toFixed(0)} ms, regret ${(t2 - t1).toFixed(0)} ms, greedy ${(t3 - t2).toFixed(0)} ms`);
for (const [n, r] of [["regret", reg], ["greedy", gr]]) {
  const T = r.tot;
  console.log(`${n}: arrive ${(T.arrive / 1e9).toFixed(0)}B served ${(T.served / 1e9).toFixed(0)}B lost ${(T.lost / 1e9).toFixed(1)}B | fleet $${M(T.costFleet)} OD $${M(T.costOD)} rev $${M(T.rev)} margin $${M(T.margin)} | fleet util ${(T.fleetUsedH / T.fleetUpH * 100).toFixed(0)}% OD accel-h ${Math.round(T.odH)}`);
}
const noPair = reg.classes.filter((x, i) => !reg.pairs[i].length).map(x => x.key);
console.log("classes with no eligible pool:", noPair);
const H0 = reg.hours, rows = reg.classes.map((c, k) => [c.key, c.members.reduce((a, i) => a + H0.reduce((x, h) => x + h.lost[i], 0), 0) * 3600, c.members.reduce((a, i) => a + H0.reduce((x, h) => x + h.arrive[i], 0), 0) * 3600]).sort((a, b) => b[1] - a[1]).slice(0, 10);
for (const [k, l, a] of rows) console.log("  lost", k.padEnd(34), (l / 1e9).toFixed(0) + "B of", (a / 1e9).toFixed(0) + "B");
const h = reg.hours, peak = h.reduce((a, b) => (b.arrive.reduce((x, y) => x + y) > a.arrive.reduce((x, y) => x + y) ? b : a));
console.log("peak hour", peak.t, "arrive tok/s", Math.round(peak.arrive.reduce((a, b) => a + b)), "OD accels", peak.odUsed, "fleet used/up", peak.fleetUsed, peak.fleetUp, "iters", peak.iters);
await server.close();
