// Compares web/src/engine.js against a fixture of model.py results.
// Usage: node web/scripts/parity.mjs <fixture.json>   (driven by tests/test_web_parity.py)
import { readFileSync } from "node:fs";
import { pathToFileURL, fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const E = await import(pathToFileURL(path.join(here, "..", "src", "engine.js")).href);
const fx = JSON.parse(readFileSync(process.argv[2], "utf8"));

const fails = [];
const close = (a, b, tol = 1e-6) => (a == null && b == null) || Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
let checks = 0;

for (const [tier, t] of Object.entries(fx.tiers)) {
  const base = {};
  for (const [c, ser] of Object.entries(t.series)) base[c] = E.costPerM(ser[ser.length - 1][1], t.tps[c]);
  for (const c of Object.keys(t.base)) {
    checks++; if (!close(base[c], t.base[c])) fails.push(`${tier} base ${c}: js ${base[c]} py ${t.base[c]}`);
    const x = E.crossover(base, c), y = t.cross[c];
    checks++; if (!close(x.move, y.move) || x.newLeader !== y.newLeader) fails.push(`${tier} crossover ${c}: js ${JSON.stringify(x)} py ${JSON.stringify(y)}`);
  }
}
for (const k of fx.cases) {
  const t = fx.tiers[k.tier];
  const rows = E.rebalance(E.costGrid(t.series, t.tps), 5e9, "H100_SXM", k.threshold, k.fee);
  const s = E.rebalanceSummary(rows, k.fee);
  checks++;
  if (s.switches !== k.switches || !close(s.net, k.net) || rows.map(r => r.held).join() !== k.held.join())
    fails.push(`${k.tier} thr=${k.threshold} fee=${k.fee}: js ${s.switches} sw / ${s.net} ; py ${k.switches} sw / ${k.net}`);
}
const switched = fx.cases.reduce((n, k) => n + k.switches, 0);
if (fails.length) { console.log(fails.join("\n")); process.exit(1); }
console.log(`PARITY OK: ${checks} checks, ${switched} total switches exercised`);
