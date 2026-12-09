// Times the v3 background job (month simulation + commitment plan) and prints the plan totals by term.
// Usage: node scripts/plan-check.mjs
import { createServer } from "vite";
const server = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "error" });
const S = await server.ssrLoadModule("/src/v4/sim.js");
const scen = [{ key: "down", label: "Down", growth: 0, p: 25 }, { key: "base", label: "Base", growth: 10, p: 50 }, { key: "up", label: "Up", growth: 20, p: 25 }];
const p = { seed: 1, scale: 2.5, noise: 1, spikes: true, holidays: false, growth: 10, prices: S.DEFAULT_PRICES, tight: 3, outages: true, stockouts: true, deliveries: true, mode: "both", capital: 3.5e6, extra: [],
  opts: { residency: true, fastLocal: true, deferH: 12, profitableOnly: true, loadMin: 10, plans: ["greedy", "fleet"], algo: "regret" } };
const r = S.monthRun(p, 0);
const t0 = performance.now();
const cash = r.sim.hours[r.sim.hours.length - 1].cash;
const plan = S.planCommitments(r.sim, r.supply, { scenarios: scen, lead: 2, resalePct: 30, profitableOnly: true, cash, ...JSON.parse(process.env.PLAN || "{}") });
console.log(`plan ${(performance.now() - t0).toFixed(0)} ms; month profit $${(r.sim.tot.margin / 1e6).toFixed(3)}M`);
const M = v => "$" + (v / 1e6).toFixed(2) + "M";
console.log(`total +${plan.tot.Q} cost ${M(plan.tot.cost)} ev ${M(plan.tot.ev)} | ` + plan.tot.perScen.map(x => `${x.key} ${M(x.value)}`).join(" "));
console.log(`prepay ${M(plan.tot.prepay)} of cash ${M(cash)} (unconstrained ${M(plan.tot.prepayUnlimited)}), lam ${plan.tot.lam.toFixed(3)}`);
if (plan.tot.byTerm) console.log("by term", JSON.stringify(plan.tot.byTerm));
for (const x of plan.rows.filter(x => x.Q > 0).slice(0, 12)) console.log(`  ${x.chip} ${x.region} ${x.vendor} ${S.CLUSTER_CLASSES[x.ci].short} ${x.term ?? ""}m +${x.Q} rate ${x.rate.toFixed(2)} v ${x.v.toFixed(2)} be ${(x.frac * 100).toFixed(0)}% ev ${M(x.ev)}`);
await server.close();
