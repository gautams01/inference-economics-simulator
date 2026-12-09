// Server-renders every tab to catch runtime errors that a build cannot.
// Usage: node scripts/render-check.mjs
import { createServer } from "vite";
import React from "react";
import { renderToString } from "react-dom/server";
const server = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "error" });
const { default: App } = await server.ssrLoadModule("/src/App.jsx");
let fail = 0;
for (const odOnly of [true, false]) for (const tab of ["guide", "workload", "fleet", "plan", "grow", "risk"]) {
  try {
    const html = renderToString(React.createElement(App, { initialTab: tab, initialOdOnly: odOnly }));
    const bad = (html.match(/NaN|undefined|Infinity/g) || []).length;
    console.log(`${odOnly ? "od-only " : "contract"} ${tab.padEnd(9)} ok ${String(html.length).padStart(7)} chars${bad ? `  !! ${bad} NaN/undefined/Infinity` : ""}`);
    if (bad) fail++;
  } catch (e) { fail++; console.log(`${tab} FAILED: ${e.stack.split("\n").slice(0, 4).join(" | ")}`); }
}
await server.close();
process.exit(fail ? 1 : 0);
