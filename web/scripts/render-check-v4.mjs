// Server-renders the v4 page at several hours to catch runtime errors a build cannot.
// Usage: node scripts/render-check-v4.mjs
import { createServer } from "vite";
import React from "react";
import { renderToString } from "react-dom/server";
const ce = console.error; console.error = (m, ...a) => { if (!String(m).includes("useLayoutEffect")) ce(m, ...a); };
const server = await createServer({ server: { middlewareMode: true }, appType: "custom", logLevel: "error" });
const { default: V4 } = await server.ssrLoadModule("/src/v4/V4.jsx");
let fail = 0;
for (const mode of ["both", "reserved", "ondemand"]) for (const hour of [0, 380, 719]) {
  try {
    const t0 = performance.now(), html = renderToString(React.createElement(V4, { initialHour: hour, initialMode: mode }));
    const bad = (html.match(/NaN|undefined|Infinity/g) || []).length;
    console.log(`${mode.padEnd(8)} hour ${String(hour).padStart(3)} ok ${String(html.length).padStart(7)} chars ${Math.round(performance.now() - t0)} ms${bad ? `  !! ${bad} NaN/undefined/Infinity` : ""}`);
    if (bad) fail++;
  } catch (e) { fail++; console.log(`hour ${hour} FAILED: ${e.stack.split("\n").slice(0, 4).join(" | ")}`); }
}
await server.close();
process.exit(fail ? 1 : 0);
