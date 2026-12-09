import { useState, useMemo, useRef, useLayoutEffect, useEffect, memo, createContext, useContext, Fragment } from "react";
import * as S from "./sim.js";
import { CATALOG, SAMPLE_PROFILES, TIER_NAME, PRICE_CARD } from "../chips.js";

// ═════════════════════════════════════════════════════════════════════════════
// INFERENCE ECONOMICS SIMULATOR v4 — one page, one month, hour by hour.
// Player on top; the month (workload, accelerator mix, economics, events); this hour
// (workload, matching, supply); how the matcher works; scenario inputs.
// ═════════════════════════════════════════════════════════════════════════════

// ─── Theme (same as v1) ─────────────────────────────────────────────────────
const F = "'Public Sans', system-ui, -apple-system, 'Segoe UI', sans-serif";
const D = "'Archivo', 'Helvetica Neue', Arial, sans-serif";
const BG = "#f6f7f9", PANEL = "#ffffff", LINE = "#d7dde3", TINT = "#eef3f7";
const INK = "#18202a", INK2 = "#3b4652", INK3 = "#66717d", INK4 = "#8a949e";
const ACC = "#1f5a85", GOOD = "#2c7a5a", NEG = "#b4472f", GOLD = "#9a6f0a";
const GOOD_BG = "#e2f1e9", NEG_BG = "#f9ebe7", NEG_LINE = "#e7c2b8";

// ─── Identity colors ────────────────────────────────────────────────────────
// Accelerators: one hue family per vendor (NVIDIA blues, AMD greens, others distinct).
const CHIP_ORDER = ["B200", "H200", "H100_SXM", "A100_80GB", "L40S", "MI325X", "MI300X", "GAUDI3", "TPU_V6E", "TRN3", "TRN2", "POSITRON"];
const CHIP_COLOR = { B200: "#123f73", H200: "#1f5fa8", H100_SXM: "#2a78d6", A100_80GB: "#6ea6e6", L40S: "#a9cbf2", MI325X: "#0d6b47", MI300X: "#1baf7a",
  GAUDI3: "#e87ba4", TPU_V6E: "#eda100", TRN3: "#b4472f", TRN2: "#eb6834", POSITRON: "#7d5ba6" };
const TIER_COLOR = { fast: "#eb6834", standard: "#2a78d6", economy: "#1baf7a" };
const PROFILE_COLOR = { enterprise: "#2a78d6", coding: "#eb6834", agents: "#1baf7a", consumer: "#eda100", batch: "#e87ba4", api: "#7d5ba6" };
// Regions: one hue family per geography (US blues, EU golds, APAC greens).
const REGION_COLOR = { "US-East": "#123f73", "US-Central": "#2a78d6", "US-West": "#6ea6e6", "EU-West": "#9a6f0a", "EU-Central": "#eda100", "APAC-NE": "#0d6b47", "APAC-SE": "#1baf7a" };
const MODEL_SHORT = { llama31_8b: "Llama 3.1 8B", mistral_24b: "Mistral 24B", llama33_70b: "Llama 3.3 70B", qwen25_72b: "Qwen 2.5 72B", gptoss_120b: "GPT-OSS 120B", deepseek_v3: "DeepSeek-V3" };
const MODEL_COLOR = { llama31_8b: "#e87ba4", mistral_24b: "#7d5ba6", llama33_70b: "#eda100", qwen25_72b: "#2a78d6", gptoss_120b: "#1baf7a", deepseek_v3: "#eb6834" };
const SRC_COLOR = { fleet: "#1f5a85", market: "#eb6834" };
const EVENT_COLOR = { spike: "#eb6834", holiday: "#7d5ba6", outage: "#b4472f", maint: "#9a6f0a", stockout: "#66717d", delivery: "#2c7a5a" };
const PROFILE_LABEL = Object.fromEntries(SAMPLE_PROFILES.map(p => [p.key, p.label]));
const TIERS = ["fast", "standard", "economy"];
const NO_STACKS = [];
const shortOf = c => CATALOG[c]?.short || c;

// ─── Formatting ─────────────────────────────────────────────────────────────
const isNum = n => n != null && isFinite(n);
const fmtN = v => !isNum(v) ? "—" : Math.abs(v) >= 1e9 ? (v / 1e9).toFixed(1) + "B" : Math.abs(v) >= 1e6 ? (v / 1e6).toFixed(Math.abs(v) < 1e7 ? 2 : 1) + "M" : Math.abs(v) >= 1e4 ? (v / 1e3).toFixed(0) + "K" : Math.abs(v) >= 1e3 ? (v / 1e3).toFixed(1) + "K" : Math.round(v).toLocaleString();
const fmtUSD = v => !isNum(v) ? "—" : (v < 0 ? "−$" : "$") + (Math.abs(v) >= 1e6 ? (Math.abs(v) / 1e6).toFixed(2) + "M" : Math.abs(v) >= 1e4 ? (Math.abs(v) / 1e3).toFixed(1) + "K" : Math.round(Math.abs(v)).toLocaleString());
const fmtHr = v => !isNum(v) ? "—" : "$" + v.toFixed(2);
const fmtPerM = v => !isNum(v) ? "—" : "$" + v.toFixed(v < 1 ? 3 : 2);
const pct = (a, b) => (b > 0 ? Math.round(a / b * 100) : 0) + "%";
const DOW = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const when = (t, tz = 0) => { const d = new Date(S.START + (t + tz) * 3600e3); return { dow: DOW[d.getUTCDay()], day: S.dayOf(t, tz), hh: String(d.getUTCHours()).padStart(2, "0") + ":00" }; };
const hourLabel = t => { const w = when(t); return `Day ${w.day} · ${w.dow} ${w.hh}`; };
const sumArr = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };

// ─── Layout primitives ──────────────────────────────────────────────────────
function useWidth(fallback = 900) {
  const ref = useRef(null);
  const [w, setW] = useState(fallback);
  useLayoutEffect(() => {
    if (!ref.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(300, Math.round(e.contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}
function niceTicks(lo, hi, n = 4) {
  if (lo === hi) hi = lo + 1;
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw) || raw;
  const out = []; for (let v = Math.floor(lo / step) * step; v <= hi + step * 0.999; v += step) { out.push(+v.toFixed(10)); if (v >= hi) break; }
  return out;
}
// Summary card: one topic, label/value rows (dark header, pale body).
const goTo = kind => document.getElementById("sec-" + kind)?.scrollIntoView({ behavior: "smooth", block: "start" });
// Overview card for one section: header in the section's color (click to jump there), what the section holds, then
// its headline numbers. cols: optional value-column headings (rows are [label, value, color, value2, color2]).
function SummaryCard({ kind, title, rows, cols }) {
  const c = SECTION[kind];
  const val = (v, color, k) => <span key={k} style={{ fontWeight: 700, color: color || INK, whiteSpace: "nowrap", textAlign: "right" }}>{v}</span>;
  return (
    <div style={{ border: `1px solid ${c.color}40`, borderRadius: 6, overflow: "hidden", background: PANEL, minWidth: 0, display: "flex", flexDirection: "column" }}>
      <div onClick={() => goTo(kind)} title={`Go to ${title}`} style={{ background: c.color, color: "#fff", padding: "7px 12px", cursor: "pointer", display: "flex", justifyContent: "space-between", gap: 8 }}>
        <span style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em", textTransform: "uppercase" }}>{title}</span>
        <span style={{ fontSize: 11, opacity: 0.85 }}>↓</span></div>
      <div style={{ background: c.tint, color: INK2, fontSize: 12, lineHeight: 1.4, padding: "6px 12px" }}>{SECTION_DESC[kind]}</div>
      <div style={{ padding: "6px 12px 8px", display: "grid", gridTemplateColumns: cols ? "1fr auto auto" : "1fr auto", columnGap: 16, rowGap: 6, fontSize: 13, alignItems: "baseline" }}>
        {cols && <><span />{cols.map(h => <span key={h} style={{ textAlign: "right", fontSize: 11, color: INK3, textTransform: "uppercase", letterSpacing: "0.05em" }}>{h}</span>)}</>}
        {rows.map(([l, v, color, v2, color2]) => <Fragment key={l}><span style={{ color: INK2 }}>{l}</span>{val(v, color, "a")}{cols && val(v2, color2, "b")}</Fragment>)}
      </div>
    </div>
  );
}
// Page sections: each a tinted block with its own colored header band.
const SECTION = {
  overview:  { color: "#2f3742", tint: "#eef0f3" },
  workload:  { color: "#1d5e6e", tint: "#eaf3f4" },
  fleet:     { color: "#1c3d5a", tint: "#ebf0f5" },
  economics: { color: "#2a5e3c", tint: "#ebf4ee" },
  planning:  { color: "#6b2f57", tint: "#f7eef3" },
  algorithm: { color: "#4a3d73", tint: "#f0eef6" },
  scenario:  { color: "#6a5530", tint: "#f5f1e9" },
};
const SECTION_DESC = {
  overview: "This hour at a glance, and how demand was matched to supply.",
  workload: "What customers ask for and what gets served, by speed tier, use case, region and LLM.",
  fleet: "Which accelerators run the work, where they sit on the speed × throughput curve, and what is contracted.",
  economics: "Revenue, cost and profit: over time, by segment and per token.",
  algorithm: "How work is matched to accelerators each hour, and how reserved capacity is chosen.",
  scenario: "The inputs: demand, supply, contracts and token prices.",
};
const SectionColor = createContext(null);
function Section({ kind, title, sub = SECTION_DESC[kind], right, children }) {
  const c = SECTION[kind];
  return (
    <section id={"sec-" + kind} style={{ scrollMarginTop: 70, marginTop: 40, background: `color-mix(in srgb, ${c.color} 5%, #fff)`, border: `2px solid ${c.color}`, borderLeftWidth: 8, borderRadius: 8, overflow: "hidden", boxShadow: "0 2px 10px rgba(24,32,42,0.10)" }}>
      <div style={{ background: c.color, color: "#fff", padding: "10px 16px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
        <div><span style={{ fontFamily: D, fontWeight: 800, fontSize: 17, letterSpacing: "0.06em", textTransform: "uppercase" }}>{title}</span>
          {sub && <span style={{ fontSize: 13, opacity: 0.85, marginLeft: 12 }}>{sub}</span>}</div>
        {right}
      </div>
      <div style={{ padding: 14 }}><SectionColor.Provider value={c.color}>{children}</SectionColor.Provider></div>
    </section>
  );
}
// Lettered box: a light header bar in its section's color, then the content.
// Lettered box: a light header bar in its section's color (click the title to collapse or expand), then the content.
function Panel({ letter, title, right, children, style, defaultOpen = true, collapsed }) {
  const color = useContext(SectionColor) || ACC;
  const [open, setOpen] = useState(collapsed == null ? defaultOpen : !collapsed);
  useEffect(() => { if (collapsed != null) setOpen(!collapsed); }, [collapsed]);   // a parent can collapse or reopen it
  return (
    <div style={{ background: PANEL, border: `1px solid ${color}80`, borderRadius: 6, minWidth: 0, overflow: "hidden", boxShadow: "0 1px 5px rgba(24,32,42,0.13)", ...style }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", padding: "8px 16px", background: `${color}40`, borderBottom: open ? `1px solid ${color}66` : "none" }}>
        <div onClick={() => setOpen(o => !o)} title={open ? "Collapse" : "Expand"} style={{ fontFamily: D, fontWeight: 700, fontSize: 15, color: INK, cursor: "pointer", userSelect: "none" }}>
          <span style={{ color: INK4, display: "inline-block", width: 16, fontSize: 12 }}>{open ? "▾" : "▸"}</span>{letter && <span style={{ display: "inline-block", minWidth: 20, textAlign: "center", background: color, color: "#fff", borderRadius: 4, padding: "0 5px", marginRight: 9, fontSize: 13 }}>{letter}</span>}{title}</div>
        {open && right}
      </div>
      {open && <div style={{ padding: "12px 16px 14px" }}>{children}</div>}
    </div>
  );
}
const Grid = ({ min = 440, gap = 16, children, style }) => <div style={{ display: "grid", gridTemplateColumns: `repeat(auto-fit, minmax(min(${min}px, 100%), 1fr))`, gap, alignItems: "start", ...style }}>{children}</div>;
function Pill({ active, onClick, children, title }) {
  return <button onClick={onClick} title={title} style={{ fontFamily: F, fontSize: 12, fontWeight: 600, padding: "3px 10px", borderRadius: 14, cursor: "pointer",
    border: `1px solid ${active ? ACC : LINE}`, background: active ? ACC : PANEL, color: active ? "#fff" : INK2, whiteSpace: "nowrap" }}>{children}</button>;
}
const Pills = ({ value, onChange, options, label }) => (
  <div style={{ display: "flex", gap: 5, alignItems: "center", flexWrap: "wrap", fontSize: 12, color: INK3 }}>
    {label && <span style={{ marginRight: 2 }}>{label}</span>}
    {options.map(([k, l]) => <Pill key={k} active={value === k} onClick={() => onChange(k)}>{l}</Pill>)}
  </div>
);
// Profit heatmap: one row per segment, one cell per day; green = profit, red = loss. Rows expand to sub-segments.
const HEAT_LO = [241, 242, 244], HEAT_POS = [44, 122, 90], HEAT_NEG = [180, 71, 47];
const HEAT_REV = [31, 90, 133], HEAT_COST = [106, 85, 48];
const heat = (v, seq) => { if (v == null) return "#fafbfc"; const a = Math.min(1, Math.abs(v)), to = seq === "rev" ? HEAT_REV : seq === "cost" ? HEAT_COST : v >= 0 ? HEAT_POS : HEAT_NEG; return `rgb(${HEAT_LO.map((f, i) => Math.round(f + (to[i] - f) * a)).join(",")})`; };
// today = column of the shown hour; bin = days per column.
function ProfitHeat({ data, metric, setMetric, open, setOpen, today, onSeek, subName, openKey, bin = 1 }) {
  const Dn = data.rows[0]?.rev.length ?? S.DAYS, unitName = bin > 1 ? "week" : "day";
  const val = (r, d) => { const p = r.rev[d] - r.cost[d];
    if (metric === "rev") return r.rev[d] > 0 ? r.rev[d] / data.maxRev : null;
    if (metric === "cost") return r.cost[d] > 0 ? r.cost[d] / data.maxCost : null;
    if (metric === "profit") return r.rev[d] || r.cost[d] ? p / data.maxAbs : null;
    return r.rev[d] > 0 ? p / r.rev[d] / 0.5 : r.cost[d] > 0 ? -1 : null; };   // margin, full color at ±50%
  const tip = (r, d) => { const w = when(d * 24), p = r.rev[d] - r.cost[d];
    return `${r.label} — ${bin > 1 ? `Week ${d + 1}` : `Day ${d + 1} (${w.dow})`}\nRevenue ${fmtUSD(r.rev[d])} · cost ${fmtUSD(r.cost[d])}\nProfit ${fmtUSD(p)}${r.rev[d] > 0 ? ` (${pct(p, r.rev[d])} margin)` : ""}`; };
  const lossDays = r => { let n = 0; for (let d = 0; d < Dn; d++) if (r.rev[d] - r.cost[d] < 0) n++; return n; };
  const Row = ({ r, depth, k }) => {
    const isOpen = open[k], canOpen = depth === 0 && r.subs.length > 0, ld = lossDays(r);
    return (
      <div style={{ display: "grid", gridTemplateColumns: "minmax(150px, 230px) 1fr 76px 64px", gap: 10, alignItems: "center", padding: "2px 0" }}>
        <div onClick={canOpen ? () => setOpen(o => ({ ...o, [k]: !o[k] })) : undefined}
          style={{ fontSize: depth ? 12 : 13, fontWeight: depth ? 400 : 600, color: depth ? INK2 : INK, paddingLeft: depth ? 26 : 0, cursor: canOpen ? "pointer" : "default", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis", fontStyle: r.key === "_idle" ? "italic" : undefined }}>
          {depth === 0 && <span style={{ color: INK4, display: "inline-block", width: 14 }}>{canOpen ? (isOpen ? "▾" : "▸") : ""}</span>}<Swatch color={r.color} size={depth ? 7 : 9} />{r.label}
        </div>
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${Dn}, 1fr)`, gap: 1 }}>
          {Array.from({ length: Dn }, (_, d) => <div key={d} title={tip(r, d)} onClick={() => onSeek(d * bin * 24 + 12)}
            style={{ height: depth ? 14 : 18, background: heat(val(r, d), metric), cursor: "pointer", borderRadius: 2, outline: d === today ? `1.5px solid ${INK}` : undefined, outlineOffset: -1 }} />)}
        </div>
        <div style={{ textAlign: "right", fontSize: depth ? 12 : 13, fontWeight: depth ? 500 : 700, color: r.profit >= 0 ? GOOD : NEG }}>{fmtUSD(r.profit)}</div>
        <div style={{ textAlign: "right", fontSize: 12, color: ld > Dn / 2 ? NEG : ld ? INK2 : INK4 }}>{ld ? `${ld} / ${Dn}` : "—"}</div>
      </div>);
  };
  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 8 }}>
        <Pills label="Color by" value={metric} onChange={setMetric} options={[["rev", "Revenue"], ["cost", "Cost"], ["profit", "Profit $"], ["margin", "Profit %"]]} />
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: INK3 }}>
          <span>{{ rev: "$0", cost: "$0", profit: `−${fmtUSD(data.maxAbs)}`, margin: "−50%" }[metric]}</span>
          <div style={{ width: 140, height: 10, borderRadius: 2, background: metric === "rev" || metric === "cost" ? `linear-gradient(90deg, ${heat(0, metric)}, ${heat(1, metric)})` : `linear-gradient(90deg, ${heat(-1)}, ${heat(0)}, ${heat(1)})` }} />
          <span>{{ rev: `${fmtUSD(data.maxRev)}/${unitName}`, cost: `${fmtUSD(data.maxCost)}/${unitName}`, profit: `+${fmtUSD(data.maxAbs)}`, margin: "+50%" }[metric]}</span>
          <span style={{ marginLeft: 10 }}>Click a row for its {subName}s; click a {unitName} to open it.</span>
        </div>
      </div>
      <div style={{ overflowX: "auto" }}><div style={{ minWidth: 640 }}>
        <div style={{ display: "grid", gridTemplateColumns: "minmax(150px, 230px) 1fr 76px 64px", gap: 10, alignItems: "end", fontSize: 11, color: INK3, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.05em", paddingBottom: 4, borderBottom: `1px solid ${LINE}`, marginBottom: 4 }}>
          <span>Segment</span>
          <div style={{ display: "grid", gridTemplateColumns: `repeat(${Dn}, 1fr)`, gap: 1, textTransform: "none", letterSpacing: 0, fontWeight: 500 }}>
            {Array.from({ length: Dn }, (_, d) => { const we = bin === 1 && S.isWeekend(d * 24), lab = bin === 1 || Dn <= 26 || d % 4 === 0;
              return <div key={d} style={{ textAlign: "center", color: we ? INK4 : INK3, borderBottom: we ? `2px solid ${LINE}` : "2px solid transparent", fontSize: Dn > 40 ? 9 : 11 }}>{lab ? (bin > 1 ? `W${d + 1}` : d + 1) : ""}</div>; })}
          </div>
          <span style={{ textAlign: "right" }}>{bin > 1 ? "Horizon" : "Month"}</span><span style={{ textAlign: "right" }}>Loss {unitName}s</span>
        </div>
        {data.rows.map(r => { const k = openKey + "|" + r.key;
          return <div key={k}><Row r={r} depth={0} k={k} />{open[k] && r.subs.map(q => <Row key={q.key} r={q} depth={1} k={k + "|" + q.key} />)}</div>; })}
      </div></div>
    </div>
  );
}
const sel = { fontFamily: F, fontSize: 12, height: 26, borderRadius: 6, border: `1px solid ${LINE}`, background: PANEL, color: INK2, padding: "0 6px", marginLeft: 4 };

// Unit economics: per segment, price per 1M output tokens (tick) against the cost stack per 1M.
const UE_PARTS = [["prod", "Compute at full replicas", "#5b7083"], ["slack", "Part-filled replicas", "#e0a43a"], ["idle", "Reserved idle", "#b9c1c9"], ["down", "Reserved down", "#d9dde2"]];
function UnitEcon({ rows, idle, totTok }) {
  const per = (r, k) => (r.tok > 0 ? r[k] / r.tok * 1e6 : 0);
  const rs = rows.filter(r => r.tok > 0).map(r => ({ ...r, price: per(r, "rev"), stack: UE_PARTS.map(([k]) => per(r, k)) }))
    .map(r => ({ ...r, cost1: r.stack.reduce((a, b) => a + b, 0) })).map(r => ({ ...r, profit1: r.price - r.cost1 }))
    .sort((a, b) => b.profit1 - a.profit1);
  const idle1 = totTok > 0 ? idle / totTok * 1e6 : 0;
  const max = Math.max(0.01, ...rs.map(r => Math.max(r.price, r.cost1)));
  const X = v => `${v / max * 100}%`;
  return (
    <div>
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 11, color: INK3, marginBottom: 8 }}>
        <span><span style={{ display: "inline-block", width: 2, height: 12, background: INK, marginRight: 6, verticalAlign: "middle" }} />Price (what a token sells for)</span>
        {UE_PARTS.map(([k, l, c]) => <span key={k}><Swatch color={c} />{l}</span>)}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "minmax(140px, 200px) 1fr 70px 70px 80px 70px", gap: "4px 10px", alignItems: "center", fontSize: 12 }}>
        {["Segment", "", "Price", "Cost", "Profit", "Tokens"].map((x, i) => <div key={i} style={{ fontSize: 11, fontWeight: 600, color: INK3, textTransform: "uppercase", letterSpacing: "0.05em", textAlign: i < 2 ? "left" : "right" }}>{x}</div>)}
        {rs.map(r => { let acc = 0;
          return [
            <div key={r.key + "l"} style={{ fontWeight: 600, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}><Swatch color={r.color} />{r.label}</div>,
            <div key={r.key + "b"} style={{ position: "relative", height: 16, background: "#f4f6f8", borderRadius: 3 }}
              title={`${r.label}\nPrice ${fmtPerM(r.price)} per 1M\n` + UE_PARTS.map(([k, l], i) => `${l}: ${fmtPerM(r.stack[i])}`).join("\n")}>
              {r.stack.map((v, i) => { const left = acc; acc += v; return v > 0 && <div key={i} style={{ position: "absolute", left: X(left), width: X(v), top: 2, bottom: 2, background: UE_PARTS[i][2] }} />; })}
              <div style={{ position: "absolute", left: X(r.price), top: -2, bottom: -2, width: 2, background: INK }} />
            </div>,
            <div key={r.key + "p"} style={{ textAlign: "right" }}>{fmtPerM(r.price)}</div>,
            <div key={r.key + "c"} style={{ textAlign: "right" }}>{fmtPerM(r.cost1)}</div>,
            <div key={r.key + "m"} style={{ textAlign: "right", fontWeight: 700, color: r.profit1 >= 0 ? GOOD : NEG }}>{(r.profit1 < 0 ? "−" : "") + fmtPerM(Math.abs(r.profit1))}</div>,
            <div key={r.key + "t"} style={{ textAlign: "right", color: INK3 }}>{fmtN(r.tok)}</div>,
          ]; })}
      </div>
      {idle1 > 0 && <div style={{ fontSize: 12, color: INK3, marginTop: 8 }}>Plus reserved hours that ran nothing: {fmtUSD(idle)}, or {fmtPerM(idle1)} per 1M across all tokens served — not tied to any one workload (switch to a Hardware view to place it).</div>}
    </div>
  );
}

// Profit matrix: two attributes at a time; cells colored by the chosen measure, totals on the edges.
function ProfitMatrix({ m, metric }) {
  const val = c => { if (!c) return null; const p = c.rev - c.cost;
    if (metric === "rev") return c.rev > 0 ? c.rev / m.maxRev : null;
    if (metric === "cost") return c.cost > 0 ? c.cost / m.maxCost : null;
    if (metric === "profit") return p / m.maxAbs;
    if (metric === "per") return c.tok > 0 ? p / c.tok * 1e6 / m.maxPer : (c.cost > 0 ? -1 : null);
    return c.rev > 0 ? p / c.rev / 0.5 : c.cost > 0 ? -1 : null; };
  const txt = c => { if (!c) return ""; const p = c.rev - c.cost;
    if (metric === "rev") return fmtUSD(c.rev); if (metric === "cost") return fmtUSD(c.cost); if (metric === "profit") return fmtUSD(p);
    if (metric === "per") return c.tok > 0 ? (p < 0 ? "−" : "") + fmtPerM(Math.abs(p / c.tok * 1e6)) : "—";
    return c.rev > 0 ? pct(p, c.rev) : "—"; };
  const seq = metric === "rev" || metric === "cost" ? metric : null, dense = m.cols.length > 12;
  const tip = (r, c, x) => x ? `${r.label} × ${c.label}\nRevenue ${fmtUSD(x.rev)} · cost ${fmtUSD(x.cost)}\nProfit ${fmtUSD(x.rev - x.cost)}${x.rev > 0 ? ` (${pct(x.rev - x.cost, x.rev)})` : ""}\n${fmtN(x.tok)} tokens` : `${r.label} × ${c.label}: nothing`;
  const ink = v => (v != null && Math.abs(v) > 0.55 ? "#fff" : INK);
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ borderCollapse: "separate", borderSpacing: 2, fontSize: dense ? 10 : 12, minWidth: "100%" }}>
        <thead><tr><th />{m.cols.map(c => <th key={c.key} style={{ fontWeight: 600, color: INK2, padding: "2px 4px", whiteSpace: "nowrap", fontSize: dense ? 10 : 11 }}>{c.color && <Swatch color={c.color} size={7} />}{c.label}</th>)}
          <th style={{ fontWeight: 700, color: INK, padding: "2px 6px", fontSize: 11 }}>Total</th></tr></thead>
        <tbody>
          {m.rows.map(r => (
            <tr key={r.key}>
              <td style={{ fontWeight: 600, whiteSpace: "nowrap", paddingRight: 8 }}>{r.color && <Swatch color={r.color} />}{r.label}</td>
              {m.cols.map(c => { const x = m.cell[r.key + "§" + c.key], v = val(x);
                return <td key={c.key} title={tip(r, c, x)} style={{ background: heat(v, seq), color: ink(v), textAlign: "center", padding: dense ? "5px 2px" : "6px 6px", borderRadius: 3, whiteSpace: "nowrap", minWidth: dense ? 34 : 56 }}>{dense ? "" : txt(x)}</td>; })}
              <td title={tip(r, { label: "all" }, r)} style={{ background: heat(val(r), seq), color: ink(val(r)), textAlign: "center", padding: "6px 6px", borderRadius: 3, fontWeight: 700, whiteSpace: "nowrap" }}>{txt(r)}</td>
            </tr>))}
          <tr><td style={{ fontWeight: 700, paddingRight: 8 }}>Total</td>
            {m.cols.map(c => <td key={c.key} title={tip({ label: "all" }, c, c)} style={{ background: heat(val(c), seq), color: ink(val(c)), textAlign: "center", padding: dense ? "5px 2px" : "6px 6px", borderRadius: 3, fontWeight: 700, whiteSpace: "nowrap" }}>{dense ? "" : txt(c)}</td>)}
            <td /></tr>
        </tbody>
      </table>
      {dense && <div style={{ fontSize: 11, color: INK3, marginTop: 4 }}>Many columns: hover a cell for its numbers.</div>}
    </div>
  );
}

// Scenario table: monthly growth and probability for Down / Base / Up; one of them drives the hourly simulation.
const TERM_COLOR = { 12: "#8a6d1f", 36: "#1f5a85", 60: "#5b3f8c" };
const SCEN_COLOR = { down: "#b4472f", base: "#1f5a85", up: "#2c7a5a" };
function ScenarioTable({ scen, onField, simScen, setSimScen }) {
  const cell = { width: 54, padding: "2px 5px", fontSize: 12, fontFamily: F, textAlign: "right", border: `1px solid ${LINE}`, borderRadius: 4, background: "#fffdf5", color: "#1a4fb0" };
  const num = (x, f, min, max) => <input type="number" min={min} max={max} step={1} defaultValue={x[f]} key={x.key + f + x[f]} style={cell}
    onBlur={e => { const v = parseFloat(e.target.value); if (isFinite(v) && v >= min && v <= max && v !== x[f]) onField(x.key, f, v); }} onKeyDown={e => { if (e.key === "Enter") e.target.blur(); }} />;
  const tot = scen.reduce((a, x) => a + x.p, 0);
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ fontSize: 11, fontWeight: 600, color: INK3, letterSpacing: "0.06em", textTransform: "uppercase", marginBottom: 4 }}>Demand scenarios</div>
      <table style={{ ...table, fontSize: 12 }}>
        <thead><tr><th style={th("left")} /><th style={th()}>Growth / mo<br />(year 1)</th><th style={th()}>Probability</th><th style={th("center")}>Simulate</th></tr></thead>
        <tbody>{scen.map(x => (
          <tr key={x.key}><td style={td({ textAlign: "left", fontWeight: 600, color: SCEN_COLOR[x.key] })}>{x.label}</td>
            <td style={td({ padding: "3px 6px" })}>{num(x, "growth", -20, 60)} %</td>
            <td style={td({ padding: "3px 6px" })}>{num(x, "p", 0, 100)} %</td>
            <td style={td({ textAlign: "center" })}><input type="radio" checked={simScen === x.key} onChange={() => setSimScen(x.key)} aria-label={`Simulate ${x.label}`} /></td></tr>))}</tbody>
      </table>
      <div style={{ fontSize: 11, color: tot === 100 ? INK3 : NEG, marginTop: 3, lineHeight: 1.4 }}>{tot === 100 ? "The hourly month runs the selected scenario; the commitment plan weighs all three. After month 12 each keeps growing at half its rate in year 2, a quarter in year 3, and so on." : `Probabilities add to ${tot}% — they are rescaled to 100%.`}</div>
    </div>
  );
}

// Reserved terms: discount against on-demand for 1-, 3- and 5-year contracts.
function TermTable({ terms, onDisc }) {
  const cell = { width: 54, padding: "2px 5px", fontSize: 12, fontFamily: F, textAlign: "right", border: `1px solid ${LINE}`, borderRadius: 4, background: "#fffdf5", color: "#1a4fb0" };
  return (
    <div style={{ marginBottom: 12 }}>
      <table style={{ ...table, fontSize: 12 }}>
        <thead><tr><th style={th("left")}>Term</th><th style={th()}>Discount vs on-demand</th></tr></thead>
        <tbody>{terms.map(x => (
          <tr key={x.months}><td style={td({ textAlign: "left", fontWeight: 600, color: TERM_COLOR[x.months] })}>{S.termLabel(x.months)}</td>
            <td style={td({ padding: "3px 6px" })}><input type="number" min={0} max={90} step={1} defaultValue={x.disc} key={x.months + "_" + x.disc} style={cell}
              onBlur={e => { const v = parseFloat(e.target.value); if (isFinite(v) && v >= 0 && v <= 90 && v !== x.disc) onDisc(x.months, v); }} onKeyDown={e => { if (e.key === "Enter") e.target.blur(); }} /> %</td></tr>))}</tbody>
      </table>
    </div>
  );
}

// Commitment table with an expandable probability-of-use chart per bucket.
// off (on-demand only): no contracts are signed, so every bucket shows zero.
function PlanTable({ plan, all, open, setOpen, off }) {
  const zero = r => ({ ...r, Q: 0, term: null, cost: 0, prepay: 0, ev: 0, perScen: r.perScen.map(x => ({ ...x, value: 0 })) });
  const rows = off ? [...new Map(plan.rows.filter(r => r.Q > 0).map(r => [r.key.split("|").slice(0, 3).join("|"), zero(r)])).values()]
    : all ? plan.rows : plan.rows.filter(r => r.Q > 0), cols = 7 + plan.scenarios.length;
  const T = off ? { ...plan.tot, Q: 0, cost: 0, prepay: 0, ev: 0, byTerm: [], perScen: plan.tot.perScen.map(x => ({ ...x, value: 0 })) } : plan.tot;
  const money = v => (off ? <span style={{ color: INK4 }}>$0</span> : fmtUSD(v));
  return (
    <div>
    {off && <div style={{ fontSize: 13, color: INK2, marginBottom: 10 }}><b style={{ color: INK }}>On-demand only:</b> no reserved contracts are signed, so every value below is zero. Choose Both or Reserved only under Scenario → Supply to see the plan.</div>}
    {!off && plan.prepayPct > 0 && T.cash != null && <div style={{ fontSize: 13, color: INK2, marginBottom: 10 }}>
      Prepayment at signing ({plan.prepayPct}%): <b style={{ color: INK }}>{fmtUSD(T.prepay)}</b> of <b style={{ color: INK }}>{fmtUSD(Math.max(0, T.cash))}</b> cash at the end of the month (unused capital plus earnings).
      {T.limited ? <> Cash is the limit — without it the plan would prepay {fmtUSD(T.prepayUnlimited)}, so the commitments with the least expected gain per prepaid dollar were dropped.</> : " Cash is not the limit."}</div>}
    <div style={{ overflowX: "auto" }}>
      <table style={table}>
        <thead><tr><th style={th("left")}>Accelerator · region · vendor</th><th style={th()}>Recommended new<br /><span style={{ fontWeight: 500, textTransform: "none" }}>need now: avg · peak</span></th><th style={th("left")}>Term</th>
          <th style={th()}>$ / accel-hour<br /><span style={{ fontWeight: 500, textTransform: "none" }}>value used · reserved<br />rate · resale idle</span></th><th style={th()}>Break-even<br />utilization</th><th style={th()}>Contract cost<br /><span style={{ fontWeight: 500, textTransform: "none" }}>whole term · prepaid</span></th>
          <th style={th()}>Expected<br />net gain</th>{plan.scenarios.map(sc => <th key={sc.key} style={{ ...th(), color: SCEN_COLOR[sc.key] }}>{sc.label}</th>)}</tr></thead>
        <tbody>
          {rows.length === 0 && !off && <tr><td colSpan={cols} style={td({ textAlign: "left", color: INK3 })}>No new commitment pays for itself under these assumptions.</td></tr>}
          {rows.map(r => { const o = open[r.key];
            return [<tr key={r.key} onClick={off ? undefined : () => setOpen(x => ({ ...x, [r.key]: !x[r.key] }))} style={{ cursor: off ? "default" : "pointer" }}>
              <td style={td({ textAlign: "left", fontWeight: 600, whiteSpace: "normal", minWidth: 220 })}><span style={{ color: INK4, display: "inline-block", width: 14 }}>{off ? "" : o ? "▾" : "▸"}</span><Swatch color={CHIP_COLOR[r.chip]} />{shortOf(r.chip)} · {r.region} · {r.vendor}<div style={{ fontWeight: 400, fontSize: 11, color: INK3, paddingLeft: 30 }}>{S.CLUSTER_CLASSES[r.ci].label}{off ? "" : ` · ${r.rateBasis}`}</div></td>
              <td style={td()}><span style={{ fontWeight: 700, color: r.Q > 0 ? SECTION.fleet.color : INK4 }}>{r.Q > 0 ? `+${r.Q.toLocaleString()}` : "0"}</span>
                {!off && <div style={{ fontSize: 11, color: INK3 }}>{fmtN(r.mean)} · {fmtN(r.peak)}</div>}</td>
              <td style={td({ textAlign: "left", fontWeight: 600, color: r.term ? TERM_COLOR[r.term] || INK : INK4 })}>{r.term ? S.termLabel(r.term) : "—"}</td>
              <td style={td({ color: off ? INK4 : INK2 })}>{off ? "—" : `${fmtHr(r.v)} · ${fmtHr(r.rate)} · ${fmtHr(r.sal)}`}</td>
              <td style={td({ color: off ? INK4 : INK2 })}>{off || r.frac >= 1 ? "—" : pct(r.frac, 1)}</td>
              <td style={td()}>{off ? money(0) : r.Q > 0 ? <>{fmtUSD(r.cost)}<div style={{ fontSize: 11, color: INK3 }}>{fmtUSD(r.prepay)}</div></> : "—"}</td>
              <td style={td({ fontWeight: 700, color: r.ev >= 0 ? GOOD : NEG })}>{off ? money(0) : r.Q > 0 ? fmtUSD(r.ev) : "—"}</td>
              {r.perScen.map(x => <td key={x.key} style={td({ color: x.value >= 0 ? GOOD : NEG })}>{off ? money(0) : r.Q > 0 ? fmtUSD(x.value) : "—"}</td>)}
            </tr>,
            o && !off && <tr key={r.key + "_c"}><td colSpan={cols} style={{ padding: "8px 12px 14px", background: TINT }}><UseCurve r={r} plan={plan} /></td></tr>];
          })}
          {(rows.length > 0 || off) && <tr style={{ borderTop: `2px solid ${INK}` }}>
            <td style={td({ textAlign: "left", fontWeight: 700 })}>Total</td>
            <td style={td({ fontWeight: 700 })}>{T.Q ? `+${T.Q.toLocaleString()}` : "0"}</td>
            <td style={td({ textAlign: "left", fontSize: 11, color: INK2, whiteSpace: "normal" })}>{T.byTerm.filter(x => x.Q).map(x => <div key={x.months} style={{ whiteSpace: "nowrap" }}><span style={{ color: TERM_COLOR[x.months], fontWeight: 600 }}>{S.termLabel(x.months)}</span> +{x.Q.toLocaleString()}</div>)}</td><td style={td()} /><td style={td()} />
            <td style={td({ fontWeight: 700 })}>{money(T.cost)}{!off && <div style={{ fontSize: 11, fontWeight: 400, color: INK3 }}>{fmtUSD(T.prepay)}</div>}</td>
            <td style={td({ fontWeight: 700, color: T.ev >= 0 ? GOOD : NEG })}>{money(T.ev)}</td>
            {T.perScen.map(x => <td key={x.key} style={td({ fontWeight: 700, color: x.value >= 0 ? GOOD : NEG })}>{money(x.value)}</td>)}</tr>}
        </tbody>
      </table>
    </div>
    <ul style={{ fontSize: 12, color: INK3, lineHeight: 1.55, margin: "10px 0 0", paddingLeft: 18 }}>
      <li><b style={{ color: INK2 }}>Newsvendor rule:</b> sign up to the level where the next accelerator is used in just enough hours to pay for itself — its <b>break-even utilization</b> = (reserved rate − resale) ÷ (value used − resale).</li>
      <li><b style={{ color: INK2 }}>Value used:</b> the on-demand price that hour avoids, or — when on-demand is sold out or can't host the replica — the additional revenue from customers that would otherwise be turned away.</li>
      <li><b style={{ color: INK2 }}>Contract cost</b> is the total paid over the term; <b style={{ color: INK2 }}>expected net gain</b> and the scenario columns are value minus that cost, so a positive number means the contract pays for itself.</li>
      <li><b style={{ color: INK2 }}>Prepayment:</b> vendors take {plan.prepayPct}% of the contract value at signing, paid from cash on hand; the rest is paid over the term.</li>
      <li><b style={{ color: INK2 }}>Term:</b> capacity is added one cluster at a time from the bottom up; each takes the 1-, 3- or 5-year term with the highest expected gain per hour.</li>
      {!off && <li>Click a row for its probability-of-use curve: the commitment stops where it crosses break-even.</li>}
    </ul>
    </div>
  );
}

// Probability that the k-th new reserved accelerator has work, by scenario and blended, against the break-even
// probability; the commitment stops where the blended curve meets it.
function UseCurve({ r, plan }) {
  const [wrap, W] = useWidth(700);
  const h = 190, P = { l: 44, r: 12, t: 10, b: 30 }, kMax = r.curve[r.curve.length - 1].k || 1;
  const x = k => P.l + k / kMax * (W - P.l - P.r), y = p => P.t + (1 - p) * (h - P.t - P.b);
  const path = f => r.curve.map((c, i) => `${i ? "L" : "M"}${x(c.k).toFixed(1)},${y(f(c)).toFixed(1)}`).join("");
  return (
    <div ref={wrap}>
      <Legend items={[...plan.scenarios.map(sc => ({ key: sc.key, label: sc.label, color: SCEN_COLOR[sc.key] })), { key: "all", label: "Blended", color: INK }, { key: "be", label: "Break-even", color: GOLD, dash: "4,3" }]} />
      <svg width={W} height={h} style={{ display: "block" }}>
        {[0, 0.25, 0.5, 0.75, 1].map(p => <g key={p}><line x1={P.l} x2={W - P.r} y1={y(p)} y2={y(p)} stroke={LINE} strokeWidth={0.6} /><text x={P.l - 6} y={y(p) + 4} textAnchor="end" fontSize={11} fill={INK3}>{p * 100}%</text></g>)}
        {niceTicks(0, kMax, 5).filter(k => k <= kMax).map(k => <text key={k} x={x(k)} y={h - 12} textAnchor="middle" fontSize={11} fill={INK3}>{fmtN(k)}</text>)}
        <text x={(P.l + W - P.r) / 2} y={h - 1} textAnchor="middle" fontSize={11} fill={INK3}>new reserved accelerators</text>
        {plan.scenarios.map((sc, si) => <path key={sc.key} d={path(c => c.byS[si])} fill="none" stroke={SCEN_COLOR[sc.key]} strokeWidth={1.5} opacity={0.8} />)}
        <path d={path(c => c.p)} fill="none" stroke={INK} strokeWidth={2.5} />
        {r.frac < 1 && <line x1={P.l} x2={W - P.r} y1={y(r.frac)} y2={y(r.frac)} stroke={GOLD} strokeWidth={1.5} strokeDasharray="4,3" />}
        {r.Q > 0 && <><rect x={x(r.kb)} width={x(r.kb + r.Q) - x(r.kb)} y={P.t} height={h - P.t - P.b} fill={SECTION.planning.color} opacity={0.08} />
          <line x1={x(r.kb + r.Q)} x2={x(r.kb + r.Q)} y1={P.t} y2={h - P.b} stroke={SECTION.planning.color} strokeWidth={2} /><text x={x(r.kb + r.Q) + 4} y={P.t + 10} fontSize={11} fontWeight={700} fill={SECTION.planning.color}>{r.kb ? `${r.kb}–${r.kb + r.Q}` : `commit ${r.Q}`} · {S.termLabel(r.term)}</text></>}
      </svg>
      <div style={{ fontSize: 11, color: INK3 }}>Share of hours over the {r.term ? S.termLabel(r.term) : S.termLabel(plan.terms[0].months)} term (months {plan.lead + 1}–{plan.lead + (r.term || plan.terms[0].months)}) in which the k-th new accelerator would have work, after reserved capacity in place{r.kb ? ` and the ${r.kb} new accelerators on longer terms below this one` : ""}. Additional revenue per accelerator-hour when this work would otherwise be turned away: {fmtHr(r.revAcc)}{r.od != null ? `; on-demand price avoided when on-demand has room: ${fmtHr(r.od)}` : "; on-demand can't host this cluster size"}.</div>
    </div>
  );
}

// Operating points over the month for one LLM × accelerator. Curves: the roofline model for the mix of requests
// served on it, one per replica width used (batch sizes on replicas of exactly that many accelerators). Points: where
// each group's work actually ran, hour by hour — a part-full replica runs a smaller batch, so its users get more speed
// and each accelerator makes fewer tokens.
const TIER_DASH = { economy: "2,3", standard: "5,3", fast: "9,3" };
const OP_GROUP = {
  tier: r => [r.ti, TIER_NAME[r.ti], TIER_COLOR[r.ti]],
  profile: r => [r.pr, PROFILE_LABEL[r.pr], PROFILE_COLOR[r.pr]],
  region: r => [r.rg, r.rg, REGION_COLOR[r.rg]],
};
function OpPoints({ data, hour, onSeek }) {
  const [wrap, W] = useWidth(800);
  const models = [...new Set(data.map(d => d.model))];
  const [model, setModel] = useState(data.some(d => d.model === "gptoss_120b") ? "gptoss_120b" : data[0]?.model);
  const chips = data.filter(d => d.model === model).map(d => d.chip);
  const [chipSel, setChip] = useState("H100_SXM");
  const [by, setBy] = useState("profile");
  const chip = chips.includes(chipSel) ? chipSel : chips[0];
  const combo = data.find(d => d.model === model && d.chip === chip);
  const view = useMemo(() => {
    if (!combo) return null;
    const mix = { model, ...combo.mix };
    const widths = [...combo.widths].sort((a, b) => a - b), curves = new Map(widths.map(w => [w, S.widthCurve(chip, mix, w)]));
    // per group × width: the realized point every hour
    const N = combo.hours.length, series = new Map();
    combo.hours.forEach((recs, t) => {
      const agg = new Map();
      for (const r of recs) { const [g, label, color] = OP_GROUP[by](r), k = g + "|" + r.w; let x = agg.get(k); if (!x) agg.set(k, (x = { g, label, color, w: r.w, tok: 0, acc: 0 })); x.tok += r.tok; x.acc += r.acc; }
      for (const [k, x] of agg) {
        const cv = curves.get(x.w), y = Math.min(x.tok / x.acc, cv[0]?.perAccel ?? Infinity), u = S.speedAt(cv, y);   // the request mix is a month average, so cap at the curve
        let s = series.get(k); if (!s) series.set(k, (s = { key: k, g: x.g, label: x.label, color: x.color, w: x.w, pts: new Array(N).fill(null) }));
        s.pts[t] = { u, y, tok: x.tok, acc: x.acc };
      }
    });
    const tokMax = Math.max(1e-9, ...[...series.values()].flatMap(s => s.pts.filter(Boolean).map(p => p.tok)));
    const yLo = Math.min(...[...curves.values()].flat().map(q => q.perAccel), ...[...series.values()].flatMap(s => s.pts.filter(Boolean).map(p => p.y)));
    return { mix, widths, curves, series: [...series.values()], tokMax, yLo };
  }, [combo, chip, model, by]);
  const sel = { fontFamily: F, fontSize: 13, padding: "3px 6px", border: `1px solid ${LINE}`, borderRadius: 4, background: PANEL, color: INK };
  if (!view) return <div style={{ fontSize: 13, color: INK3 }}>Nothing served this month.</div>;
  const all = [...view.curves.values()].flat(), xMin = 10, xMax = Math.max(400, ...all.map(q => q.perUser)) * 1.15;
  // log y: from the decade below the lowest point to just above the curve's top
  const yMax = Math.max(1, ...all.map(q => q.perAccel)) * 1.25, yMin = Math.pow(10, Math.floor(Math.log10(Math.max(1, view.yLo * 0.8))));
  const h = 320, P = { l: 58, r: 16, t: 14, b: 34 }, color = SECTION.fleet.color, wMax = view.widths[view.widths.length - 1];
  const x = u => P.l + Math.log(Math.max(xMin, Math.min(xMax, u)) / xMin) / Math.log(xMax / xMin) * (W - P.l - P.r), y = v => P.t + (1 - Math.log(Math.max(yMin, v) / yMin) / Math.log(yMax / yMin)) * (h - P.t - P.b);
  const xt = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000].filter(v => v <= xMax);
  const yt = []; for (let d = yMin; d <= yMax; d *= 10) for (const m of [1, 2, 5]) if (d * m >= yMin && d * m <= yMax) yt.push(d * m);
  const rOf = tok => 3 + 9 * Math.sqrt(tok / view.tokMax);
  const nowPts = view.series.map(s => ({ s, p: s.pts[hour] })).filter(d => d.p).sort((a, b) => b.p.tok - a.p.tok);
  const groups = [...new Map(view.series.map(s => [s.g, { key: s.g, label: s.label, color: s.color }])).values()];
  return (
    <div ref={wrap}>
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", alignItems: "center", marginBottom: 8, fontSize: 12, color: INK3 }}>
        <label>LLM <select value={model} onChange={e => setModel(e.target.value)} style={sel}>{models.map(m => <option key={m} value={m}>{MODEL_SHORT[m]}</option>)}</select></label>
        <label>Accelerator <select value={chip} onChange={e => setChip(e.target.value)} style={sel}>{chips.map(c => <option key={c} value={c}>{shortOf(c)}</option>)}</select></label>
        <Pills label="Points by" value={by} onChange={setBy} options={[["tier", "Speed tier"], ["profile", "Use case"], ["region", "Customer region"]]} />
      </div>
      <div style={{ fontSize: 12, color: INK3, marginBottom: 6 }}>{fmtN(combo.accH)} accelerator-hours this month · requests average {fmtN(view.mix.isl)} input / {fmtN(view.mix.osl)} output tokens, {pct(view.mix.cacheHit, 1)} cached · large dots: this hour (size = tokens served), small dots: every hour of the month</div>
      <Legend items={[...groups, ...view.widths.map(w => ({ key: "w" + w, label: `replicas of ${w} accelerators`, color, dash: w === wMax ? undefined : "5,3" }))]} />
      <svg width={W} height={h} style={{ display: "block" }}>
        {yt.map(v => <g key={v}><line x1={P.l} x2={W - P.r} y1={y(v)} y2={y(v)} stroke={LINE} strokeWidth={0.6} /><text x={P.l - 6} y={y(v) + 4} textAnchor="end" fontSize={11} fill={INK3}>{fmtN(v)}</text></g>)}
        {xt.map(v => <text key={v} x={x(v)} y={h - 18} textAnchor="middle" fontSize={11} fill={INK3}>{v}</text>)}
        <text x={(P.l + W - P.r) / 2} y={h - 3} textAnchor="middle" fontSize={11} fill={INK3}>interactivity — tokens/s per user (log scale)</text>
        <text transform={`translate(12,${(P.t + h - P.b) / 2}) rotate(-90)`} textAnchor="middle" fontSize={11} fill={INK3}>tokens/s per accelerator (log scale)</text>
        {TIERS.map(t => <g key={t}><line x1={x(PRICE_CARD[t].speed)} x2={x(PRICE_CARD[t].speed)} y1={P.t} y2={h - P.b} stroke={TIER_COLOR[t]} strokeWidth={1} strokeDasharray={TIER_DASH[t]} opacity={0.6} />
          <text x={x(PRICE_CARD[t].speed) + 3} y={P.t + 9} fontSize={10} fontWeight={600} fill={TIER_COLOR[t]}>{TIER_NAME[t]} floor {PRICE_CARD[t].speed}</text></g>)}
        {view.widths.map(w => <path key={w} d={view.curves.get(w).map((q, i) => `${i ? "L" : "M"}${x(q.perUser).toFixed(1)},${y(q.perAccel).toFixed(1)}`).join("")} fill="none" stroke={color} strokeWidth={2} strokeDasharray={w === wMax ? undefined : "5,3"} opacity={0.9} />)}
        {view.series.map(s => <path key={s.key} d={s.pts.map(p => (p ? `M${x(p.u).toFixed(1)},${y(p.y).toFixed(1)}h0` : "")).join("")} stroke={s.color} strokeWidth={4.5} strokeLinecap="round" opacity={0.35} fill="none" />)}
        {nowPts.map(({ s, p }) => <g key={s.key}>
          <circle cx={x(p.u)} cy={y(p.y)} r={rOf(p.tok)} fill={s.color} stroke={PANEL} strokeWidth={2}>
            <title>{`${s.label} on ${s.w}-accelerator replicas: ${Math.round(p.u)} tok/s per user, ${fmtN(p.y)} tok/s per accelerator, ${fmtN(p.tok)} tok/s total served on ${fmtN(p.acc)} accelerators`}</title></circle>
          <text x={x(p.u) + rOf(p.tok) + 4} y={y(p.y) + 4} fontSize={10.5} fill={INK2} stroke={PANEL} strokeWidth={3} paintOrder="stroke">{s.label}{view.widths.length > 1 ? ` · ${s.w}` : ""}</text></g>)}
      </svg>
      <div style={{ fontSize: 11, color: INK3, marginTop: 6, lineHeight: 1.45 }}>Curves: roofline model of this LLM on this accelerator for the mix of requests it served, across batch sizes, one per replica size in use. A replica sized for its tier's speed floor runs below full batch most hours — demand is below peak and replicas keep headroom for bursts — so its users get more speed than the floor and the point sits higher up the curve. Points below the curve's right end are replicas idle part of the hour.</div>
    </div>
  );
}

// Profit bridge: totals as dark bars from zero, each reduction as a red bar stepping down from the running level.
function Bridge({ rows }) {
  let level = 0;
  const bars = rows.map(r => { if (r.total) { level = r.v; return { ...r, lo: Math.min(0, r.v), hi: Math.max(0, r.v) }; } const hi = level; level -= r.v; return { ...r, lo: Math.min(level, hi), hi: Math.max(level, hi) }; });
  const top = Math.max(1, ...bars.map(b => b.hi)), bot = Math.min(0, ...bars.map(b => b.lo)), X = v => (v - bot) / (top - bot) * 100;
  const base = rows[0].v || 1;
  return (
    <div style={{ display: "grid", gap: 3 }}>
      {bars.map(b => (
        <div key={b.label} style={{ display: "grid", gridTemplateColumns: "minmax(150px, 270px) 1fr 84px 48px", gap: 10, alignItems: "center", fontSize: 13, padding: "2px 0", borderTop: b.total && b !== bars[0] ? `1px solid ${LINE}` : undefined }}>
          <span style={{ color: b.total ? INK : INK2, fontWeight: b.total ? 700 : 400, paddingLeft: b.total ? 0 : 12 }}>{b.label}</span>
          <div style={{ position: "relative", height: 16 }}>
            {bot < 0 && <div style={{ position: "absolute", left: `${X(0)}%`, top: -2, bottom: -2, borderLeft: `1px solid ${INK4}` }} />}
            <div style={{ position: "absolute", left: `${X(b.lo)}%`, width: `${Math.max(0.3, X(b.hi) - X(b.lo))}%`, top: 2, bottom: 2, borderRadius: 3,
              background: b.total ? (b.v >= 0 ? (b === bars[bars.length - 1] ? GOOD : SECTION.economics.color) : NEG) : b.side === "rev" ? GOLD : NEG, opacity: b.total ? 1 : 0.85 }} />
          </div>
          <span style={{ textAlign: "right", fontWeight: b.total ? 700 : 500, color: b.total ? (b.v >= 0 ? INK : NEG) : b.v > 0 ? (b.side === "rev" ? GOLD : NEG) : INK4 }}>{b.total ? fmtUSD(b.v) : b.v > 0 ? "−" + fmtUSD(b.v) : "—"}</span>
          <span style={{ textAlign: "right", fontSize: 11, color: INK3 }}>{pct(b.v, base)}</span>
        </div>))}
      <div style={{ display: "flex", gap: 14, fontSize: 11, color: INK3, marginTop: 4 }}>
        <span><Swatch color={GOLD} />revenue not earned</span><span><Swatch color={NEG} />cost</span><span style={{ marginLeft: "auto" }}>% of revenue if all demand were served</span>
      </div>
    </div>
  );
}
const Swatch = ({ color, size = 9 }) => <span style={{ display: "inline-block", width: size, height: size, borderRadius: 2, background: color, marginRight: 6, verticalAlign: "middle", flex: "none" }} />;
const th = (align = "right") => ({ padding: "6px 9px", textAlign: align, color: INK3, borderBottom: `1px solid ${LINE}`, fontSize: 11, whiteSpace: "nowrap", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.05em", position: "sticky", top: 0, background: PANEL });
const td = (x = {}) => ({ padding: "6px 9px", borderBottom: `1px solid ${LINE}`, whiteSpace: "nowrap", color: INK, textAlign: "right", ...x });
const table = { width: "100%", borderCollapse: "collapse", fontSize: 13 };
const Bar = ({ parts, max, width = 120 }) => (
  <div style={{ display: "flex", height: 9, width, background: "#eef1f4", borderRadius: 3, overflow: "hidden" }}>
    {parts.filter(p => p.v > 0).map((p, i) => <div key={i} title={p.title} style={{ width: `${Math.min(100, p.v / (max || 1) * 100)}%`, background: p.color, borderRight: "1px solid #fff" }} />)}
  </div>
);
function Slider({ label, value, onChange, min, max, step = 1, fmt = v => v, hint }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, fontWeight: 600, color: INK3, textTransform: "uppercase", letterSpacing: "0.06em", marginBottom: 4 }}>
        <span>{label}</span><span style={{ color: INK, letterSpacing: 0 }}>{fmt(value)}</span></div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={e => onChange(+e.target.value)} style={{ width: "100%" }} />
      {hint && <div style={{ fontSize: 11, color: INK3, marginTop: 2, lineHeight: 1.4 }}>{hint}</div>}
    </div>
  );
}
function Toggle({ label, value, onChange, hint }) {
  return (
    <label style={{ display: "flex", gap: 8, alignItems: "flex-start", marginBottom: 10, cursor: "pointer", fontSize: 13, color: INK }}>
      <input type="checkbox" checked={value} onChange={e => onChange(e.target.checked)} style={{ marginTop: 3, accentColor: ACC }} />
      <span>{label}{hint && <span style={{ display: "block", fontSize: 11, color: INK3, lineHeight: 1.4 }}>{hint}</span>}</span>
    </label>
  );
}
// Token prices: $ per 1M input / output tokens for each LLM and speed tier. Edits apply on Enter or when leaving the box.
function PriceTable({ prices, onPrice }) {
  const cell = { width: 62, padding: "3px 5px", fontSize: 12, fontFamily: F, textAlign: "right", border: `1px solid ${LINE}`, borderRadius: 4, background: "#fffdf5", color: "#1a4fb0" };
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ ...table, fontSize: 12 }}>
        <thead>
          <tr><th style={th("left")}>LLM</th>{TIERS.map(t => <th key={t} colSpan={2} style={{ ...th("center"), color: TIER_COLOR[t] }}>{TIER_NAME[t]} <span style={{ color: INK4, textTransform: "none", fontWeight: 500 }}>≥ {PRICE_CARD[t].speed} tok/s</span></th>)}</tr>
          <tr><th style={th("left")} />{TIERS.flatMap(t => [<th key={t + "i"} style={th()}>Input</th>, <th key={t + "o"} style={th()}>Output</th>])}</tr>
        </thead>
        <tbody>{Object.keys(MODEL_SHORT).map(m => (
          <tr key={m}><td style={td({ textAlign: "left", fontWeight: 600 })}><Swatch color={MODEL_COLOR[m]} />{MODEL_SHORT[m]}</td>
            {TIERS.flatMap(t => ["in", "out"].map(k => (
              <td key={t + k} style={td({ padding: "3px 6px" })}>$<input type="number" min={0} step={0.01} defaultValue={prices[m][t][k]} style={cell}
                onBlur={e => { const v = parseFloat(e.target.value); if (isFinite(v) && v >= 0 && v !== prices[m][t][k]) onPrice(m, t, k, v); }}
                onKeyDown={e => { if (e.key === "Enter") e.target.blur(); }} /></td>)))}
          </tr>))}</tbody>
      </table>
    </div>
  );
}
const InputGroup = ({ title, children }) => (
  <div style={{ background: PANEL, border: `1px solid ${LINE}`, borderRadius: 6, padding: "12px 14px", minWidth: 0, overflowX: "auto" }}>
    <div style={{ fontFamily: D, fontWeight: 700, fontSize: 14, marginBottom: 10 }}>{title}</div>{children}
  </div>
);
const Legend = ({ items }) => (
  <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 14px", fontSize: 12, color: INK2, marginBottom: 6 }}>
    {items.map(it => <span key={it.key} style={{ display: "inline-flex", alignItems: "center" }}>
      {it.dash ? <svg width={18} height={8} style={{ marginRight: 6 }}><line x1={0} x2={18} y1={4} y2={4} stroke={it.color} strokeWidth={2} strokeDasharray={it.dash} /></svg> : <Swatch color={it.color} />}{it.label}</span>)}
  </div>
);

// ─── Month chart: stacked areas + lines over 744 hours, weekend shading, cursor, hover, click to seek ──
// res = hours per point; total = points in the full domain (data may cover only the first part while later
// months are still being simulated).
// right: { lines, fmt } — lines drawn against a second axis on the right, its zero level with the left axis's zero.
const TimeChart = memo(function TimeChart({ stacks, lines = [], right, padRight, hour, onSeek, yFmt = fmtN, unit = "", height = 190, markers = [], res = 1, total }) {
  const [wrap, W] = useWidth(900);
  const [hov, setHov] = useState(null);
  const L = (stacks[0] || lines[0])?.values.length ?? 0, N = total ?? L, P = { l: 62, r: right || padRight ? 62 : 10, t: 10, b: 22 };
  const hoursAll = N * res, days = Math.round(hoursAll / 24), long = hoursAll > S.HOURS;
  const g = useMemo(() => {
    const acc = new Float64Array(L);
    const layers = stacks.map(s => { const lo = Float64Array.from(acc); for (let t = 0; t < L; t++) acc[t] += s.values[t]; return { ...s, lo, hi: Float64Array.from(acc) }; });
    let mx = 0, mn = 0; for (let t = 0; t < L; t++) { mx = Math.max(mx, acc[t]); for (const l of layers) mn = Math.min(mn, l.hi[t]); } for (const l of lines) for (let t = 0; t < L; t++) { mx = Math.max(mx, l.values[t]); mn = Math.min(mn, l.values[t]); }
    const ticks = niceTicks(mn, mx || 1, 4), top = ticks[ticks.length - 1], bot = Math.min(0, ticks[0]);
    const x = t => P.l + (t + 0.5) / N * (W - P.l - P.r), y = v => P.t + (1 - (v - bot) / (top - bot)) * (height - P.t - P.b);
    const area = l => { if (!L) return ""; let d = `M${x(0).toFixed(1)},${y(l.hi[0]).toFixed(1)}`; for (let t = 1; t < L; t++) d += `L${x(t).toFixed(1)},${y(l.hi[t]).toFixed(1)}`; for (let t = L - 1; t >= 0; t--) d += `L${x(t).toFixed(1)},${y(l.lo[t]).toFixed(1)}`; return d + "Z"; };
    const line = v => { let d = ""; for (let t = 0; t < L; t++) d += (t ? "L" : "M") + x(t).toFixed(1) + "," + y(v[t]).toFixed(1); return d; };
    const weekends = []; if (hoursAll <= 3 * S.HOURS) for (let d = 0; d < days; d++) if (S.isWeekend(d * 24)) weekends.push(d);
    let rt = null;
    if (right) {
      let rmx = 0, rmn = 0; for (const l of right.lines) for (let t = 0; t < L; t++) { rmx = Math.max(rmx, l.values[t]); rmn = Math.min(rmn, l.values[t]); }
      const f = -bot / (top - bot), rtk = niceTicks(rmn, rmx || 1, 4); let rtop = rtk[rtk.length - 1], rbot = Math.min(0, rtk[0]);
      if (f > 0 && f < 1) { rbot = Math.min(rbot, -rtop * f / (1 - f)); rtop = Math.max(rtop, -rbot * (1 - f) / f); }   // zero at the same height
      const y2 = v => P.t + (1 - (v - rbot) / (rtop - rbot)) * (height - P.t - P.b);
      rt = { ticks: rtk.filter(v => v >= rbot - 1e-9 && v <= rtop + 1e-9), y: y2, lns: right.lines.map(l => { let d = ""; for (let t = 0; t < L; t++) d += (t ? "L" : "M") + x(t).toFixed(1) + "," + y2(l.values[t]).toFixed(1); return { ...l, d }; }) };
    }
    return { layers: layers.map(l => ({ ...l, d: area(l) })), lns: lines.map(l => ({ ...l, d: line(l.values) })), ticks, x, y, weekends, rt };
  }, [stacks, lines, right, W, height, N]);
  const tAt = e => { const r = wrap.current.getBoundingClientRect(), mx = e.clientX - r.left; return { t: Math.max(0, Math.min(L - 1, Math.round((mx - P.l) / (W - P.l - P.r) * N - 0.5))), mx, my: e.clientY - r.top }; };
  const dayX = d => g.x(d * 24 / res - 0.5);
  const label = i => { const t = i * res; if (!long) return hourLabel(t); const m = Math.floor(t / S.HOURS), w = when(t % S.HOURS);
    return `${m ? `Month ${m}` : "Now"} · Day ${w.day}${res < 24 ? ` · ${w.dow} ${w.hh}` : ""}`; };
  const hv = hov && hov.t;
  return (
    <div ref={wrap} style={{ position: "relative", width: "100%" }}>
      <svg width={W} height={height} style={{ display: "block", cursor: "crosshair" }} onMouseMove={e => setHov(tAt(e))} onMouseLeave={() => setHov(null)} onClick={e => onSeek(tAt(e).t)}>
        {g.weekends.map(d => <rect key={d} x={dayX(d)} y={P.t} width={dayX(d + 1) - dayX(d)} height={height - P.t - P.b} fill="#f0f2f5" />)}
        {g.ticks.map(v => <g key={v}><line x1={P.l} x2={W - P.r} y1={g.y(v)} y2={g.y(v)} stroke={LINE} strokeWidth={v === 0 ? 1 : 0.6} /><text x={P.l - 6} y={g.y(v) + 4} textAnchor="end" fontSize={11} fill={INK3}>{yFmt(v)}</text></g>)}
        {!long && Array.from({ length: days }, (_, d) => <line key={d} x1={dayX(d)} x2={dayX(d)} y1={height - P.b} y2={height - P.b + (when(d * 24).dow === "Mon" ? 6 : 3)} stroke={INK4} />)}
        {!long && Array.from({ length: days }, (_, d) => d).filter(d => d === 0 || when(d * 24).dow === "Mon").map(d => <text key={d} x={dayX(d) + 2} y={height - 6} fontSize={11} fill={INK3}>Day {d + 1}</text>)}
        {long && Array.from({ length: Math.round(hoursAll / S.HOURS) }, (_, m) => <g key={m}><line x1={dayX(m * S.DAYS)} x2={dayX(m * S.DAYS)} y1={P.t} y2={height - P.b + 6} stroke={m ? LINE : INK4} />
          <text x={dayX(m * S.DAYS) + 3} y={height - 6} fontSize={11} fill={INK3}>{m ? `M${m}` : "Now"}</text></g>)}
        {g.layers.map(l => <path key={l.key} d={l.d} fill={l.color} opacity={0.88} />)}
        {g.lns.map(l => <path key={l.key} d={l.d} fill="none" stroke={l.color} strokeWidth={l.width || 1.5} strokeDasharray={l.dash} />)}
        {g.rt && <>{g.rt.ticks.map(v => <text key={v} x={W - P.r + 6} y={g.rt.y(v) + 4} fontSize={11} fill={right.lines[0].color}>{right.fmt(v)}</text>)}
          {g.rt.lns.map(l => <path key={l.key} d={l.d} fill="none" stroke={l.color} strokeWidth={l.width || 1.5} strokeDasharray={l.dash} />)}</>}
        {markers.map((m, i) => <g key={i}><line x1={g.x(m.t)} x2={g.x(m.t)} y1={P.t} y2={P.t + 7} stroke={m.color} strokeWidth={2} /><title>{m.label}</title></g>)}
        <line x1={g.x(hour)} x2={g.x(hour)} y1={P.t - 4} y2={height - P.b} stroke={INK} strokeWidth={1.5} />
        {hv != null && <line x1={g.x(hv)} x2={g.x(hv)} y1={P.t} y2={height - P.b} stroke={INK4} strokeDasharray="2,2" />}
      </svg>
      {hov && <div style={{ position: "absolute", left: Math.min(hov.mx + 14, W - 230), top: Math.max(0, hov.my - 10), width: 220, background: "#fff", border: `1px solid ${LINE}`, borderRadius: 4, padding: "6px 9px", fontSize: 12, color: INK2, pointerEvents: "none", boxShadow: "0 2px 6px rgba(0,0,0,0.08)", zIndex: 5, lineHeight: 1.45 }}>
        <b style={{ color: INK }}>{label(hv)}</b>
        {[...g.lns.map(l => ({ ...l, v: l.values[hv] })), ...[...g.layers].reverse().map(l => ({ ...l, v: l.values[hv] }))].filter(l => l.v !== 0).slice(0, 10).map(l =>
          <div key={l.key} style={{ display: "flex", justifyContent: "space-between", gap: 8 }}><span><Swatch color={l.color} size={7} />{l.label}</span><b>{yFmt(l.v)}{unit}</b></div>)}
        {g.rt && g.rt.lns.map(l => <div key={l.key} style={{ display: "flex", justifyContent: "space-between", gap: 8 }}><span><Swatch color={l.color} size={7} />{l.label} (right axis)</span><b>{right.fmt(l.values[hv])}</b></div>)}
        <div style={{ color: INK4, fontSize: 11 }}>{long ? "click to open this month in detail" : "click to jump here"}</div>
      </div>}
    </div>
  );
});

// ─── Sankey: demand group → supply group, sized by tokens/s ──
function Sankey({ left, right, links, unit = "tok/s total" }) {
  const [wrap, W] = useWidth(700);
  const [hover, setHover] = useState(null);
  const sumBy = (side, k) => links.filter(l => l[side] === k).reduce((s, l) => s + l.value, 0);
  const L = left.map(n => ({ ...n, value: sumBy("from", n.key) })).filter(n => n.value > 0);
  const R = right.map(n => ({ ...n, value: sumBy("to", n.key) })).filter(n => n.value > 0);
  const total = Math.max(1e-9, L.reduce((s, n) => s + n.value, 0));
  const gap = 6, nodeW = 10, P = { l: W < 560 ? 120 : 180, r: W < 560 ? 104 : 150, t: 4, b: 4 };
  const k = 300 / total, slot = n => Math.max(28, n.value * k);
  const colH = ns => ns.reduce((s, n) => s + slot(n), 0) + gap * Math.max(0, ns.length - 1);
  const H = P.t + P.b + Math.max(colH(L), colH(R), 40);
  const place = (ns, x) => { let y = P.t + (H - P.t - P.b - colH(ns)) / 2; return Object.fromEntries(ns.map(n => { const h = Math.max(1.5, n.value * k), top = y + (slot(n) - h) / 2, o = { ...n, x, y: top, h, inY: top, outY: top }; y += slot(n) + gap; return [n.key, o]; })); };
  const ln = place(L, P.l), rn = place(R, W - P.r - nodeW);
  const lo = Object.fromEntries(L.map((n, i) => [n.key, i])), ro = Object.fromEntries(R.map((n, i) => [n.key, i]));
  const ls = links.filter(l => l.value > 0 && ln[l.from] && rn[l.to]).sort((a, b) => lo[a.from] - lo[b.from] || ro[a.to] - ro[b.to]);
  const paths = ls.map(l => { const a = ln[l.from], h = l.value * k, y0 = a.outY; a.outY += h; return { l, y0, h }; });
  for (const p of [...paths].sort((a, b) => ro[a.l.to] - ro[b.l.to] || lo[a.l.from] - lo[b.l.from])) { const b = rn[p.l.to]; p.y1 = b.inY; b.inY += p.h; }
  const x0 = P.l + nodeW, x1 = W - P.r - nodeW, xm = (x0 + x1) / 2;
  const band = p => `M${x0},${p.y0} C${xm},${p.y0} ${xm},${p.y1} ${x1},${p.y1} L${x1},${p.y1 + p.h} C${xm},${p.y1 + p.h} ${xm},${p.y0 + p.h} ${x0},${p.y0 + p.h} Z`;
  const lit = p => !hover ? 0.42 : hover.link ? (hover.link === p.l ? 0.75 : 0.1) : (hover.side === "L" ? p.l.from === hover.node : p.l.to === hover.node) ? 0.7 : 0.1;
  const pos = e => { const r = wrap.current.getBoundingClientRect(); return { mx: e.clientX - r.left, my: e.clientY - r.top }; };
  const names = Object.fromEntries([...L, ...R].map(n => [n.key, n.label]));
  const tip = !hover ? null : hover.link ? hover.link.tip : (() => {
    const side = hover.side === "L" ? "from" : "to", other = hover.side === "L" ? "to" : "from", n = (hover.side === "L" ? ln : rn)[hover.node];
    return [<b key="h">{n.label}: {fmtN(n.value)} {unit}</b>, ...ls.filter(l => l[side] === hover.node).sort((a, b) => b.value - a.value).slice(0, 8).map((l, i) => <span key={i}>{hover.side === "L" ? "→ " : "← "}{names[l[other]]}: {fmtN(l.value)} ({Math.round(l.value / n.value * 100)}%)</span>)];
  })();
  const label = (n, side) => <g key={side + n.key} onMouseMove={e => setHover({ node: n.key, side, ...pos(e) })} onMouseLeave={() => setHover(null)}>
    <rect x={n.x} y={n.y} width={nodeW} height={n.h} rx={2} fill={n.color} />
    <text x={side === "L" ? n.x - 6 : n.x + nodeW + 6} y={n.y + n.h / 2 - 2} textAnchor={side === "L" ? "end" : "start"} fill={INK} fontSize={12} fontWeight={600}>{n.label}</text>
    <text x={side === "L" ? n.x - 6 : n.x + nodeW + 6} y={n.y + n.h / 2 + 11} textAnchor={side === "L" ? "end" : "start"} fill={INK3} fontSize={11}>{fmtN(n.value)} {unit}{n.sub ? ` · ${n.sub}` : ""}</text>
  </g>;
  if (!L.length) return <div ref={wrap} style={{ color: INK4, fontSize: 13, padding: 20 }}>Nothing served this hour.</div>;
  return (
    <div ref={wrap} style={{ width: "100%", position: "relative" }}>
      <svg width={W} height={H} style={{ display: "block" }}>
        {paths.map((p, i) => <path key={i} d={band(p)} fill={p.l.color} opacity={lit(p)} onMouseMove={e => setHover({ link: p.l, ...pos(e) })} onMouseLeave={() => setHover(null)} />)}
        {Object.values(ln).map(n => label(n, "L"))}
        {Object.values(rn).map(n => label(n, "R"))}
      </svg>
      {hover && tip && <div style={{ position: "absolute", left: Math.min(hover.mx + 14, W - 270), top: hover.my + 14, width: 256, background: "#fff", border: `1px solid ${LINE}`, borderRadius: 4, padding: "7px 10px", fontSize: 12, color: INK2, lineHeight: 1.5, pointerEvents: "none", boxShadow: "0 2px 6px rgba(0,0,0,0.08)", display: "flex", flexDirection: "column", zIndex: 5 }}>{tip}</div>}
    </div>
  );
}

// ─── Sparkline: available vs in use over the month, with the cursor ──

// ═════════════════════════════════════════════════════════════════════════════
export default function V4({ initialHour = 0, initialMode = "ondemand" }) {
  // Scenario
  const [seed, setSeed] = useState(1);
  const scale = 2.5;   // demand volume: 2.5× the sample customer profiles
  // Held fixed (not key drivers): hour-to-hour noise, weekly demand spikes, node failures, market stockouts, the
  // mid-month B200 delivery, the routing rules and replica start-up time. No holiday week in a generic month.
  const noise = 1, spikes = true, holidays = false, outages = true, stockouts = true, deliveries = true;
  const residency = true, fastLocal = true, loadMin = 10, capOn = true, algo = "regret", regretPlan = false;
  // Demand scenarios for the 12-month outlook; the hourly month runs one of them.
  const [scen, setScen] = useState([{ key: "down", label: "Down", growth: 0, p: 25 }, { key: "base", label: "Base", growth: 10, p: 50 }, { key: "up", label: "Up", growth: 20, p: 25 }]);
  const [simScen, setSimScen] = useState("base");
  const setScenField = (k, f, v) => setScen(xs => xs.map(x => (x.key === k ? { ...x, [f]: v } : x)));
  const growth = scen.find(x => x.key === simScen).growth;
  // Commitment planning
  const [lead, setLead] = useState(2);
  const [terms, setTerms] = useState(S.DEFAULT_TERMS);
  const [prepayPct, setPrepayPct] = useState(25);   // share of a new contract's value paid at signing
  const [priceY1, setPriceY1] = useState(10);     // market price change, % over the next 12 months
  const [priceLater, setPriceLater] = useState(-15);  // % a year after that
  const [resalePct, setResalePct] = useState(30);
  const [openPlan, setOpenPlan] = useState({});
  const [showAllPlan, setShowAllPlan] = useState(false);
  const [tight, setTight] = useState(3);
  const [capital, setCapital] = useState(3.5e6);
  const [mode, setMode] = useState(initialMode);
  const [deferH, setDeferH] = useState(12);
  const [prices, setPrices] = useState(S.DEFAULT_PRICES);
  const [priceKey, setPriceKey] = useState(0);
  const setPrice = (m, t, k, v) => setPrices(pr => ({ ...pr, [m]: { ...pr[m], [t]: { ...pr[m][t], [k]: v } } }));
  // Economics views
  const [mRow, setMRow] = useState("model");
  const [mCol, setMCol] = useState("chip");
  const [mMetric, setMMetric] = useState("margin");
  const [profitableOnly, setProfitableOnly] = useState(true);
  // Player and views
  const [hour, setHour] = useState(initialHour);
  const [playing, setPlaying] = useState(false);
  const [played, setPlayed] = useState(false);   // the play button pulses until it is first used
  const [speed, setSpeed] = useState(12);
  const [wlBy, setWlBy] = useState("tier");
  const [mixBy, setMixBy] = useState("chip");
  const [sanL, setSanL] = useState("profile");
  const [sanR, setSanR] = useState("chip");
  const [econView, setEconView] = useState("hour");
  const [profBy, setProfBy] = useState("profile");
  const [ueBy, setUeBy] = useState("model");
  const [gView, setGView] = useState("time");
  const [heatBy, setHeatBy] = useState("margin");
  const [openSeg, setOpenSeg] = useState({});
  const [profWin, setProfWin] = useState("mtd");
  const [openChip, setOpenChip] = useState({});
  const [openUse, setOpenUse] = useState({});

  const demand0 = useMemo(() => S.buildDemand({ seed, scale, noise, spikes, holidays, growth, prices }), [seed, scale, noise, spikes, holidays, growth, prices]);
  const supply0 = useMemo(() => S.buildSupply({ seed, tight, outages, stockouts, deliveries, mode, capital: capOn ? capital : null }), [seed, tight, outages, stockouts, deliveries, mode, capOn, capital]);
  // With nothing prepaid there is no idle capacity to defer Economy work into, so it runs as it arrives.
  const opts = { residency, fastLocal, deferH: mode === "ondemand" ? 0 : deferH, profitableOnly, loadMin, plans: regretPlan ? ["regret", "greedy", "fleet"] : ["greedy", "fleet"] };
  const optDeps = [residency, fastLocal, deferH, profitableOnly, loadMin, algo, mode, regretPlan];
  const planOpts = { scenarios: scen, lead, terms, resalePct, priceY1, priceLater, prepayPct, profitableOnly };
  const demand = demand0, supply = supply0;
  const sim = useMemo(() => S.simulate(demand, supply, { ...opts, algo }), [demand, supply, ...optDeps]);
  // Background work: the 12-month commitment plan (its own copy of this month's simulation, projected forward
  // by each scenario). The page keeps the last results on screen while new ones are computed. Without workers (server render) it runs inline.
  const bgParams = { p: { seed, scale, noise, spikes, holidays, growth, prices, tight, outages, stockouts, deliveries, mode, capital: capOn ? capital : null, extra: [], opts: { ...opts, algo } },
    planOpts };
  const bgKey = JSON.stringify(bgParams);
  const [bg, setBg] = useState(null);
  const inlineBg = useMemo(() => (typeof Worker === "undefined" ? { key: bgKey, ...S.backgroundPlan(bgParams) } : null), [bgKey]);
  useEffect(() => {
    if (typeof Worker === "undefined") return;
    const w = new Worker(new URL("./plan.worker.js", import.meta.url), { type: "module" });
    w.onmessage = e => setBg({ key: bgKey, ...e.data });
    w.postMessage(bgParams);
    return () => w.terminate();
  }, [bgKey]);
  const bgNow = inlineBg || bg, plan = bgNow?.plan, bgStale = !bgNow || bgNow.key !== bgKey;
  const { streams } = demand, { pools } = supply, H = sim.hours, N = S.HOURS;

  // E. Operating points: per LLM × accelerator, each hour's placements by use case × tier × customer region × replica
  // width (tokens/s and accelerators), and the token-weighted request mix it served.
  const opData = useMemo(() => {
    const M = new Map();
    H.forEach((x, t) => { for (const a of x.alloc) { if (a.acc <= 0) continue; const st = streams[a.s], pl = pools[a.p], k = st.model + "|" + pl.chip;
      let c = M.get(k); if (!c) M.set(k, (c = { model: st.model, chip: pl.chip, accH: 0, tok: 0, isl: 0, osl: 0, cacheHit: 0, widths: new Set(), hours: H.map(() => new Map()) }));
      c.accH += a.acc; c.tok += a.tok; c.isl += a.tok * st.isl; c.osl += a.tok * st.osl; c.cacheHit += a.tok * st.cacheHit; c.widths.add(a.tp);
      const rk = `${st.profile}|${st.tier}|${st.region}|${a.tp}`, m = c.hours[t]; let r = m.get(rk);
      if (!r) m.set(rk, (r = { pr: st.profile, ti: st.tier, rg: st.region, w: a.tp, tok: 0, acc: 0 })); r.tok += a.tok; r.acc += a.acc; } });
    return [...M.values()].map(c => ({ model: c.model, chip: c.chip, accH: c.accH, widths: c.widths, hours: c.hours.map(m => [...m.values()]),
      mix: { isl: Math.round(c.isl / c.tok), osl: Math.round(c.osl / c.tok), cacheHit: +(c.cacheHit / c.tok).toFixed(2) } })).sort((a, b) => b.accH - a.accH);
  }, [sim]);

  // Playback
  useEffect(() => {
    if (!playing) return;
    const step = speed > 24 ? Math.round(speed / 24) : 1, ms = 1000 / Math.min(speed, 24);
    const id = setInterval(() => setHour(h => { if (h + step >= N) { setPlaying(false); return N - 1; } return h + step; }), ms);
    return () => clearInterval(id);
  }, [playing, speed]);
  useEffect(() => {
    const onKey = e => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      if (e.key === " ") { e.preventDefault(); setPlaying(p => !p); }
      else if (e.key === "ArrowRight") setHour(h => Math.min(N - 1, h + (e.shiftKey ? 24 : 1)));
      else if (e.key === "ArrowLeft") setHour(h => Math.max(0, h - (e.shiftKey ? 24 : 1)));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const seek = t => { setPlaying(false); setHour(t); };

  // ── Grouping helpers ──
  const sGroup = {
    tier: s => [s.tier, TIER_NAME[s.tier], TIER_COLOR[s.tier]],
    profile: s => [s.profile, PROFILE_LABEL[s.profile], PROFILE_COLOR[s.profile]],
    region: s => [s.region, s.region, REGION_COLOR[s.region]],
    model: s => [s.model, MODEL_SHORT[s.model], MODEL_COLOR[s.model]],
  };
  const pGroup = {
    chip: p => [p.chip, shortOf(p.chip), CHIP_COLOR[p.chip]],
    source: p => [p.kind, p.kind === "fleet" ? "Reserved" : "On-demand", SRC_COLOR[p.kind]],
    region: p => [p.region, p.region, REGION_COLOR[p.region]],
    vendor: p => [p.provider, p.provider, null],
  };
  const groupOrder = { tier: TIERS, profile: SAMPLE_PROFILES.map(p => p.key), region: S.REGIONS, model: Object.keys(MODEL_SHORT), chip: CHIP_ORDER, source: ["fleet", "market"] };
  const ordered = (by, keys) => [...keys].sort((a, b) => ((groupOrder[by] || []).indexOf(a) - (groupOrder[by] || []).indexOf(b)) || String(a).localeCompare(String(b)));
  const VENDOR_PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7d5ba6", "#008300", "#4aa3b5"];

  // ── B. Workload over the month ──
  const wlSeries = useMemo(() => {
    const g = {};
    streams.forEach((s, i) => { const [k, label, color] = sGroup[wlBy](s); g[k] = g[k] || { key: k, label, color, values: new Float64Array(N) }; for (let t = 0; t < N; t++) g[k].values[t] += H[t].served[i]; });
    const lost = new Float64Array(N), arr = new Float64Array(N);
    for (let t = 0; t < N; t++) { lost[t] = sumArr(H[t].lost); arr[t] = sumArr(H[t].arrive); }
    return { stacks: [...ordered(wlBy, Object.keys(g)).map(k => g[k]), { key: "lost", label: "Not served", color: "#7a1f1f", values: lost }],
             lines: [{ key: "arr", label: "Demand arriving", color: INK, values: arr, dash: "3,2" },
                     { key: "trend", label: "Demand, 24-hour average", color: "#6a3d9a", width: 2.5, values: Float64Array.from(arr, (_, t) => { let a = 0, n = 0; for (let k = Math.max(0, t - 12); k < Math.min(N, t + 12); k++) { a += arr[k]; n++; } return a / n; }) }] };
  }, [sim, wlBy]);

  const mixSeries = useMemo(() => {
    const g = {}, vendors = [...new Set(pools.map(p => p.provider))];
    for (let t = 0; t < N; t++) for (const a of H[t].alloc) {
      const [k, label, color] = pGroup[mixBy](pools[a.p]);
      g[k] = g[k] || { key: k, label, color: color || VENDOR_PAL[vendors.indexOf(k) % VENDOR_PAL.length], values: new Float64Array(N) };
      g[k].values[t] += a.acc;
    }
    let keys = ordered(mixBy, Object.keys(g));
    if (mixBy === "vendor" && keys.length > 8) {   // fold the long tail into "Other"
      keys.sort((a, b) => sumArr(g[b].values) - sumArr(g[a].values));
      const other = { key: "other", label: "Other vendors", color: INK4, values: new Float64Array(N) };
      for (const k of keys.slice(7)) for (let t = 0; t < N; t++) other.values[t] += g[k].values[t];
      g.other = other; keys = [...keys.slice(0, 7), "other"];
    }
    keys.forEach((k, i) => { if (mixBy === "vendor" && k !== "other") g[k].color = VENDOR_PAL[i]; });
    return { stacks: keys.map(k => g[k]), lines: mode === "ondemand" ? [] : [{ key: "up", label: "Reserved in service", color: INK, values: Float64Array.from(H, h => h.fleetUp), dash: "3,2" }] };
  }, [sim, mixBy, mode]);

  // ── Economics: per hour, per day (each hour shows its day's total) or cumulative ──
  const money = useMemo(() => {
    const run = f => {
      const v = Float64Array.from(H, f);
      if (econView === "cum") for (let t = 1; t < N; t++) v[t] += v[t - 1];
      if (econView === "day") for (let d = 0; d < S.DAYS; d++) { let a = 0; for (let t = d * 24; t < d * 24 + 24; t++) a += v[t]; for (let t = d * 24; t < d * 24 + 24; t++) v[t] = a; }
      return v;
    };
    const profit = run(x => x.rev - x.costFleet - x.costOD);
    return {
      stacks: [{ key: "fleet", label: "Reserved cost", color: "#b7cbe0", values: run(x => x.costFleet) },
               { key: "od", label: "On-demand cost", color: "#f3c09c", values: run(x => x.costOD) }],
      lines: [{ key: "rev", label: "Revenue", color: "#14532d", width: 2.5, values: run(x => x.rev) }],
      cash: H[0].cash == null ? null : [{ key: "cash", label: "Cash on hand", color: "#1c3d5a", width: 2, values: Float64Array.from(H, x => x.cash) }],
      profit: [{ key: "gain", label: "Profit", color: GOOD, values: profit.map(v => Math.max(0, v)) },
               { key: "loss", label: "Loss", color: NEG, values: profit.map(v => Math.min(0, v)) }],
    };
  }, [sim, econView]);

  const WL = wlSeries, MX = mixSeries, MN = money;
  // ── Event ticks on the month charts ──
  const demandMarks = useMemo(() => demand.events.map(e => ({ t: e.t, color: EVENT_COLOR[e.kind], label: e.label })), [demand]);
  const supplyMarks = useMemo(() => supply.events.filter(e => e.kind !== "stockout").map(e => ({ t: e.t, color: EVENT_COLOR[e.kind], label: e.label })), [supply]);

  // ── This hour ──
  const h = H[hour];
  const arrive = sumArr(h.arrive), served = sumArr(h.served), lost = sumArr(h.lost);
  const peakArr = useMemo(() => Math.max(...H.map(x => sumArr(x.arrive))), [sim]);
  const reqMin = streams.reduce((a, s, i) => a + h.arrive[i] * 60 / s.osl, 0);
  const mtd = { rev: 0, cost: 0, arrive: 0, served: 0 };
  for (let t = 0; t <= hour; t++) { mtd.rev += H[t].rev; mtd.cost += H[t].costFleet + H[t].costOD; mtd.arrive += sumArr(H[t].arrive); mtd.served += Math.min(sumArr(H[t].served), sumArr(H[t].arrive)); }
  const usedByPool = new Float64Array(pools.length), tokByPool = new Float64Array(pools.length);
  for (const a of h.calloc) { usedByPool[a.p] += a.acc; tokByPool[a.p] += a.tok; }

  // Workload now, grouped the same way as panel A; each group expands to its streams (use case × region × LLM × tier).
  const WL_DIM = { tier: "Speed tier", profile: "Use case", region: "Region", model: "LLM" };
  const mixDim = wlBy === "tier" ? "profile" : "tier";
  const useRows = (() => {
    const g = {};
    streams.forEach((st, i) => { const [k, label, color] = sGroup[wlBy](st); (g[k] = g[k] || { key: k, label, color, idx: [] }).idx.push(i); });
    return ordered(wlBy, Object.keys(g)).map(k => {
      const r = g[k], sum = f => r.idx.reduce((a, i) => a + f(i), 0);
      const part = dim => { const m = {}; for (const i of r.idx) { const [kk, l, c] = sGroup[dim](streams[i]); (m[kk] = m[kk] || { k: kk, l, c, v: 0 }).v += h.arrive[i]; } return ordered(dim, Object.keys(m)).map(x => m[x]); };
      return { ...r, mix: part(mixDim),
        arrive: sum(i => h.arrive[i]), served: sum(i => h.served[i]), lost: sum(i => h.lost[i]), req: sum(i => h.arrive[i] * 60 / streams[i].osl) };
    });
  })();
  const useMax = Math.max(...useRows.map(r => r.arrive), 1);
  const streamLabel = st => ["profile", "region", "model", "tier"].filter(d => d !== wlBy).map(d => sGroup[d](st)[1]).join(" · ");
  const chipsOfStream = i => { const m = {}; for (const a of h.alloc) if (a.s === i) m[pools[a.p].chip] = (m[pools[a.p].chip] || 0) + a.tok; return Object.entries(m).sort((a, b) => b[1] - a[1]); };

  // Matching now (Sankey)
  const sankey = useMemo(() => {
    const Ls = {}, Rs = {}, links = {}, vendors = [...new Set(pools.map(p => p.provider))];
    for (const a of h.alloc) {
      const s = streams[a.s], p = pools[a.p], [lk, ll, lc] = sGroup[sanL](s), [rk, rl, rc] = pGroup[sanR](p);
      Ls[lk] = { key: lk, label: ll, color: lc }; Rs[rk] = { key: rk, label: rl, color: rc || VENDOR_PAL[vendors.indexOf(rk) % VENDOR_PAL.length] };
      const k = lk + "→" + rk; links[k] = links[k] || { from: lk, to: rk, value: 0, acc: 0, color: lc, from_l: ll, to_l: rl }; links[k].value += a.tok; links[k].acc += a.acc;
    }
    const ls = Object.values(links).map(l => ({ ...l, tip: [<b key="a">{l.from_l} → {l.to_l}</b>, <span key="b">{fmtN(l.value)} tok/s total on {l.acc.toLocaleString()} accelerators</span>] }));
    return { left: ordered(sanL, Object.keys(Ls)).map(k => Ls[k]), right: ordered(sanR, Object.keys(Rs)).map(k => Rs[k]).sort((a, b) => sanR === "vendor" ? ls.filter(l => l.to === b.key).reduce((s, l) => s + l.value, 0) - ls.filter(l => l.to === a.key).reduce((s, l) => s + l.value, 0) : 0), links: ls };
  }, [sim, hour, sanL, sanR]);

  // Supply grouped the same way as panel C (sparklines over the month, numbers for this hour).
  const SUP_DIM = { chip: "Accelerator", source: "Capacity type", region: "Region", vendor: "Vendor" };
  const supColor = useMemo(() => Object.fromEntries(mixSeries.stacks.map(x => [x.key, x.color])), [mixSeries]);
  // Average $/hr: reserved weighted by accelerators under contract, on-demand by accelerators available this hour.
  const wavg = (ps, w) => { let a = 0, b = 0; for (const p of ps) { a += p.price * w(p); b += w(p); } return b > 0 ? a / b : null; };
  const supRows = (() => {
    const g = {};
    pools.forEach((p, i) => { const [k, label, color] = pGroup[mixBy](p); (g[k] = g[k] || { key: k, label, color: supColor[k] || color || INK4, ps: [] }).ps.push({ ...p, i, avail: p.qty[hour], used: Math.round(usedByPool[i]), tok: tokByPool[i] }); });
    const rows = Object.values(g).map(r => { const ps = r.ps, mk = ps.filter(p => p.kind === "market"), fl = ps.filter(p => p.kind === "fleet");
      return { ...r, avail: ps.reduce((a, p) => a + p.avail, 0), used: ps.reduce((a, p) => a + p.used, 0), fleetUp: fl.reduce((a, p) => a + p.avail, 0),
        fleetUsed: fl.reduce((a, p) => a + p.used, 0), mktUsed: mk.reduce((a, p) => a + p.used, 0),
        avgRes: wavg(fl, p => p.owned[hour]), avgOD: wavg(mk, p => p.avail), tok: ps.reduce((a, p) => a + p.tok, 0) }; });
    return mixBy === "vendor" ? rows.sort((a, b) => b.used - a.used || b.avail - a.avail) : ordered(mixBy, rows.map(r => r.key)).map(k => rows.find(r => r.key === k));
  })();
  // Inside a group, pools are listed under their region (accelerator view) or their accelerator (other views).
  // Cluster layout of a pool: networked blocks a replica can span, or standalone nodes.
  const clusterText = p => { if (!p.clusters) return `standalone ${p.node}-accelerator nodes (no fast network between them)`;
    const c = p.clusters, nodesOnly = c.every(x => x === p.node);
    return nodesOnly ? `${c.length} standalone ${p.node}-accelerator nodes` : `${c.length === 1 ? "1 networked cluster" : `${c.length} networked clusters`}: ${c.join(" + ")}`; };
  const supSub = mixBy === "chip" ? p => [p.region, p.region] : p => [p.chip, shortOf(p.chip)];
  const supSubOrder = mixBy === "chip" ? S.REGIONS : CHIP_ORDER;

  // ── F–H. Why profit is what it is, over the selected period ──
  // Every dollar is traced to a cause. Revenue side: demand at list price, minus what went unserved (by reason).
  // Cost side: accelerator-hours that carried tokens at full replica capacity, the unused part of
  // part-filled replicas, and reserved hours that ran nothing (idle, or down for failures and maintenance).
  // Segment revenue is each served token at its use case's price, scaled so each hour sums to that hour's revenue.
  const PROF_HW = { chip: pGroup.chip, vendor: pGroup.vendor, hwregion: pGroup.region, source: pGroup.source };
  const clsOf = useMemo(() => { const o = new Int32Array(streams.length); sim.classes.forEach((c, k) => c.members.forEach(i => { o[i] = k; })); return o; }, [sim]);
  // Why a demand class goes unserved: nothing eligible at all, nothing eligible at a profit, or the eligible pools were full.
  const lostWhy = useMemo(() => sim.pairs.map(L => !L.length ? "noHw" : profitableOnly && !L.some(e => e.ok) ? "unprof" : "cap"), [sim, profitableOnly]);
  const win = profWin === "hour" ? [hour, hour] : profWin === "mtd" ? [0, hour] : [0, N - 1];
  const whyFor = dim => {
    const [t0, t1] = win;
    const hw = !!PROF_HW[dim], key = hw ? PROF_HW[dim] : sGroup[dim], vendors = [...new Set(pools.map(q => q.provider))];
    const seg = {}, row = (k, l, c) => (seg[k] = seg[k] || { key: k, label: l, color: c || VENDOR_PAL[vendors.indexOf(k) % VENDOR_PAL.length], tok: 0, rev: 0, cost: 0, prod: 0, slack: 0, idle: 0, down: 0, pen: 0, lost: { noHw: 0, unprof: 0, cap: 0, cash: 0 } });
    const B = { rev: 0, pen: 0, prod: 0, slack: 0, idle: 0, down: 0, noHw: 0, unprof: 0, cap: 0, cash: 0 };
    const cls = {}, pool = {}, pair = {};
    for (let t = t0; t <= t1; t++) {
      const x = H[t], used = new Float64Array(pools.length);
      B.rev += x.rev; B.pen += x.pen;
      let raw = 0; for (const a of x.alloc) raw += a.tok * streams[a.s].revPerM * (1 - a.pen);
      const f = raw > 0 ? x.rev / raw : 0;
      for (const a of x.alloc) {
        const st = streams[a.s], pl = pools[a.p], [k, l, c] = hw ? key(pl) : key(st), r = row(k, l, c);
        const cost = a.acc * pl.price, fill = a.acc * a.cap > 0 ? Math.min(1, a.tok / (a.acc * a.cap)) : 1, rv = a.tok * st.revPerM * (1 - a.pen) * f;
        r.tok += a.tok * 3600; r.rev += rv; r.cost += cost; r.prod += cost * fill; r.slack += cost * (1 - fill); r.pen += a.tok * st.revPerM * a.pen * f;
        B.prod += cost * fill; B.slack += cost * (1 - fill); used[a.p] += a.acc;
        const pk = pl.chip + "|" + st.model, q = (pair[pk] = pair[pk] || { chip: pl.chip, model: st.model, rev: 0, prod: 0, slack: 0, tok: 0 });
        q.rev += rv; q.prod += cost * fill; q.slack += cost * (1 - fill); q.tok += a.tok * 3600;
      }
      streams.forEach((st, i) => { if (!(x.lost[i] > 0)) return;
        const k = clsOf[i], why = lostWhy[k] === "cap" && x.cashBound ? "cash" : lostWhy[k], v = x.lost[i] * 3600 * st.revPerM / 1e6;
        B[why] += v; const c = (cls[k] = cls[k] || { k, why, rev: 0, tok: 0 }); c.rev += v; c.tok += x.lost[i] * 3600;
        if (!hw) { const [kk, l, cc] = key(st); row(kk, l, cc).lost[why] += v; } });
      pools.forEach((pl, i) => { if (pl.kind !== "fleet") return;
        const idle = Math.max(0, pl.qty[t] - used[i]) * pl.price, down = Math.max(0, pl.owned[t] - pl.qty[t]) * pl.price;
        B.idle += idle; B.down += down;
        const o = (pool[i] = pool[i] || { i, idle: 0, paid: 0 }); o.idle += idle; o.paid += pl.owned[t] * pl.price;
        if (hw) { const [k, l, cc] = key(pl); const r = row(k, l, cc); r.idle += idle; r.down += down; r.cost += idle + down; } });
    }
    const rows = Object.values(seg).map(r => ({ ...r, unserved: r.lost.noHw + r.lost.unprof + r.lost.cap + r.lost.cash, profit: r.rev - r.cost })).sort((a, b) => b.profit - a.profit);
    const cost = B.prod + B.slack + B.idle + B.down;

    // Levers: the specific fixes, each with the $ it is worth over the period.
    // Growth: demand turned away, merged across regions by LLM × tier × reason. Valued at the revenue it would bring.
    const C = sim.classes, grow = {}, cut = [];
    for (const c of Object.values(cls)) {
      const k = C[c.k], L = sim.pairs[c.k], best = L.find(e => e.ok) || L[0], gk = `${k.model}|${k.tier}|${c.why}`;
      const g = (grow[gk] = grow[gk] || { model: k.model, tier: k.tier, why: c.why, v: 0, tok: 0, profit: 0, regions: [], lo: Infinity, price: 0 });
      g.v += c.rev; g.tok += c.tok; g.regions.push(k.region); g.price = Math.max(g.price, k.revPerM);
      if (best) { g.lo = Math.min(g.lo, best.rank); g.chip = g.lo === best.rank ? pools[best.pi].chip : g.chip; if (c.why === "cap" || c.why === "cash") g.profit += c.rev * Math.max(0, 1 - best.rank / k.revPerM); }
    }
    const growth = Object.values(grow).map(g => {
      const what = `${MODEL_SHORT[g.model]} ${TIER_NAME[g.tier]}`, where = ordered("region", g.regions).join(", ");
      return { v: g.v, ...(g.why === "cash" ? { title: `Free up cash for: ${what}`, detail: `${where}. On-demand capacity was there but cash on hand ran out, so ${fmtN(g.tok)} tokens were turned away. More starting capital, a smaller reserved commitment, or faster customer payment would serve it.` } : g.why === "cap" ? { title: `Add capacity: ${what}`, detail: `${where}. Profitable pools were full — ${fmtN(g.tok)} tokens turned away. Cheapest option ${shortOf(g.chip)} at ${fmtPerM(g.lo)} vs ${fmtPerM(g.price)} per 1M, so about ${fmtUSD(g.profit)} of it would be profit.` }
        : g.why === "unprof" ? { title: `Cut the cost to serve: ${what}`, detail: `${where}. Every option costs more than the price — cheapest is ${shortOf(g.chip)} at ${fmtPerM(g.lo)} vs ${fmtPerM(g.price)} per 1M. Compile it on a chip that is faster per $, or reprice the tier.` }
        : { title: `No hardware for: ${what}`, detail: `${where}. Nothing compiled reaches ${TIER_NAME[g.tier]} speed for this LLM in the allowed regions. Compile it on a chip available there${g.tier === "fast" ? ", or let Fast work leave its geography" : ""}.` }) };
    }).sort((a, b) => b.v - a.v);
    // Cost: money spent that earned nothing, or earned less than it cost.
    for (const o of Object.values(pool)) if (o.idle > 0) { const pl = pools[o.i];
      cut.push({ v: o.idle, title: `Idle reserved ${shortOf(pl.chip)} — ${pl.provider} ${pl.region}`, detail: `${pct(o.idle, o.paid)} of paid hours ran nothing, mostly nights and weekends. Fill it with Economy or batch work, or move part of the contract to on-demand.` }); }
    for (const q of Object.values(pair)) {
      if (q.prod > q.rev) cut.push({ v: q.prod - q.rev, title: `${MODEL_SHORT[q.model]} on ${shortOf(q.chip)} loses money even when full`, detail: `${fmtPerM(q.prod / q.tok * 1e6)} cost vs ${fmtPerM(q.rev / q.tok * 1e6)} price per 1M. It lands there because reserved capacity was otherwise idle; a chip faster per $ for this LLM would earn the difference.` });
      if (q.slack > 0.2 * (q.prod + q.slack) && q.slack > 50) cut.push({ v: q.slack, title: `Part-empty ${MODEL_SHORT[q.model]} replicas on ${shortOf(q.chip)}`, detail: `Replicas averaged ${pct(q.prod, q.prod + q.slack)} full. Narrower replicas, or pooling demand from more regions onto fewer replicas, closes the gap.` });
    }
    cut.sort((a, b) => b.v - a.v);
    return { rows, B, cost, growth: growth.filter(l => l.v >= 1).slice(0, 5), cut: cut.filter(l => l.v >= 1).slice(0, 5), hw };
  };
  const winDeps = [sim, profWin, profWin === "month" ? 0 : hour, lostWhy];
  const why = useMemo(() => whyFor(profBy), [...winDeps, profBy]);
  const whyUE = useMemo(() => (ueBy === profBy ? why : whyFor(ueBy)), [...winDeps, ueBy, why]);

  // Daily revenue and cost per segment and sub-segment, over the whole month (for the heatmap in G).
  const SUB_OF = { profile: "model", model: "profile", tier: "model", region: "model", chip: "model", vendor: "chip", hwregion: "chip", source: "chip" };
  const DIM_NAME = { profile: "use case", model: "LLM", tier: "tier", region: "region", chip: "accelerator", vendor: "vendor", hwregion: "region", source: "capacity type" };
  const daily = useMemo(() => {
    const Dn = S.DAYS, sub = SUB_OF[profBy], hw = !!PROF_HW[profBy], subHw = !!PROF_HW[sub], vendors = [...new Set(pools.map(q => q.provider))];
    const by = (d, st, pl) => (PROF_HW[d] ? PROF_HW[d](pl) : sGroup[d](st));
    const mk = (o, k, l, c) => (o[k] = o[k] || { key: k, label: l, color: c || VENDOR_PAL[vendors.indexOf(k) % VENDOR_PAL.length], rev: new Float64Array(Dn), cost: new Float64Array(Dn), subs: {} });
    const g = {}, IDLE = ["_idle", "Reserved, idle or down", INK4];
    for (let t = 0; t < N; t++) {
      const x = H[t], d = Math.floor(t / 24), used = new Float64Array(pools.length);
      let raw = 0; for (const a of x.alloc) raw += a.tok * streams[a.s].revPerM * (1 - a.pen);
      const f = raw > 0 ? x.rev / raw : 0;
      for (const a of x.alloc) {
        const st = streams[a.s], pl = pools[a.p], rv = a.tok * st.revPerM * (1 - a.pen) * f, c = a.acc * pl.price;
        const r = mk(g, ...by(profBy, st, pl)), q = mk(r.subs, ...by(sub, st, pl));
        r.rev[d] += rv; r.cost[d] += c; q.rev[d] += rv; q.cost[d] += c; used[a.p] += a.acc;
      }
      pools.forEach((pl, i) => { if (pl.kind !== "fleet") return; const c = Math.max(0, pl.owned[t] - used[i]) * pl.price; if (!c) return;
        const r = hw ? mk(g, ...by(profBy, null, pl)) : mk(g, ...IDLE); r.cost[d] += c;
        if (hw) mk(r.subs, ...(subHw ? by(sub, null, pl) : IDLE)).cost[d] += c; });
    }
    const tot = r => sumArr(r.rev) - sumArr(r.cost), fin = r => ({ ...r, profit: tot(r), subs: Object.values(r.subs).map(q => ({ ...q, profit: tot(q) })).sort((a, b) => b.profit - a.profit) });
    const rows = Object.values(g).map(fin).sort((a, b) => (a.key === "_idle") - (b.key === "_idle") || b.profit - a.profit);
    let maxAbs = 1, maxRev = 1, maxCost = 1;
    for (const r of rows) for (let k = 0; k < Dn; k++) { maxAbs = Math.max(maxAbs, Math.abs(r.rev[k] - r.cost[k])); maxRev = Math.max(maxRev, r.rev[k]); maxCost = Math.max(maxCost, r.cost[k]); }
    return { rows, maxAbs, maxRev, maxCost, sub };
  }, [sim, profBy]);


  // Two-attribute profit matrix over the selected period. Idle / down reserved hours can be placed only when both
  // attributes describe hardware or time; otherwise they are reported beside the matrix.
  const M_DIMS = { profile: "Use case", model: "LLM", tier: "Speed tier", region: "Customer region", chip: "Accelerator", vendor: "Vendor", hwregion: "Accelerator region", source: "Capacity type", hod: "Hour of day", daytype: "Weekday / weekend" };
  const M_WORK = { profile: 1, model: 1, tier: 1, region: 1 };
  const matrix = useMemo(() => {
    const [t0, t1] = profWin === "hour" ? [hour, hour] : profWin === "mtd" ? [0, hour] : [0, N - 1];
    const vendors = [...new Set(pools.map(q => q.provider))];
    const get = (d, st, pl, t) => d === "hod" ? [t % 24, String(t % 24).padStart(2, "0"), null] : d === "daytype" ? (S.isWeekend(t) ? ["we", "Weekend", null] : ["wd", "Weekday", null])
      : PROF_HW[d] ? PROF_HW[d](pl) : sGroup[d](st);
    const R = {}, C = {}, cell = {}, add = (r, c, rev, cost, tok) => { const k = r[0] + "§" + c[0], x = (cell[k] = cell[k] || { rev: 0, cost: 0, tok: 0 }); x.rev += rev; x.cost += cost; x.tok += tok;
      R[r[0]] = R[r[0]] || { key: r[0], label: r[1], color: r[2] || VENDOR_PAL[vendors.indexOf(r[0]) % VENDOR_PAL.length], rev: 0, cost: 0, tok: 0 }; C[c[0]] = C[c[0]] || { key: c[0], label: c[1], color: c[2] || VENDOR_PAL[vendors.indexOf(c[0]) % VENDOR_PAL.length], rev: 0, cost: 0, tok: 0 };
      for (const o of [R[r[0]], C[c[0]]]) { o.rev += rev; o.cost += cost; o.tok += tok; } };
    const idleIn = !M_WORK[mRow] && !M_WORK[mCol];
    let outside = 0;
    for (let t = t0; t <= t1; t++) {
      const x = H[t], used = new Float64Array(pools.length);
      let raw = 0; for (const a of x.alloc) raw += a.tok * streams[a.s].revPerM * (1 - a.pen);
      const f = raw > 0 ? x.rev / raw : 0;
      for (const a of x.alloc) { const st = streams[a.s], pl = pools[a.p]; used[a.p] += a.acc;
        add(get(mRow, st, pl, t), get(mCol, st, pl, t), a.tok * st.revPerM * (1 - a.pen) * f, a.acc * pl.price, a.tok * 3600); }
      pools.forEach((pl, i) => { if (pl.kind !== "fleet") return; const c = Math.max(0, pl.owned[t] - used[i]) * pl.price; if (!c) return;
        if (idleIn) add(get(mRow, null, pl, t), get(mCol, null, pl, t), 0, c, 0); else outside += c; });
    }
    const order = (d, o) => { const ks = Object.keys(o); return d === "hod" ? ks.sort((a, b) => a - b) : d === "daytype" ? ["wd", "we"].filter(k => o[k]) : ordered(PROF_HW[d] ? { hwregion: "region" }[d] || d : d, ks); };
    const rows = order(mRow, R).map(k => R[k]), cols = order(mCol, C).map(k => C[k]);
    let maxAbs = 1, maxRev = 1, maxCost = 1, maxPer = 0.01;
    for (const c of Object.values(cell)) { maxAbs = Math.max(maxAbs, Math.abs(c.rev - c.cost)); maxRev = Math.max(maxRev, c.rev); maxCost = Math.max(maxCost, c.cost); if (c.tok > 0) maxPer = Math.max(maxPer, Math.abs(c.rev - c.cost) / c.tok * 1e6); }
    return { rows, cols, cell, outside, maxAbs, maxRev, maxCost, maxPer };
  }, [sim, mRow, mCol, profWin, profWin === "month" ? 0 : hour]);

  const winLabel = profWin === "hour" ? "this hour" : profWin === "mtd" ? "month to date" : "full month";
  // One-line diagnosis per segment: the largest thing pulling its profit down (or, if profitable, what limits growth).
  const driver = (r, hw) => {
    const gap = Math.max(0, r.prod - r.rev), costs = [
      [gap, `costs more than its price even with full replicas (${fmtPerM(r.prod / r.tok * 1e6)} vs ${fmtPerM(r.rev / r.tok * 1e6)} per 1M)`],
      [r.slack, `replicas only ${pct(r.prod, r.prod + r.slack)} full — ${fmtUSD(r.slack)} paid for unused capacity`],
      [r.idle, `reserved capacity idle — ${fmtUSD(r.idle)} paid for nothing`],
      [r.down, `reserved capacity down — ${fmtUSD(r.down)}`]].sort((a, b) => b[0] - a[0]);
    const lostTop = Object.entries(r.lost).sort((a, b) => b[1] - a[1])[0], LOST = { noHw: "no eligible hardware", unprof: "no option profitable at the price", cap: "out of capacity", cash: "out of cash for on-demand" };
    if (r.profit < 0 && costs[0][0] > 0) return <><b style={{ color: NEG }}>Losing:</b> {costs[0][1]}.</>;
    if (!hw && lostTop[1] > 0.15 * Math.max(r.rev, 1)) return <><b style={{ color: GOLD }}>Turning away</b> {fmtUSD(r.unserved)} of demand, mostly {LOST[lostTop[0]]}.</>;
    if (r.profit >= 0 && r.tok) return <><b style={{ color: GOOD }}>Healthy:</b> sells at {fmtPerM(r.rev / r.tok * 1e6)}, costs {fmtPerM(r.prod / r.tok * 1e6)} per 1M when full{costs[0][0] > 0.1 * r.rev ? `; biggest drag: ${costs[0][1]}` : ""}.</>;
    return costs[0][0] > 0 ? <>{costs[0][1]}.</> : "—";
  };

  // Matcher detail: this hour's placements
  const placements = [...h.calloc].sort((a, b) => a.step - b.step || b.tok - a.tok);
  const STEP_NAME = { 1: { regret: "Place (regret)", greedy: "Place (tier order)", fleet: "Place (reserved first)" }[h.order], 2: "Backfill to reserved", 3: "Deferred economy", 4: "Idle reserved" };

  const lostWarn = arrive > 0 && lost / arrive > 0.05;
  const CLOCKS = ["US-East", "US-West", "EU-Central", "APAC-NE"];
  const localClock = r => { const w = when(hour, S.REGION_TZ[r]); return `${r} ${w.dow} ${w.hh}`; };
  const jump = [["Peak demand", H.reduce((b, x) => (sumArr(x.arrive) > sumArr(H[b].arrive) ? x.t : b), 0)],
                ["Most unserved", H.reduce((b, x) => (sumArr(x.lost) > sumArr(H[b].lost) ? x.t : b), 0)],
                ["Most on-demand", H.reduce((b, x) => (x.odUsed > H[b].odUsed ? x.t : b), 0)],
                ["Quietest", H.reduce((b, x) => (sumArr(x.arrive) < sumArr(H[b].arrive) ? x.t : b), 0)]];

  return (
    <div style={{ minHeight: "100vh", background: BG, color: INK, fontFamily: F }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;700;800&family=Public+Sans:wght@400;500;600;700&display=swap');
        *{box-sizing:border-box;margin:0;padding:0}
        body{background:${BG};font-variant-numeric:tabular-nums}
        input[type=range]{-webkit-appearance:none;background:${LINE};border-radius:3px;height:4px}
        input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:15px;height:15px;border-radius:50%;background:${ACC};cursor:pointer;border:2px solid #fff;box-shadow:0 1px 2px rgba(24,32,42,.25)}
        button:focus-visible{outline:2px solid ${ACC};outline-offset:1px}
        a{color:${ACC};text-decoration:none;font-weight:600} a:hover{text-decoration:underline}
      `}</style>

      <div style={{ maxWidth: 1320, margin: "0 auto", padding: "20px 16px 60px" }}>
        {/* Header */}
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: 10, marginBottom: 14 }}>
          <div>
            <div style={{ fontFamily: D, fontWeight: 800, fontSize: 26, letterSpacing: "-0.01em" }}>Inference Economics Simulator</div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 12, fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: INK3 }}>Demand scenario</span>
            <Pills value={simScen} onChange={setSimScen} options={scen.map(x => [x.key, x.label])} />
          </div>
        </div>

        {/* Player */}
        <div style={{ position: "sticky", top: 0, zIndex: 20, background: BG, padding: "8px 0 10px", borderBottom: `1px solid ${LINE}`, display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <style>{`@keyframes fmPulse{0%{box-shadow:0 0 0 0 ${ACC}88}70%{box-shadow:0 0 0 9px ${ACC}00}100%{box-shadow:0 0 0 0 ${ACC}00}}`}</style>
          <button onClick={() => { if (hour >= N - 1) setHour(0); setPlaying(p => !p); setPlayed(true); }} title="Run the month hour by hour (Space)"
            style={{ height: 34, padding: "0 16px 0 12px", borderRadius: 17, border: "none", background: ACC, color: "#fff", fontFamily: F, fontSize: 14, fontWeight: 700, cursor: "pointer", display: "inline-flex", alignItems: "center", gap: 7, animation: played ? "none" : "fmPulse 1.8s ease-out infinite" }}>
            <span style={{ fontSize: 13 }}>{playing ? "❚❚" : "▶"}</span>{playing ? "Pause" : hour > 0 && hour < N - 1 ? "Resume simulation" : "Start simulation"}</button>
          <button onClick={() => seek(Math.max(0, hour - 1))} title="← (shift: a day)" style={{ height: 32, padding: "0 9px", borderRadius: 6, border: `1px solid ${LINE}`, background: PANEL, cursor: "pointer" }}>‹</button>
          <button onClick={() => seek(Math.min(N - 1, hour + 1))} title="→ (shift: a day)" style={{ height: 32, padding: "0 9px", borderRadius: 6, border: `1px solid ${LINE}`, background: PANEL, cursor: "pointer" }}>›</button>
          <div title={CLOCKS.map(localClock).join(" · ")} style={{ fontFamily: D, fontWeight: 700, fontSize: 16, minWidth: 190, cursor: "help" }}>{hourLabel(hour)}</div>
          <input type="range" min={0} max={N - 1} value={hour} onChange={e => seek(+e.target.value)} style={{ flex: "1 1 220px" }} aria-label="Hour of the month" />
          <select value="" onChange={e => e.target.value !== "" && seek(+e.target.value)} aria-label="Jump to"
            style={{ fontFamily: F, fontSize: 12, height: 28, borderRadius: 6, border: `1px solid ${LINE}`, background: PANEL, color: INK2, padding: "0 6px" }}>
            <option value="">Jump to…</option>
            {jump.map(([l, t]) => <option key={l} value={t}>{l}</option>)}
          </select>
          <Pills value={speed} onChange={setSpeed} options={[[6, "6 h/s"], [12, "12 h/s"], [24, "1 day/s"], [72, "3 days/s"]]} />
        </div>

        {/* ═════ OVERVIEW ═════ */}
        <Section kind="overview" title="Overview">
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(280px, 100%), 1fr))", gap: 12 }}>
          <SummaryCard kind="workload" title="Compute Demand" rows={[
            ["Demand this hour", `${fmtN(arrive)} tok/s total`],
            ["Requests", `${fmtN(reqMin)}/min`],
            ["vs month peak", `${Math.round(arrive / peakArr * 100)}%`],
            ["Served this hour", pct(Math.min(served, arrive), arrive), lostWarn ? NEG : null],
            ["Served, month to date", pct(mtd.served, mtd.arrive)]]} />
          <SummaryCard kind="fleet" title="Compute Supply" rows={[
            ["Accelerators running", (h.fleetUsed + h.odUsed).toLocaleString()],
            ["Reserved in use", mode === "ondemand" ? "— (none held)" : `${h.fleetUsed.toLocaleString()} of ${h.fleetUp.toLocaleString()}`],
            ["Reserved utilization", mode === "ondemand" || !h.fleetUp ? "—" : pct(h.fleetUsed, h.fleetUp)],
            ["On-demand in use", mode === "reserved" ? "— (none allowed)" : h.odUsed.toLocaleString()]]} />
          <SummaryCard kind="economics" title="Economics" cols={["This hour", "Month to date"]} rows={[
            ["Revenue", fmtUSD(h.rev), null, fmtUSD(mtd.rev)],
            ["Cost", fmtUSD(h.costFleet + h.costOD), null, fmtUSD(mtd.cost)],
            ["Profit", fmtUSD(h.rev - h.costFleet - h.costOD), h.rev - h.costFleet - h.costOD >= 0 ? GOOD : NEG, fmtUSD(mtd.rev - mtd.cost), mtd.rev - mtd.cost >= 0 ? GOOD : NEG],
            ...(h.cash != null ? [["Cash on hand", "", null, fmtUSD(h.cash), h.cash > 0 ? null : NEG]] : [])]} />
        </div>

        <div style={{ marginTop: 22 }}>
          <Panel letter="A" title="Matching results — compute demand served by compute supply, this hour">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 16, flexWrap: "wrap", marginBottom: 10, paddingBottom: 10, borderBottom: `1px solid ${LINE}` }}>
              <div>
                <div style={{ fontFamily: D, fontWeight: 800, fontSize: 13, letterSpacing: "0.08em", textTransform: "uppercase", color: INK, marginBottom: 6 }}>◀ Compute demand <span style={{ fontFamily: F, fontWeight: 500, fontSize: 12, letterSpacing: 0, textTransform: "none", color: INK3 }}>grouped by</span></div>
                <Pills value={sanL} onChange={setSanL} options={[["profile", "Use case"], ["tier", "Tier"], ["region", "Region"], ["model", "LLM"]]} />
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontFamily: D, fontWeight: 800, fontSize: 13, letterSpacing: "0.08em", textTransform: "uppercase", color: INK, marginBottom: 6 }}><span style={{ fontFamily: F, fontWeight: 500, fontSize: 12, letterSpacing: 0, textTransform: "none", color: INK3 }}>grouped by</span> Compute supply ▶</div>
                <div style={{ display: "flex", justifyContent: "flex-end" }}><Pills value={sanR} onChange={setSanR} options={[["chip", "Accelerator"], ["vendor", "Vendor"], ["region", "Region"], ["source", "Reserved vs on-demand"]]} /></div>
              </div>
            </div>
            <Sankey left={sankey.left} right={sankey.right} links={sankey.links} />
          </Panel>
        </div>
        </Section>

        {/* ═════ WORKLOAD ═════ */}
        <Section kind="workload" title="Compute Demand">
        <div style={{ display: "grid", gap: 22 }}>
          <Panel letter="B" title="Workload served — output tokens/s, total" right={<div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}><Pills label="By" value={wlBy} onChange={setWlBy} options={[["tier", "Speed tier"], ["profile", "Use case"], ["region", "Region"], ["model", "LLM"]]} /></div>}>
            <Legend items={[...WL.stacks, ...WL.lines]} />
            <TimeChart stacks={WL.stacks} lines={WL.lines} hour={hour} onSeek={seek} unit=" tok/s total" markers={demandMarks} />
          </Panel>
          <Panel letter="C" title={`Workload now — by ${WL_DIM[wlBy].toLowerCase()}`}>
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>{WL_DIM[wlBy]}</th><th style={th("left")}>By {WL_DIM[mixDim].toLowerCase()}</th><th style={th()}>tok/s total</th><th style={th()}>Req/min</th><th style={th()}>Served</th></tr></thead>
                <tbody>{useRows.map(r => {
                  const ok = wlBy + "|" + r.key, open = openUse[ok];
                  const rows = open ? r.idx.filter(i => h.arrive[i] > 0 || h.served[i] > 0).sort((a, b) => h.arrive[b] - h.arrive[a]) : [];
                  return [<tr key={r.key} onClick={() => setOpenUse(o => ({ ...o, [ok]: !o[ok] }))} style={{ cursor: "pointer" }}>
                    <td style={td({ textAlign: "left", fontWeight: 600 })}><span style={{ color: INK4, display: "inline-block", width: 14 }}>{open ? "▾" : "▸"}</span><Swatch color={r.color} />{r.label}</td>
                    <td style={td({ textAlign: "left" })}><Bar max={useMax} parts={r.mix.map(x => ({ v: x.v, color: x.c, title: `${x.l}: ${fmtN(x.v)} tok/s total` }))} /></td>
                    <td style={td()}>{fmtN(r.arrive)}</td>
                    <td style={td({ color: INK2 })}>{fmtN(r.req)}</td>
                    <td style={td({ color: r.lost > r.arrive * 0.05 ? NEG : r.lost > 0 ? GOLD : GOOD, fontWeight: 600 })}>{r.arrive ? pct(Math.min(r.arrive, r.arrive - r.lost), r.arrive) : "—"}</td>
                  </tr>,
                  open && <tr key={r.key + "_h"} style={{ background: TINT }}>{["Stream · request shape · price", "Running on", "tok/s total", "Req/min", "Served"].map((x, k) =>
                    <td key={k} style={td({ textAlign: k < 2 ? "left" : "right", paddingLeft: k ? 9 : 30, fontSize: 11, color: INK3, fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" })}>{x}</td>)}</tr>,
                  ...rows.map(i => { const st = streams[i], ch = chipsOfStream(i);
                    return <tr key={st.key} style={{ background: TINT, fontSize: 12 }}>
                      <td style={td({ textAlign: "left", paddingLeft: 30 })}>{streamLabel(st)}
                        <div style={{ color: INK3 }}>{st.isl.toLocaleString()} in ({Math.round(st.cacheHit * 100)}% cached) / {st.osl.toLocaleString()} out · ${st.revPerM.toFixed(2)}/1M out</div></td>
                      <td style={td({ textAlign: "left", color: INK2, whiteSpace: "normal", minWidth: 120 })}>{ch.length ? ch.slice(0, 3).map(([c, v]) => `${shortOf(c)} ${pct(v, h.served[i])}`).join(", ") : <span style={{ color: NEG }}>not served</span>}</td>
                      <td style={td()}>{fmtN(h.arrive[i])}</td>
                      <td style={td({ color: INK2 })}>{fmtN(h.arrive[i] * 60 / st.osl)}</td>
                      <td style={td({ color: h.lost[i] > 0 ? NEG : GOOD, fontWeight: 600 })}>{st.tier === "economy" && h.served[i] < h.arrive[i] && h.lost[i] === 0 ? <span style={{ color: GOLD }}>queued</span> : pct(Math.min(h.served[i], h.arrive[i]), h.arrive[i])}{h.lost[i] > 0 && <div style={{ fontWeight: 400, fontSize: 11 }}>{fmtN(h.lost[i])} lost</div>}</td>
                    </tr>; })];
                })}</tbody>
              </table>
            </div>
          </Panel>
        </div>

        </Section>

        {/* ═════ FLEET ═════ */}
        <Section kind="fleet" title="Compute Supply">
        <div style={{ display: "grid", gap: 22 }}>
          <Panel letter="D" title="Accelerators in use" right={<Pills label="By" value={mixBy} onChange={setMixBy} options={[["chip", "Accelerator"], ["source", "Reserved vs on-demand"], ["region", "Region"], ["vendor", "Vendor"]]} />}>
            <Legend items={[...MX.stacks, ...MX.lines]} />
            <TimeChart stacks={MX.stacks} lines={MX.lines} hour={hour} onSeek={seek} markers={supplyMarks} />
          </Panel>
          <Panel letter="E" title="Operating points — interactivity × throughput">
            <OpPoints data={opData} hour={hour} onSeek={seek} />
          </Panel>
          <Panel letter="F" title="Supply details">
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>{SUP_DIM[mixBy]}</th><th style={th()}>Available</th><th style={th()}>In use</th><th style={th("left")}>Utilization</th><th style={th()}>Reserved<br />in use</th><th style={th()}>On-demand<br />in use</th><th style={th()}>Avg reserved<br />$/hr</th><th style={th()}>Avg on-demand<br />$/hr</th><th style={th()}>tok/s served<br />(total)</th><th style={th()}>Largest free<br />block</th></tr></thead>
                <tbody>{supRows.map(r => {
                  const ok = mixBy + "|" + r.key, open = openChip[ok];
                  const subs = supSubOrder.map(g => ({ g, ps: r.ps.filter(p => supSub(p)[0] === g).sort((a, b) => (a.kind === "fleet" ? -1 : 0) - (b.kind === "fleet" ? -1 : 0) || a.price - b.price) })).filter(x => x.ps.length);
                  return [<tr key={r.key} onClick={() => setOpenChip(o => ({ ...o, [ok]: !o[ok] }))} style={{ cursor: "pointer" }}>
                    <td style={td({ textAlign: "left", fontWeight: 600 })}><span style={{ color: INK4, display: "inline-block", width: 14 }}>{open ? "▾" : "▸"}</span><Swatch color={r.color} />{r.label}
                      {mixBy === "chip" && <span style={{ fontWeight: 400, color: INK3, fontSize: 12 }}> · {CATALOG[r.key].memory_gb} GB · {CATALOG[r.key].mem_bw_tbs} TB/s</span>}</td>
                    <td style={td()}>{r.avail.toLocaleString()}</td>
                    <td style={td({ fontWeight: 600 })}>{Math.round(r.used).toLocaleString()}</td>
                    <td style={td({ textAlign: "left" })}><Bar width={100} max={r.avail} parts={[{ v: r.fleetUsed, color: SRC_COLOR.fleet, title: "reserved" }, { v: r.mktUsed, color: SRC_COLOR.market, title: "on-demand" }]} /></td>
                    <td style={td({ color: INK2 })}>{r.fleetUp ? `${r.fleetUsed} / ${r.fleetUp}` : "—"}</td>
                    <td style={td({ color: r.mktUsed ? SRC_COLOR.market : INK4 })}>{r.mktUsed || "—"}</td>
                    <td style={td({ color: INK2 })}>{r.avgRes != null ? fmtHr(r.avgRes) : "—"}</td>
                    <td style={td({ color: INK2 })}>{r.avgOD != null ? fmtHr(r.avgOD) : "—"}</td>
                    <td style={td()}>{r.tok ? fmtN(r.tok) : "—"}</td>
                    <td style={td({ color: INK2 })}>{Math.max(0, ...r.ps.map(p => h.big[p.i]))}</td>
                  </tr>,
                  open && subs.flatMap(x => [
                    <tr key={ok + x.g} style={{ background: TINT }}><td colSpan={10} style={td({ textAlign: "left", paddingLeft: 30, fontSize: 12, fontWeight: 700, color: INK2 })}>{supSub(x.ps[0])[1]} — {x.ps.reduce((a, p) => a + p.avail, 0).toLocaleString()} available, {x.ps.reduce((a, p) => a + p.used, 0).toLocaleString()} in use</td></tr>,
                    ...x.ps.map(p => <tr key={ok + p.id} style={{ fontSize: 12 }}>
                      <td style={td({ textAlign: "left", paddingLeft: 44 })}>{p.provider}{mixBy !== "chip" && mixBy !== "region" ? ` ${p.region}` : ""} <span style={{ color: INK3 }}>· {p.kind === "fleet" ? `reserved, ${p.contract}` : `on-demand (${p.segment})`}</span>
                        <div style={{ color: INK3, fontSize: 11 }}>{clusterText(p)}</div></td>
                      <td style={td({ color: p.avail === 0 ? NEG : INK })}>{p.avail === 0 ? (p.kind === "fleet" && p.owned[hour] === 0 ? "not yet" : "none") : p.avail.toLocaleString()}</td>
                      <td style={td({ fontWeight: 600 })}>{p.used || "—"}</td>
                      <td style={td({ textAlign: "left" })}><Bar width={100} max={Math.max(p.avail, 1)} parts={[{ v: p.used, color: SRC_COLOR[p.kind] }]} /></td>
                      <td style={td({ color: INK2 })}>{p.kind === "fleet" ? `${p.used} / ${p.avail}` : ""}</td>
                      <td style={td({ color: p.used ? SRC_COLOR.market : INK4 })}>{p.kind === "market" ? p.used || "—" : ""}</td>
                      <td style={td({ color: INK2 })}>{p.kind === "fleet" ? fmtHr(p.price) : ""}</td>
                      <td style={td({ color: INK2 })}>{p.kind === "market" ? fmtHr(p.price) : ""}</td>
                      <td style={td()}>{p.tok ? fmtN(p.tok) : "—"}{p.kind === "fleet" && p.owned[hour] > p.avail && <div style={{ color: NEG }}>{p.owned[hour] - p.avail} down</div>}</td>
                      <td style={td({ color: INK2 })}>{h.big[p.i]}</td>
                    </tr>)])];
                })}</tbody>
              </table>
            </div>
          </Panel>
          <Panel letter="G" title="Reserved contracts details" collapsed={mode === "ondemand"}
            right={<div style={{ display: "flex", alignItems: "center", gap: 10 }}>{bgStale && <span style={{ fontSize: 12, color: GOLD }}>{plan ? "Updating…" : "Building…"}</span>}{mode !== "ondemand" && <Pills value={showAllPlan ? "all" : "rec"} onChange={v => setShowAllPlan(v === "all")} options={[["rec", "Recommended"], ["all", "All buckets"]]} />}</div>}>
            {plan ? <PlanTable plan={plan} all={showAllPlan} open={openPlan} setOpen={setOpenPlan} off={mode === "ondemand"} /> : <div style={{ fontSize: 13, color: INK3 }}>Building the plan in the background…</div>}
          </Panel>
        </div>

        </Section>

        {/* ═════ ECONOMICS ═════ */}
        <Section kind="economics" title="Economics"
          right={<div style={{ display: "flex", alignItems: "center", gap: 8 }}><span style={{ fontSize: 12, opacity: 0.85 }}>Period for I–L</span><Pills value={profWin} onChange={setProfWin} options={[["hour", "This hour"], ["mtd", "Month to date"], ["month", "Full month"]]} /></div>}>
        <div style={{ display: "grid", gap: 22 }}>
          <Panel letter="H" title={`Revenue, cost and profit — ${{ hour: "per hour", day: "per day", cum: "cumulative" }[econView]}`}
            right={<Pills value={econView} onChange={setEconView} options={[["hour", "Per hour"], ["day", "Per day"], ["cum", "Cumulative"]]} />}>
            <Legend items={[...MN.stacks, ...MN.lines]} />
            <TimeChart stacks={MN.stacks} lines={MN.lines} padRight={!!MN.cash} hour={hour} onSeek={seek} yFmt={v => fmtUSD(v)} height={200} />
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 12, flexWrap: "wrap", margin: "14px 0 4px" }}>
              <Legend items={[...MN.profit, ...(MN.cash ? MN.cash.map(c => ({ ...c, label: "Cash on hand (right axis)" })) : [])]} />
              <span style={{ fontSize: 12, color: INK3 }}>Month profit <b style={{ color: sim.tot.margin >= 0 ? GOOD : NEG }}>{fmtUSD(sim.tot.margin)}</b> on {fmtUSD(sim.tot.rev)} revenue ({pct(sim.tot.margin, sim.tot.rev)}){MN.cash && <> · cash ends at <b>{fmtUSD(MN.cash[0].values[MN.cash[0].values.length - 1])}</b></>}</span>
            </div>
            <TimeChart stacks={MN.profit} right={MN.cash && { lines: MN.cash, fmt: v => fmtUSD(v) }} hour={hour} onSeek={seek} yFmt={v => fmtUSD(v)} height={180} />
            {MN.cash && <div style={{ fontSize: 11, color: INK3, marginTop: 4 }}>Cash on hand: unused capital plus earnings, after on-demand rentals; reserved is prepaid.{sim.hours.some(x => x.cashBound) ? ` Cash limited on-demand in ${sim.hours.filter(x => x.cashBound).length} hours.` : ""}</div>}
          </Panel>
          <Panel letter="I" title={`Unit economics — per 1M output tokens, ${winLabel}`}
            right={<div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
              <Pills label="Workload:" value={ueBy} onChange={setUeBy} options={[["profile", "Use case"], ["model", "LLM"], ["tier", "Tier"], ["region", "Region"]]} />
              <Pills label="Hardware:" value={ueBy} onChange={setUeBy} options={[["chip", "Accelerator"], ["vendor", "Vendor"], ["hwregion", "Region"], ["source", "Capacity"]]} /></div>}>
            <UnitEcon rows={whyUE.rows} idle={whyUE.hw ? 0 : whyUE.B.idle + whyUE.B.down} totTok={whyUE.rows.reduce((a, r) => a + r.tok, 0)} />
          </Panel>
          <Panel letter="J" title={gView === "time" ? "Profitability by segment — day by day" : `Profitability by segment — ${winLabel}`}
            right={<Pills value={gView} onChange={setGView} options={[["time", "Over time"], ["table", "Summary"]]} />}>
            <div style={{ display: "flex", gap: 18, flexWrap: "wrap", marginBottom: 10 }}>
              <Pills label="Workload:" value={profBy} onChange={setProfBy} options={[["profile", "Use case"], ["model", "LLM"], ["tier", "Speed tier"], ["region", "Customer region"]]} />
              <Pills label="Hardware:" value={profBy} onChange={setProfBy} options={[["chip", "Accelerator"], ["vendor", "Vendor"], ["hwregion", "Region"], ["source", "Reserved vs on-demand"]]} />
            </div>
            {gView === "time" ? <ProfitHeat data={daily} today={Math.floor(hour / 24)}
              metric={heatBy} setMetric={setHeatBy} open={openSeg} setOpen={setOpenSeg} onSeek={seek} subName={DIM_NAME[daily.sub]} openKey={profBy} /> :
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Segment</th><th style={th()}>Revenue</th><th style={th()}>Cost</th><th style={th()}>Profit</th><th style={th()}>Price / cost<br />per 1M if full</th><th style={th()}>Replica<br />fill</th><th style={th()}>{why.hw ? "Reserved idle" : "Unserved"}</th><th style={th("left")}>Main driver</th></tr></thead>
                <tbody>
                  {why.rows.map(r => (
                    <tr key={r.key}>
                      <td style={td({ textAlign: "left", fontWeight: 600 })}><Swatch color={r.color} />{r.label}</td>
                      <td style={td()}>{fmtUSD(r.rev)}</td>
                      <td style={td()}>{fmtUSD(r.cost)}</td>
                      <td style={td({ fontWeight: 700, color: r.profit >= 0 ? GOOD : NEG })}>{fmtUSD(r.profit)}<div style={{ fontWeight: 400, fontSize: 11 }}>{r.rev > 0 ? pct(r.profit, r.rev) : ""}</div></td>
                      <td style={td({ color: r.tok && r.prod / r.tok > r.rev / r.tok ? NEG : INK2 })}>{r.tok ? `${fmtPerM(r.rev / r.tok * 1e6)} / ${fmtPerM(r.prod / r.tok * 1e6)}` : "—"}</td>
                      <td style={td({ color: r.prod + r.slack > 0 && r.prod / (r.prod + r.slack) < 0.75 ? GOLD : INK2 })}>{r.prod + r.slack > 0 ? pct(r.prod, r.prod + r.slack) : "—"}</td>
                      <td style={td({ color: (why.hw ? r.idle : r.unserved) > 0 ? NEG : INK4 })}>{(why.hw ? r.idle : r.unserved) > 0 ? fmtUSD(why.hw ? r.idle : r.unserved) : "—"}</td>
                      <td style={td({ textAlign: "left", whiteSpace: "normal", minWidth: 260, fontSize: 12, color: INK2 })}>{driver(r, why.hw)}</td>
                    </tr>))}
                  {!why.hw && why.B.idle + why.B.down > 0 && <tr style={{ fontStyle: "italic" }}>
                    <td style={td({ textAlign: "left", fontWeight: 600 })}><Swatch color={INK4} />Reserved, idle or down</td>
                    <td style={td()}>—</td><td style={td()}>{fmtUSD(why.B.idle + why.B.down)}</td>
                    <td style={td({ fontWeight: 700, color: NEG })}>{fmtUSD(-(why.B.idle + why.B.down))}</td><td style={td()} /><td style={td()} /><td style={td()} />
                    <td style={td({ textAlign: "left", whiteSpace: "normal", fontSize: 12, color: INK2 })}>Paid for whether used or not; belongs to no workload. See Hardware views for which contracts.</td>
                  </tr>}
                  <tr style={{ borderTop: `2px solid ${INK}` }}>
                    <td style={td({ textAlign: "left", fontWeight: 700 })}>Total</td>
                    <td style={td({ fontWeight: 700 })}>{fmtUSD(why.B.rev)}</td>
                    <td style={td({ fontWeight: 700 })}>{fmtUSD(why.cost)}</td>
                    <td style={td({ fontWeight: 700, color: why.B.rev - why.cost >= 0 ? GOOD : NEG })}>{fmtUSD(why.B.rev - why.cost)}</td>
                    <td style={td()} /><td style={td({ color: INK2 })}>{why.B.prod + why.B.slack > 0 ? pct(why.B.prod, why.B.prod + why.B.slack) : "—"}</td>
                    <td style={td({ fontWeight: 700, color: NEG })}>{fmtUSD(why.hw ? why.B.idle : why.B.noHw + why.B.unprof + why.B.cap + why.B.cash)}</td><td />
                  </tr>
                </tbody>
              </table>
            </div>}
          </Panel>
          <Panel letter="K" title={`Two-way matrix — ${winLabel}`}>
            <div style={{ display: "flex", gap: 14, flexWrap: "wrap", alignItems: "center", marginBottom: 10, fontSize: 12, color: INK3 }}>
              <label>Rows <select value={mRow} onChange={e => setMRow(e.target.value)} style={sel}>{Object.entries(M_DIMS).filter(([k]) => k !== mCol).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
              <label>Columns <select value={mCol} onChange={e => setMCol(e.target.value)} style={sel}>{Object.entries(M_DIMS).filter(([k]) => k !== mRow).map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
              <Pills label="Show" value={mMetric} onChange={setMMetric} options={[["margin", "Profit %"], ["profit", "Profit $"], ["per", "Profit per 1M"], ["rev", "Revenue"], ["cost", "Cost"]]} />
            </div>
            <ProfitMatrix m={matrix} metric={mMetric} />
            {matrix.outside > 0 && <div style={{ fontSize: 12, color: INK3, marginTop: 6 }}>Not in the matrix: {fmtUSD(matrix.outside)} of reserved hours that ran nothing (they belong to no {M_WORK[mRow] ? M_DIMS[mRow].toLowerCase() : M_DIMS[mCol].toLowerCase()}).</div>}
          </Panel>
          <Panel letter="L" title={`Profit bridge — ${winLabel}`}>
            <Bridge rows={[
              { label: "Revenue if all demand were served", v: why.B.rev + why.B.noHw + why.B.unprof + why.B.cap + why.B.cash, total: true },
              { label: "Unserved: no eligible hardware", v: why.B.noHw, side: "rev" },
              { label: "Unserved: no option profitable at the price", v: why.B.unprof, side: "rev" },
              { label: "Unserved: out of capacity", v: why.B.cap, side: "rev" },
              ...(why.B.cash > 0 ? [{ label: "Unserved: out of cash for on-demand", v: why.B.cash, side: "rev" }] : []),
              { label: "Revenue", v: why.B.rev, total: true },
              { label: "Serving cost, replicas full", v: why.B.prod },
              { label: "Part-filled replicas", v: why.B.slack },
              { label: "Reserved, idle", v: why.B.idle },
              { label: "Reserved, down (failures, maintenance)", v: why.B.down },
              { label: "Profit", v: why.B.rev - why.cost, total: true },
            ]} />
          </Panel>
        </div>
        </Section>

        {/* ═════ ALGORITHM ═════ */}
        <Section kind="algorithm" title="Algorithm">
        <div style={{ display: "grid", gap: 22 }}>
          <Panel letter="M" title="How it works">
            <div style={{ display: "grid", gap: 14, fontSize: 13, color: INK2, lineHeight: 1.55 }}>
              {[
                ["What a token costs", [
                  ["Demand is pooled", "Requests are grouped by customer region × LLM × speed tier. Each group's request shape and price blend its use cases."],
                  ["Speed sets the operating point", "Every LLM × accelerator has an interactivity × throughput curve (roofline model): bigger batches make more tokens per accelerator but fewer per user. Tier prices are fixed, so work runs at the most tokens per accelerator that still meets its tier's speed floor."],
                  ["Every pairing is priced", "A pool qualifies if its chip runs the LLM (compiled), meets the speed floor and fits a replica in one networked cluster; EU work stays in the EU and Fast work in its geography. Cost per token is the pool's $/hr over its tokens per accelerator-hour."],
                ]],
                ["Where work runs — every hour", [
                  ["Keep what is running", "Last hour's replicas are offered back first. A new replica loses time loading the LLM, so work moves only when that pays."],
                  ["Place, two ways", "One plan fills by tier (Fast, then Standard, then Economy, highest price first); the other fills reserved capacity before renting. Both place whole replicas at the size needing the fewest accelerators and, by default, never rent at a loss. The hour keeps whichever earns more after on-demand spend: tier order protects high-price tokens, reserved-first keeps paid-for capacity busy."],
                  ["Backfill", "On-demand work that idle reserved capacity can carry moves onto it, saving the rental."],
                  ["Share replicas", "Work of one LLM and tier on the same pool, from any region, is merged onto one set of replicas, which can be wider and more efficient. Freed accelerators take work still waiting."],
                  ["Defer and fill", "Economy work can wait for leftover reserved capacity, up to a deadline. Reserved capacity still idle then takes even unprofitable work: any revenue beats an idle, already-paid accelerator."],
                ]],
                ["What to reserve — over the next year", [
                  ["Layer the commitment", "Capacity is added in layers against the demand scenarios. Each layer takes the term with the best expected gain per contract hour, weighing its discount, how often it would be used, where market prices are heading and what idle hours resell for. Steady base load goes on long terms, peaks on short ones or on-demand."],
                  ["Cash limits it", "Each contract's prepayment comes from cash on hand. When cash runs short, the layers that return least per dollar prepaid are dropped first."],
                ]],
              ].map(([head, items]) => (
                <div key={head}>
                  <div style={{ fontSize: 11, fontWeight: 600, color: INK3, letterSpacing: "0.06em", textTransform: "uppercase", marginBottom: 4 }}>{head}</div>
                  <ul style={{ margin: 0, paddingLeft: 18 }}>{items.map(([b, t]) => <li key={b} style={{ marginBottom: 3 }}><b style={{ color: INK }}>{b}.</b> {t}</li>)}</ul>
                </div>))}
            </div>
          </Panel>
          <Panel letter="N" title={`This hour's placements (${h.calloc.length})`} defaultOpen={false}>
            <div style={{ maxHeight: 520, overflow: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Step</th><th style={th("left")}>Workload</th><th style={th("left")}>Pool</th><th style={th()}>Accel.</th><th style={th()}>tok/s total</th><th style={th()}>Cost / price per 1M</th></tr></thead>
                <tbody>{placements.map((a, i) => { const s = sim.classes[a.c], p = pools[a.p], unit = p.price / (a.cap * 3600) * 1e6;
                  return <tr key={i} style={{ fontSize: 12 }}>
                    <td style={td({ textAlign: "left", color: INK3 })}>{STEP_NAME[a.step]}<div style={{ fontSize: 11, color: a.kept ? GOOD : GOLD }}>{a.kept ? "already running" : "new replica"}</div></td>
                    <td style={td({ textAlign: "left" })}>{s.region} · {MODEL_SHORT[s.model]} · <span style={{ color: TIER_COLOR[s.tier], fontWeight: 600 }}>{TIER_NAME[s.tier]}</span><div style={{ color: INK3 }}>{[...new Set(s.members.map(i => streams[i].profile))].map(k => PROFILE_LABEL[k].split(" ")[0]).join(", ")}</div></td>
                    <td style={td({ textAlign: "left" })}><Swatch color={CHIP_COLOR[p.chip]} size={7} />{shortOf(p.chip)} · {p.provider} {p.region}{p.region !== s.region ? <span style={{ color: GOLD }}> ({p.geo === s.geo ? "other region" : "cross-geography"})</span> : ""}<div style={{ color: INK3 }}>{p.kind === "fleet" ? "reserved" : "on-demand"} · {fmtHr(p.price)}/hr · replicas of {a.tp}</div></td>
                    <td style={td()}>{a.acc}</td>
                    <td style={td()}>{fmtN(a.tok)}</td>
                    <td style={td({ color: unit > s.revPerM ? NEG : INK2 })}>{fmtPerM(unit)} / {fmtPerM(s.revPerM)}</td>
                  </tr>; })}</tbody>
              </table>
            </div>
          </Panel>
        </div>

        </Section>

        {/* ═════ SCENARIO ═════ */}
        <Section kind="scenario" title="Scenario"
          right={<button onClick={() => setSeed(s => s + 1)} title="Re-draws the month's random parts: hour-to-hour demand noise, demand spikes, node failures and market stockouts" style={{ fontFamily: F, fontSize: 12, fontWeight: 600, padding: "4px 12px", borderRadius: 14, border: "none", background: PANEL, color: SECTION.scenario.color, cursor: "pointer" }}>New random draw (#{seed})</button>}>
        <Grid min={360}>
          <InputGroup title="Demand">
            <ScenarioTable scen={scen} onField={setScenField} simScen={simScen} setSimScen={setSimScen} />
          </InputGroup>
          <InputGroup title="Supply">
            <Pills label="Capacity" value={mode} onChange={setMode} options={[["both", "Both"], ["reserved", "Reserved only"], ["ondemand", "On-demand only"]]} />
            <div style={{ fontSize: 11, color: INK3, margin: "4px 0 12px", lineHeight: 1.4 }}>{{
              both: "Reserved capacity (contract $/hr, paid every hour) plus on-demand from the market when reserved is full or can't serve the work.",
              reserved: "Reserved capacity only — no on-demand. Demand reserved capacity can't serve goes unserved.",
              ondemand: "No contracts: the same positions are rented on-demand at market rates and billed only for hours used. Economy work runs as it arrives (nothing prepaid to defer it into)." }[mode]}</div>
            <Slider label="Market availability" value={tight} onChange={setTight} min={0.25} max={5} step={0.25} fmt={v => `×${v}`} hint="Scales how many on-demand accelerators vendors can rent us (×3 by default, to show more on-demand use)." />
            <Slider label="Starting capital" value={capital} onChange={setCapital} min={0.5e6} max={6e6} step={0.1e6} fmt={v => fmtUSD(v)}
              hint={mode === "ondemand" ? "On-demand only: all capital is available for rentals, plus revenue as it comes in." :
                supply.commit < supply.fullCommit ? `Prepays reserved capacity first: covers ${pct(supply.commit, supply.fullCommit)} of the reserved fleet (${fmtUSD(supply.commit)} of ${fmtUSD(supply.fullCommit)}), so every position is scaled down; ${fmtUSD(supply.cash0)} plus revenue as it comes in pays for on-demand.`
                : `Prepays the reserved fleet (${fmtUSD(supply.commit)}); the other ${fmtUSD(supply.cash0)}, plus revenue as it comes in, pays for on-demand.`} />
            <div style={{ fontSize: 11, fontWeight: 600, color: INK3, letterSpacing: "0.06em", textTransform: "uppercase", margin: "14px 0 8px", paddingTop: 10, borderTop: `1px solid ${LINE}` }}>Serving policy</div>
            <Toggle label="Serve only at a profit" value={profitableOnly} onChange={setProfitableOnly} hint="Skip pairings whose full cost exceeds the token's price (idle reserved capacity still takes them)." />
            <Slider label="Economy can wait" value={deferH} onChange={setDeferH} min={0} max={24} fmt={v => (v ? `${v} h` : "no")} hint={mode === "ondemand" ? "Not used with on-demand only: there is no prepaid capacity to queue into." : "Economy requests are queued into idle reserved capacity up to this long before they must run."} />
          </InputGroup>
          <InputGroup title="Reserved commitments">
            <TermTable terms={terms} onDisc={(m, v) => setTerms(ts => ts.map(x => (x.months === m ? { ...x, disc: v } : x)))} />
            <Slider label="Market prices — next 12 months" value={priceY1} onChange={setPriceY1} min={-40} max={40} step={5} fmt={v => `${v > 0 ? "+" : ""}${v}%`} hint="Change in on-demand prices and token revenue per accelerator-hour over the coming year." />
            <Slider label="Market prices — after that" value={priceLater} onChange={setPriceLater} min={-40} max={40} step={5} fmt={v => `${v > 0 ? "+" : ""}${v}% / year`} hint="A contract's rate is fixed: rising prices favor locking in longer terms, falling prices favor shorter ones." />
            <Slider label="Prepayment at signing" value={prepayPct} onChange={setPrepayPct} min={0} max={100} step={5} fmt={v => `${v}% of contract value`} hint="Paid from cash on hand (unused capital plus this month's earnings), so cash limits how much can be signed." />
            <Slider label="Lead time" value={lead} onChange={setLead} min={0} max={6} fmt={v => (v ? `${v} month${v > 1 ? "s" : ""}` : "none")} hint="Months from signing to having the capacity; the term starts then." />
            <Slider label="Resale of idle reserved hours" value={resalePct} onChange={setResalePct} min={0} max={80} step={5} fmt={v => `${v}% of the rate`} hint="What an idle reserved accelerator-hour can be resold for (spot / sublease)." />
          </InputGroup>
        </Grid>
        <div style={{ marginTop: 22 }}>
          <InputGroup title="Token prices — $ per 1M tokens (this sets revenue)">
            <PriceTable key={priceKey} prices={prices} onPrice={setPrice} />
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginTop: 8, fontSize: 11, color: INK3 }}>
              <span>Defaults: a speed-tier price card scaled by LLM size. Cached input is billed at {Math.round(S.CACHED_RATIO.standard * 100)}% of the input price.</span>
              <button onClick={() => { setPrices(S.DEFAULT_PRICES); setPriceKey(k => k + 1); }} style={{ fontFamily: F, fontSize: 12, fontWeight: 600, padding: "3px 10px", borderRadius: 14, border: `1px solid ${LINE}`, background: PANEL, color: INK2, cursor: "pointer" }}>Reset prices</button>
            </div>
          </InputGroup>
        </div>
        <div style={{ fontSize: 12, color: INK3, marginTop: 16, lineHeight: 1.6 }}>
          Throughput per accelerator = roofline model of each chip × LLM × request shape at the tier's per-user speed, calibrated to published benchmarks (η = {S.ETA.toFixed(3)} dense, {S.ETA_MOE.toFixed(3)} MoE), divided by each workload's burst headroom.
          Revenue = tokens served × the token prices above: output tokens at the output price, input tokens at the input price (cached input at {Math.round(S.CACHED_RATIO.standard * 100)}% of it), from each workload's request shape.
        </div>
        </Section>
      </div>
    </div>
  );
}
