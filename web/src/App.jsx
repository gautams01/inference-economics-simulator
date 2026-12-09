import { useState, useMemo, useRef, useLayoutEffect } from "react";
import DATA from "./data.json";
import * as E from "./engine.js";
import { CATALOG, MODELS, SAMPLE_FLEET, SAMPLE_PROFILES, REF_RATES, sampleAvailability, ASIC_OFFERS, DEFAULT_PORTS, TIERS3, TIER_NAME, PRICE_CARD, MODEL_PRICE_MULT, PROVIDER_REGIONS, SITE_REGION } from "./chips.js";

// ═════════════════════════════════════════════════════════════════════════════
// INFERENCE ECONOMICS SIMULATOR — fleet, workload, market, optimizer, sensitivity
// Layout follows the Compute Management Dashboard: an Instructions tab, then one
// question per tab, each read top to bottom (result → panels → inputs → derivation).
// Each input lives on exactly one tab; other tabs read it ("Using: …").
//
// Data provenance (badged everywhere in the UI):
//   PUBLISHED/SOURCED — prices and throughput from src/data.json (Python pipeline)
//   ESTIMATE          — calibrated roofline throughput for chips with no published figure
//   SAMPLE            — our fleet, customer workload and market availability (editable)
// ═════════════════════════════════════════════════════════════════════════════

const CFG = DATA.config;
const PUBLISHED = DATA.throughput_used;
const ALL = Object.keys(CATALOG);
const MARKET = ALL.filter(c => DATA.prices.ondemand?.[c]);          // chips with a market price index
const TIERS = ["ondemand", "reserved"];
const TIER_LABEL = { ondemand: "On-demand", reserved: "Reserved 1-yr" };
// Market chips get categorical colors (validated reference palette, slots 1–6 in this order).
const CHIP_COLOR = { H100_SXM: "#2a78d6", B200: "#eb6834", MI300X: "#1baf7a", H200: "#eda100", A100_80GB: "#e87ba4", L40S: "#008300" };
const colorOf = c => CHIP_COLOR[c] || "#8a949e";
const shortOf = c => CATALOG[c]?.short || c;
const CHIPS = MARKET;   // used by shared chart helpers

// ── Throughput per accelerator: published where it exists, calibrated roofline estimate otherwise ──
const SHAPE = E.workloadShape(E.LLAMA70B, CFG.model.input_len, CFG.model.output_len);
const ETA = E.calibrateEta(CATALOG.H100_SXM, SHAPE, CFG.chips.H100_SXM.gpus_per_replica, PUBLISHED.H100_SXM);
const TP = {};
for (const c of ALL) {
  const r = E.pickTp(CATALOG[c], SHAPE), est = r ? r.perAccel * ETA : null;
  TP[c] = PUBLISHED[c] > 0
    ? { tps: PUBLISHED[c], prov: "published", tpr: CFG.chips[c]?.gpus_per_replica ?? r.tp, est, bound: r?.bound, batch: r?.batch }
    : { tps: est, prov: "estimate", tpr: r?.tp, est, bound: r?.bound, batch: r?.batch };
}
const H200_CHECK = PUBLISHED.H200 ? { est: TP.H200.est, pub: PUBLISHED.H200, err: (TP.H200.est / PUBLISHED.H200 - 1) * 100 } : null;

// ── Throughput for any (chip, model, request shape) ──
// Published figure if one exists for exactly that chip, model and shape; otherwise the roofline
// estimate. Dense models use eta calibrated on H100 + Llama 3.3 70B; MoE models use their own eta
// calibrated on H200 + GPT-OSS 120B (MoE kernels run further from the roofline).
const PUB = {};
for (const r of DATA.throughput) if (r.value) PUB[`${r.chip}|${r.model}|${r.input_len}|${r.output_len}`] = { value: r.value, url: r.source_url, notes: r.notes };
const pubFor = (chip, modelKey, isl, osl) => PUB[`${chip}|${MODELS[modelKey].pubName}|${isl}|${osl}`];
const MOE_REF = pubFor("H200", "gptoss_120b", 1000, 1000);
const ETA_MOE = MOE_REF ? MOE_REF.value / E.pickTp(CATALOG.H200, E.workloadShape(MODELS.gptoss_120b, 1000, 1000)).perAccel : ETA;
const TP_CACHE = new Map();
function tpFor(chip, modelKey, isl, osl) {
  const k = `${chip}|${modelKey}|${isl}|${osl}`;
  if (TP_CACHE.has(k)) return TP_CACHE.get(k);
  const shape = E.workloadShape(MODELS[modelKey], isl, osl), r = E.pickTp(CATALOG[chip], shape);
  const pub = pubFor(chip, modelKey, isl, osl);
  const out = !r ? null : pub ? { tps: pub.value, prov: "published", tpr: r.tp, bound: r.bound, est: r.perAccel * (shape.moe ? ETA_MOE : ETA) }
    : { tps: r.perAccel * (shape.moe ? ETA_MOE : ETA), prov: "estimate", tpr: r.tp, bound: r.bound };
  TP_CACHE.set(k, out);
  return out;
}
// Out-of-sample checks: every published figure not used for calibration, vs the estimate.
const VALIDATION = DATA.throughput.filter(r => r.value).map(r => {
  const mk = Object.keys(MODELS).find(k => MODELS[k].pubName === r.model);
  if (!mk || !CATALOG[r.chip]) return null;
  const isl = +r.input_len, osl = +r.output_len, shape = E.workloadShape(MODELS[mk], isl, osl), x = E.pickTp(CATALOG[r.chip], shape);
  const calib = (r.chip === "H100_SXM" && mk === "llama33_70b" && isl === 1000) || (r.chip === "H200" && mk === "gptoss_120b" && isl === 1000);
  return x && { chip: r.chip, model: MODELS[mk].label, shape: `${isl}/${osl}`, pub: r.value, est: x.perAccel * (shape.moe ? ETA_MOE : ETA), calib };
}).filter(Boolean);

// ── Market: real provider on-demand prices (latest snapshot) + index prices ──
const LAST = Object.fromEntries(TIERS.map(t => [t, Object.fromEntries(Object.entries(DATA.prices[t] || {}).map(([c, s]) => [c, s[s.length - 1][1]]))]));
const RES_RATIO = Object.fromEntries(MARKET.filter(c => LAST.reserved[c]).map(c => [c, LAST.reserved[c] / LAST.ondemand[c]]));
const median = a => { const b = [...a].sort((x, y) => x - y), n = b.length; return n ? (n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2) : null; };
const RAW_OFFERS = (DATA.offers || []).map(o => ({ ...o, id: `${o.provider}|${o.chip}`, listPrice: +o.usd_per_gpu_hour, listings: +o.listings })).filter(o => TP[o.chip]?.tps > 0);
const LIST_SCALE = Object.fromEntries(MARKET.map(c => { const m = median(RAW_OFFERS.filter(o => o.chip === c && o.segment === "neocloud").map(o => o.listPrice)); return [c, REF_RATES[c] && m ? REF_RATES[c].od / m : 1]; }));
const OFFERS = [...RAW_OFFERS.map(o => ({ ...o, price: o.listPrice * LIST_SCALE[o.chip], availBase: sampleAvailability(o) })),
  ...ASIC_OFFERS.map(o => ({ ...o, id: `${o.provider}|${o.chip}`, date: RAW_OFFERS[0]?.date, listPrice: o.usd_per_gpu_hour, price: o.usd_per_gpu_hour, availBase: o.avail }))];
// A representative $/hr per chip: transacted reference rate, else the cheapest offer, else the fleet's list rate.
const CHIP_PRICE = Object.fromEntries(ALL.map(c => [c, REF_RATES[c]?.od ?? (OFFERS.filter(o => o.chip === c).map(o => o.price).sort((a, b) => a - b)[0]) ?? SAMPLE_FLEET.find(r => r.chip === c)?.odFallback ?? null]));
const ETA_OF = m => (MODELS[m].moe ? ETA_MOE : ETA);
const DEFAULT_PORT_SET = Object.fromEntries(Object.entries(DEFAULT_PORTS).flatMap(([m, cs]) => cs.map(c => [`${m}|${c}`, true])));
const SEGMENTS = ["hyperscaler", "neocloud", "marketplace"];
const OFFER_DATE = OFFERS[0]?.date;

// Month 0 = the month of the latest price data.
const LAST_DATE = E.unionDates(DATA.prices.ondemand).slice(-1)[0];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const monthLabel = m => { const y = +LAST_DATE.slice(0, 4), mo = +LAST_DATE.slice(5, 7) - 1 + m; const yy = y + Math.floor(mo / 12); return `${MONTHS[((mo % 12) + 12) % 12]} '${String(yy).slice(2)}`; };
const fmtTok = v => !isFinite(v) ? "—" : v >= 1e9 ? (v / 1e9).toFixed(1) + "B" : v >= 1e6 ? (v / 1e6).toFixed(v < 1e7 ? 2 : 0) + "M" : Math.round(v).toLocaleString();
const PROFILE_COLOR = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"];
const TIER_COLOR = { fast: "#eb6834", standard: "#2a78d6", economy: "#1baf7a" };
const round8 = v => Math.max(0, Math.round(v / 8) * 8);

// ─── Formatting ─────────────────────────────────────────────────────────────
const isNum = n => n != null && isFinite(n);
const fmtPerM = n => !isNum(n) ? "—" : "$" + n.toFixed(n < 1 ? 3 : 2);
const fmtHr = n => !isNum(n) ? "—" : "$" + n.toFixed(2);
const fmtBig = n => { if (!isNum(n)) return "—"; const a = Math.abs(n), s = n < 0 ? "−" : ""; if (a >= 1e9) return s + (a / 1e9).toFixed(1) + "B"; if (a >= 1e6) return s + (a / 1e6).toFixed(2) + "M"; if (a >= 1e3) return s + (a / 1e3).toFixed(1) + "K"; return s + a.toFixed(0); };
const fmtUSD = n => !isNum(n) ? "—" : (n < 0 ? "−$" : "$") + fmtBig(Math.abs(n));
const fmtPct = (n, d = 1) => !isNum(n) ? "—" : (n > 0 ? "+" : "") + n.toFixed(d) + "%";
const fmtDate = d => { if (!d) return "—"; const [y, m, dd] = d.split("-"); return `${["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][+m - 1]} ${+dd}, ${y}`; };

// ─── UI primitives (match Inference Cost Modeler) ───────────────────────────
const F = "'Public Sans', system-ui, -apple-system, 'Segoe UI', sans-serif";   // body (tabular numerals set globally)
const S = F;
const D = "'Archivo', 'Helvetica Neue', Arial, sans-serif";               // display: titles, tabs, big numbers
// Palette from the Compute Financing Guide: cool neutrals, one navy accent.
const BG = "#f6f7f9", PANEL = "#ffffff", LINE = "#d7dde3", TINT = "#eef3f7";
const INK = "#18202a", INK2 = "#3b4652", INK3 = "#66717d", INK4 = "#8a949e";
const ACC = "#1f5a85", GOOD = "#2c7a5a", NEG = "#b4472f", GOLD = "#9a6f0a";
const GOOD_BG = "#e2f1e9", GOOD_LINE = "#b5d8c5", GOLD_BG = "#fbf5e4", GOLD_LINE = "#e8d9a0", NEG_BG = "#f9ebe7", NEG_LINE = "#e7c2b8";
const GRN = GOOD, CYN = ACC, AMB = GOLD, RED = NEG, VIO = ACC, ORG = NEG;

function Metric({ label, value, sub, accent, warn }) {
  return (
    <div style={{ background: warn ? NEG_BG : PANEL, border: `1px solid ${warn ? NEG_LINE : LINE}`, borderRadius: 6, padding: "12px 14px", flex: "1 1 160px", minWidth: 160 }}>
      <div style={{ fontSize: 11, fontWeight: 600, color: warn ? NEG : INK3, letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 4, fontFamily: F }}>{label}</div>
      <div style={{ fontSize: 24, fontWeight: 800, color: accent || INK, fontFamily: D, letterSpacing: "-0.01em", lineHeight: 1.1 }}>{value}</div>
      {sub && <div style={{ fontSize: 12, color: INK3, marginTop: 3, fontFamily: F }}>{sub}</div>}
    </div>
  );
}
function Field({ label, children }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ fontSize: 11, fontWeight: 600, color: INK3, fontFamily: F, textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 5 }}>{label}</div>
      {children}
    </div>
  );
}
const Hint = ({ children }) => <div style={{ fontSize: 11, color: "#66717d", fontFamily: F, marginTop: 2, lineHeight: 1.4 }}>{children}</div>;
function SliderField({ label, value, onChange, min, max, step = 1, fmtFn, hint }) {
  return (
    <Field label={label}>
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <input type="range" min={min} max={max} step={step} value={value} onChange={e => onChange(Number(e.target.value))} style={{ flex: 1, accentColor: ACC, height: 3 }} />
        <span style={{ fontSize: 15, color: ACC, fontFamily: F, fontWeight: 700, minWidth: 58, textAlign: "right" }}>{fmtFn ? fmtFn(value) : value}</span>
      </div>
      {hint && <Hint>{hint}</Hint>}
    </Field>
  );
}
function SelectField({ label, value, onChange, options, hint }) {
  return (
    <Field label={label}>
      <select value={value} onChange={e => onChange(e.target.value)} style={{ width: "100%", padding: "7px 8px", background: PANEL, border: `1px solid ${LINE}`, borderRadius: 4, color: INK, fontSize: 14, fontFamily: F, outline: "none" }}>
        {options.map(o => <option key={o.value} value={o.value} disabled={o.disabled} style={{ background: PANEL }}>{o.label}</option>)}
      </select>
      {hint && <Hint>{hint}</Hint>}
    </Field>
  );
}
const th = (align = "right") => ({ padding: "7px 10px", textAlign: align, color: INK3, borderBottom: `1px solid ${LINE}`, fontSize: 11, whiteSpace: "nowrap", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.06em" });
const td = (x = {}) => ({ padding: "7px 10px", borderBottom: `1px solid ${LINE}`, whiteSpace: "nowrap", color: INK, ...x });
const Tag = ({ children, color = INK3 }) => <span style={{ fontSize: 9, color, marginLeft: 4, letterSpacing: "0.04em" }}>{children}</span>;
const Swatch = ({ chip }) => <span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 2, background: colorOf(chip), marginRight: 6, verticalAlign: "middle" }} />;
const ChipName = ({ chip, bold }) => <span style={{ color: INK, fontWeight: bold ? 600 : 400 }}><Swatch chip={chip} />{shortOf(chip)}</span>;
function Pill({ active, onClick, children, disabled, title }) {
  return (
    <button onClick={onClick} disabled={disabled} title={title} style={{
      padding: "5px 11px", fontSize: 12, fontFamily: F, borderRadius: 4, cursor: disabled ? "not-allowed" : "pointer", border: "1px solid", transition: "all 0.15s",
      background: active ? ACC : PANEL, color: disabled ? INK4 : active ? "#ffffff" : INK3,
      borderColor: active ? ACC : LINE, fontWeight: 600,
    }}>{children}</button>
  );
}
const BADGE = {
  published: ["PUBLISHED", GOOD, GOOD_BG, GOOD_LINE], sourced: ["SOURCED", GOOD, GOOD_BG, GOOD_LINE],
  estimate: ["ESTIMATE", ACC, "#e3edf6", "#b7cde0"], sample: ["SAMPLE", INK3, "#f1f3f5", LINE],
  missing: ["MISSING", NEG, NEG_BG, NEG_LINE], scenario: ["SCENARIO", GOLD, GOLD_BG, GOLD_LINE],
};
const Badge = ({ kind, label }) => { const [t, c, bg, ln] = BADGE[kind]; return <span style={{ fontSize: 10, color: c, background: bg, border: `1px solid ${ln}`, borderRadius: 3, padding: "0 5px", marginLeft: 6, fontWeight: 700, letterSpacing: "0.06em", whiteSpace: "nowrap" }}>{label || t}</span>; };

// ─── Charts (inline SVG, crosshair + tooltip on hover) ──────────────────────
function niceTicks(lo, hi, n = 4) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw) || raw;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const toT = d => Date.parse(d + "T00:00:00Z");

// Measure container width so charts draw at true pixel size (text never scales).
function useWidth(fallback = 680) {
  const ref = useRef(null);
  const [w, setW] = useState(fallback);
  useLayoutEffect(() => {
    if (!ref.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(320, Math.round(e.contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

function LineChart({ series, height = 210, yFmt = v => v.toFixed(2), xType = "date", xFmt, markerX, zeroLine, yTitle, markers = [], padR = 160 }) {
  const [hover, setHover] = useState(null);
  const [wrap, W] = useWidth();
  const H = height, P = { t: 12, r: padR, b: 24, l: 60 };
  const pw = W - P.l - P.r, ph = H - P.t - P.b;
  const pts = series.flatMap(s => s.points);
  if (!pts.length) return <div ref={wrap} style={{ fontSize: 12, color: INK3, fontFamily: F, padding: 12 }}>No data for this view.</div>;
  const X = p => xType === "date" ? toT(p[0]) : p[0];
  let x0 = Math.min(...pts.map(X)), x1 = Math.max(...pts.map(X)); if (x0 === x1) { x0 -= 1; x1 += 1; }
  let y0 = Math.min(...pts.map(p => p[1])), y1 = Math.max(...pts.map(p => p[1]));
  if (zeroLine) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  const flat = y1 === y0, yFlat = y0;
  const pad = (y1 - y0) * 0.08 || Math.abs(y1) * 0.1 || 1; y0 -= pad; y1 += pad;
  const sx = v => P.l + (v - x0) / (x1 - x0) * pw, sy = v => P.t + ph - (v - y0) / (y1 - y0) * ph;
  const yt = flat ? [yFlat] : niceTicks(y0, y1);  // flat series: one tick, no rounded duplicates
  const xt = xType === "date"
    ? Array.from({ length: 5 }, (_, i) => x0 + (x1 - x0) * i / 4)
    : niceTicks(x0, x1, 6);
  const xLabel = v => xType === "date" ? (() => { const d = new Date(v).toISOString().slice(0, 10); const [y, m, dd] = d.split("-"); return `${["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][+m - 1]} ${+dd}${(x1 - x0) > 2e10 ? " '" + y.slice(2) : ""}`; })() : (xFmt ? xFmt(v) : v);
  // Direct labels at series ends, nudged apart.
  const ends = series.filter(s => s.points.length).map(s => { const p = s.points[s.points.length - 1]; return { s, y: sy(p[1]), v: p[1] }; }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 12) ends[i].y = ends[i - 1].y + 12;
  const onMove = e => {
    const r = e.currentTarget.getBoundingClientRect();
    const xv = x0 + ((e.clientX - r.left) / r.width * W - P.l) / pw * (x1 - x0);
    if (xv < x0 - (x1 - x0) * 0.02 || xv > x1 + (x1 - x0) * 0.02) { setHover(null); return; }
    const rows = series.map(s => { let best = null; for (const p of s.points) if (!best || Math.abs(X(p) - xv) < Math.abs(X(best) - xv)) best = p; return best && { s, p: best }; }).filter(Boolean);
    if (!rows.length) return;
    setHover({ x: X(rows[0].p), rows });
  };
  return (
    <div ref={wrap} style={{ width: "100%" }}>
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} style={{ display: "block" }} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
      {yt.map(v => <g key={"y" + v}><line x1={P.l} x2={W - P.r} y1={sy(v)} y2={sy(v)} stroke="#e6eaee" strokeWidth={0.6} /><text x={P.l - 6} y={sy(v) + 3} textAnchor="end" fill={INK3} fontSize={11} fontFamily={F}>{yFmt(v)}</text></g>)}
      {xt.map((v, i) => <text key={"x" + i} x={sx(v)} y={H - 6} textAnchor="middle" fill={INK3} fontSize={11} fontFamily={F}>{xLabel(v)}</text>)}
      {zeroLine && y0 < 0 && y1 > 0 && <line x1={P.l} x2={W - P.r} y1={sy(0)} y2={sy(0)} stroke="#c5ccd3" strokeWidth={0.8} />}
      {markerX != null && <line x1={sx(xType === "date" ? toT(markerX) : markerX)} x2={sx(xType === "date" ? toT(markerX) : markerX)} y1={P.t} y2={P.t + ph} stroke="#c5ccd3" strokeDasharray="3,3" strokeWidth={0.8} />}
      {yTitle && <text x={P.l} y={P.t - 2} fill={INK4} fontSize={10} fontFamily={F}>{yTitle}</text>}
      {series.map(s => <polyline key={s.key} points={s.points.map(p => `${sx(X(p)).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ")} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} strokeLinejoin="round" />)}
      {markers.map((m, i) => <g key={"m" + i}><circle cx={sx(xType === "date" ? toT(m.x) : m.x)} cy={sy(m.y)} r={4} fill={m.color} stroke="#ffffff" strokeWidth={2} /></g>)}
      {ends.map(({ s, y, v }) => <g key={"l" + s.key}><rect x={W - P.r + 6} y={y - 4} width={7} height={7} rx={1.5} fill={s.color} /><text x={W - P.r + 17} y={y + 3} fill={INK} fontSize={11} fontFamily={F}>{s.label} {yFmt(v)}</text></g>)}
      {hover && (() => {
        const hx = sx(hover.x), bw = 150, bh = 16 + hover.rows.length * 13, bx = hx + 10 + bw > W - P.r ? hx - 10 - bw : hx + 10;
        return (<g pointerEvents="none">
          <line x1={hx} x2={hx} y1={P.t} y2={P.t + ph} stroke="#c5ccd3" strokeWidth={0.8} />
          {hover.rows.map(r => <circle key={r.s.key} cx={sx(X(r.p))} cy={sy(r.p[1])} r={3.5} fill={r.s.color} stroke="#ffffff" strokeWidth={1.5} />)}
          <rect x={bx} y={P.t + 4} width={bw} height={bh} rx={4} fill="#ffffff" stroke="#66717d" />
          <text x={bx + 8} y={P.t + 16} fill={INK2} fontSize={11} fontFamily={F}>{xType === "date" ? fmtDate(new Date(hover.x).toISOString().slice(0, 10)) : (xFmt ? xFmt(hover.x) : hover.x)}</text>
          {hover.rows.map((r, i) => <g key={r.s.key}><rect x={bx + 8} y={P.t + 22 + i * 13} width={7} height={7} rx={1.5} fill={r.s.color} /><text x={bx + 20} y={P.t + 29 + i * 13} fill={INK} fontSize={11} fontFamily={F}>{r.s.label}: {yFmt(r.p[1])}</text></g>)}
        </g>);
      })()}
    </svg>
    </div>
  );
}

// Which chip holds the workload each day (rebalancing timeline).
function TimelineStrip({ rows }) {
  const [wrap, W] = useWidth();
  if (!rows.length) return null;
  const P = { l: 60, r: 160 }, pw = W - P.l - P.r, n = rows.length;
  const segs = []; let st = 0;
  for (let i = 1; i <= n; i++) if (i === n || rows[i].held !== rows[st].held) { segs.push({ a: st, b: i, chip: rows[st].held }); st = i; }
  return (
    <div ref={wrap} style={{ width: "100%" }}><svg width={W} height={26} viewBox={`0 0 ${W} 26`} style={{ display: "block" }}>
      <text x={P.l - 6} y={14} textAnchor="end" fill={INK3} fontSize={10} fontFamily={F}>held</text>
      {segs.map((g, i) => <rect key={i} x={P.l + g.a / n * pw} y={5} width={Math.max((g.b - g.a) / n * pw - 1, 1)} height={12} rx={2} fill={colorOf(g.chip)}><title>{`${shortOf(g.chip)}: ${rows[g.a].date} → ${rows[g.b - 1].date}`}</title></rect>)}
      {segs.filter(g => (g.b - g.a) / n * pw > 40).map((g, i) => <text key={"t" + i} x={P.l + g.a / n * pw + 5} y={14.5} fill="#ffffff" fontSize={10} fontWeight={700} fontFamily={F}>{shortOf(g.chip)}</text>)}
    </svg></div>
  );
}

// Winner map: move chip A (x) and chip B (y), others fixed → cheapest chip per cell.
function WinnerHeatmap({ base, a, b, range }) {
  const steps = []; for (let v = -range; v <= range + 1e-9; v += range / 4) steps.push(+v.toFixed(2));
  const cell = 44, L = 52, T = 8;
  const W = L + steps.length * cell + 8, H = T + steps.length * cell + 30;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxWidth: 480, height: "auto", display: "block" }}>
      {[...steps].reverse().map((my, ri) => steps.map((mx, ci) => {
        const costs = { ...base, [a]: base[a] * (1 + mx / 100), [b]: base[b] * (1 + my / 100) };
        const w = E.cheapest(costs), cur = mx === 0 && my === 0;
        return (<g key={ri + "-" + ci}>
          <rect x={L + ci * cell + 1} y={T + ri * cell + 1} width={cell - 2} height={cell - 2} rx={3} fill={colorOf(w)} opacity={0.85} stroke={cur ? INK : "none"} strokeWidth={cur ? 2 : 0}>
            <title>{`${shortOf(a)} ${fmtPct(mx, 0)}, ${shortOf(b)} ${fmtPct(my, 0)} → ${shortOf(w)} cheapest`}</title>
          </rect>
          <text x={L + ci * cell + cell / 2} y={T + ri * cell + cell / 2 + 3} textAnchor="middle" fill="#ffffff" fontSize={10} fontWeight={700} fontFamily={F}>{shortOf(w).slice(0, 6)}</text>
        </g>);
      }))}
      {steps.map((v, i) => <text key={"xl" + i} x={L + i * cell + cell / 2} y={T + steps.length * cell + 12} textAnchor="middle" fill={INK3} fontSize={10} fontFamily={F}>{v > 0 ? "+" : ""}{v}</text>)}
      {[...steps].reverse().map((v, i) => <text key={"yl" + i} x={L - 6} y={T + i * cell + cell / 2 + 3} textAnchor="end" fill={INK3} fontSize={10} fontFamily={F}>{v > 0 ? "+" : ""}{v}</text>)}
      <text x={L + steps.length * cell / 2} y={H - 2} textAnchor="middle" fill={INK2} fontSize={11} fontFamily={F}>{shortOf(a)} price move (%) →</text>
    </svg>
  );
}

// ─── Page structure (mirrors the Compute Management Dashboard layout) ───────
// Every analysis tab reads top-to-bottom the same way:
//   header + question → how it works → RESULT → lettered panels (A, B, …) → INPUTS → DERIVATION.

function TabHeader({ title, sub, question, bullets }) {
  return (
    <div style={{ marginBottom: 22 }}>
      <h1 style={{ fontFamily: D, fontWeight: 800, fontSize: 26, color: INK, letterSpacing: "-0.01em", lineHeight: 1.2 }}>
        {title}{sub && <span style={{ color: ACC, fontWeight: 700 }}> — {sub}</span>}
      </h1>
      {question && <div style={{ fontSize: 15, color: INK2, marginTop: 6, fontStyle: "italic" }}>{question}</div>}
      {bullets && <ul style={{ margin: "12px 0 0", paddingLeft: 18, display: "grid", gap: 6, fontSize: 14, color: INK2, lineHeight: 1.55 }}>
        {bullets.map(([lead, text], i) => <li key={i}><b style={{ color: INK }}>{lead}:</b> {text}</li>)}
      </ul>}
    </div>
  );
}

function SectionLabel({ children, right }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 12, margin: "30px 0 12px" }}>
      <div style={{ fontSize: 12, fontWeight: 700, color: INK2, letterSpacing: "0.1em", textTransform: "uppercase", whiteSpace: "nowrap" }}>{children}</div>
      <div style={{ flex: 1, height: 1, background: LINE }} />
      {right}
    </div>
  );
}

function Panel({ letter, title, note, children, style }) {
  return (
    <div style={{ background: PANEL, border: `1px solid ${LINE}`, borderRadius: 6, padding: "16px 18px", minWidth: 0, ...style }}>
      {title && <div style={{ fontFamily: D, fontWeight: 700, fontSize: 16, color: ACC, marginBottom: 12, lineHeight: 1.3 }}>{letter && <span style={{ color: INK3, marginRight: 6 }}>{letter}.</span>}{title}</div>}
      {children}
      {note && <div style={{ fontSize: 13, color: INK3, marginTop: 10, lineHeight: 1.55 }}>{note}</div>}
    </div>
  );
}

const Grid = ({ min = 420, gap = 16, children, style }) => <div style={{ display: "grid", gridTemplateColumns: `repeat(auto-fit, minmax(min(${min}px, 100%), 1fr))`, gap, alignItems: "start", ...style }}>{children}</div>;
const KpiRow = ({ children }) => <div style={{ display: "flex", flexWrap: "wrap", gap: 12, marginBottom: 16 }}>{children}</div>;

function Callout({ tone = "gold", children }) {
  const t = { gold: [GOLD_BG, GOLD_LINE, GOLD], good: [GOOD_BG, GOOD_LINE, GOOD], info: [TINT, "#b7cde0", ACC] }[tone];
  return <div style={{ background: t[0], border: `1px solid ${t[1]}`, borderLeft: `4px solid ${t[2]}`, borderRadius: 6, padding: "10px 14px", fontSize: 14, color: INK2, lineHeight: 1.55, marginBottom: 16 }}>{children}</div>;
}

function Answer({ tone = "good", kicker, value, unit, lines }) {
  const [bg, ln, ac] = tone === "good" ? [GOOD_BG, GOOD_LINE, GOOD] : tone === "gold" ? [GOLD_BG, GOLD_LINE, GOLD] : [PANEL, LINE, INK];
  return (
    <div style={{ background: bg, border: `1px solid ${ln}`, borderRadius: 8, padding: "18px 20px", marginBottom: 16, display: "flex", gap: 22, alignItems: "center", flexWrap: "wrap" }}>
      <div>
        <div style={{ fontSize: 12, fontWeight: 700, color: ac, letterSpacing: "0.08em", textTransform: "uppercase" }}>{kicker}</div>
        <div style={{ fontFamily: D, fontWeight: 800, fontSize: 38, color: INK, lineHeight: 1.1 }}>{value}{unit && <span style={{ fontSize: 17, fontWeight: 600, color: INK2 }}> {unit}</span>}</div>
      </div>
      <div style={{ fontSize: 14, color: INK2, lineHeight: 1.65, flex: "1 1 320px" }}>{lines.filter(Boolean).map((l, i) => <div key={i}>{l}</div>)}</div>
    </div>
  );
}

function Derivation({ steps, footnote }) {
  const [open, setOpen] = useState(() => new Set());
  const all = open.size === steps.length;
  const toggle = i => setOpen(o => { const n = new Set(o); n.has(i) ? n.delete(i) : n.add(i); return n; });
  return (
    <>
      <SectionLabel right={<button onClick={() => setOpen(all ? new Set() : new Set(steps.map((_, i) => i)))} style={{ fontSize: 12, fontWeight: 600, color: ACC, background: PANEL, border: `1px solid ${LINE}`, borderRadius: 4, padding: "4px 10px", cursor: "pointer" }}>{all ? "Collapse all" : "Expand all"}</button>}>Derivation — how the numbers are built</SectionLabel>
      <div style={{ background: PANEL, border: `1px solid ${LINE}`, borderRadius: 6 }}>
        {steps.map(([title, body], i) => (
          <div key={i} style={{ borderTop: i ? `1px solid ${LINE}` : "none" }}>
            <button onClick={() => toggle(i)} style={{ width: "100%", display: "flex", alignItems: "center", gap: 14, padding: "12px 16px", background: "none", border: "none", cursor: "pointer", textAlign: "left" }}>
              <span style={{ fontSize: 12, fontWeight: 700, color: ACC, letterSpacing: "0.08em", minWidth: 62 }}>STEP {String(i + 1).padStart(2, "0")}</span>
              <span style={{ fontFamily: D, fontWeight: 700, fontSize: 15, color: INK, flex: 1 }}>{title}</span>
              <span style={{ fontSize: 18, color: INK3 }}>{open.has(i) ? "−" : "+"}</span>
            </button>
            {open.has(i) && <div style={{ padding: "0 16px 14px 92px", fontSize: 14, color: INK2, lineHeight: 1.65 }}>{body}</div>}
          </div>
        ))}
      </div>
      {footnote && <div style={{ fontSize: 12, color: INK3, marginTop: 10, lineHeight: 1.6 }}>{footnote}</div>}
    </>
  );
}
const Eq = ({ children }) => <code style={{ display: "block", background: TINT, border: `1px solid ${LINE}`, borderRadius: 4, padding: "8px 12px", margin: "8px 0", fontFamily: "'Public Sans', sans-serif", fontWeight: 600, color: INK }}>{children}</code>;

function InputCard({ children, wide }) {
  return <div style={{ background: PANEL, border: `1px solid ${LINE}`, borderRadius: 6, padding: "12px 14px 4px", gridColumn: wide ? "1 / -1" : undefined }}>{children}</div>;
}
const InputGroup = ({ title, children }) => (
  <div style={{ marginBottom: 14 }}>
    <div style={{ fontSize: 12, fontWeight: 700, color: INK3, letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 8 }}>{title}</div>
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))", gap: 12 }}>{children}</div>
  </div>
);


// Stacked area by month (history solid, forecast lighter), with direct labels at the right.
function StackedArea({ months, keys, labels, colors, height = 260, fmt = fmtTok }) {
  const [hover, setHover] = useState(null);
  const [wrap, W] = useWidth();
  const H = height, P = { t: 12, r: 200, b: 26, l: 60 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
  const n = months.length, totals = months.map(m => keys.reduce((s, k) => s + m.by[k], 0));
  const yMax = Math.max(...totals) * 1.08, yt = niceTicks(0, yMax);
  const sx = i => P.l + (n === 1 ? 0 : i / (n - 1) * pw), sy = v => P.t + ph - v / yMax * ph;
  const cum = months.map(m => { let a = 0; return keys.map(k => (a += m.by[k])); });
  const split = months.findIndex(m => m.forecast);
  const onMove = e => { const r = e.currentTarget.getBoundingClientRect(); const i = Math.round(((e.clientX - r.left) - P.l) / pw * (n - 1)); setHover(i >= 0 && i < n ? i : null); };
  const ends = keys.map((k, j) => ({ k, j, y: sy(cum[n - 1][j] - months[n - 1].by[k] / 2) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
  return (
    <div ref={wrap} style={{ width: "100%" }}>
      <svg width={W} height={H} style={{ display: "block" }} onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        {yt.map(v => <g key={v}><line x1={P.l} x2={W - P.r} y1={sy(v)} y2={sy(v)} stroke="#e6eaee" /><text x={P.l - 6} y={sy(v) + 3} textAnchor="end" fill={INK3} fontSize={11}>{fmt(v)}</text></g>)}
        {keys.map((k, j) => {
          const top = cum.map((c, i) => `${sx(i)},${sy(c[j])}`), bot = cum.map((c, i) => `${sx(i)},${sy(j ? c[j - 1] : 0)}`).reverse();
          return <polygon key={k} points={[...top, ...bot].join(" ")} fill={colors[j]} opacity={0.85} stroke="#ffffff" strokeWidth={1} />;
        })}
        {split > 0 && <><rect x={sx(split - 1)} y={P.t} width={W - P.r - sx(split - 1)} height={ph} fill="#ffffff" opacity={0.35} />
          <line x1={sx(split - 1)} x2={sx(split - 1)} y1={P.t} y2={P.t + ph} stroke={INK3} strokeDasharray="4,3" />
          <text x={sx(split - 1) - 6} y={P.t + 12} textAnchor="end" fill={INK3} fontSize={11}>history</text>
          <text x={sx(split - 1) + 6} y={P.t + 12} fill={INK3} fontSize={11}>forecast</text></>}
        {months.map((m, i) => (i % 3 === 0 || i === n - 1) && <text key={i} x={sx(i)} y={H - 8} textAnchor="middle" fill={INK3} fontSize={11}>{monthLabel(m.m)}</text>)}
        {ends.map(({ k, j, y }) => <g key={k}><rect x={W - P.r + 8} y={y - 4} width={8} height={8} rx={1.5} fill={colors[j]} /><text x={W - P.r + 20} y={y + 4} fill={INK} fontSize={11}>{labels[j]}</text></g>)}
        {hover != null && (() => {
          const hx = sx(hover), bw = 190, bx = hx + 12 + bw > W - P.r ? hx - 12 - bw : hx + 12, rows = keys.length + 1;
          return <g pointerEvents="none">
            <line x1={hx} x2={hx} y1={P.t} y2={P.t + ph} stroke={INK3} />
            <rect x={bx} y={P.t + 4} width={bw} height={20 + rows * 15} rx={4} fill="#ffffff" stroke={LINE} />
            <text x={bx + 8} y={P.t + 18} fill={INK} fontSize={11} fontWeight={700}>{monthLabel(months[hover].m)}{months[hover].forecast ? " (forecast)" : ""}</text>
            {keys.map((k, j) => <g key={k}><rect x={bx + 8} y={P.t + 25 + j * 15} width={8} height={8} rx={1.5} fill={colors[j]} /><text x={bx + 20} y={P.t + 33 + j * 15} fill={INK2} fontSize={11}>{labels[j]}: {fmt(months[hover].by[k])}</text></g>)}
            <text x={bx + 8} y={P.t + 33 + keys.length * 15} fill={INK} fontSize={11} fontWeight={700}>Total: {fmt(totals[hover])} / day</text>
          </g>;
        })()}
      </svg>
    </div>
  );
}

const NumIn = ({ value, onChange, step = 1, min = 0, width = 76 }) => (
  <input type="number" value={value} step={step} min={min} onChange={e => onChange(e.target.value === "" ? 0 : Number(e.target.value))}
    style={{ width, padding: "4px 6px", border: `1px solid ${LINE}`, borderRadius: 4, fontSize: 14, fontFamily: F, color: INK, background: "#fbfcfd", textAlign: "right" }} />
);
const Bar = ({ value, max, color = ACC }) => <div style={{ height: 8, background: "#eef1f4", borderRadius: 4, minWidth: 90 }}><div style={{ width: `${Math.min(100, value / max * 100)}%`, height: "100%", background: color, borderRadius: 4 }} /></div>;


// Share bars in four columns (fleet composition, like the Compute Supply tab).
function Composition({ cols }) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 22 }}>
      {cols.map(([title, rows]) => (
        <div key={title}>
          <div style={{ fontSize: 12, fontWeight: 700, color: INK3, letterSpacing: "0.08em", textTransform: "uppercase", marginBottom: 8 }}>{title}</div>
          {rows.map(([label, share, title2]) => (
            <div key={label} title={title2} style={{ marginBottom: 7 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, color: INK }}><span>{label}</span><b>{Math.round(share * 100)}%</b></div>
              <div style={{ height: 6, background: "#eef1f4", borderRadius: 3, marginTop: 2 }}><div style={{ width: `${share * 100}%`, height: "100%", background: ACC, borderRadius: 3 }} /></div>
            </div>))}
        </div>))}
    </div>
  );
}
const shares = (rows, key, weight) => {
  const m = {}; let tot = 0;
  for (const r of rows) { const k = key(r), w = weight(r); m[k] = (m[k] || 0) + w; tot += w; }
  return Object.entries(m).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, tot ? v / tot : 0, `${fmtTok(v)}`]);
};

// Supply curve: every source sorted by $/1M, width = tokens/day it can serve; demand lines on top.
function SupplyCurve({ steps, demands, height = 260 }) {
  const [wrap, W] = useWidth();
  const [hover, setHover] = useState(null);
  const H = height, P = { t: 16, r: 16, b: 34, l: 60 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
  const total = steps.reduce((s, x) => s + x.cap, 0) || 1, xMax = Math.max(total, ...demands.map(d => d.v)) * 1.03;
  const yMax = Math.max(...steps.map(s => s.perM), 0.1) * 1.1;
  const sx = v => P.l + v / xMax * pw, sy = v => P.t + ph - v / yMax * ph;
  let acc = 0;
  const rects = steps.map(s => { const r = { ...s, x0: acc, x1: acc + s.cap }; acc += s.cap; return r; });
  return (
    <div ref={wrap} style={{ width: "100%" }}>
      <svg width={W} height={H} style={{ display: "block" }} onMouseLeave={() => setHover(null)}>
        {niceTicks(0, yMax).map(v => <g key={v}><line x1={P.l} x2={W - P.r} y1={sy(v)} y2={sy(v)} stroke="#e6eaee" /><text x={P.l - 6} y={sy(v) + 3} textAnchor="end" fill={INK3} fontSize={11}>${v.toFixed(2)}</text></g>)}
        {niceTicks(0, xMax, 5).map(v => <text key={v} x={sx(v)} y={H - 18} textAnchor="middle" fill={INK3} fontSize={11}>{fmtTok(v)}</text>)}
        <text x={P.l + pw / 2} y={H - 3} textAnchor="middle" fill={INK2} fontSize={11}>cumulative capacity, output tokens/day →</text>
        <text x={P.l} y={P.t - 4} fill={INK3} fontSize={11}>$ per 1M output tokens</text>
        {rects.map((r, i) => <rect key={i} x={sx(r.x0)} y={sy(r.perM)} width={Math.max(sx(r.x1) - sx(r.x0) - 0.5, 0.5)} height={sy(0) - sy(r.perM)} fill={r.color} opacity={hover === i ? 1 : 0.8} onMouseEnter={() => setHover(i)} />)}
        {demands.map(d => <g key={d.label}><line x1={sx(d.v)} x2={sx(d.v)} y1={P.t} y2={sy(0)} stroke={INK} strokeWidth={1.5} strokeDasharray={d.dash} />
          <text x={sx(d.v) + 4} y={P.t + 12 + d.dy} fill={INK} fontSize={11} fontWeight={700}>{d.label}</text></g>)}
        {hover != null && (() => { const r = rects[hover], bx = Math.min(sx(r.x0), W - 230);
          return <g pointerEvents="none"><rect x={bx} y={P.t + 30} width={220} height={52} rx={4} fill="#fff" stroke={LINE} />
            <text x={bx + 8} y={P.t + 46} fontSize={11} fontWeight={700} fill={INK}>{r.label}</text>
            <text x={bx + 8} y={P.t + 61} fontSize={11} fill={INK2}>${r.perM.toFixed(3)}/1M · {r.gpus.toLocaleString()} accelerators</text>
            <text x={bx + 8} y={P.t + 75} fontSize={11} fill={INK2}>{fmtTok(r.cap)} tokens/day</text></g>; })()}
      </svg>
    </div>
  );
}

// Hourly stacked area over one week (168 h), one layer per profile.
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
function WeekArea({ series, labels, colors, height = 250, fmt = v => fmtTok(v * 86400) }) {
  const [wrap, W] = useWidth();
  const [hover, setHover] = useState(null);
  const H = height, P = { t: 12, r: 200, b: 26, l: 60 }, pw = W - P.l - P.r, ph = H - P.t - P.b, n = 168;
  const cum = Array.from({ length: n }, (_, t) => { let a = 0; return series.map(s => (a += s[t])); });
  const tot = cum.map(c => c[c.length - 1]), yMax = Math.max(...tot) * 1.08, yt = niceTicks(0, yMax);
  const sx = t => P.l + t / (n - 1) * pw, sy = v => P.t + ph - v / yMax * ph;
  const ends = series.map((s, j) => ({ j, y: sy(cum[n - 1][j] - s[n - 1] / 2) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
  return (
    <div ref={wrap} style={{ width: "100%" }}>
      <svg width={W} height={H} style={{ display: "block" }} onMouseLeave={() => setHover(null)}
        onMouseMove={e => { const r = e.currentTarget.getBoundingClientRect(); const t = Math.round((e.clientX - r.left - P.l) / pw * (n - 1)); setHover(t >= 0 && t < n ? t : null); }}>
        {yt.map(v => <g key={v}><line x1={P.l} x2={W - P.r} y1={sy(v)} y2={sy(v)} stroke="#e6eaee" /><text x={P.l - 6} y={sy(v) + 3} textAnchor="end" fill={INK3} fontSize={11}>{fmt(v)}</text></g>)}
        {DAYS.map((d, i) => <g key={d}>{i > 0 && <line x1={sx(i * 24)} x2={sx(i * 24)} y1={P.t} y2={P.t + ph} stroke="#e6eaee" />}<text x={sx(i * 24 + 12)} y={H - 8} textAnchor="middle" fill={i >= 5 ? ACC : INK3} fontSize={11} fontWeight={i >= 5 ? 700 : 400}>{d}</text></g>)}
        {series.map((_, j) => { const top = cum.map((c, t) => `${sx(t)},${sy(c[j])}`), bot = cum.map((c, t) => `${sx(t)},${sy(j ? c[j - 1] : 0)}`).reverse();
          return <polygon key={j} points={[...top, ...bot].join(" ")} fill={colors[j]} opacity={0.85} stroke="#fff" strokeWidth={0.5} />; })}
        {ends.map(({ j, y }) => <g key={j}><rect x={W - P.r + 8} y={y - 4} width={8} height={8} rx={1.5} fill={colors[j]} /><text x={W - P.r + 20} y={y + 4} fill={INK} fontSize={11}>{labels[j]}</text></g>)}
        {hover != null && (() => { const hx = sx(hover), bw = 200, bx = hx + 12 + bw > W - P.r ? hx - 12 - bw : hx + 12;
          return <g pointerEvents="none"><line x1={hx} x2={hx} y1={P.t} y2={P.t + ph} stroke={INK3} />
            <rect x={bx} y={P.t + 4} width={bw} height={22 + (series.length + 1) * 15} rx={4} fill="#fff" stroke={LINE} />
            <text x={bx + 8} y={P.t + 18} fill={INK} fontSize={11} fontWeight={700}>{DAYS[Math.floor(hover / 24)]} {String(hover % 24).padStart(2, "0")}:00 ET</text>
            {series.map((s, j) => <g key={j}><rect x={bx + 8} y={P.t + 25 + j * 15} width={8} height={8} rx={1.5} fill={colors[j]} /><text x={bx + 20} y={P.t + 33 + j * 15} fill={INK2} fontSize={11}>{labels[j]}: {fmt(s[hover])}</text></g>)}
            <text x={bx + 8} y={P.t + 33 + series.length * 15} fill={INK} fontSize={11} fontWeight={700}>Total: {fmt(tot[hover])} /day rate</text></g>; })()}
      </svg>
    </div>
  );
}

// Load-duration curve: the week's hourly demand sorted high to low, with the bands the optimizer buys.
function LoadDuration({ rates, bands, height = 220 }) {
  const [wrap, W] = useWidth();
  const H = height, P = { t: 12, r: 16, b: 30, l: 60 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
  const sorted = [...rates].sort((a, b) => b - a), yMax = sorted[0] * 1.08, n = sorted.length, mean = rates.reduce((a, b) => a + b, 0) / n;
  const sx = i => P.l + i / n * pw, sy = v => P.t + ph - v / yMax * ph;
  return (
    <div ref={wrap} style={{ width: "100%" }}>
      <svg width={W} height={H} style={{ display: "block" }}>
        {bands.map((b, i) => <rect key={i} x={P.l} y={sy(b.hi)} width={b.hours / n * pw} height={sy(b.lo) - sy(b.hi)} fill={ACC} opacity={0.08 + 0.5 * b.hours / n} stroke="#fff" />)}
        {niceTicks(0, yMax).map(v => <g key={v}><line x1={P.l} x2={W - P.r} y1={sy(v)} y2={sy(v)} stroke="#e6eaee" /><text x={P.l - 6} y={sy(v) + 3} textAnchor="end" fill={INK3} fontSize={11}>{fmtTok(v * 86400)}</text></g>)}
        <polyline points={sorted.map((v, i) => `${sx(i)},${sy(v)}`).join(" ")} fill="none" stroke={INK} strokeWidth={2} />
        <line x1={P.l} x2={W - P.r} y1={sy(mean)} y2={sy(mean)} stroke={INK3} strokeDasharray="4,3" />
        <text x={W - P.r - 4} y={sy(mean) - 4} textAnchor="end" fill={INK2} fontSize={11}>weekly average</text>
        {[0, 42, 84, 126, 168].map(h => <text key={h} x={sx(h)} y={H - 14} textAnchor="middle" fill={INK3} fontSize={11}>{h} h</text>)}
        <text x={P.l + pw / 2} y={H - 1} textAnchor="middle" fill={INK2} fontSize={11}>hours per week demand is at least this high →</text>
      </svg>
    </div>
  );
}

// Throughput per accelerator vs speed each user sees, one line per chip, with tier thresholds.
// Flow diagram: demand groups (left) → the supply serving them (right); band width = tokens/day.
// left/right: [{ key, label, sub, color }]; links: [{ from, to, value, color, tip: [lines] }].
function Sankey({ left, right, links, fmt = fmtTok }) {
  const [wrap, W] = useWidth(900);
  const [hover, setHover] = useState(null);   // { link } or { node, side } plus mouse position
  const sumBy = (side, k) => links.filter(l => l[side] === k).reduce((s, l) => s + l.value, 0);
  const L = left.map(n => ({ ...n, value: sumBy("from", n.key) })).filter(n => n.value > 0);
  const R = right.map(n => ({ ...n, value: sumBy("to", n.key) })).filter(n => n.value > 0);
  const total = Math.max(1, L.reduce((s, n) => s + n.value, 0));
  const gap = 8, nodeW = 12, P = { l: W < 640 ? 120 : 190, r: W < 640 ? 120 : 210, t: 6, b: 6 };
  // Bars scale with tokens/day; every node also gets a slot tall enough for its two label lines.
  const k = 340 / total, slot = n => Math.max(30, n.value * k);
  const colH = ns => ns.reduce((s, n) => s + slot(n), 0) + gap * (ns.length - 1);
  const H = P.t + P.b + Math.max(colH(L), colH(R));
  const place = (ns, x) => { let y = P.t + (H - P.t - P.b - colH(ns)) / 2; return Object.fromEntries(ns.map(n => { const h = Math.max(1.5, n.value * k), top = y + (slot(n) - h) / 2, o = { ...n, x, y: top, h, inY: top, outY: top }; y += slot(n) + gap; return [n.key, o]; })); };
  const ln = place(L, P.l), rn = place(R, W - P.r - nodeW);
  const order = (ns) => Object.fromEntries(ns.map((n, i) => [n.key, i]));
  const lo = order(L), ro = order(R);
  const ls = links.filter(l => l.value > 0 && ln[l.from] && rn[l.to]).sort((a, b) => lo[a.from] - lo[b.from] || ro[a.to] - ro[b.to]);
  const paths = ls.map(l => { const a = ln[l.from], h = l.value * k, y0 = a.outY; a.outY += h; return { l, y0, h }; });
  for (const p of [...paths].sort((a, b) => ro[a.l.to] - ro[b.l.to] || lo[a.l.from] - lo[b.l.from])) { const b = rn[p.l.to]; p.y1 = b.inY; b.inY += p.h; }
  const x0 = P.l + nodeW, x1 = W - P.r - nodeW, xm = (x0 + x1) / 2;
  const band = p => `M${x0},${p.y0} C${xm},${p.y0} ${xm},${p.y1} ${x1},${p.y1} L${x1},${p.y1 + p.h} C${xm},${p.y1 + p.h} ${xm},${p.y0 + p.h} ${x0},${p.y0 + p.h} Z`;
  const lit = p => !hover ? 0.42 : hover.link ? (hover.link === p.l ? 0.75 : 0.1) : (hover.side === "L" ? p.l.from === hover.node : p.l.to === hover.node) ? 0.7 : 0.1;
  const pos = e => { const r = wrap.current.getBoundingClientRect(); return { mx: e.clientX - r.left, my: e.clientY - r.top }; };
  const tipLines = !hover ? null : hover.link ? hover.link.tip
    : (() => { const side = hover.side === "L" ? "from" : "to", other = hover.side === "L" ? "to" : "from", names = Object.fromEntries([...L, ...R].map(n => [n.key, n.label]));
        const n = (hover.side === "L" ? ln : rn)[hover.node];
        return [<b key="h">{n.label}: {fmt(n.value)} tokens/day</b>, ...ls.filter(l => l[side] === hover.node).sort((a, b) => b.value - a.value).slice(0, 8).map((l, i) => <span key={i}>{hover.side === "L" ? "→ " : "← "}{names[l[other]]}: {fmt(l.value)} ({Math.round(l.value / n.value * 100)}%)</span>)]; })();
  const label = (n, side) => <g key={side + n.key} style={{ cursor: "default" }} onMouseMove={e => setHover({ node: n.key, side, ...pos(e) })} onMouseLeave={() => setHover(null)}>
    <rect x={n.x} y={n.y} width={nodeW} height={n.h} rx={2} fill={n.color} />
    <text x={side === "L" ? n.x - 8 : n.x + nodeW + 8} y={n.y + n.h / 2 - 2} textAnchor={side === "L" ? "end" : "start"} fill={INK} fontSize={12} fontWeight={600} fontFamily={F}>{n.label}</text>
    <text x={side === "L" ? n.x - 8 : n.x + nodeW + 8} y={n.y + n.h / 2 + 11} textAnchor={side === "L" ? "end" : "start"} fill={INK3} fontSize={11} fontFamily={F}>{fmt(n.value)}/day{n.sub ? ` · ${n.sub}` : ""}</text>
  </g>;
  return (
    <div ref={wrap} style={{ width: "100%", position: "relative" }}>
      <svg width={W} height={H} style={{ display: "block" }}>
        {paths.map((p, i) => <path key={i} d={band(p)} fill={p.l.color} opacity={lit(p)} onMouseMove={e => setHover({ link: p.l, ...pos(e) })} onMouseLeave={() => setHover(null)} />)}
        {Object.values(ln).map(n => label(n, "L"))}
        {Object.values(rn).map(n => label(n, "R"))}
      </svg>
      {hover && tipLines && <div style={{ position: "absolute", left: Math.min(hover.mx + 14, W - 280), top: hover.my + 14, width: 264, background: "#ffffff", border: `1px solid ${LINE}`, borderRadius: 4, padding: "7px 10px", fontSize: 12, color: INK2, fontFamily: F, lineHeight: 1.5, pointerEvents: "none", boxShadow: "0 2px 6px rgba(0,0,0,0.08)", display: "flex", flexDirection: "column", zIndex: 5 }}>{tipLines}</div>}
    </div>
  );
}

function FrontierChart({ series, tiers, height = 300, targets = [], hlines = [], empty = "No chip can serve this model.",
                         yLabel = "output tokens/sec per accelerator", yFmt = v => Math.round(v).toLocaleString(), yUnit = "per accel" }) {
  const [wrap, W] = useWidth();
  const [hover, setHover] = useState(null);
  const H = height, P = { t: 16, r: 130, b: 36, l: 64 }, pw = W - P.l - P.r, ph = H - P.t - P.b;
  const pts = series.flatMap(s => s.points);
  if (!pts.length) return <div ref={wrap} style={{ fontSize: 13, color: INK3, padding: 12 }}>{empty}</div>;
  const x0 = Math.log10(Math.max(5, Math.min(...pts.map(p => p.perUser)) * 0.8)), x1 = Math.log10(Math.max(...pts.map(p => p.perUser), ...tiers.map(t => t.x)) * 1.2);
  const yMax = Math.max(...pts.map(p => p.perAccel), ...targets.map(t => t.y), ...hlines.map(h => h.y)) * 1.1;
  const sx = v => P.l + (Math.log10(v) - x0) / (x1 - x0) * pw, sy = v => P.t + ph - v / yMax * ph;
  const xt = [5, 10, 20, 50, 100, 200, 500, 1000, 2000].filter(v => Math.log10(v) >= x0 && Math.log10(v) <= x1);
  const ends = series.map(s => ({ s, y: sy(s.points[0].perAccel), x: sx(s.points[0].perUser) })).sort((a, b) => a.y - b.y);
  return (
    <div ref={wrap} style={{ width: "100%" }}>
      <svg width={W} height={H} style={{ display: "block" }} onMouseLeave={() => setHover(null)}>
        {niceTicks(0, yMax).map(v => <g key={v}><line x1={P.l} x2={W - P.r} y1={sy(v)} y2={sy(v)} stroke="#e6eaee" /><text x={P.l - 6} y={sy(v) + 3} textAnchor="end" fill={INK3} fontSize={11}>{yFmt(v)}</text></g>)}
        {xt.map(v => <text key={v} x={sx(v)} y={H - 20} textAnchor="middle" fill={INK3} fontSize={11}>{v}</text>)}
        <text x={P.l + pw / 2} y={H - 4} textAnchor="middle" fill={INK2} fontSize={11}>tokens/sec each user sees (log scale) →</text>
        <text x={P.l} y={P.t - 4} fill={INK3} fontSize={11}>{yLabel}</text>
        {hlines.map((h, i) => <g key={"h" + i}><line x1={P.l} x2={W - P.r} y1={sy(h.y)} y2={sy(h.y)} stroke={h.color} strokeDasharray="2,3" strokeWidth={1.5} /><text x={W - P.r + 4} y={sy(h.y) + 4} fill={h.color} fontSize={10} fontWeight={700}>{h.label}</text></g>)}
        {tiers.map(t => <g key={t.label}><line x1={sx(t.x)} x2={sx(t.x)} y1={P.t} y2={P.t + ph} stroke={t.color} strokeDasharray="4,3" strokeWidth={1.5} /><text x={sx(t.x) + 4} y={P.t + 12} fill={t.color} fontSize={11} fontWeight={700}>{t.label}</text></g>)}
        {series.map(s => <g key={s.key}>
          <polyline points={s.points.map(p => `${sx(p.perUser)},${sy(p.perAccel)}`).join(" ")} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dash} />
          {s.points.map((p, i) => <circle key={i} cx={sx(p.perUser)} cy={sy(p.perAccel)} r={3} fill={s.color} onMouseEnter={() => setHover({ s, p })} />)}
        </g>)}
        {targets.map((t, i) => <g key={"t" + i} onMouseEnter={() => setHover({ t })}><path d={`M${sx(t.x)},${sy(t.y) - 7} L${sx(t.x) + 7},${sy(t.y)} L${sx(t.x)},${sy(t.y) + 7} L${sx(t.x) - 7},${sy(t.y)} Z`} fill="#ffffff" stroke={t.color} strokeWidth={2.5} /></g>)}
        {series.map(s => { const p = s.points[s.points.length - 1]; return <text key={s.key + "l"} x={Math.min(sx(p.perUser) + 6, W - P.r + 4)} y={sy(p.perAccel) + 4} fill={INK} fontSize={11}>{s.label}</text>; })}
        {hover?.t && <g pointerEvents="none"><rect x={Math.min(sx(hover.t.x) + 10, W - 250)} y={P.t + 20} width={240} height={50} rx={4} fill="#fff" stroke={LINE} />
          <text x={Math.min(sx(hover.t.x) + 18, W - 242)} y={P.t + 36} fontSize={11} fontWeight={700} fill={INK}>{hover.t.label}</text>
          <text x={Math.min(sx(hover.t.x) + 18, W - 242)} y={P.t + 52} fontSize={11} fill={INK2}>needs ≥ {yFmt(hover.t.y)} {yUnit} at ≥ {hover.t.x} tok/s per user</text></g>}
        {hover?.p && <g pointerEvents="none"><rect x={Math.min(sx(hover.p.perUser) + 8, W - 210)} y={P.t + 20} width={200} height={50} rx={4} fill="#fff" stroke={LINE} />
          <text x={Math.min(sx(hover.p.perUser) + 16, W - 202)} y={P.t + 36} fontSize={11} fontWeight={700} fill={INK}>{hover.s.label} · TP{hover.p.tp} · batch {hover.p.batch}</text>
          <text x={Math.min(sx(hover.p.perUser) + 16, W - 202)} y={P.t + 52} fontSize={11} fill={INK2}>{Math.round(hover.p.perUser)} tok/s per user · {yFmt(hover.p.perAccel)} {yUnit}</text></g>}
      </svg>
    </div>
  );
}

// ─── Main app ───────────────────────────────────────────────────────────────
const TABS = [
  { key: "guide", label: "INSTRUCTIONS", sub: "how to read this dashboard" },
  { key: "workload", label: "WORKLOAD", sub: "what we must serve" },
  { key: "fleet", label: "FLEET", sub: "what we have" },
  { key: "plan", label: "ECONOMICS & PLAN", sub: "margin by tier, best fleet" },
  { key: "grow", label: "COMPILE OR BUY", sub: "compiler vs more capacity" },
  { key: "risk", label: "RISK", sub: "workload scenarios, price risk" },
];
// Workload layers: profile → region → LLM. Each (profile, region, LLM) becomes one serving unit.
const TZ = { US: 0, EU: 6, APAC: 13 };          // hours ahead of US Eastern; profile peak hours are local time
const REGIONS = Object.keys(TZ);
const GEO_COLOR = { US: "#2a78d6", EU: "#eda100", APAC: "#1baf7a" };
const MODEL_COLOR = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7d5ba6", "#4aa3b5"];
// Kernel efficiency of an unported pair, as a share of the calibrated estimate (1 = NVIDIA-production level).
const EFF_GRID = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2];
const effColor = e => (e <= 0.7 ? GOOD : e <= 0.9 ? GOLD : NEG);
// Compact "model → chip" label for chart legends.
const portShort = (m, c) => `${modelShort(m).replace("DeepSeek-V3 671B", "DeepSeek-V3").replace("Mistral Small 3 24B", "Mistral 24B").replace("GPT-OSS 120B", "GPT-OSS").replace(/ \d\.\d /, " ")} → ${shortOf(c)}`;
const effLabel = e => (e == null ? `never (> ${Math.round(EFF_GRID[EFF_GRID.length - 1] * 100)}%)` : e <= EFF_GRID[0] ? `≤ ${Math.round(EFF_GRID[0] * 100)}%` : `${Math.round(e * 100)}%`);
const DAYS_MO = 730 / 24;   // days in an average month (730 h)
const MATCH_LEFT = { profile: "Customer profile", region: "Demand region", tier: "Speed tier", model: "LLM" };
const MATCH_RIGHT = { chip: "Accelerator", provider: "Provider", geo: "Serving region" };
const modelShort = m => MODELS[m].label.split(" (")[0];
const unitsOf = ps => ps.flatMap(p => { const rTot = p.regions.reduce((a, r) => a + r.share, 0) || 1;
  return p.regions.flatMap((r, ri) => { const wTot = r.workloads.reduce((a, w) => a + w.share, 0) || 1;
    return r.workloads.map((w, wi) => ({ ...p, ...w, region: r.region, parent: p.key, pLabel: p.label, key: `${p.key}.${ri}.${wi}`,
      share: (r.share / rTot) * (w.share / wTot), burst: w.burst ?? 1, label: `${p.label} · ${r.region} · ${modelShort(w.model)}` })); }); });
// Weekly shape in US Eastern: the local-time shape shifted by the region's time zone.
const unitShape = u => { const a = E.weekShape(u), k = TZ[u.region] ?? 0; return a.map((_, i) => a[(i + k) % a.length]); };
// Burst headroom: capacity is provisioned above the hourly average, so each accelerator counts for less.
const withBurst = (x, b) => x && { ...x, tps: x.tps / (b || 1) };
const selStyle = { padding: "4px 6px", border: `1px solid ${LINE}`, borderRadius: 4, fontSize: 13, fontFamily: F, color: INK, background: PANEL };
const linkBtn = { fontSize: 12, fontWeight: 600, color: ACC, background: "none", border: "none", padding: "0 8px 0 0", cursor: "pointer" };
const inLbl = { fontSize: 11, fontWeight: 700, color: INK3, letterSpacing: "0.08em", textTransform: "uppercase" };
const xBtn = { fontSize: 12, fontWeight: 600, color: ACC, background: PANEL, border: `1px solid ${LINE}`, borderRadius: 4, padding: "3px 9px", cursor: "pointer" };
const CS0 = { target: "all", vol: 100, isl: 100, fast: 0, cache: 0, price: 0, growth: 100, model: "" };
// One workload driver at a time, low and high (Risk tab tornado).
const DRIVERS = [
  { label: "Volume", loL: "−25%", hiL: "+25%", lo: { vol: 75 }, hi: { vol: 125 } },
  { label: "Monthly growth", loL: "half", hiL: "1.5×", lo: { growth: 50 }, hi: { growth: 150 } },
  { label: "Prompt length", loL: "½×", hiL: "2×", lo: { isl: 50 }, hi: { isl: 200 } },
  { label: "Fast-tier share", loL: "−10 pts", hiL: "+10 pts", lo: { fast: -10 }, hi: { fast: 10 } },
  { label: "Prompt-cache hit rate", loL: "−20 pts", hiL: "+20 pts", lo: { cache: -20 }, hi: { cache: 20 } },
  { label: "Tier prices", loL: "−20%", hiL: "+20%", lo: { price: -20 }, hi: { price: 20 } },
];
const sgnUSD = v => (v > 0 ? "+" : "") + fmtUSD(v);
// Horizontal bars around zero: each row's change at the driver's low and high value.
function Tornado({ rows, fmt }) {
  const mx = Math.max(1, ...rows.flatMap(r => [Math.abs(r.low), Math.abs(r.high)]));
  const bar = (v, top, light, title) => { const w = Math.abs(v) / mx * 50;
    return <div title={title} style={{ position: "absolute", top, height: 13, left: `${v < 0 ? 50 - w : 50}%`, width: `${Math.max(w, 0.3)}%`, background: v < 0 ? NEG : GOOD, opacity: light ? 0.5 : 0.9, borderRadius: 3 }} />; };
  return (
    <div style={{ display: "grid", gap: 10 }}>
      <div style={{ display: "grid", gridTemplateColumns: "170px 1fr 210px", gap: 12, fontSize: 12, color: INK3 }}><span /><div style={{ display: "flex", justifyContent: "space-between" }}><span>← margin falls</span><span>margin rises →</span></div><span /></div>
      {rows.map(r => (
        <div key={r.label} style={{ display: "grid", gridTemplateColumns: "170px 1fr 210px", gap: 12, alignItems: "center", fontSize: 13 }}>
          <span style={{ color: INK, fontWeight: 600 }}>{r.label}</span>
          <div style={{ position: "relative", height: 32 }}>
            <div style={{ position: "absolute", left: "50%", top: 0, bottom: 0, width: 1, background: INK4 }} />
            {bar(r.low, 2, true, `${r.lowLabel}: ${fmt(r.low)}`)}{bar(r.high, 17, false, `${r.highLabel}: ${fmt(r.high)}`)}
          </div>
          <div style={{ fontSize: 12, color: INK2, lineHeight: 1.45 }}><div>{r.lowLabel}: <b style={{ color: r.low < 0 ? NEG : GOOD }}>{fmt(r.low)}</b></div><div>{r.highLabel}: <b style={{ color: r.high < 0 ? NEG : GOOD }}>{fmt(r.high)}</b></div></div>
        </div>))}
    </div>
  );
}
const SCENARIOS = { low: ["Low growth", 0.5], base: ["Base", 1], high: ["High growth", 1.5] };
const HIST = 12, FC = 12;

// initialTab / initialOdOnly: optional, used by scripts/render-check.mjs to render every tab and mode.
export default function App({ initialTab = "guide", initialOdOnly = true, initialRegionOn } = {}) {
  const [tab, setTabRaw] = useState(initialTab);
  const setTab = k => { setTabRaw(k); if (typeof window !== "undefined") window.scrollTo({ top: 0 }); };
  // Fleet tab
  const [odOnly, setOdOnly] = useState(initialOdOnly);
  const [fleet, setFleet] = useState(SAMPLE_FLEET);
  const [utilPct, setUtilPct] = useState(80);
  const [basis, setBasis] = useState("capacity");
  // Workload tab
  const [profiles, setProfiles] = useState(SAMPLE_PROFILES);
  const [scen, setScen] = useState("base");
  const [weekMonth, setWeekMonth] = useState(0);
  const [openProf, setOpenProf] = useState(null);
  const [openChip, setOpenChip] = useState({});
  const [regClosed, setRegClosed] = useState({});
  // Market tab
  const [avail, setAvail] = useState(Object.fromEntries(OFFERS.map(o => [o.id, o.availBase])));
  const [segs, setSegs] = useState({ hyperscaler: true, neocloud: true, marketplace: false });
  const [tight, setTight] = useState(100);
  const [supplyGrowth, setSupplyGrowth] = useState(3);
  const [idxTier, setIdxTier] = useState("ondemand");
  const [chipFilter, setChipFilter] = useState("all");
  // Optimizer tab
  const [inspect, setInspect] = useState(1);
  const [profitableOnly, setProfitableOnly] = useState(true);
  // Economics tab
  const [card, setCard] = useState(PRICE_CARD);
  const [econProf, setEconProf] = useState(() => unitsOf(SAMPLE_PROFILES)[0].key);
  const [splitTier, setSplitTier] = useState("standard");
  const [kvOverhead, setKvOverhead] = useState(5);
  const [capBlock, setCapBlock] = useState(64);
  const [effView, setEffView] = useState("buy");
  const [tpSel, setTpSel] = useState(null);   // panel A picks ("model|chip"); null = default picks
  const [tpOpen, setTpOpen] = useState(null);
  const [tpY, setTpY] = useState("accel");          // panel A y-axis: per accelerator or per $
  const [parTier, setParTier] = useState("standard"); // panel B speed tier   // panel A: efficiency needed to beat buying, or to pay back
  const [paybackMo, setPaybackMo] = useState(6);   // a new compile must pay back within this many months
  const [cs, setCs] = useState(CS0);
  // Compiler tab
  const [ports, setPorts] = useState(DEFAULT_PORT_SET);
  const [weekCost, setWeekCost] = useState(20);
  const [weeksNewStack, setWeeksNewStack] = useState(6);
  const [weeksKnownStack, setWeeksKnownStack] = useState(2);
  // Risk tab
  const [threshold, setThreshold] = useState(CFG.rebalance.rebalance_threshold_pct);
  const [fee, setFee] = useState(CFG.rebalance.switching_cost_usd);
  const [demandVol, setDemandVol] = useState(4);
  const [priceVolPct, setPriceVolPct] = useState(null);
  const [priceDrift, setPriceDrift] = useState(0);
  const [hedge, setHedge] = useState(50);
  const [fwdPremium, setFwdPremium] = useState(3);
  const [recovery, setRecovery] = useState(70);
  const [riskAversion, setRiskAversion] = useState(0.5);
  const [budgetOn, setBudgetOn] = useState(true);
  const [budgetM, setBudgetM] = useState(5);
  const [vendorCap, setVendorCap] = useState(35);
  const [prepayPct, setPrepayPct] = useState(20);
  const [prepayCapM, setPrepayCapM] = useState(15);
  const [safeCommit, setSafeCommit] = useState(true);
  const [regionOn, setRegionOn] = useState(initialRegionOn ?? true);       // match demand to supply by region
  const [residency, setResidency] = useState(true);     // EU demand stays in the EU
  const [fastLocal, setFastLocal] = useState(true);     // Fast tier only from its own region
  const [flowLeft, setFlowLeft] = useState("profile");
  const [flowRight, setFlowRight] = useState("chip");
  const [openMatch, setOpenMatch] = useState({});
  const [crossPen, setCrossPen] = useState(10);         // % of revenue lost on cross-region tokens

  const util = utilPct / 100;
  const TPx = TP;
  const isPorted = (m, c) => !!ports[`${m}|${c}`];
  const setRow = (i, k, v) => setFleet(f => f.map((r, j) => (j === i ? { ...r, [k]: v } : r)));
  const setProf = (i, k, v) => setProfiles(p => p.map((r, j) => (j === i ? { ...r, [k]: v } : r)));
  const editProf = (i, f) => setProfiles(ps => ps.map((p, j) => (j === i ? f(p) : p)));
  const editRegion = (i, ri, f) => editProf(i, p => ({ ...p, regions: p.regions.map((r, k) => (k === ri ? f(r) : r)) }));
  const editWl = (i, ri, wi, k, v) => editRegion(i, ri, r => ({ ...r, workloads: r.workloads.map((w, q) => (q === wi ? { ...w, [k]: v } : w)) }));
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;

  // ── Fleet ──
  const odRateOf = r => r.odFallback ?? REF_RATES[r.chip]?.od ?? LAST.ondemand[r.chip];
  const activeIn = (r, m) => odOnly || r.endsMonth == null || m <= r.endsMonth;
  const fleetRows = fleet.map(r => {
    const t = TPx[r.chip], rate = odOnly ? odRateOf(r) : r.costHr;
    const capDay = r.qty * t.tps * util * 86400, costMo = r.qty * rate * E.HOURS_PER_MONTH;
    return { ...r, ...t, rate, capDay, costMo, perM: E.costPerM(rate, t.tps, util), committed: odOnly ? 0 : r.qty * r.costHr * E.HOURS_PER_MONTH * (r.endsMonth ?? 0) };
  });
  const sum = (rows, f) => rows.reduce((s, r) => s + f(r), 0);
  const fleetTot = { qty: sum(fleetRows, r => r.qty), capDay: sum(fleetRows, r => r.capDay), costMo: sum(fleetRows, r => r.costMo), committed: sum(fleetRows, r => r.committed) };
  fleetTot.perM = fleetTot.capDay ? fleetTot.costMo / (fleetTot.capDay * E.HOURS_PER_MONTH / 24) * 1e6 : null;
  const wtdTerm = !odOnly && fleetTot.capDay ? sum(fleetRows, r => r.capDay * (r.endsMonth ?? 0)) / fleetTot.capDay : 0;
  const weight = basis === "capacity" ? r => r.capDay : r => r.qty;
  const effRows = (() => {
    const by = {};
    for (const r of fleetRows) { const b = by[r.chip] || (by[r.chip] = { chip: r.chip, qty: 0, cost: 0 }); b.qty += r.qty; b.cost += r.qty * r.rate; }
    const ref = by.H100_SXM ? by.H100_SXM.cost / by.H100_SXM.qty : LAST.ondemand.H100_SXM;
    const sp = CATALOG.H100_SXM;
    return Object.values(by).map(b => { const rate = b.cost / b.qty, s = CATALOG[b.chip];
      return { ...b, rate, tok: (TPx[b.chip].tps / rate) / (TPx.H100_SXM.tps / ref), flops: (s.eight_bit_tflops / rate) / (sp.eight_bit_tflops / ref), bw: (s.mem_bw_tbs / rate) / (sp.mem_bw_tbs / ref) };
    }).sort((a, b) => b.tok - a.tok);
  })();

  // ── Workload: volume by month, weekly pattern by profile, throughput by profile ──
  const months = useMemo(() => E.workloadSeries(profiles, HIST, FC, SCENARIOS[scen][1]), [profiles, scen]);
  const monthsLow = useMemo(() => E.workloadSeries(profiles, HIST, FC, SCENARIOS.low[1]), [profiles]);
  const now = months.find(m => m.m === 0), end = months[months.length - 1], yearAgo = months[0];
  const mo = k => months.find(m => m.m === k) || now;
  const units = useMemo(() => unitsOf(profiles), [profiles]);
  const shapes = useMemo(() => Object.fromEntries(units.map(u => [u.key, unitShape(u)])), [units]);
  const shapeOf = p => E.workloadShape(MODELS[p.model], p.isl, p.osl, p.cacheHit ?? 0);
  // Max-throughput (any speed) and per-tier throughput for every serving unit × chip; null if not compiled or doesn't fit.
  // Tier throughput is net of the unit's burst headroom.
  const TPC = useMemo(() => Object.fromEntries(units.map(p => [p.key, Object.fromEntries(ALL.map(c => [c, isPorted(p.model, c) ? E.tpsAtSpeed(CATALOG[c], shapeOf(p), ETA_OF(p.model), 0) : null]))])), [units, ports]);
  const TPT = useMemo(() => Object.fromEntries(units.map(p => [p.key, Object.fromEntries(TIERS3.map(t => [t, Object.fromEntries(ALL.map(c => [c, isPorted(p.model, c) ? withBurst(E.tpsAtSpeed(CATALOG[c], shapeOf(p), ETA_OF(p.model), card[t].speed), p.burst) : null]))]))])), [units, ports, card]);
  // Revenue per 1M output tokens for a profile in a tier (output price + its input tokens, cached share at the cached price).
  const revPerMx = (cd, p, t) => (MODEL_PRICE_MULT[p.model] ?? 1) * (cd[t].output + (p.isl / p.osl) * ((p.cacheHit ?? 0) * cd[t].cached + (1 - (p.cacheHit ?? 0)) * cd[t].input));
  const unitHourly = m => units.map(u => shapes[u.key].map(v => m.by[u.parent] * u.share / 86400 * v));     // tokens/s, per unit × 168 h
  const hourly = m => { const uh = unitHourly(m);                                                          // summed per profile
    return profiles.map(p => { const o = new Array(168).fill(0); units.forEach((u, k) => { if (u.parent === p.key) uh[k].forEach((v, h) => { o[h] += v; }); }); return o; }); };
  // Reference-equivalent demand (Llama 3.3 70B, 1000/1000 tokens), converted by each profile's H200 throughput.
  const refConv = Object.fromEntries(units.map(u => [u.key, TPC[u.key].H200?.tps ? TPx.H200.tps / TPC[u.key].H200.tps : 1]));
  const refPeak = m => { const h = unitHourly(m); let mx = 0; for (let t = 0; t < 168; t++) mx = Math.max(mx, units.reduce((s, u, i) => s + h[i][t] * refConv[u.key], 0)); return mx * 86400; };
  const peakRefNow = refPeak(now), peakRefNext = refPeak(mo(1)), peakRefEnd = refPeak(end);
  const weekM = mo(weekMonth), weekH = hourly(weekM);
  const weekTotal = Array.from({ length: 168 }, (_, t) => weekH.reduce((s, h) => s + h[t], 0));
  const wk = { avg: mean(weekTotal), peak: Math.max(...weekTotal), trough: Math.min(...weekTotal),
               weekday: mean(weekTotal.slice(0, 120)), weekend: mean(weekTotal.slice(120)) };
  const peakAt = weekTotal.indexOf(wk.peak);

  // ── Market (availability is SAMPLE; prices are real) ──
  const offersIn = OFFERS.filter(o => segs[o.segment]);
  const availIn = (o, m) => round8(avail[o.id] * (tight / 100) * Math.pow(1 + supplyGrowth / 100, m));
  const offerRows = offersIn.map(o => ({ ...o, perM: E.costPerM(o.price, TPx[o.chip].tps, util), availNow: availIn(o, 1), capDay: availIn(o, 1) * TPx[o.chip].tps * util * 86400 }))
    .sort((a, b) => a.perM - b.perM);
  const mktTot = { gpus: sum(offerRows, o => o.availNow), capDay: sum(offerRows, o => o.capDay), providers: new Set(offerRows.map(o => o.provider)).size };

  // ── Optimizer ──
  const footprint = prov => { const f = PROVIDER_REGIONS[prov] || { US: 100 }, t = Object.values(f).reduce((x, y) => x + y, 0) || 1; return Object.entries(f).map(([g, v]) => [g, v / t]); };
  // Region rule for the matcher: null = barred, else share of the token's revenue lost serving it from elsewhere.
  const regionFit = (src, cls) => !regionOn || !src.geo || src.geo === cls.region ? 0 : (residency && cls.region === "EU") || (fastLocal && cls.tier === "fast") ? null : crossPen / 100;
  const sourcesFor = m => {
    const src = [];
    for (const r of fleetRows) if (activeIn(r, m) && r.qty > 0)
      src.push({ pool: `fleet:${r.id}`, kind: "fleet", id: r.id, chip: r.chip, provider: r.provider, geo: SITE_REGION[r.region] ?? "US", site: r.region, tier: odOnly ? "ondemand" : "committed", sunk: !odOnly, price: r.rate, avail: r.qty });
    for (const o of offersIn) {
      const a = availIn(o, m); if (!a) continue;
      // One pool per region the provider operates in, sized by its footprint share.
      for (const [geo, w] of footprint(o.provider)) {
        const n = Math.round(a * w), pool = `mkt:${o.id}@${geo}`; if (n <= 0) continue;
        src.push({ pool, kind: "market", id: o.id, chip: o.chip, provider: o.provider, segment: o.segment, geo, site: geo, tier: "ondemand", price: o.price, avail: n });
        if (!odOnly && RES_RATIO[o.chip]) src.push({ pool, kind: "market", id: o.id, chip: o.chip, provider: o.provider, segment: o.segment, geo, site: geo, tier: "reserved", price: o.price * RES_RATIO[o.chip], avail: n });
      }
    }
    return src;
  };
  const sunkFor = m => (odOnly ? 0 : sum(fleetRows.filter(r => activeIn(r, m)), r => r.qty * r.costHr * E.HOURS_PER_MONTH));
  // One demand class per profile × speed tier: the profile's weekly shape scaled by the tier's share.
  const classesOf = (us, shp, lowSeries, m, cd) => {
    const low = lowSeries.find(x => x.m === m.m);
    return us.flatMap(p => { const vol = m.by[p.parent] * p.share;
      const rates = shp[p.key].map(v => vol / 86400 * v), r = low && m.by[p.parent] ? low.by[p.parent] / m.by[p.parent] : 1;
      const bands = E.ldcBands(rates).map(b => ({ ...b, hoursLow: rates.filter(x => x * r > (b.lo + b.hi) / 2).length }));
      return TIERS3.filter(t => (p.tiers?.[t] ?? 0) > 0).map(t => { const sh = p.tiers[t] / 100;
        return { key: `${p.key}:${t}`, model: p.model, region: p.region, sizeGB: MODELS[p.model].params * MODELS[p.model].weightBytes / 1e9, tier: t,
                 bands: bands.map(b => ({ ...b, rate: b.rate * sh })), avgTokDay: vol * sh, revPerTok: revPerMx(cd, p, t) / 1e6 }; });
    });
  };
  const classesFor = m => classesOf(units, shapes, monthsLow, m, card);
  const planArgs = (m, classes, tps) => ({ month: m.m, classes, sources: sourcesFor(m.m), tpsOf: tps, util, sunkCost: sunkFor(m.m),
    budget: budgetOn ? budgetM * 1e6 : Infinity, prepayPct: odOnly ? 0 : prepayPct / 100, prepayCap: odOnly ? Infinity : prepayCapM * 1e6, safeCommit, profitableOnly, regionFit });
  // Second pass applies the vendor share cap to the uncapped plan's size.
  const planMonth = args => { const p = E.planSupply(args); return vendorCap < 100 && p.gpus > 0 ? E.planSupply({ ...args, provCap: Math.floor(vendorCap / 100 * p.gpus) }) : p; };
  const tpsOf = (chip, cls) => { const [pk, t] = cls.split(":"); return TPT[pk]?.[t]?.[chip]; };
  // Planning inputs only: UI state (expanders, toggles, inspected month) must not re-run the planner.
  const planDeps = [ports, months, monthsLow, units, shapes, TPT, card, fleet, odOnly, util, budgetOn, budgetM, prepayPct, prepayCapM, safeCommit, profitableOnly, vendorCap, regionOn, residency, fastLocal, crossPen, segs, tight, supplyGrowth, avail];
  const plan = useMemo(() => months.filter(m => m.m >= 0).map(m => {
    const args = planArgs(m, classesFor(m), tpsOf), p = planMonth(args);
    const free = E.planSupply({ ...args, budget: Infinity });                       // same plan with no budget: what the budget costs us
    const fleetOnly = E.planSupply({ month: m.m, classes: args.classes, tpsOf, util, sources: fleetRows.filter(r => activeIn(r, m.m)).map(r => ({ pool: r.id, chip: r.chip, provider: r.provider, geo: SITE_REGION[r.region] ?? "US", sunk: true, price: 0, avail: r.qty, tier: "x" })), regionFit });
    const sqCost = sum(fleetRows.filter(r => activeIn(r, m.m)), r => r.qty * r.rate * E.HOURS_PER_MONTH);
    return { ...p, avgTokDay: m.avg, refPeak: refPeak(m), unservedSupply: p.unservedTok - p.budgetCut, freeTotal: free.total, sqCost, sqUnserved: fleetOnly.unservedTok };
  }), planDeps);
  const insp = plan.find(p => p.month === inspect) || plan[1];
  const fc = plan.filter(p => p.month >= 1);
  const yr = { revenue: sum(fc, p => p.revenue), margin: sum(fc, p => p.margin), total: sum(fc, p => p.total), sq: sum(fc, p => p.sqCost), unserved: sum(fc, p => p.unservedTok), budgetCut: sum(fc, p => p.budgetCut), sqUnserved: sum(fc, p => p.sqUnserved), tokens: sum(fc, p => p.avgTokDay * E.HOURS_PER_MONTH / 24) };
  const unitOf = k => units.find(u => u.key === k.split(":")[0]);
  const profOf = k => profiles.find(p => p.key === unitOf(k)?.parent);
  const profLabel = k => { const t = k.split(":")[1]; return `${unitOf(k)?.label || k}${t ? " · " + TIER_NAME[t] : ""}`; };
  const supplySteps = Object.values(sourcesFor(1).filter(s => s.tier !== "reserved").reduce((g, s) => { const k = s.kind + s.id; g[k] = g[k] ? { ...g[k], avail: g[k].avail + s.avail } : s; return g; }, {})).map(s => ({ label: `${s.kind === "fleet" ? "Our fleet · " : ""}${s.provider} · ${shortOf(s.chip)}`, perM: s.sunk ? 0 : E.costPerM(s.price, TPx[s.chip].tps, util), cap: s.avail * TPx[s.chip].tps * util * 86400, gpus: s.avail, color: s.kind === "fleet" ? ACC : colorOf(s.chip) }))
    .sort((a, b) => a.perM - b.perM);

  // ── Economics: margin per accelerator-hour, best hardware per tier, prefill/decode split ──
  const ep = units.find(u => u.key === econProf) || units[0];
  const costPerMOn = (p, t, c) => { const x = TPT[p.key][t][c]; return x && CHIP_PRICE[c] ? CHIP_PRICE[c] / (x.tps * util * 3600) * 1e6 : null; };
  const frontierSeries = useMemo(() => {
    const sh = shapeOf(ep), chips = ALL.filter(c => isPorted(ep.model, c) && TPC[ep.key][c]).sort((a, b) => TPC[ep.key][b].tps - TPC[ep.key][a].tps).slice(0, 7);
    return chips.map(c => ({ key: c, label: shortOf(c), color: CHIP_COLOR[c] || "#8a949e", points: E.frontier(CATALOG[c], sh, ETA_OF(ep.model)) }));
  }, [ep, ports]);
  const splitRows = useMemo(() => units.map(p => {
    const t = (p.tiers?.[splitTier] ?? 0) > 0 ? splitTier : TIERS3.find(x => (p.tiers?.[x] ?? 0) > 0), sh = shapeOf(p), ok = ALL.filter(c => isPorted(p.model, c) && CHIP_PRICE[c]);
    const colo = ok.map(c => ({ c, cost: costPerMOn(p, t, c) })).filter(x => x.cost != null).sort((a, b) => a.cost - b.cost)[0];
    const pre = ok.map(c => { const sec = E.prefillSecPerOut(CATALOG[c], sh, ETA_OF(p.model)); return sec != null && { c, cost: CHIP_PRICE[c] * sec / 3600 / util * 1e6 }; }).filter(Boolean).sort((a, b) => a.cost - b.cost)[0];
    const dec = ok.map(c => { const x = E.tpsAtSpeed(CATALOG[c], sh, ETA_OF(p.model), card[t].speed, true); return x && { c, cost: CHIP_PRICE[c] / (x.tps * util * 3600) * 1e6 }; }).filter(Boolean).sort((a, b) => a.cost - b.cost)[0];
    const split = pre && dec ? (pre.cost + dec.cost) * (1 + kvOverhead / 100) : null;
    return { p, t, colo, pre, dec, split, saving: colo && split ? (1 - split / colo.cost) * 100 : null };
  }), [units, ports, card, util, splitTier, kvOverhead]);
  const nextP = plan.find(p => p.month === 1) || plan[0];

  // ── Compiler: value of compiling each (model, chip) pair not yet compiled ──
  const usedModels = [...new Set(units.map(u => u.model))];
  // The largest-volume unit running a model: its request shape represents the model in chip tables.
  const repUnit = m => units.filter(u => u.model === m).sort((a, b) => now.by[b.parent] * b.share - now.by[a.parent] * a.share)[0];
  const chipHasSupply = c => fleet.some(r => r.chip === c && r.qty > 0) || offersIn.some(o => o.chip === c);
  const portValues = useMemo(() => {
    if (tab !== "grow") return { base: null, rows: [], buys: [], bestBuy: null };   // heavy: only while the tab is open
    const m = mo(inspect), args = planArgs(m, classesFor(m), tpsOf);
    const base = E.planSupply(args), fleetSrc = args.sources.filter(x => x.kind === "fleet"), baseF = E.planSupply({ ...args, sources: fleetSrc });

    // Buy: capBlock more of a chip from its cheapest vendor, at a given $/hr.
    const buyGain = (c, o, price) => E.planSupply({ ...args, sources: [...args.sources, ...footprint(o.provider).map(([geo]) => ({ pool: `buy:${c}`, kind: "market", id: `buy:${c}`, chip: c, provider: o.provider, segment: o.segment, geo, site: geo, tier: "ondemand", price, avail: capBlock }))] });
    const MIN_GAIN = 1000;   // $/mo: below this a lever "adds nothing"
    const buys = [];
    for (const c of ALL) {
      const offs = offersIn.filter(o => o.chip === c);
      if (!offs.length) continue;
      const o = offs.reduce((a, b) => (b.price < a.price ? b : a)), usable = units.some(pr => TPC[pr.key][c]);
      const at = usable ? buyGain(c, o, o.price) : null, gain = at ? at.margin - base.margin : 0;
      // Break-even price: the highest $/hr at which the block still adds MIN_GAIN a month.
      let worth = null;
      if (usable) {
        const g = p => buyGain(c, o, p).margin - base.margin;
        let lo, hi;
        if (gain > MIN_GAIN) { lo = o.price; hi = o.price * 2; if (g(hi) > MIN_GAIN) { lo = hi; hi = o.price * 4; } }
        else { lo = o.price * 0.2; hi = o.price; if (!(g(lo) > MIN_GAIN)) lo = null; }
        if (lo != null && g(hi) > MIN_GAIN) worth = hi;
        else if (lo != null) { for (let i = 0; i < 7; i++) { const mid = (lo + hi) / 2; if (g(mid) > MIN_GAIN) lo = mid; else hi = mid; } worth = lo; }
      }
      buys.push({ chip: c, provider: o.provider, price: o.price, usable, gain, worth, servedGain: at ? base.unservedTok - at.unservedTok : 0 });
    }
    buys.sort((a, b) => b.gain - a.gain || (b.worth ?? 0) / b.price - (a.worth ?? 0) / a.price);
    const bestBuy = buys.find(b => b.gain > MIN_GAIN) || null;

    // Compile: margin gain if the pair were compiled, at each kernel efficiency (share of the calibrated estimate).
    const out = [];
    for (const md of usedModels) for (const c of ALL) {
      if (isPorted(md, c) || !chipHasSupply(c)) continue;
      if (!units.some(pr => pr.model === md && E.pickTp(CATALOG[c], shapeOf(pr)))) continue;
      const tpAt = e => (chip, cls) => { const [pk, t] = cls.split(":"), pr = units.find(q => q.key === pk);
        if (chip === c && pr.model === md) return withBurst(E.tpsAtSpeed(CATALOG[c], shapeOf(pr), ETA_OF(md) * e, card[t].speed), pr.burst);
        return tpsOf(chip, cls); };
      const top = E.planSupply({ ...args, tpsOf: tpAt(EFF_GRID[EFF_GRID.length - 1]) }).margin - base.margin;
      const raw = top > MIN_GAIN ? EFF_GRID.map((e, i) => i === EFF_GRID.length - 1 ? top : E.planSupply({ ...args, tpsOf: tpAt(e) }).margin - base.margin) : EFF_GRID.map(() => top);
      // The greedy fill can do slightly worse with an extra option; an operator would just not use it,
      // and faster kernels can't hurt — so gain is floored at 0 and non-decreasing in efficiency.
      const gains = raw.reduce((acc, g) => [...acc, Math.max(0, g, acc[acc.length - 1] ?? 0)], []);
      const gainFleet = fleetSrc.some(x => x.chip === c) ? E.planSupply({ ...args, sources: fleetSrc, tpsOf: tpAt(1) }).margin - baseF.margin : 0;
      const known = ALL.some(x => CATALOG[x].vendor === CATALOG[c].vendor && Object.keys(ports).some(k => k.endsWith(`|${x}`) && ports[k]));
      const weeks = known ? weeksKnownStack : weeksNewStack, cost = weeks * weekCost * 1000;
      // Lowest efficiency at which the monthly gain reaches a target (linear between grid points).
      const need = target => { for (let i = 0; i < EFF_GRID.length; i++) if (gains[i] >= target) {
          if (i === 0) return EFF_GRID[0];
          const [e0, e1, g0, g1] = [EFF_GRID[i - 1], EFF_GRID[i], gains[i - 1], gains[i]];
          return g1 > g0 ? e0 + (e1 - e0) * (target - g0) / (g1 - g0) : e1; } return null; };
      out.push({ model: md, chip: c, gains, gain: gains[EFF_GRID.indexOf(1)], gainFleet, weeks, cost, known,
        effPay: need(Math.max(MIN_GAIN, cost / paybackMo)), effBuy: bestBuy ? need(bestBuy.gain) : need(MIN_GAIN),
        servedGain: base.unservedTok - E.planSupply({ ...args, tpsOf: tpAt(1) }).unservedTok });
    }
    out.sort((a, b) => (a.effPay ?? 9) - (b.effPay ?? 9) || b.gain - a.gain);
    return { base, rows: out, buys, bestBuy };
  }, [tab, paybackMo, vendorCap, regionOn, residency, fastLocal, crossPen, units, ports, card, inspect, fleet, odOnly, util, budgetOn, budgetM, prepayPct, prepayCapM, safeCommit, profitableOnly, segs, tight, supplyGrowth, avail, weekCost, weeksNewStack, weeksKnownStack, scen, capBlock]);
  const fleetIdle = sum(fleetRows.filter(r => activeIn(r, inspect)), r => r.qty) - sum(insp.allocs.filter(a => a.kind === "fleet"), a => a.gpus);
  // Compile target in benchmark terms: output tokens/s per accelerator at efficiency e, with each user at the
  // Standard tier's speed (Economy if the chip can't reach Standard), on the model's typical request.
  const tputTarget = (m, c, e) => { const sh = shapeOf(repUnit(m));
    for (const t of ["standard", "economy"]) { const x = E.tpsAtSpeed(CATALOG[c], sh, ETA_OF(m) * e, card[t].speed); if (x) return { tps: x.tps, t }; }
    return null; };
  // ── Cost parity: what an uncompiled chip must reach to match our current fleet's tokens per dollar ──
  // $/hr per chip: what we pay for positions we hold, else the cheapest vendor offer, else the reference rate.
  const priceOf = c => { const rs = fleetRows.filter(r => r.chip === c && r.qty > 0);
    if (rs.length) return sum(rs, r => r.rate * r.qty) / sum(rs, r => r.qty);
    const o = offersIn.filter(x => x.chip === c).map(x => x.price); return o.length ? Math.min(...o) : CHIP_PRICE[c]; };
  // Best compiled chip we already hold for a model: most output tokens per $ at a per-user speed.
  const bestFleetAt = (m, speed) => { const sh = shapeOf(repUnit(m)), held = [...new Set(fleet.filter(r => r.qty > 0).map(r => r.chip))];
    return held.filter(c => isPorted(m, c)).map(c => { const x = E.tpsAtSpeed(CATALOG[c], sh, ETA_OF(m), speed), p = priceOf(c);
      return x && p ? { c, tps: x.tps, price: p, tpd: x.tps * 3600 / p } : null; }).filter(Boolean).sort((a, b) => b.tpd - a.tpd)[0] || null; };
  const parity = useMemo(() => {
    if (tab !== "grow") return [];
    const speed = card[parTier].speed;
    return usedModels.map(m => {
      const sh = shapeOf(repUnit(m));
      const fl = bestFleetAt(m, speed);
      const cands = ALL.filter(c => !isPorted(m, c) && chipHasSupply(c) && E.pickTp(CATALOG[c], sh)).map(c => {
        const p = priceOf(c), x = E.tpsAtSpeed(CATALOG[c], sh, ETA_OF(m), speed);
        const need = fl && p ? fl.tpd * p / 3600 : null;   // tok/s per accelerator that matches the fleet's tokens per $
        // Per-user speed the candidate could offer at the fleet's cost: fastest estimated configuration with tokens/$ ≥ the fleet's.
        const ok = fl && p ? E.frontier(CATALOG[c], sh, ETA_OF(m)).filter(q => q.perAccel * 3600 / p >= fl.tpd) : [];
        return { c, price: p, est: x ? x.tps : null, need, ratio: x && need ? need / x.tps : null, speedAtParity: ok.length ? Math.max(...ok.map(q => q.perUser)) : null };
      }).sort((a, b) => (a.ratio ?? 9) - (b.ratio ?? 9));
      return { m, fl, cands };
    }).filter(x => x.cands.length);
  }, [tab, parTier, card, fleet, ports, odOnly, units, segs, util]);

  // ── Matching engine read-out for the inspected month: stage cards, flow diagram, detail table ──
  const match = (() => {
    const allocs = insp.allocs, unit = k => unitOf(k) || {};
    const leftOf = {
      profile: k => { const i = profiles.findIndex(p => p.key === unit(k).parent); return [unit(k).parent, profiles[i]?.label, PROFILE_COLOR[i]]; },
      region: k => [unit(k).region, unit(k).region, GEO_COLOR[unit(k).region] || INK4],
      tier: k => { const t = k.split(":")[1]; return [t, TIER_NAME[t], TIER_COLOR[t]]; },
      model: k => [unit(k).model, modelShort(unit(k).model), MODEL_COLOR[usedModels.indexOf(unit(k).model) % MODEL_COLOR.length]],
    }[flowLeft];
    const provs = [...new Set(allocs.map(a => a.provider))];
    const rightOf = {
      chip: a => [a.chip, shortOf(a.chip), colorOf(a.chip)],
      provider: a => [a.provider, a.provider, MODEL_COLOR[provs.indexOf(a.provider) % MODEL_COLOR.length]],
      geo: a => [a.geo, `Served in ${a.geo}`, GEO_COLOR[a.geo] || INK4],
    }[flowRight];
    const L = {}, R = {}, links = {};
    const add = (lk, rk, tok, a) => {
      const id = lk + ">" + rk, l = links[id] || (links[id] = { from: lk, to: rk, value: 0, gpus: 0, cost: 0, cross: 0, tiers: {} });
      l.value += tok; if (a) { l.gpus += a.gpus; l.cost += a.cost; if (a.cross) l.cross += tok; l.tiers[a.svcTier] = (l.tiers[a.svcTier] || 0) + tok; }
    };
    for (const a of allocs) {
      const [lk, ll, lc] = leftOf(a.cls), [rk, rl, rc] = rightOf(a);
      L[lk] = L[lk] || { key: lk, label: ll, color: lc }; R[rk] = R[rk] || { key: rk, label: rl, color: rc, gpus: 0 }; R[rk].gpus += a.gpus;
      add(lk, rk, a.tokens / DAYS_MO, a);
    }
    for (const [k, v] of Object.entries(insp.unmet)) if (v > 1) {
      const [lk, ll, lc] = leftOf(k); L[lk] = L[lk] || { key: lk, label: ll, color: lc };
      R.__un = R.__un || { key: "__un", label: "Unserved", color: "#c5ccd3" };
      add(lk, "__un", v / DAYS_MO);
    }
    const names = Object.fromEntries([...Object.values(L), ...Object.values(R)].map(n => [n.key, n.label]));
    const linkList = Object.values(links).map(l => ({ ...l, color: L[l.from].color,
      tip: l.to === "__un" ? [<b key="h">{names[l.from]}: unserved</b>, <span key="v">{fmtTok(l.value)} tokens/day</span>]
        : [<b key="h">{names[l.from]} → {names[l.to]}</b>, <span key="v">{fmtTok(l.value)} tokens/day on {l.gpus.toLocaleString()} accelerators</span>, <span key="c">{fmtUSD(l.cost)}/month · {fmtPerM(l.value ? l.cost / (l.value * DAYS_MO) * 1e6 : null)}/1M</span>,
           <span key="t">{TIERS3.filter(t => l.tiers[t]).map(t => `${TIER_NAME[t]} ${fmtTok(l.tiers[t])}`).join(" · ")}</span>,
           l.cross > 0 && <span key="x" style={{ color: GOLD }}>{Math.round(l.cross / l.value * 100)}% served cross-region</span>] }));
    const right = Object.values(R).sort((a, b) => (a.key === "__un") - (b.key === "__un") || sum(linkList.filter(l => l.to === b.key), l => l.value) - sum(linkList.filter(l => l.to === a.key), l => l.value))
      .map(n => ({ ...n, sub: n.gpus ? `${n.gpus.toLocaleString()} accel.` : null }));
    const left = Object.values(L).sort((a, b) => sum(linkList.filter(l => l.from === b.key), l => l.value) - sum(linkList.filter(l => l.from === a.key), l => l.value));

    // Detail table: per chip, one row per workload × source.
    const byChip = {};
    for (const a of allocs) {
      const c = byChip[a.chip] || (byChip[a.chip] = { chip: a.chip, gpus: 0, fleet: 0, hrs: 0, tokens: 0, cost: 0, rows: {} });
      c.gpus += a.gpus; c.hrs += a.gpus * a.bandHours; c.tokens += a.tokens; c.cost += a.cost; if (a.kind === "fleet") c.fleet += a.gpus;
      const rk = `${a.cls}|${a.pool}|${a.tier}`, r = c.rows[rk] || (c.rows[rk] = { ...a, gpus: 0, hrs: 0, tokens: 0, cost: 0 });
      r.gpus += a.gpus; r.hrs += a.gpus * a.bandHours; r.tokens += a.tokens; r.cost += a.cost;
    }
    const chips = Object.values(byChip).map(c => ({ ...c, rows: Object.values(c.rows).sort((a, b) => b.tokens - a.tokens) })).sort((a, b) => b.tokens - a.tokens);

    // Stage cards: what each step does, and what it did this month.
    const cls = classesFor(mo(inspect)), srcs = sourcesFor(inspect).filter(s => s.tier !== "reserved");
    const served = sum(allocs, a => a.tokens), crossTok = sum(allocs.filter(a => a.cross), a => a.tokens);
    const stages = [
      ["Slice demand", <>Every profile × region × LLM × speed tier is one demand class. Its hourly demand over a typical week is sorted high to low and cut into bands: the bottom band runs all 168 hours, upper bands only at peak.</>,
        <>{cls.length} classes · {sum(cls, c => c.bands.length)} bands · {fmtTok(sum(cls, c => c.avgTokDay))}/day</>],
      ["Price every source per token", <>For each class, every accelerator we hold or can rent is priced per token: $/hr × hours billed ÷ (tokens/s at the tier's speed × utilization). Tokens/s is chart A's best batch that still meets the speed. Chips that can't reach it, can't fit the model, or aren't compiled for it drop out.</>,
        <>{new Set(srcs.map(s => s.kind + s.id)).size} sources across {new Set(srcs.map(s => s.provider)).size} providers</>],
      ["Check the region", regionOn ? <>Supply in the demand's own region is preferred.{residency ? " EU demand stays in the EU (residency)." : ""}{fastLocal ? " Fast-tier demand is only served from its own region (latency)." : ""} Anything else may cross regions but loses {crossPen}% of that token's revenue, so local supply wins unless it's notably dearer.</> : <>Region matching is off: any accelerator anywhere can serve any demand at no penalty. Turn it on in the inputs.</>,
        regionOn ? <>{served ? Math.round(crossTok / served * 100) : 0}% of tokens served cross-region · {fmtUSD(insp.penalty || 0)} penalty</> : <>Ignored</>],
      ["Fill in merit order", <>Largest models first (fewest chips can host them), then longest-running bands, each taking the cheapest eligible source first in whole accelerators — never more than a provider has in that region{vendorCap < 100 ? `, or ${vendorCap}% of the fleet from one vendor` : ""}{!odOnly && prepayPct > 0 ? ", or past the prepayment cap" : ""}.</>,
        <>{insp.gpus.toLocaleString()} accelerators · {sum(allocs.filter(a => a.kind === "fleet"), a => a.gpus).toLocaleString()} from our fleet</>],
      ["Budget and profit", <>{profitableOnly ? "A source is skipped if it costs more per token than the tier earns. " : ""}If the month costs more than the budget, the least profitable tokens are dropped first. What's left uncovered is unserved — no eligible supply, or over budget.</>,
        insp.unservedTok > 0 ? <>{fmtTok(insp.unservedSupply / DAYS_MO)}/day no supply · {fmtTok(insp.budgetCut / DAYS_MO)}/day budget</> : <>All demand served</>],
    ];
    return { left, right, links: linkList, chips, stages };
  })();

  // ── Risk: workload scenarios — edit the profiles, re-plan the whole year ──
  const shiftFast = (tiers, d) => { const f = { fast: 0, standard: 0, economy: 0, ...tiers };
    if (d > 0) { const mv = Math.min(d, f.standard + f.economy), e = Math.min(f.economy, mv); return { fast: f.fast + mv, standard: f.standard - (mv - e), economy: f.economy - e }; }
    const mv = Math.min(-d, f.fast); return { ...f, fast: f.fast - mv, standard: f.standard + mv }; };
  const tweak = x => {
    const hit = p => !x.target || x.target === "all" || (Array.isArray(x.target) ? x.target.includes(p.key) : x.target === p.key);
    const wl = w => ({ ...w, isl: Math.max(100, Math.round(w.isl * (x.isl ?? 100) / 100)), cacheHit: Math.min(0.95, Math.max(0, (w.cacheHit ?? 0) + (x.cache ?? 0) / 100)),
      model: x.model && (!x.fromModels || x.fromModels.includes(w.model)) ? x.model : w.model });
    const ps = profiles.map(p => !hit(p) ? p : { ...p, customers: p.customers * (x.vol ?? 100) / 100, growthPct: p.growthPct * (x.growth ?? 100) / 100,
      tiers: x.fast && (p.tiers?.fast ?? 0) > 0 ? shiftFast(p.tiers, x.fast) : p.tiers, regions: p.regions.map(r => ({ ...r, workloads: r.workloads.map(wl) })) });
    const f = 1 + (x.price ?? 0) / 100;
    return [ps, f === 1 ? card : Object.fromEntries(TIERS3.map(t => [t, { ...card[t], input: card[t].input * f, cached: card[t].cached * f, output: card[t].output * f }]))];
  };
  const planYear = ([ps, cd]) => {
    const ms = E.workloadSeries(ps, HIST, FC, SCENARIOS[scen][1]).filter(m => m.m >= 1), low = E.workloadSeries(ps, HIST, FC, SCENARIOS.low[1]);
    const us = unitsOf(ps), shp = Object.fromEntries(us.map(u => [u.key, unitShape(u)]));
    const tpt = Object.fromEntries(us.map(p => { const sh = shapeOf(p);
      return [p.key, Object.fromEntries(TIERS3.filter(t => (p.tiers?.[t] ?? 0) > 0).map(t => [t, Object.fromEntries(ALL.map(c => [c, isPorted(p.model, c) ? withBurst(E.tpsAtSpeed(CATALOG[c], sh, ETA_OF(p.model), cd[t].speed), p.burst) : null]))]))]; }));
    const tps = (chip, cls) => { const [pk, t] = cls.split(":"); return tpt[pk]?.[t]?.[chip]; };
    const o = { revenue: 0, cost: 0, unserved: 0, tokens: 0, gpus: 0, byChip: {} };
    for (const m of ms) {
      const p = planMonth(planArgs(m, classesOf(us, shp, low, m, cd), tps));
      o.revenue += p.revenue; o.cost += p.total; o.unserved += p.unservedTok; o.tokens += m.avg * E.HOURS_PER_MONTH / 24;
      if (m.m === FC) { o.gpus = p.gpus; for (const a of p.allocs) o.byChip[a.chip] = (o.byChip[a.chip] || 0) + a.gpus; }
    }
    return { ...o, margin: o.revenue - o.cost, served: o.tokens ? 1 - o.unserved / o.tokens : 1 };
  };
  const riskDeps = [regionOn, residency, fastLocal, crossPen, tab, profiles, card, ports, fleet, odOnly, util, budgetOn, budgetM, vendorCap, prepayPct, prepayCapM, safeCommit, profitableOnly, segs, tight, supplyGrowth, avail, scen];
  const rs = useMemo(() => {
    if (tab !== "risk") return null;
    const largest = [...profiles].sort((a, b) => now.by[b.key] - now.by[a.key])[0];
    const DENSE = ["llama33_70b", "qwen25_72b"], dense = DENSE.filter(m => units.some(u => u.model === m));
    const defs = [
      { key: "agents", label: "Agent boom", what: "Agentic workflows and coding agents double", x: { target: ["agents", "coding"], vol: 200 } },
      { key: "longctx", label: "Longer prompts", what: "Every request's input is 3× longer (RAG, agent memory)", x: { isl: 300 } },
      { key: "fast", label: "Users want speed", what: "20 points of each interactive mix moves to the Fast tier", x: { fast: 20 } },
      dense.length && { key: "moe", label: "Shift to frontier MoE", what: `Workloads on ${dense.map(modelShort).join(" and ")} move to ${modelShort("deepseek_v3")}`, x: { fromModels: dense, model: "deepseek_v3" } },
      { key: "churn", label: "Largest segment halves", what: `${largest.label} volume falls 50%`, x: { target: largest.key, vol: 50 } },
      { key: "price", label: "Price war", what: "Every tier's price falls 30%", x: { price: -30 } },
      { key: "cache", label: "Better prompt caching", what: "Cache hit rates rise 20 points", x: { cache: 20 } },
    ].filter(Boolean);
    const base = planYear(tweak({}));
    return { base, scens: defs.map(d => ({ ...d, r: planYear(tweak(d.x)) })),
      drivers: DRIVERS.map(d => ({ ...d, lo: planYear(tweak(d.lo)).margin - base.margin, hi: planYear(tweak(d.hi)).margin - base.margin })).sort((a, b) => Math.abs(b.hi - b.lo) - Math.abs(a.hi - a.lo)) };
  }, riskDeps);
  const custom = useMemo(() => (tab === "risk" ? planYear(tweak(cs)) : null), [...riskDeps, cs]);
  const fleetShift = (a, b) => { const d = ALL.map(c => [c, (b.byChip[c] || 0) - (a.byChip[c] || 0)]).sort((x, y) => Math.abs(y[1]) - Math.abs(x[1]))[0];
    return !d || !d[1] ? "none" : `${d[1] > 0 ? "+" : "−"}${Math.abs(d[1]).toLocaleString()} ${shortOf(d[0])}`; };

  // ── Risk: Monte Carlo cost paths and futures hedging ──
  const histVol = useMemo(() => {
    // Realized volatility of the Compute Desk daily index (the list-price index is too noisy: composition changes, not price moves).
    const vols = Object.keys(DATA.prices.reserved).map(c => { const s2 = DATA.prices.reserved[c].map(x => x[1]), r = s2.slice(1).map((v, i) => Math.log(v / s2[i])), mu = mean(r);
      return Math.sqrt(mean(r.map(x => (x - mu) ** 2))) * Math.sqrt(21); });
    return mean(vols) * 100;
  }, []);
  const pVol = priceVolPct ?? Math.round(histVol * 10) / 10;
  const baseCost = fc.map(p => p.freeTotal);
  const paths = useMemo(() => E.simulatePaths({ n: 400, months: baseCost.length, demandVol: demandVol / 100, priceVol: pVol / 100, priceDrift: priceDrift / 100, corr: 0.3, seed: 11 }), [demandVol, pVol, priceDrift, baseCost.length]);
  const fwdPrice = 1 + fwdPremium / 100, rec = recovery / 100;
  const frontierH = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100].map(h => { const st = E.distStats(paths.map(pt => E.hedgedCost(baseCost, pt, h / 100, fwdPrice, rec)));
    return { h, ...st, score: st.mean + riskAversion * (st.cvar95 - st.mean) }; });
  const bestH = frontierH.reduce((a, b) => (b.score < a.score ? b : a));
  const fan = (h) => baseCost.map((_, m) => { const v = paths.map(pt => E.hedgedCost(baseCost.map((b, i) => (i === m ? b : 0)), pt, h / 100, fwdPrice, rec)).sort((a, b) => a - b);
    return { p10: v[Math.floor(0.1 * v.length)], p50: v[Math.floor(0.5 * v.length)], p90: v[Math.floor(0.9 * v.length)] }; });
  const fanU = fan(0), fanH = fan(hedge);

  // ── Risk: backtest rebalancing policies on real daily prices (reference workload) ──
  const odVol = sum(nextP.allocs.filter(a => a.tier === "ondemand"), a => a.gpus * TPx[a.chip].tps * util * 3600 * a.bandHours / (E.HOURS_PER_MONTH / 24));
  const bt = useMemo(() => {
    const vol = odVol > 0 ? odVol : 20e9;
    const ser = Object.fromEntries(MARKET.map(c => [c, DATA.prices.ondemand[c].map(([d, v]) => [d, v * LIST_SCALE[c]])]));
    const grid = E.costGrid(ser, Object.fromEntries(MARKET.map(c => [c, TPx[c].tps])), util);
    const baseline = E.cheapest(grid[0].costs);
    const pols = [
      ["Stay on the day-1 cheapest chip", E.rebalance(grid, vol, baseline, Infinity, fee)],
      [`Threshold rule (>${threshold}% cheaper)`, E.rebalance(grid, vol, baseline, threshold, fee)],
      [`Forecast rule (7-day trend, >${threshold}%)`, E.rebalanceForecast(grid, vol, baseline, threshold, fee)],
      ["Hindsight best (no switching cost)", E.oracle(grid, vol, baseline)],
    ].map(([name, rows]) => ({ name, rows, cost: sum(rows, r => r.daily), switches: rows.filter(r => r.switched).length }));
    return { vol, baseline, pols, days: grid.length };
  }, [odVol, util, threshold, fee]);

  const table = { width: "100%", borderCollapse: "collapse", fontSize: 14 };
  const zebra = i => (i % 2 ? "#fafbfc" : "transparent");
  const tabName = k => { const l = TABS.find(t => t.key === k).label.toLowerCase(); return l[0].toUpperCase() + l.slice(1); };
  const goTab = k => <button onClick={() => setTab(k)} style={{ background: "none", border: "none", padding: 0, color: ACC, fontWeight: 700, cursor: "pointer", fontSize: "inherit", fontFamily: "inherit" }}>{tabName(k)} →</button>;
  const Using = ({ items }) => (
    <div style={{ fontSize: 13, color: INK3, background: PANEL, border: `1px solid ${LINE}`, borderRadius: 6, padding: "8px 12px", marginBottom: 16, lineHeight: 1.6 }}>
      <b style={{ color: INK2 }}>Using:</b> {items.map((it, i) => <span key={i}>{i ? " · " : ""}{it[0]} <span style={{ color: INK4 }}>(</span>{goTab(it[1])}<span style={{ color: INK4 }}>)</span></span>)}
    </div>
  );
  const ChipCell = ({ chip, bold }) => <span style={{ fontWeight: bold ? 700 : 500, color: INK, whiteSpace: "nowrap" }}>{shortOf(chip)}</span>;
  const modeLabel = odOnly ? "on-demand only" : "contracts allowed";

  // ════════════════════════════════════════════════════════════════════════
  return (
    <div style={{ minHeight: "100vh", background: BG, color: INK, fontFamily: F }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;700;800&family=Public+Sans:wght@400;500;600;700&display=swap');
        *{box-sizing:border-box;margin:0;padding:0}
        body{background:#f6f7f9;font-variant-numeric:tabular-nums}
        input[type=range]{-webkit-appearance:none;background:#d7dde3;border-radius:3px;height:4px}
        input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:15px;height:15px;border-radius:50%;background:#1f5a85;cursor:pointer;border:2px solid #ffffff;box-shadow:0 1px 2px rgba(24,32,42,.25)}
        select:focus,input[type=number]:focus{border-color:#1f5a85!important;outline:none}
        button:focus-visible{outline:2px solid #1f5a85;outline-offset:1px}
        a{color:#1f5a85;text-decoration:none;font-weight:600} a:hover{text-decoration:underline}
        ::-webkit-scrollbar{width:6px;height:6px}
        ::-webkit-scrollbar-thumb{background:#c5ccd3;border-radius:3px}
      `}</style>

      {/* ── Tab bar ── */}
      <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 8, borderBottom: `1px solid ${LINE}`, background: "rgba(246,247,249,0.96)", padding: "10px 20px", position: "sticky", top: 0, zIndex: 50 }}>
        <span style={{ fontSize: 19, fontWeight: 800, color: INK, fontFamily: D, whiteSpace: "nowrap", marginRight: 14 }}>Inference Economics Simulator</span>
        {TABS.map((t, i) => {
          const on = tab === t.key;
          return (
            <button key={t.key} onClick={() => setTab(t.key)} style={{ textAlign: "left", background: on ? ACC : PANEL, border: `1px solid ${on ? ACC : "#b7cde0"}`, borderRadius: 6, boxShadow: on ? "0 2px 6px rgba(24,32,42,.18)" : "0 1px 2px rgba(24,32,42,.08)", padding: "6px 12px", cursor: "pointer", display: "flex", flexDirection: "column", gap: 1 }}>
              <span style={{ fontSize: 12, fontWeight: 700, letterSpacing: "0.06em", fontFamily: D, color: on ? "#ffffff" : INK }}>{i ? `${i}. ` : ""}{t.label}</span>
              <span style={{ fontSize: 11, color: on ? "rgba(255,255,255,.85)" : INK3 }}>{t.sub}</span>
            </button>
          );
        })}
        <span style={{ marginLeft: "auto", fontSize: 12, color: INK3 }}>Mode: <b style={{ color: odOnly ? ACC : GOLD }}>{modeLabel}</b></span>
      </div>

      <div style={{ maxWidth: 1180, margin: "0 auto", padding: "30px 20px 60px" }}>

        {/* ═══════════════════════════ INSTRUCTIONS ═══════════════════════════ */}
        {tab === "guide" && (<>
          <TabHeader title="Instructions" sub="how to read this dashboard"
            question={`We serve ${CFG.model.name} (${CFG.model.precision}) on a mix of rented GPUs and ASICs. Capacity is scarce: given what we hold, what customers will need, and what vendors can actually sell us, which fleet should we run each month?`} />
          <div style={{ fontSize: 15, color: INK2, lineHeight: 1.6, marginBottom: 20 }}>
            Start with <b style={{ color: INK }}>what customers need</b> (tab 1) and <b style={{ color: INK }}>what we hold</b> (tab 2). Tab 3 turns them into unit economics by speed tier and a month-by-month plan for the best fleet. Tab 4 asks where the next dollar of margin comes from: <b style={{ color: INK }}>compiling models for hardware we can already reach, or buying more</b>. Tab 5 stresses the plan against different workloads and GPU-hour prices. Every tab reads top to bottom: <b style={{ color: INK }}>result, panels, the inputs that tab owns, then a step-by-step derivation</b>. Each input lives on exactly one tab; the others show a "Using" line linking back.
          </div>
          <Callout tone="info"><b>Procurement mode: {modeLabel}.</b> {odOnly ? "By default we rent everything on demand at each provider's published hourly price — no reserved or long-term contracts, so any GPU can be released next month." : "Contracts are allowed: the fleet's reserved/leased lines are paid until they end, and the optimizer may also buy 1-year reserved capacity."} Switch it on the {goTab("fleet")} tab.</Callout>

          {[
            ["workload", "Forecast the workload", "How many tokens must we serve, when during the week, on which models and at which speed tiers?", "A demand forecast (history, typical week, load-duration curve) built from layered inputs: customer profiles → regions → LLMs → workload specs.", "Volume, growth, tier mix and weekly pattern per profile; region shares; LLMs with input, cached and output tokens and burst."],
            ["fleet", "Inventory the fleet", "What do we hold today, where, at what price, and how many tokens a day can it serve?", "Our rented positions across GPUs and ASICs, with composition, specs and per-chip $-efficiency.", "Procurement mode, quantities, contract terms, utilization."],
            ["plan", "Price the tiers, plan the fleet", "What does each chip earn at each speed tier — and which capacity should serve each customer each month?", "The throughput-vs-speed frontier, then a region-aware merit-order fill of every profile × region × LLM × tier from our fleet and the market — shown as a flow from workloads to the accelerators serving them — and the resulting monthly P&L.", "Price card, budget, vendor cap, prepayment, safe-commit, month to inspect."],
            ["grow", "Compile or buy", "Is the next dollar of margin in compiling models onto hardware we can already reach, or in renting more accelerators?", "For each model × chip pair not yet compiled, the kernel efficiency it must reach to pay back or beat buying; for each chip, the margin from more capacity and the most it is worth per hour. Plus the supply curve, compile matrix, vendor offers and prefill/decode split.", "Compiled pairs, compile cost, payback target, vendor segments, availability, tightness."],
            ["risk", "Stress the workload", "If customers' workloads change, what happens to margin and to the fleet we need?", "Preset workload scenarios, a sensitivity tornado and a build-your-own scenario, each re-planning the year; then GPU-price risk: Monte Carlo, futures hedging and a switching backtest.", "Custom scenario, volatility, hedging, switching rule."],
          ].map(([k, title, q, desc, inputs], i, arr) => (
            <div key={k}>
              <div style={{ background: PANEL, border: `1px solid ${LINE}`, borderLeft: `4px solid ${ACC}`, borderRadius: 6, padding: "14px 18px", display: "flex", gap: 18 }}>
                <div style={{ fontFamily: D, fontWeight: 800, fontSize: 22, color: ACC, minWidth: 34 }}>{String(i + 1).padStart(2, "0")}</div>
                <div style={{ flex: 1 }}>
                  <div style={{ display: "flex", alignItems: "baseline", gap: 10, flexWrap: "wrap" }}>
                    <span style={{ fontFamily: D, fontWeight: 700, fontSize: 17, color: INK }}>{title}</span>
                    <button onClick={() => setTab(k)} style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.08em", color: ACC, background: "#e3edf6", border: "1px solid #b7cde0", borderRadius: 3, padding: "1px 7px", cursor: "pointer" }}>TAB {i + 1}: {TABS.find(t => t.key === k).label} →</button>
                  </div>
                  <div style={{ fontSize: 14, fontStyle: "italic", color: ACC, margin: "4px 0" }}>"{q}"</div>
                  <div style={{ fontSize: 14, color: INK2, lineHeight: 1.6 }}>{desc}</div>
                  <div style={{ fontSize: 13, color: INK3, marginTop: 4 }}><b>Inputs on this tab:</b> {inputs}</div>
                </div>
              </div>
              {i < arr.length - 1 && <div style={{ textAlign: "center", color: INK4, fontSize: 14, lineHeight: "22px" }}>▼</div>}
            </div>
          ))}

          <SectionLabel>Where the numbers come from</SectionLabel>
          <Grid min={340}>
            <Panel title="Market data">
              <div style={{ display: "grid", gap: 6, fontSize: 14, color: INK2, lineHeight: 1.55 }}>
                <div><b style={{ color: INK }}>GPU-hour rates:</b> <a href="https://data.ornn.com/markets" target="_blank" rel="noreferrer">Ornn OCPI ↗</a> and <a href="https://www.silicondata.com/products/silicon-index" target="_blank" rel="noreferrer">Silicon Data ↗</a> (transacted on-demand), <a href="https://www.computedesk.com/indexes-overview" target="_blank" rel="noreferrer">Compute Desk ↗</a> (1-year reserved), cross-checked with <a href="https://gpu-index.semianalysis.com/" target="_blank" rel="noreferrer">SemiAnalysis ↗</a>. Rate check below.</div>
                <div><b style={{ color: INK }}>Vendor price spreads:</b> 13 providers' public list prices (<a href="https://github.com/ewyluda/gpu-price-index" target="_blank" rel="noreferrer">gpu-price-index ↗</a>), scaled to the transacted rates above.</div>
                <div><b style={{ color: INK }}>Throughput:</b> <a href={DATA.throughput.find(r => r.chip === "H100_SXM")?.source_url} target="_blank" rel="noreferrer">NVIDIA TensorRT-LLM benchmarks ↗</a>; other chips and models from a roofline model calibrated to them.</div>
              </div>
            </Panel>
            <Panel title="Illustrative inputs">
              <div style={{ fontSize: 14, color: INK2, lineHeight: 1.6 }}>
                The fleet, customer profiles and how much each vendor can supply are made-up but realistic examples, so the framework runs end to end. Replace them with real figures on the Workload, Fleet and Compile or buy tabs. Colors: <span style={{ color: GOOD, fontWeight: 700 }}>green</span> good · <span style={{ color: NEG, fontWeight: 700 }}>red</span> bad · <span style={{ color: GOLD, fontWeight: 700 }}>gold</span> caution.
              </div>
            </Panel>
          </Grid>
          <Panel title="Rate check — $/GPU-hr across the main price references (early Dec 2026)" style={{ marginTop: 16 }} note="On-demand references are transacted prices from neoclouds; list prices (and hyperscalers) run higher. The dashboard uses the 'Rate used' column for our positions and to scale vendor list prices.">
            <table style={table}>
              <thead><tr><th style={th("left")}>Chip</th><th style={th()}>Ornn OCPI</th><th style={th()}>Silicon Data</th><th style={th()}>Compute Desk 1-yr</th><th style={th()}>SemiAnalysis</th><th style={th()}>Raw list median</th><th style={th()}>Rate used</th></tr></thead>
              <tbody>{MARKET.map((c, i) => { const r = REF_RATES[c] || {}, raw = median(RAW_OFFERS.filter(o => o.chip === c && o.segment === "neocloud").map(o => o.listPrice));
                return (<tr key={c} style={{ background: zebra(i) }}>
                  <td style={td()}><ChipCell chip={c} bold /></td>
                  <td style={td({ textAlign: "right" })}>{r.ornn ? fmtHr(r.ornn) : "—"}</td>
                  <td style={td({ textAlign: "right" })}>{r.silicon ? fmtHr(r.silicon) : "—"}</td>
                  <td style={td({ textAlign: "right" })}>{r.computeDesk1y ? fmtHr(r.computeDesk1y) : "—"}</td>
                  <td style={td({ textAlign: "right", color: INK2 })}>{r.semianalysis || "—"}</td>
                  <td style={td({ textAlign: "right", color: INK3 })}>{raw ? fmtHr(raw) : "—"}</td>
                  <td style={td({ textAlign: "right", fontWeight: 700 })}>{r.od ? fmtHr(r.od) : <span style={{ color: INK3 }}>list</span>}</td>
                </tr>); })}</tbody>
            </table>
          </Panel>
        </>)}

        {/* ═══════════════════════════ 1. WORKLOAD ═══════════════════════════ */}
        {tab === "workload" && (<>
          <TabHeader title="Workload" sub="what we must serve" question="How many tokens do our customers need, when during the week, and on which models?" />

          <SectionLabel right={<div style={{ display: "flex", gap: 6 }}>{Object.entries(SCENARIOS).map(([k, [l]]) => <Pill key={k} active={scen === k} onClick={() => setScen(k)}>{l}</Pill>)}</div>}>Demand forecast</SectionLabel>
          <Panel letter="A" title="Daily output tokens by profile" note={`Monthly averages: 12 months of history, then the ${SCENARIOS[scen][0].toLowerCase()} forecast (switch above — low halves every profile's growth, high adds 50%). The plan also uses the low case to decide what's safe to commit to.`}>
            <StackedArea months={months} keys={profiles.map(p => p.key)} labels={profiles.map(p => p.label)} colors={PROFILE_COLOR} />
          </Panel>

          <Panel letter="B" title={`Typical week by hour — ${monthLabel(weekM.m)}`} style={{ marginTop: 16 }}
            note="Demand rate each hour in US Eastern, shown as tokens/day at that rate. Profiles peak at different times, and EU and APAC traffic peaks hours earlier in Eastern time, so the combined peak is lower than the peaks added up.">
            <div style={{ maxWidth: 380, marginBottom: 6 }}><SliderField label="Month shown" value={weekMonth} onChange={setWeekMonth} min={0} max={FC} step={1} fmtFn={m => monthLabel(m)} /></div>
            <WeekArea series={weekH} labels={profiles.map(p => p.label)} colors={PROFILE_COLOR} />
          </Panel>

          <Panel letter="C" title="Load-duration curve" style={{ marginTop: 16 }} note="The week's 168 hourly demand levels, highest first. The plan cuts each workload's curve into bands: the bottom band runs all week, upper bands only for the hours shown, so peak capacity is rented only while it's needed.">
            <LoadDuration rates={weekTotal} bands={E.ldcBands(weekTotal)} />
          </Panel>

          <SectionLabel right={<Pill onClick={() => setProfiles(SAMPLE_PROFILES)}>Reset to sample</Pill>}>Inputs</SectionLabel>
          <Panel title="Customer profiles → regions → LLMs → workload specs" note="Click a profile to open it: one row for the profile's tiers and weekly pattern, then one row per region × LLM with its workload specs. Shares are rescaled to 100% if they don't add up. All values are illustrative.">
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Profile</th><th style={th("left")}>Regions · LLMs</th><th style={th()}>Customers</th><th style={th()}>M tok/cust/day</th><th style={th()}>Growth/mo</th><th style={th()}>Today/day</th><th style={th()}>Share</th><th style={th()}>In 12 months</th></tr></thead>
                <tbody>{profiles.map((p, i) => {
                  const open = openProf === p.key, rTot = sum(p.regions, r => r.share) || 1, tierTot = TIERS3.reduce((a, t) => a + (p.tiers?.[t] ?? 0), 0);
                  const toggle = () => setOpenProf(open ? null : p.key);
                  return [
                    <tr key={p.key} style={{ background: open ? "#e3edf6" : zebra(i) }}>
                      <td style={td({ cursor: "pointer" })} onClick={toggle}><span style={{ display: "inline-block", width: 14, color: ACC, fontWeight: 700 }}>{open ? "▾" : "▸"}</span><span style={{ display: "inline-block", width: 9, height: 9, borderRadius: 2, background: PROFILE_COLOR[i], marginRight: 7 }} /><b>{p.label}</b></td>
                      <td style={td({ color: INK2, fontSize: 13, cursor: "pointer" })} onClick={toggle}>{p.regions.map(r => `${r.region} ${Math.round(r.share / rTot * 100)}%`).join(" · ")}<div style={{ fontSize: 12, color: INK3 }}>{[...new Set(p.regions.flatMap(r => r.workloads.map(w => modelShort(w.model))))].join(", ")}</div></td>
                      <td style={td({ textAlign: "right" })}><NumIn value={p.customers} onChange={v => setProf(i, "customers", v)} width={66} /></td>
                      <td style={td({ textAlign: "right" })}><NumIn value={p.perCustomerM} onChange={v => setProf(i, "perCustomerM", v)} width={72} /></td>
                      <td style={td({ textAlign: "right" })}><NumIn value={p.growthPct} step={0.5} onChange={v => setProf(i, "growthPct", v)} width={52} />%</td>
                      <td style={td({ textAlign: "right", fontWeight: 600 })}>{fmtTok(now.by[p.key])}</td>
                      <td style={td({ textAlign: "right", color: INK2 })}>{(now.by[p.key] / now.avg * 100).toFixed(0)}%</td>
                      <td style={td({ textAlign: "right" })}>{fmtTok(end.by[p.key])}</td>
                    </tr>,
                    open && <tr key={p.key + "-x"}><td colSpan={8} style={{ padding: "10px 14px 14px 30px", background: "#f7f9fb", borderBottom: `1px solid ${LINE}` }}>
                      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px 22px", fontSize: 13, color: INK2, marginBottom: 10 }}>
                        <span style={inLbl}>Profile</span>
                        <span>Tiers {TIERS3.map(t => <span key={t} style={{ marginLeft: 6 }}>{TIER_NAME[t][0]} <NumIn value={p.tiers?.[t] ?? 0} step={5} onChange={v => setProf(i, "tiers", { ...p.tiers, [t]: Math.max(0, v) })} width={52} /></span>)} %{tierTot !== 100 && <b style={{ color: NEG }}> (= {tierTot}%)</b>}</span>
                        <span title="Local hour when this profile's demand peaks on a weekday.">Peak <NumIn value={p.peakHour} onChange={v => setProf(i, "peakHour", Math.min(23, Math.max(0, v)))} width={48} />:00 local</span>
                        <span title="How wide the daily peak is: hours either side of the peak hour before demand falls off sharply (a bell curve's width). Small = a sharp spike, large = a broad plateau.">Spread <NumIn value={p.spread} step={0.5} onChange={v => setProf(i, "spread", Math.max(0.5, v))} width={50} /> h</span>
                        <span title="The lowest demand ever gets overnight, as a % of the weekday peak. 10% = almost nothing at night; 50% = half of peak runs around the clock.">Night floor <NumIn value={p.floorPct} step={5} onChange={v => setProf(i, "floorPct", Math.min(100, v))} width={50} />%</span>
                        <span title="Weekend demand as a % of the same hour on a weekday. 25% = mostly a weekday business; over 100% = busier on weekends.">Weekend <NumIn value={p.weekendPct} step={5} onChange={v => setProf(i, "weekendPct", v)} width={56} />%</span>
                      </div>
                      <table style={{ ...table, fontSize: 13, background: PANEL, border: `1px solid ${LINE}` }}>
                        <thead><tr><th style={th("left")}>Region</th><th style={th()}>% of profile</th><th style={th("left")}>LLM</th><th style={th()}>% of region</th><th style={th()}>Input tok</th><th style={th()}>Cached</th><th style={th()}>Output tok</th><th style={th()}>Burst</th><th style={th()} /></tr></thead>
                        <tbody>{p.regions.flatMap((r, ri) => { const wTot = sum(r.workloads, w => w.share) || 1, last = ri === p.regions.length - 1;
                          return r.workloads.map((w, wi) => { const uk = `${p.key}.${ri}.${wi}`;
                            const edge = wi === r.workloads.length - 1 && !last ? { borderBottom: `2px solid ${LINE}` } : {};
                            return (<tr key={uk}>
                              {wi === 0 && <td rowSpan={r.workloads.length} style={td({ verticalAlign: "top", borderBottom: last ? undefined : `2px solid ${LINE}`, whiteSpace: "nowrap" })}>
                                <select value={r.region} onChange={e => editRegion(i, ri, x => ({ ...x, region: e.target.value }))} style={selStyle}>{REGIONS.map(g => <option key={g}>{g}</option>)}</select>
                                <div style={{ marginTop: 4 }}><button onClick={() => editRegion(i, ri, x => ({ ...x, workloads: [...x.workloads, { ...x.workloads[x.workloads.length - 1], share: 20 }] }))} style={linkBtn}>+ LLM</button>{p.regions.length > 1 && <button onClick={() => editProf(i, x => ({ ...x, regions: x.regions.filter((_, k) => k !== ri) }))} style={linkBtn}>remove</button>}</div>
                              </td>}
                              {wi === 0 && <td rowSpan={r.workloads.length} style={td({ textAlign: "right", verticalAlign: "top", borderBottom: last ? undefined : `2px solid ${LINE}` })}><NumIn value={r.share} step={5} onChange={v => editRegion(i, ri, x => ({ ...x, share: Math.max(0, v) }))} width={58} /></td>}
                              <td style={td(edge)}><select value={w.model} onChange={e => editWl(i, ri, wi, "model", e.target.value)} style={selStyle}>{Object.entries(MODELS).map(([k, m]) => <option key={k} value={k}>{m.label}</option>)}</select></td>
                              <td style={td({ textAlign: "right", ...edge })}><NumIn value={w.share} step={5} onChange={v => editWl(i, ri, wi, "share", Math.max(0, v))} width={58} /></td>
                              <td style={td({ textAlign: "right", ...edge })}><NumIn value={w.isl} step={500} onChange={v => editWl(i, ri, wi, "isl", Math.max(100, v))} width={72} /></td>
                              <td style={td({ textAlign: "right", ...edge })}><NumIn value={Math.round((w.cacheHit ?? 0) * 100)} step={5} onChange={v => editWl(i, ri, wi, "cacheHit", Math.min(95, Math.max(0, v)) / 100)} width={50} />%</td>
                              <td style={td({ textAlign: "right", ...edge })}><NumIn value={w.osl} step={100} onChange={v => editWl(i, ri, wi, "osl", Math.max(50, v))} width={66} /></td>
                              <td style={td({ textAlign: "right", ...edge })}><NumIn value={w.burst ?? 1} step={0.05} onChange={v => editWl(i, ri, wi, "burst", Math.max(1, v))} width={48} />×</td>
                              <td style={td(edge)}>{r.workloads.length > 1 && <button onClick={() => editRegion(i, ri, x => ({ ...x, workloads: x.workloads.filter((_, k) => k !== wi) }))} style={linkBtn} title="Remove this LLM">✕</button>}</td>
                            </tr>); }); })}</tbody>
                      </table>
                      <button onClick={() => editProf(i, x => ({ ...x, regions: [...x.regions, { region: REGIONS.find(g => !x.regions.some(q => q.region === g)) || "US", share: 20, workloads: [{ ...x.regions[0].workloads[0], share: 100 }] }] }))} style={{ ...xBtn, marginTop: 8 }}>+ add region</button>
                    </td></tr>,
                  ];
                })}</tbody>
                <tfoot><tr><td style={td({ fontWeight: 700 })}>Total</td><td colSpan={4} style={td()} /><td style={td({ textAlign: "right", fontWeight: 700 })}>{fmtTok(now.avg)}</td><td style={td({ textAlign: "right" })}>100%</td><td style={td({ textAlign: "right", fontWeight: 700 })}>{fmtTok(end.avg)}</td></tr></tfoot>
              </table>
            </div>
          </Panel>
          <div style={{ fontSize: 13, color: INK3, marginTop: 10, lineHeight: 1.55 }}><b style={{ color: INK2 }}>Specs:</b> input and output tokens are per request; cached input is the share of the prompt served from the prompt cache (skips prompt compute, billed at the cached price); burst is capacity headroom for spikes within an hour (1.2× = provision 20% above the hourly average). Which chips can run each model is on the {goTab("fleet")} tab.<br /><b style={{ color: INK2 }}>Weekly pattern:</b> demand peaks at the peak hour (local time) on weekdays; spread is how many hours the peak lasts either side before falling off (small = a sharp spike, large = a broad plateau); night floor is the lowest demand gets overnight, as a % of the peak; weekend is weekend demand as a % of the same hour on a weekday. Hover any of them for details.</div>
        </>)}

        {/* ═══════════════════════════ 2. FLEET ═══════════════════════════ */}
        {tab === "fleet" && (<>
          <TabHeader title="Fleet" sub="what we already have"
            question="Which accelerators do we hold, from whom, at what price — and how many tokens a day can they serve?" />

          <SectionLabel>Supply book</SectionLabel>
          <KpiRow>
            <Metric label="Accelerators" value={fleetTot.qty.toLocaleString()} sub={`${fleet.length} positions · ${new Set(fleet.map(r => r.provider)).size} providers · ${new Set(fleet.map(r => r.chip)).size} chip types`} />
            <Metric label="Capacity" value={`${fmtTok(fleetTot.capDay)}/day`} sub={`output tokens at ${utilPct}% utilization`} />
            <Metric label="Monthly cost" value={fmtUSD(fleetTot.costMo)} sub={odOnly ? "at on-demand rates" : "contracted rates"} />
            <Metric label="Blended cost" value={fmtPerM(fleetTot.perM)} sub="per 1M output tokens if fully used" />
            {odOnly
              ? <Metric label="Lock-in" value="None" accent={GOOD} sub="every position releasable monthly" />
              : <Metric label="Committed remaining" value={fmtUSD(fleetTot.committed)} accent={GOLD} sub={`weighted remaining term ${wtdTerm.toFixed(1)} mo`} />}
            <Metric label="Headroom vs peak today" value={fmtPct((fleetTot.capDay / peakRefNow - 1) * 100, 0)} accent={fleetTot.capDay >= peakRefNow ? GOOD : NEG} sub={`peak hour ${fmtTok(peakRefNow)}/day rate (ref. equivalent)`} />
          </KpiRow>

          <Panel letter="A" title={`Fleet composition — share of ${basis === "capacity" ? "token capacity" : "accelerators"}`} note="Hover a bar for the underlying amount. Switch between capacity and accelerator counts in the inputs below.">
            <Composition cols={[
              ["By provider", shares(fleetRows, r => r.provider, weight)],
              ["By chip", shares(fleetRows, r => shortOf(r.chip), weight)],
              ["By region", shares(fleetRows, r => r.region, weight)],
              ["By contract", shares(fleetRows, r => (odOnly ? "On-demand" : r.contract), weight)],
            ]} />
          </Panel>

          <Panel letter="B" title="Positions by accelerator → region → provider" style={{ marginTop: 16 }}
            note={<>Click an accelerator for its specs and regions, and a region for its providers; quantities are edited on the provider rows. {odOnly ? "On-demand rate = the market reference rate for that chip (Ornn and Silicon Data average; hyperscaler ASICs at list price). Switch to contract mode to edit contract rates and end dates." : "Contract mode: edit the contracted $/hr and months until each contract ends. Ended contracts drop out of capacity and cost."} tok/s is on the reference workload ({CFG.model.name}, {CFG.model.input_len}/{CFG.model.output_len}).</>}>
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Accelerator · region · provider</th><th style={th()}>Qty</th><th style={th()}>$/hr each</th><th style={th("left")}>Terms</th><th style={th()}>tok/s each</th><th style={th()}>Capacity/day</th><th style={th()}>$/1M</th></tr></thead>
                <tbody>{(() => {
                  const agg = rs => { const qty = sum(rs, r => r.qty), capDay = sum(rs, r => r.capDay), costMo = sum(rs, r => r.costMo);
                    return { qty, capDay, costMo, rate: qty ? sum(rs, r => r.qty * r.rate) / qty : null, perM: capDay ? costMo / (capDay * E.HOURS_PER_MONTH / 24) * 1e6 : null, terms: odOnly ? "On-demand, monthly" : [...new Set(rs.map(r => r.contract))].join(", ") }; };
                  const caret = open => <span style={{ display: "inline-block", width: 14, color: ACC, fontWeight: 700 }}>{open ? "▾" : "▸"}</span>;
                  const plural = (n, w) => `${n} ${w}${n > 1 ? "s" : ""}`;
                  const nums = (a, tps, bold) => <>
                    <td style={td({ textAlign: "right" })}>{fmtHr(a.rate)}</td>
                    <td style={td({ fontSize: 13, color: INK2 })}>{a.terms}</td>
                    <td style={td({ textAlign: "right" })}>{Math.round(tps).toLocaleString()}</td>
                    <td style={td({ textAlign: "right", fontWeight: bold ? 600 : 400 })}>{fmtTok(a.capDay)}</td>
                    <td style={td({ textAlign: "right" })}>{fmtPerM(a.perM)}</td></>;
                  const rowsIx = fleetRows.map((r, i) => ({ ...r, i }));
                  return [...new Set(fleet.map(r => r.chip))].flatMap((chip, ci) => {
                    const cr = rowsIx.filter(r => r.chip === chip), a = agg(cr), s = CATALOG[chip], open = !!openChip[chip], t = TPx[chip];
                    const regs = [...new Set(cr.map(r => r.region))];
                    const out = [
                      <tr key={chip} style={{ background: open ? "#e3edf6" : zebra(ci), cursor: "pointer" }} onClick={() => setOpenChip(o => ({ ...o, [chip]: !o[chip] }))}>
                        <td style={td()}>{caret(open)}<ChipCell chip={chip} bold /><span style={{ fontSize: 12, color: INK3, marginLeft: 8 }}>{plural(regs.length, "region")} · {plural(new Set(cr.map(r => r.provider)).size, "provider")}</span></td>
                        <td style={td({ textAlign: "right", fontWeight: 600 })}>{a.qty.toLocaleString()}</td>
                        {nums(a, t.tps, true)}
                      </tr>];
                    if (!open) return out;
                    out.push(<tr key={chip + "-spec"}><td colSpan={7} style={{ padding: "6px 14px 8px 32px", background: "#f7f9fb", fontSize: 13, color: INK2, borderBottom: `1px solid ${LINE}` }}>
                      <b style={{ color: INK }}>{s.label}</b> · {s.kind} · {s.memory_gb} GB memory · {s.mem_bw_tbs} TB/s · {s.eight_bit_tflops.toLocaleString()} 8-bit TFLOPS · TP {t.tpr} on the reference workload
                      <div style={{ marginTop: 3 }}>Market on-demand {fmtHr(odRateOf(cr[0]))}/hr · we pay {fmtHr(a.rate)}/hr on average · {fmtUSD(a.costMo)}/month for {a.qty.toLocaleString()} accelerators{s.note ? <> · {s.note}</> : null}</div>
                    </td></tr>);
                    for (const g of regs) {
                      const rr = cr.filter(r => r.region === g), rk = chip + "|" + g, rOpen = !regClosed[rk], ra = agg(rr);
                      out.push(<tr key={rk} style={{ background: "#fbfcfd", cursor: "pointer" }} onClick={() => setRegClosed(o => ({ ...o, [rk]: !o[rk] }))}>
                        <td style={td({ paddingLeft: 32 })}>{caret(rOpen)}{g}</td>
                        <td style={td({ textAlign: "right" })}>{ra.qty.toLocaleString()}</td>
                        {nums(ra, t.tps)}
                      </tr>);
                      if (rOpen) for (const r of rr) out.push(
                        <tr key={r.id} style={{ background: "#fbfcfd" }}>
                          <td style={td({ paddingLeft: 60, color: INK2 })}>{r.provider}</td>
                          <td style={td({ textAlign: "right" })}><NumIn value={r.qty} step={8} onChange={v => setRow(r.i, "qty", v)} /></td>
                          <td style={td({ textAlign: "right" })}>{odOnly ? fmtHr(r.rate) : <NumIn value={r.costHr} step={0.05} width={70} onChange={v => setRow(r.i, "costHr", v)} />}</td>
                          <td style={td({ fontSize: 13, color: INK2 })}>{odOnly ? "On-demand, monthly" : <>{r.contract}{r.endsMonth != null && <div style={{ fontSize: 12, color: INK3, marginTop: 2 }}>ends in <NumIn value={r.endsMonth} width={50} onChange={v => setRow(r.i, "endsMonth", v)} /> mo ({monthLabel(r.endsMonth)})</div>}</>}</td>
                          <td style={td({ textAlign: "right" })}>{Math.round(r.tps).toLocaleString()}</td>
                          <td style={td({ textAlign: "right" })}>{fmtTok(r.capDay)}</td>
                          <td style={td({ textAlign: "right" })}>{fmtPerM(r.perM)}</td>
                        </tr>);
                    }
                    return out;
                  });
                })()}</tbody>
                <tfoot><tr><td style={td({ fontWeight: 700 })}>Total</td><td style={td({ textAlign: "right", fontWeight: 700 })}>{fleetTot.qty.toLocaleString()}</td><td colSpan={3} style={td()} /><td style={td({ textAlign: "right", fontWeight: 700 })}>{fmtTok(fleetTot.capDay)}</td><td style={td({ textAlign: "right", fontWeight: 700 })}>{fmtPerM(fleetTot.perM)}</td></tr></tfoot>
              </table>
            </div>
          </Panel>

          <SectionLabel>Reference guide</SectionLabel>
          <Panel letter="C" title="Per-chip $-efficiency vs H100 = 1.00×" note="Value per dollar at the rate we pay. Tokens/$ is what matters for this workload; FLOPs/$ and bandwidth/$ show whether a chip's edge comes from compute or memory.">
            <table style={table}>
              <thead><tr><th style={th("left")}>Chip</th><th style={th()}>Avg $/hr</th><th style={th()}>Tokens/$</th><th style={th()}>FLOPs/$</th><th style={th()}>Bandwidth/$</th></tr></thead>
              <tbody>{effRows.map((r, i) => (
                <tr key={r.chip} style={{ background: zebra(i) }}>
                  <td style={td()}><ChipCell chip={r.chip} bold /></td>
                  <td style={td({ textAlign: "right" })}>{fmtHr(r.rate)}</td>
                  <td style={td({ textAlign: "right", fontWeight: 700, color: r.tok >= 1.05 ? GOOD : r.tok < 0.95 ? NEG : INK })}>{r.tok.toFixed(2)}×</td>
                  <td style={td({ textAlign: "right", color: INK2 })}>{r.flops.toFixed(2)}×</td>
                  <td style={td({ textAlign: "right", color: INK2 })}>{r.bw.toFixed(2)}×</td>
                </tr>))}</tbody>
            </table>
          </Panel>

          <Panel letter="D" title="Which chips can serve which model — output tokens/sec per accelerator" style={{ marginTop: 16 }}
            note={<>Max throughput for each model customers run, at the request shape of its largest workload (in/out tokens shown; set on the {goTab("workload")} tab). — = doesn't fit on an 8-accelerator node (DeepSeek-V3 needs ~671 GB just for weights) or isn't compiled for that chip yet ({goTab("grow")}). TP = accelerators per replica.</>}>
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Chip</th>{usedModels.map(m => { const u = repUnit(m); return <th key={m} style={th()}>{modelShort(m)}<div style={{ fontWeight: 400, textTransform: "none", letterSpacing: 0 }}>{u.isl}/{u.osl}</div></th>; })}</tr></thead>
                <tbody>{ALL.map((c, i) => (
                  <tr key={c} style={{ background: zebra(i) }}>
                    <td style={td()}><ChipCell chip={c} bold /> <span style={{ color: INK3, fontSize: 12 }}>{CATALOG[c].memory_gb} GB</span></td>
                    {usedModels.map(m => { const t = TPC[repUnit(m).key][c];
                      return <td key={m} style={td({ textAlign: "right" })}>{t ? <>{Math.round(t.tps).toLocaleString()}<span style={{ fontSize: 11, color: INK3 }}> TP{t.tpr}</span></> : <span style={{ color: INK4 }}>—</span>}</td>; })}
                  </tr>))}</tbody>
              </table>
            </div>
          </Panel>

          <SectionLabel>Inputs</SectionLabel>
          <InputGroup title="Fleet">
            <InputCard><Field label="Procurement mode"><div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}><Pill active={odOnly} onClick={() => setOdOnly(true)}>On-demand only</Pill><Pill active={!odOnly} onClick={() => setOdOnly(false)}>Allow contracts</Pill></div><Hint>On-demand only (default): no reserved or long-term commitments anywhere in the model.</Hint></Field></InputCard>
            <InputCard><SliderField label="Target utilization" value={utilPct} onChange={setUtilPct} min={40} max={100} step={5} fmtFn={v => v + "%"} hint="Share of each accelerator-hour producing tokens. Benchmarks are at 100%; real fleets keep latency headroom." /></InputCard>
            <InputCard><Field label="Composition basis"><div style={{ display: "flex", gap: 6 }}><Pill active={basis === "capacity"} onClick={() => setBasis("capacity")}>Token capacity</Pill><Pill active={basis === "count"} onClick={() => setBasis("count")}>Accelerators</Pill></div><Hint>What panel A's shares are measured in.</Hint></Field></InputCard>
            <InputCard><Field label="Positions"><Pill onClick={() => setFleet(SAMPLE_FLEET)}>Reset table to sample</Pill><Hint>Quantities (and contract terms in contract mode) are edited in table B. Positions are illustrative.</Hint></Field></InputCard>
          </InputGroup>

          <Derivation steps={[
            ["What limits a chip's speed", <>Generating one token for a batch of B requests needs the weights read once (MoE: only the active experts, up to all of them) plus every request's KV cache, and the matrix maths. Generation runs at the slower of the two; reading the prompt (prefill) is extra work on top:<Eq>generation rate = min( bandwidth ÷ (weights read ÷ B + KV per request),  8-bit FLOPS ÷ 2 × active params )</Eq><Eq>tok/s per replica = 1 ÷ ( 1 ÷ generation rate + prompt FLOPs per output token ÷ 8-bit FLOPS )</Eq>Reference workload ({CFG.model.name}, {CFG.model.input_len}/{CFG.model.output_len}): weights {SHAPE.weightsGB.toFixed(1)} GB, KV cache {(SHAPE.kvAvgGB * 1000).toFixed(0)} MB per request on average.</>],
            ["How big a batch fits", <><Eq>B = (memory × TP × 90% − weights) ÷ KV per request at full length   (capped at 512)</Eq>TP is the smallest of 1/2/4/8 accelerators that fits at least 64 concurrent requests (256 for MoE, which needs big batches). If a model doesn't fit even at TP 8, that chip can't serve it.</>],
            ["Calibrating to reality", <>The raw roofline is multiplied by an efficiency factor: η = {ETA.toFixed(3)} for dense models (set so H100 + Llama 3.3 70B matches its published figure) and η = {ETA_MOE.toFixed(3)} for MoE models (set on H200 + GPT-OSS 120B). Every other published figure is an out-of-sample check:
              <table style={{ ...table, marginTop: 8, fontSize: 13 }}><thead><tr><th style={th("left")}>Chip</th><th style={th("left")}>Model</th><th style={th()}>In/out</th><th style={th()}>Published</th><th style={th()}>Estimate</th><th style={th()}>Error</th></tr></thead>
                <tbody>{VALIDATION.map((v, i) => <tr key={i}><td style={td()}>{shortOf(v.chip)}</td><td style={td()}>{v.model}</td><td style={td({ textAlign: "right" })}>{v.shape}</td><td style={td({ textAlign: "right" })}>{Math.round(v.pub).toLocaleString()}</td><td style={td({ textAlign: "right" })}>{Math.round(v.est).toLocaleString()}</td><td style={td({ textAlign: "right", fontWeight: 600, color: v.calib ? INK3 : Math.abs(v.est / v.pub - 1) < 0.1 ? GOOD : GOLD })}>{v.calib ? "calibration" : fmtPct((v.est / v.pub - 1) * 100)}</td></tr>)}</tbody></table>
              <div style={{ marginTop: 6 }}>Standard 1,000/1,000 shapes land within ~6%. Long inputs on MoE models are overestimated (+18–42%) and small dense models underestimated (−17%), so treat those estimates with extra caution.</div></>],
            ["Capacity, cost and efficiency", <><Eq>capacity/day = qty × tok/s × utilization × 86,400        $/1M = $/hr ÷ (tok/s × utilization × 3,600 ÷ 10⁶)</Eq><Eq>tokens/$ vs H100 = (tok/s ÷ $/hr) ÷ (H100 tok/s ÷ H100 $/hr)</Eq>{odOnly ? "On-demand positions are paid only while held, so the optimizer may release them." : "Contracted positions are paid every hour until they end, so the optimizer always uses them first."}</>],
          ]} />
        </>)}

        {/* ═══════════════════════════ 3. ECONOMICS & PLAN ═══════════════════════════ */}
        {tab === "plan" && (<>
          <TabHeader title="Economics & plan" sub="margin by speed tier, and the best fleet to run"
            question="What does each chip earn at each speed tier we sell — and given that, which capacity should serve each customer each month, within supply and budget?" />
          <Using items={[[`${profiles.length} profiles, ${fmtTok(now.avg)}/day, ${SCENARIOS[scen][0].toLowerCase()}`, "workload"], [`${fleetTot.qty.toLocaleString()} accelerators, ${modeLabel}, ${utilPct}% util`, "fleet"], [`compiled pairs and ${mktTot.providers} vendors' supply`, "grow"]]} />

          <SectionLabel>Unit economics — what each chip earns at each tier</SectionLabel>
          <Panel letter="A" title={`Throughput vs speed per user — ${ep.label} (${ep.isl.toLocaleString()} in / ${ep.osl} out)`}
            note="Each dot is one configuration (parallel width × batch size); hover for details. Moving left = bigger batches: more tokens per accelerator, slower for each user. A chip can serve a tier only to the right of the tier's line. Top 7 chips by max throughput shown; pick the workload in the inputs.">
            <FrontierChart series={frontierSeries} tiers={TIERS3.map(t => ({ x: card[t].speed, label: TIER_NAME[t], color: TIER_COLOR[t] }))} />
          </Panel>

          <SectionLabel right={<div style={{ maxWidth: 260, width: "100%" }}><SliderField label="Month" value={inspect} onChange={setInspect} min={0} max={FC} step={1} fmtFn={m => monthLabel(m)} /></div>}>Matching engine — {monthLabel(inspect)}</SectionLabel>
          <KpiRow>
            <Metric label="Monthly cost" value={fmtUSD(insp.total)} sub={`${fmtPerM(insp.perM)} per 1M served`} />
            <Metric label="Accelerators" value={insp.gpus.toLocaleString()} sub={`${sum(insp.allocs.filter(a => a.kind === "fleet"), a => a.gpus).toLocaleString()} ours · ${new Set(insp.allocs.map(a => a.provider)).size} providers`} />
            <Metric label="Revenue" value={fmtUSD(insp.revenue)} sub="tokens served" />
            <Metric label="Gross margin" value={fmtUSD(insp.margin)} accent={insp.margin >= 0 ? GOOD : NEG} sub={`${insp.revenue ? Math.round(insp.margin / insp.revenue * 100) : 0}% of revenue`} />
            <Metric label="Demand served" value={`${Math.round(insp.servedShare * 100)}%`} accent={insp.unservedTok > 0 ? GOLD : GOOD} sub={insp.unservedTok > 0 ? `${fmtTok(insp.unservedTok / DAYS_MO)}/day unserved` : "all demand covered"} />
          </KpiRow>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(200px, 100%), 1fr))", gap: 10, margin: "4px 0 16px" }}>
            {match.stages.map((st, i) => (
              <div key={i} style={{ background: PANEL, border: `1px solid ${LINE}`, borderTop: `3px solid ${ACC}`, borderRadius: 4, padding: "10px 12px", fontFamily: F }}>
                <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase", color: ACC, marginBottom: 6 }}>{i + 1} · {st[0]}</div>
                <div style={{ fontSize: 13, color: INK2, lineHeight: 1.5 }}>{st[1]}</div>
                <div style={{ fontSize: 12, color: INK, fontWeight: 600, marginTop: 8, paddingTop: 6, borderTop: `1px dashed ${LINE}` }}>{st[2]}</div>
              </div>))}
          </div>

          <Panel letter="B" title={`Matching flows — ${MATCH_LEFT[flowLeft]} → ${MATCH_RIGHT[flowRight]}, tokens/day`}
            note={<>Band width = output tokens per day served in {monthLabel(inspect)}; grey = unserved. Hover a band or a label for the split.{regionOn ? <> Set the left to demand region and the right to serving region to see cross-region flows.</> : null}</>}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px 20px", marginBottom: 10, fontSize: 12, color: INK3, fontFamily: F, alignItems: "center" }}>
              <span>Left: {Object.entries(MATCH_LEFT).map(([k, l]) => <Pill key={k} active={flowLeft === k} onClick={() => setFlowLeft(k)}>{l}</Pill>)}</span>
              <span>Right: {Object.entries(MATCH_RIGHT).map(([k, l]) => <Pill key={k} active={flowRight === k} onClick={() => setFlowRight(k)}>{l}</Pill>)}</span>
            </div>
            <Sankey left={match.left} right={match.right} links={match.links} />
          </Panel>

          <Panel letter="C" title="Matching detail — accelerator → workloads it serves" style={{ marginTop: 16 }}
            note={<>Click an accelerator to see each workload it serves and where from. Hours/mo = average billed hours per accelerator (peak bands run fewer hours). {odOnly ? "Everything is on demand." : "Contracted positions add $0 because they're paid regardless."}{regionOn ? <> <b style={{ color: GOLD }}>cross-region</b> = served from outside the demand's region, at a {crossPen}% revenue penalty.</> : null}</>}>
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Accelerator · workload</th><th style={th("left")}>Served from</th><th style={th()}>Accelerators</th><th style={th()}>Hours/mo</th><th style={th()}>Tokens/day</th><th style={th()}>Monthly cost</th><th style={th()}>$/1M</th></tr></thead>
                <tbody>{match.chips.flatMap((c, ci) => {
                  const open = !!openMatch[c.chip], caret = <span style={{ display: "inline-block", width: 14, color: ACC, fontWeight: 700 }}>{open ? "▾" : "▸"}</span>;
                  return [
                    <tr key={c.chip} style={{ background: open ? "#e3edf6" : zebra(ci), cursor: "pointer" }} onClick={() => setOpenMatch(o => ({ ...o, [c.chip]: !o[c.chip] }))}>
                      <td style={td()}>{caret}<ChipCell chip={c.chip} bold /><span style={{ fontSize: 12, color: INK3, marginLeft: 8 }}>{c.rows.length} workload{c.rows.length > 1 ? "s" : ""}</span></td>
                      <td style={td({ fontSize: 13, color: INK2 })}>{c.fleet > 0 ? `${c.fleet.toLocaleString()} ours` : ""}{c.fleet > 0 && c.gpus > c.fleet ? " + " : ""}{c.gpus > c.fleet ? `${(c.gpus - c.fleet).toLocaleString()} rented` : ""}</td>
                      <td style={td({ textAlign: "right", fontWeight: 600 })}>{c.gpus.toLocaleString()}</td>
                      <td style={td({ textAlign: "right", color: INK2 })}>{Math.round(c.hrs / Math.max(1, c.gpus))}</td>
                      <td style={td({ textAlign: "right", fontWeight: 600 })}>{fmtTok(c.tokens / DAYS_MO)}</td>
                      <td style={td({ textAlign: "right", fontWeight: 600 })}>{fmtUSD(c.cost)}</td>
                      <td style={td({ textAlign: "right" })}>{fmtPerM(c.tokens ? c.cost / c.tokens * 1e6 : null)}</td>
                    </tr>,
                    ...(open ? c.rows.map((r, i) => (
                      <tr key={c.chip + i} style={{ background: "#fbfcfd" }}>
                        <td style={td({ paddingLeft: 32, fontSize: 13 })}><span style={{ color: PROFILE_COLOR[profiles.findIndex(p => p.key === unitOf(r.cls)?.parent)] }}>■</span> {unitOf(r.cls)?.label} · <b style={{ color: TIER_COLOR[r.svcTier] }}>{TIER_NAME[r.svcTier]}</b></td>
                        <td style={td({ fontSize: 13, color: INK2 })}>{r.provider} · {r.site}{r.kind === "fleet" && <Tag color={ACC}>our position</Tag>}{r.cross && <Tag color={GOLD}>cross-region</Tag>}{!odOnly && r.tier !== "ondemand" && <div style={{ fontSize: 12, color: INK3 }}>{r.tier === "committed" ? "contract (paid)" : "1-yr reserved"}</div>}</td>
                        <td style={td({ textAlign: "right" })}>{r.gpus.toLocaleString()}</td>
                        <td style={td({ textAlign: "right", color: INK2 })}>{Math.round(r.hrs / Math.max(1, r.gpus))}</td>
                        <td style={td({ textAlign: "right" })}>{fmtTok(r.tokens / DAYS_MO)}</td>
                        <td style={td({ textAlign: "right" })}>{fmtUSD(r.cost)}</td>
                        <td style={td({ textAlign: "right" })}>{fmtPerM(r.tokens ? r.cost / r.tokens * 1e6 : null)}</td>
                      </tr>)) : []),
                  ];
                })}</tbody>
                <tfoot><tr><td style={td({ fontWeight: 700 })}>Total</td><td style={td()} /><td style={td({ textAlign: "right", fontWeight: 700 })}>{insp.gpus.toLocaleString()}</td><td style={td()} /><td style={td({ textAlign: "right", fontWeight: 700 })}>{fmtTok(sum(insp.allocs, a => a.tokens) / DAYS_MO)}</td><td style={td({ textAlign: "right", fontWeight: 700 })}>{fmtUSD(sum(insp.allocs, a => a.cost))}</td><td style={td()} /></tr></tfoot>
              </table>
            </div>
          </Panel>

          <SectionLabel>Financials</SectionLabel>
          <KpiRow>
            <Metric label="12-month gross margin" value={fmtUSD(yr.margin)} accent={yr.margin >= 0 ? GOOD : NEG} sub={`${yr.revenue ? Math.round(yr.margin / yr.revenue * 100) : 0}% of ${fmtUSD(yr.revenue)} revenue`} />
            <Metric label="12-month cost" value={fmtUSD(yr.total)} sub={`vs ${fmtUSD(yr.sq)} keeping today's fleet`} />
            <Metric label="Revenue per accelerator-hour" value={fmtHr(insp.revenue / Math.max(1, sum(insp.allocs, a => a.gpus * a.bandHours)))} sub={`recommended fleet, ${monthLabel(inspect)}`} />
            <Metric label="Served, 12 months" value={`${(100 - yr.unserved / yr.tokens * 100).toFixed(1)}%`} accent={yr.unserved > 0 ? GOLD : GOOD} sub={`${fmtTok(yr.budgetCut)} tokens cut for budget`} />
            <Metric label="Status quo served" value={`${(100 - yr.sqUnserved / yr.tokens * 100).toFixed(1)}%`} accent={NEG} sub="today's fleet, unchanged" />
            {!odOnly && <Metric label="Prepaid, month inspected" value={fmtUSD(insp.prepay)} accent={GOLD} sub={`cap ${fmtUSD(prepayCapM * 1e6)}`} />}
          </KpiRow>

          <Grid min={480}>
            <Panel letter="D" title="Monthly P&L" note={<>Revenue from tokens served{regionOn && crossPen > 0 ? " (net of the cross-region penalty)" : ""}, compute cost (fleet plus rented capacity) and gross margin. Hover for a month's values.</>}>
              <LineChart xType="num" xFmt={v => monthLabel(Math.round(v))} yFmt={fmtUSD} height={230} zeroLine
                series={[
                  { key: "rev", label: "revenue", color: ACC, points: plan.map(p => [p.month, p.revenue]) },
                  { key: "cost", label: "cost", color: NEG, points: plan.map(p => [p.month, p.total]) },
                  { key: "margin", label: "gross margin", color: GOOD, points: plan.map(p => [p.month, p.margin]) },
                ]} />
            </Panel>
            <Panel letter="E" title="Monthly spend vs budget" note="Spend is capped at the budget; anything above it would buy more of the demand that went unserved for budget reasons.">
              <LineChart xType="num" xFmt={v => monthLabel(Math.round(v))} yFmt={fmtUSD} height={230}
                series={[
                  { key: "free", label: "no cap", color: INK4, dash: "4,3", points: plan.map(p => [p.month, p.freeTotal]) },
                  { key: "spend", label: "plan", color: ACC, points: plan.map(p => [p.month, p.total]) },
                  ...(budgetOn ? [{ key: "cap", label: "budget", color: NEG, dash: "2,3", points: plan.map(p => [p.month, budgetM * 1e6]) }] : []),
                ]} />
            </Panel>
          </Grid>

          <Panel letter="F" title="Month-by-month plan" style={{ marginTop: 16 }} note="Click a month to inspect it in the matching engine above. Unserved is shown as tokens/day, split by cause.">
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Month</th><th style={th()}>Avg demand</th><th style={th()}>Accelerators</th><th style={th()}>From our fleet</th><th style={th()}>Unserved: {profitableOnly ? "no profitable supply" : "no supply"}</th><th style={th()}>Unserved: budget</th><th style={th()}>Revenue</th><th style={th()}>Monthly cost</th>{budgetOn && <th style={th()}>Budget used</th>}<th style={th()}>Gross margin</th></tr></thead>
                <tbody>{plan.map((p, i) => {
                  const own = sum(p.allocs.filter(a => a.kind === "fleet"), a => a.gpus);
                  return (<tr key={p.month} onClick={() => setInspect(p.month)} style={{ background: p.month === inspect ? "#e3edf6" : zebra(i), cursor: "pointer" }}>
                    <td style={td({ fontWeight: 600 })}>{monthLabel(p.month)}{p.month === 0 && <Tag color={INK3}>now</Tag>}</td>
                    <td style={td({ textAlign: "right" })}>{fmtTok(p.avgTokDay)}</td>
                    <td style={td({ textAlign: "right", fontWeight: 600 })}>{p.gpus.toLocaleString()}</td>
                    <td style={td({ textAlign: "right" })}>{own.toLocaleString()}</td>
                    <td style={td({ textAlign: "right", color: p.unservedSupply > 1 ? NEG : INK4, fontWeight: p.unservedSupply > 1 ? 700 : 400 })}>{p.unservedSupply > 1 ? fmtTok(p.unservedSupply / 30.4) : "—"}</td>
                    <td style={td({ textAlign: "right", color: p.budgetCut > 1 ? GOLD : INK4, fontWeight: p.budgetCut > 1 ? 700 : 400 })}>{p.budgetCut > 1 ? fmtTok(p.budgetCut / 30.4) : "—"}</td>
                    <td style={td({ textAlign: "right" })}>{fmtUSD(p.revenue)}</td>
                    <td style={td({ textAlign: "right", fontWeight: 600 })}>{fmtUSD(p.total)}</td>
                    {budgetOn && <td style={td({ textAlign: "right", color: p.total >= budgetM * 1e6 * 0.995 ? GOLD : INK2 })}>{Math.round(p.total / (budgetM * 1e6) * 100)}%</td>}
                    <td style={td({ textAlign: "right", color: p.margin >= 0 ? GOOD : NEG, fontWeight: 600 })}>{fmtUSD(p.margin)}</td>
                  </tr>);
                })}</tbody>
              </table>
            </div>
          </Panel>

          <SectionLabel>Inputs</SectionLabel>
          <InputGroup title="Price card ($ per 1M tokens) and tier speeds">
            {TIERS3.map(t => <InputCard key={t}><Field label={`${TIER_NAME[t]} tier`}>
              <div style={{ display: "grid", gridTemplateColumns: "auto auto", gap: "6px 10px", alignItems: "center", fontSize: 13, color: INK2 }}>
                <span>Min speed (tok/s/user)</span><NumIn value={card[t].speed} step={10} onChange={v => setCard(c => ({ ...c, [t]: { ...c[t], speed: Math.max(1, v) } }))} width={70} />
                <span>Input</span><NumIn value={card[t].input} step={0.01} onChange={v => setCard(c => ({ ...c, [t]: { ...c[t], input: v } }))} width={70} />
                <span>Cached input</span><NumIn value={card[t].cached} step={0.001} onChange={v => setCard(c => ({ ...c, [t]: { ...c[t], cached: v } }))} width={70} />
                <span>Output</span><NumIn value={card[t].output} step={0.05} onChange={v => setCard(c => ({ ...c, [t]: { ...c[t], output: v } }))} width={70} />
              </div></Field></InputCard>)}
          </InputGroup>
          <InputGroup title="Budget and risk limits">
            <InputCard><Field label="Monthly budget"><div style={{ display: "flex", gap: 6, marginBottom: 8 }}><Pill active={budgetOn} onClick={() => setBudgetOn(true)}>Capped</Pill><Pill active={!budgetOn} onClick={() => setBudgetOn(false)}>Unlimited</Pill></div></Field>
              {budgetOn && <SliderField label="Cap per month" value={budgetM} onChange={setBudgetM} min={0.5} max={30} step={0.5} fmtFn={v => "$" + v.toFixed(1) + "M"} hint="Total compute spend allowed per month, including committed positions." />}</InputCard>
            <InputCard><SliderField label="Max share per vendor" value={vendorCap} onChange={setVendorCap} min={10} max={100} step={5} fmtFn={v => v + "%"} hint="No single provider supplies more than this share of new/rented accelerators (concentration risk). 100% = no limit." /></InputCard>
            {!odOnly && <InputCard><SliderField label="Prepayment on reserved deals" value={prepayPct} onChange={setPrepayPct} min={0} max={100} step={5} fmtFn={v => v + "%"} hint="Share of a 1-year reserved contract paid upfront." />
              <SliderField label="Prepayment cap" value={prepayCapM} onChange={setPrepayCapM} min={0} max={100} step={1} fmtFn={v => "$" + v + "M"} hint="Cash we can tie up in prepayments at once." /></InputCard>}
            {!odOnly && <InputCard><Field label="Safe-commit gate"><div style={{ display: "flex", gap: 6 }}><Pill active={safeCommit} onClick={() => setSafeCommit(true)}>On</Pill><Pill active={!safeCommit} onClick={() => setSafeCommit(false)}>Off</Pill></div><Hint>Reserve a band only if it would still beat on-demand under the low-growth scenario.</Hint></Field></InputCard>}
            <InputCard><Field label="Unprofitable demand"><div style={{ display: "flex", gap: 6 }}><Pill active={!profitableOnly} onClick={() => setProfitableOnly(false)}>Serve all</Pill><Pill active={profitableOnly} onClick={() => setProfitableOnly(true)}>Only at a profit</Pill></div><Hint>"Only at a profit" (default) leaves demand unserved where every available chip would cost more than the tier's price — a signal to reprice, compile for other chips, or find faster hardware.</Hint></Field></InputCard>
          </InputGroup>
          <InputGroup title="Region matching">
            <InputCard><Field label="Match by region"><div style={{ display: "flex", gap: 6 }}><Pill active={regionOn} onClick={() => setRegionOn(true)}>Region-aware</Pill><Pill active={!regionOn} onClick={() => setRegionOn(false)}>Ignore region</Pill></div><Hint>Region-aware: demand is served from supply in its own region (US / EU / APAC) where possible. Our positions sit where table B on the Fleet tab says; vendor capacity is split by each provider's sample regional footprint.</Hint></Field></InputCard>
            {regionOn && <InputCard><Field label="EU data residency"><div style={{ display: "flex", gap: 6 }}><Pill active={residency} onClick={() => setResidency(true)}>EU stays in EU</Pill><Pill active={!residency} onClick={() => setResidency(false)}>Off</Pill></div><Hint>EU customers' prompts can't be processed outside the EU (GDPR-style contracts).</Hint></Field></InputCard>}
            {regionOn && <InputCard><Field label="Fast tier latency"><div style={{ display: "flex", gap: 6 }}><Pill active={fastLocal} onClick={() => setFastLocal(true)}>Own region only</Pill><Pill active={!fastLocal} onClick={() => setFastLocal(false)}>Any region</Pill></div><Hint>A cross-ocean round trip adds ~100–250 ms to time-to-first-token, which breaks the Fast tier's promise.</Hint></Field></InputCard>}
            {regionOn && <InputCard><SliderField label="Cross-region penalty" value={crossPen} onChange={setCrossPen} min={0} max={50} step={1} fmtFn={v => v + "% of revenue"} hint="Revenue lost on tokens served from another region (SLA credits, slower responses, churn). Also makes the matcher prefer local supply." /></InputCard>}
          </InputGroup>
          <InputGroup title="View">
            <InputCard><SelectField label="Workload for chart A" value={econProf} onChange={setEconProf} options={units.map(u => ({ value: u.key, label: u.label }))} /></InputCard>
            <InputCard><Field label="Month inspected"><Hint>Set with the slider next to the Matching engine heading, or click a row in table F.</Hint></Field></InputCard>
          </InputGroup>

          <Derivation steps={[
            ["Throughput at a speed", <>For parallel width TP and batch B: <Eq>step time = max( (weights read + B × KV per request) ÷ (bandwidth × TP),  B × 2 × active params ÷ (FLOPS × TP) )</Eq><Eq>speed per user = η ÷ step time        tokens/s per accelerator = η ÷ (step ÷ B + prompt FLOPs per output token ÷ (FLOPS × TP)) ÷ TP</Eq>MoE weights read per step = all experts × [1 − (1 − active share)^B]; MoE models may also spread experts over 16–64 accelerators (×0.85 for cross-node traffic). η = the calibrated efficiency (dense or MoE); a model × chip pair that isn't compiled yet is valued at a range of efficiencies on the Compile or buy tab. A tier uses the highest tokens/s per accelerator among configurations that fit in memory and meet its speed.</>],
            ["Revenue and margin", <><Eq>revenue per 1M output = model multiple × [ output price + (input ÷ output tokens) × (hit × cached price + (1 − hit) × input price) ]</Eq><Eq>margin per accelerator-hour = tokens/s × utilization × 3,600 ÷ 10⁶ × revenue per 1M − $/hr</Eq>A cached prompt prefix skips its prefill compute; its KV cache still takes memory.</>],
            ["Demand bands", <>For each profile × tier and month, hourly demand rate(h) = tokens/day × tier share ÷ 86,400 × shape(h). Its load-duration curve is cut into bands b with height Δ_b tokens/s, needed for H_b hours a week (H × 730 ÷ 168 per month). The bottom band runs all 730 hours.</>],
            ["Price per unit of throughput", <><Eq>accelerators for a band = ⌈ Δ_b ÷ (tier tokens/s × utilization) ⌉        unit cost = $/hr × billed hours ÷ (tokens/s × utilization)</Eq>Billed hours: on-demand = the band's hours; {odOnly ? "(contract options are off)." : <>contracted position = 0 (already paid); reserved = 730. Reserved $/hr = vendor on-demand × the index's reserved ÷ on-demand ratio.</>} With "only at a profit", a source is skipped when its cost per token exceeds the class's revenue per token.</>],
            ["Region check", <>Each class has a region (US, EU or APAC) and each source a serving region. {regionOn ? <>Same region → no penalty. {residency ? "EU demand from outside the EU → barred. " : ""}{fastLocal ? "Fast tier from another region → barred. " : ""}Otherwise allowed with penalty p = {crossPen}%:<Eq>merit-order cost = unit cost + p × revenue per token × band hours × 3,600        revenue booked = revenue × (1 − p)</Eq></> : "Region matching is off, so every source is eligible for every class."}</>],
            ["Merit-order fill", <>Profiles with the largest models go first (fewest chips can host them). Within a profile, bands run longest-first. Each band takes the cheapest sources first, limited by:<Eq>accelerators taken ≤ min( pool left,  vendor cap − already from that vendor{odOnly ? "" : ",  prepay left ÷ (12 × 730 × $/hr × prepay %)"} )</Eq>Vendor cap = max share × total accelerators in the uncapped plan (solved in a second pass).</>],
            ...(odOnly ? [] : [["Safe-commit gate", <>A reserved deal costs $/hr × 730 whether or not it's used. It is allowed for a band only if <Eq>reserved $/hr × 730 ≤ on-demand $/hr × hours the band would run in the LOW-growth scenario</Eq>i.e. it must pay off even if growth disappoints.</>]]),
            ["Budget", <>If fleet + purchases exceed the monthly budget, allocations are removed least-profitable first (cost per token minus revenue per token) until spend fits. Those tokens become unserved for budget reasons; tokens with no source are unserved for supply reasons.</>],
          ]} footnote="Each month is planned independently (on-demand capacity can be re-chosen monthly). Not modeled: sharing one accelerator between profiles at different hours, procurement lead times, minimum order sizes, and the risk that released capacity can't be re-acquired." />
        </>)}

        {/* ═══════════════════════════ 4. COMPILE OR BUY ═══════════════════════════ */}
        {tab === "grow" && (<>
          <TabHeader title="Compile or buy" sub="where the next dollar of margin comes from"
            question="Can we get more out of capacity we can already reach by compiling more models onto it — or do we simply need more accelerators?" />
          <Using items={[[`${monthLabel(inspect)} plan, budget and limits`, "plan"], [`${profiles.length} profiles' models and speed tiers`, "workload"], [`${fleetTot.qty.toLocaleString()} accelerators held`, "fleet"]]} />

          {(() => { const pv = portValues, bp = pv.rows.find(r => r.effPay != null), bb = pv.bestBuy;
            return <KpiRow>
              <Metric label="Easiest compile to justify" value={bp ? `≥ ${Math.round(tputTarget(bp.model, bp.chip, Math.max(bp.effPay, EFF_GRID[0]))?.tps ?? 0).toLocaleString()} tok/s` : "—"} accent={bp ? effColor(bp.effPay) : INK3} sub={bp ? `per accelerator: ${modelShort(bp.model)} on ${shortOf(bp.chip)} pays back in ${paybackMo} mo (${Math.round(bp.effPay * 100)}% of the estimate)` : "no new compile pays back at any throughput"} />
              <Metric label="Best buy" value={bb ? `+${fmtUSD(bb.gain)}/mo` : "—"} accent={bb ? GOOD : INK3} sub={bb ? `${capBlock} × ${shortOf(bb.chip)} at ${fmtHr(bb.price)} (${bb.provider})` : "no chip's supply is the binding limit"} />
              <Metric label={odOnly ? "Our fleet released" : "Our fleet idle"} value={fleetIdle.toLocaleString()} accent={fleetIdle > 0 ? GOLD : GOOD} sub={`accelerators the ${monthLabel(inspect)} plan doesn't use`} />
              <Metric label="Unserved demand" value={`${fmtTok(insp.unservedTok / DAYS_MO)}/day`} accent={insp.unservedTok > 0 ? NEG : GOOD} sub={`${Math.round((1 - insp.servedShare) * 100)}% of ${monthLabel(inspect)}`} />
            </KpiRow>; })()}

          <SectionLabel>Compile — what the compiler has to deliver</SectionLabel>
          {(() => {
            const fits = (m, c) => units.some(u => u.model === m && E.pickTp(CATALOG[c], shapeOf(u)));
            const rowOf = (m, c) => portValues.rows.find(x => x.model === m && x.chip === c);
            // Default picks: the model of the most valuable uncompiled pair, with two compiled references and the top candidates.
            const sel = tpSel ?? (() => { const top = [...portValues.rows].sort((a, b) => b.gain - a.gain)[0]; if (!top) return [];
              const m = top.model, refs = ALL.filter(c => isPorted(m, c) && fits(m, c) && chipHasSupply(c)).sort((a, b) => (TPC[repUnit(m).key][b]?.tps ?? 0) - (TPC[repUnit(m).key][a]?.tps ?? 0)).slice(0, 2);
              return [...refs, ...portValues.rows.filter(r => r.model === m).sort((a, b) => b.gain - a.gain).slice(0, 2).map(r => r.chip)].map(c => `${m}|${c}`); })();
            const toggle = k => setTpSel(sel.includes(k) ? sel.filter(x => x !== k) : [...sel, k]);
            const openM = tpOpen ?? sel[0]?.split("|")[0];
            // Per-$ view: million output tokens per dollar = tokens/s per accelerator × 3,600 ÷ $/hr ÷ 10⁶.
            const usd = tpY === "usd", yv = (c, v) => (usd ? v * 3600 / priceOf(c) / 1e6 : v);
            const series = sel.filter(k => !usd || priceOf(k.split("|")[1])).map((k, i) => { const [m, c] = k.split("|"), on = isPorted(m, c);
              return { key: k, m, c, on, label: `${portShort(m, c)}${on ? "" : " (est.)"}`, color: MODEL_COLOR[sel.indexOf(k) % MODEL_COLOR.length], dash: on ? undefined : "5,4",
                points: E.frontier(CATALOG[c], shapeOf(repUnit(m)), ETA_OF(m)).map(q => ({ ...q, perAccel: yv(c, q.perAccel) })) }; });
            const hlines = usd ? [...new Set(sel.map(k => k.split("|")[0]))].map(m => ({ m, f: bestFleetAt(m, card.standard.speed) })).filter(x => x.f)
              .map(x => ({ y: x.f.tpd / 1e6, color: INK3, label: `fleet best: ${shortOf(x.f.c)}${new Set(sel.map(k => k.split("|")[0])).size > 1 ? ` (${modelShort(x.m).split(" ")[0]})` : ""}` })) : [];
            const cands = series.filter(x => !x.on).map(x => { const r = rowOf(x.m, x.c), e = r && (effView === "buy" ? r.effBuy : r.effPay);
              const need = r && e != null && r.gains[r.gains.length - 1] > 1000 ? tputTarget(x.m, x.c, Math.max(e, EFF_GRID[0])) : null, est = tputTarget(x.m, x.c, 1);
              return { ...x, r, e, need, est }; });
            const goal = portValues.bestBuy ? `beat buying ${capBlock} ${shortOf(portValues.bestBuy.chip)}` : "add any margin";
            return <Panel letter="A" title="Throughput vs interactivity — compiled and candidate chips"
              note={<>The standard inference trade-off: each curve is one model on one chip, from small batches (fast for each user, low throughput — right) to big batches (slower for each user, high throughput — left). Solid = already compiled; dashed = what the chip is estimated to reach if compiled with well-optimized kernels (as efficient as NVIDIA's own software on NVIDIA chips). ◇ = the throughput an uncompiled pair must reach at the Standard tier's {card.standard.speed} tok/s per user to {effView === "buy" ? goal : `pay back its compile cost in ${paybackMo} months`}: if its dashed curve passes above the ◇, the compile is worth it at the estimated speed, and how far above is the safety margin. <b>Per dollar</b> divides throughput by each chip's $/hr (what we pay for chips we hold, otherwise the cheapest vendor offer), so a cheaper chip can win with lower raw throughput; grey dotted line = our best compiled fleet chip for that model at the Standard tier speed, which a candidate's dashed curve must clear to beat the current fleet on cost (table B has the numbers). Pick pairs on the right; each model is shown on its typical request (listed in the menu). Hover a point for its configuration.</>}>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center", marginBottom: 10, fontSize: 12, color: INK3, fontFamily: F }}>
                Y-axis: <Pill active={!usd} onClick={() => setTpY("accel")}>Per accelerator</Pill><Pill active={usd} onClick={() => setTpY("usd")}>Per dollar</Pill>
                <span style={{ width: 12 }} />◇ target = throughput needed to:
                <Pill active={effView === "buy"} onClick={() => setEffView("buy")}>{portValues.bestBuy ? `Beat buying ${capBlock} ${shortOf(portValues.bestBuy.chip)}` : "Add any margin"}</Pill>
                <Pill active={effView === "pay"} onClick={() => setEffView("pay")}>Pay back in {paybackMo} months</Pill>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-start" }}>
                <div style={{ flex: "1 1 520px", minWidth: 0 }}>
                  <FrontierChart height={340} series={series} empty="Pick at least one model × chip on the right." hlines={hlines}
                    yLabel={usd ? "million output tokens per $ (cost-adjusted)" : "output tokens/sec per accelerator"} yFmt={usd ? v => v.toFixed(v < 1 ? 2 : 1) : v => Math.round(v).toLocaleString()} yUnit={usd ? "M tokens per $" : "tok/s per accel"}
                    tiers={TIERS3.map(t => ({ x: card[t].speed, label: TIER_NAME[t], color: TIER_COLOR[t] }))}
                    targets={cands.filter(x => x.need && series.some(q => q.key === x.key)).map(x => ({ x: card[x.need.t].speed, y: yv(x.c, x.need.tps), color: x.color, label: `${portShort(x.m, x.c)}: target` }))} />
                </div>
                <div style={{ flex: "0 1 250px", border: `1px solid ${LINE}`, borderRadius: 4, maxHeight: 340, overflowY: "auto", fontFamily: F, fontSize: 13 }}>
                  <div style={{ padding: "6px 10px", fontSize: 11, fontWeight: 700, color: INK3, letterSpacing: "0.06em", textTransform: "uppercase", borderBottom: `1px solid ${LINE}`, display: "flex", justifyContent: "space-between" }}>Show<button onClick={() => setTpSel([])} style={linkBtn}>clear</button></div>
                  {usedModels.map(m => { const u = repUnit(m), open = openM === m, chips = ALL.filter(c => fits(m, c) && chipHasSupply(c)), n = sel.filter(k => k.startsWith(m + "|")).length;
                    return <div key={m} style={{ borderBottom: `1px solid ${LINE}` }}>
                      <div onClick={() => setTpOpen(open ? "" : m)} style={{ padding: "6px 10px", cursor: "pointer", background: open ? TINT : undefined }}>
                        <span style={{ color: ACC, fontWeight: 700, display: "inline-block", width: 12 }}>{open ? "▾" : "▸"}</span><b>{modelShort(m)}</b>{n > 0 && <span style={{ color: ACC, fontSize: 12 }}> · {n}</span>}
                        <div style={{ fontSize: 11, color: INK3, marginLeft: 12 }}>{u.isl.toLocaleString()} in / {u.osl.toLocaleString()} out</div></div>
                      {open && chips.map(c => { const k = `${m}|${c}`, i = sel.indexOf(k), on = isPorted(m, c);
                        return <label key={c} style={{ display: "flex", alignItems: "center", gap: 6, padding: "3px 10px 3px 24px", cursor: "pointer" }}>
                          <input type="checkbox" checked={i >= 0} onChange={() => toggle(k)} />
                          <span style={{ width: 14, borderTop: `2px ${on ? "solid" : "dashed"} ${i >= 0 ? MODEL_COLOR[i % MODEL_COLOR.length] : INK4}` }} />
                          <span style={{ color: INK }}>{shortOf(c)}</span>{!on && <span style={{ fontSize: 11, color: GOLD }}>not compiled</span>}</label>; })}
                    </div>; })}
                </div>
              </div>
              {cands.length > 0 && <div style={{ marginTop: 12, fontSize: 13, color: INK2, lineHeight: 1.7 }}>
                {cands.map(x => <div key={x.key}><span style={{ display: "inline-block", width: 14, borderTop: `2px dashed ${x.color}`, marginRight: 6, verticalAlign: "middle" }} /><b style={{ color: INK }}>{modelShort(x.m)} on {shortOf(x.c)}</b> (not compiled):{" "}
                  {x.est ? <>estimated {Math.round(x.est.tps).toLocaleString()} tok/s per accelerator at ≥ {card[x.est.t].speed} tok/s per user</> : "can't reach the tier speeds"}
                  {x.need ? <>; needs ≥ <b style={{ color: effColor(x.e) }}>{Math.round(x.need.tps).toLocaleString()}</b> to {effView === "buy" ? goal : `pay back in ${paybackMo} months`} ({Math.round(x.e * 100)}% of the estimate)</> : <>; <span style={{ color: INK3 }}>no throughput up to {Math.round(EFF_GRID[EFF_GRID.length - 1] * 100)}% of the estimate gets there</span></>}
                  {x.r && <> · compile cost {fmtUSD(x.r.cost)}</>}{" "}<button onClick={() => setPorts(p => ({ ...p, [x.key]: true }))} style={linkBtn}>compile it</button></div>)}
              </div>}
            </Panel>; })()}

          <Panel letter="B" title={`Cost parity with our current fleet — ${TIER_NAME[parTier]} tier (≥ ${card[parTier].speed} tok/s per user)`} style={{ marginTop: 16 }}
            note={<>For each LLM: the compiled chip we already hold that serves it most cheaply at this speed, and what each uncompiled chip would have to do to match it once its $/hr is accounted for. <b>Needed to match</b> = throughput at which the candidate's tokens per $ equals the fleet's (= fleet tokens per $ × candidate $/hr ÷ 3,600); the % compares it with the candidate's estimate if compiled well (100% = as efficient as NVIDIA's own software on NVIDIA chips): under 100% means the candidate would beat our fleet on cost even with somewhat weaker kernels. <b>Speed at parity</b> = the fastest per-user speed the candidate could offer at the fleet's cost per token, if it reaches its estimate. $/hr = what we pay for chips we hold, otherwise the cheapest vendor offer. Costs are at full utilization, before demand timing.</>}>
            <div style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 10, fontSize: 12, color: INK3, fontFamily: F }}>Speed tier: {TIERS3.map(t => <Pill key={t} active={parTier === t} onClick={() => setParTier(t)}>{TIER_NAME[t]} (≥ {card[t].speed})</Pill>)}</div>
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr>
                  <th style={th("left")}>LLM</th><th style={th("left")}>Our best compiled chip</th><th style={th()}>$ per 1M out</th>
                  <th style={th("left")}>Uncompiled chip</th><th style={th()}>$/hr</th><th style={th()}>Estimate if compiled</th><th style={th()}>Needed to match</th><th style={th()}>Speed at parity</th></tr></thead>
                <tbody>{parity.flatMap((g, gi) => g.cands.map((x, i) => (
                  <tr key={g.m + x.c} style={{ background: zebra(gi), borderTop: i === 0 ? `2px solid ${LINE}` : undefined }}>
                    {i === 0 && <td rowSpan={g.cands.length} style={td({ verticalAlign: "top" })}><b>{modelShort(g.m)}</b><div style={{ fontSize: 12, color: INK3 }}>{repUnit(g.m).isl.toLocaleString()} in / {repUnit(g.m).osl.toLocaleString()} out</div></td>}
                    {i === 0 && <td rowSpan={g.cands.length} style={td({ verticalAlign: "top", fontSize: 13 })}>{g.fl ? <><ChipCell chip={g.fl.c} bold /><div style={{ color: INK3, fontSize: 12 }}>{Math.round(g.fl.tps).toLocaleString()} tok/s · {fmtHr(g.fl.price)}/hr</div></> : <span style={{ color: INK4 }}>none can reach this speed</span>}</td>}
                    {i === 0 && <td rowSpan={g.cands.length} style={td({ verticalAlign: "top", textAlign: "right", fontWeight: 600 })}>{g.fl ? fmtPerM(1e6 / g.fl.tpd) : "—"}</td>}
                    <td style={td()}><ChipCell chip={x.c} /></td>
                    <td style={td({ textAlign: "right", color: INK2 })}>{fmtHr(x.price)}</td>
                    <td style={td({ textAlign: "right" })}>{x.est ? <>{Math.round(x.est).toLocaleString()} tok/s<div style={{ fontSize: 11, color: INK3 }}>{fmtPerM(x.price / (x.est * 3600) * 1e6)} per 1M</div></> : <span style={{ color: INK4 }}>can't reach this speed</span>}</td>
                    <td style={td({ textAlign: "right", background: x.ratio == null ? undefined : x.ratio <= 0.7 ? GOOD_BG : x.ratio <= 0.9 ? GOLD_BG : x.ratio <= 1 ? GOLD_BG : NEG_BG })}>{x.need != null ? <><b>≥ {Math.round(x.need).toLocaleString()}</b> tok/s<div style={{ fontSize: 11, fontWeight: 700, color: x.ratio == null ? INK4 : effColor(x.ratio) }}>{x.ratio == null ? "—" : `${Math.round(x.ratio * 100)}% of estimate`}</div></> : "—"}</td>
                    <td style={td({ textAlign: "right", color: x.speedAtParity == null ? INK4 : x.speedAtParity >= card[parTier].speed ? GOOD : NEG })}>{x.speedAtParity == null ? "never" : `${Math.round(x.speedAtParity)} tok/s`}</td>
                  </tr>)))}</tbody>
              </table>
            </div>
          </Panel>

          <Panel letter="C" title="Monthly gain vs throughput reached — top candidates" style={{ marginTop: 16 }}
            note={<>Each line is one model × chip pair's {monthLabel(inspect)} margin gain as its compiled throughput rises, shown as a % of the well-optimized estimate (the dashed curves in A = 100%). Flat stretches = the chip is already the cheapest option or supply-limited; jumps = it starts meeting a speed tier or displacing a pricier chip.{portValues.bestBuy ? <> Grey dashed = the best buy ({fmtUSD(portValues.bestBuy.gain)}/mo).</> : null}</>}>
            <LineChart xType="num" xFmt={v => Math.round(v) + "%"} yFmt={fmtUSD} height={260} padR={230}
              series={[...portValues.rows.filter(r => r.gain > 1000 || r.gains[r.gains.length - 1] > 1000).sort((a, b) => b.gains[b.gains.length - 1] - a.gains[a.gains.length - 1]).slice(0, 6)
                .map((r, i) => ({ key: r.model + r.chip, label: portShort(r.model, r.chip), color: MODEL_COLOR[i], points: EFF_GRID.map((e, j) => [e * 100, r.gains[j]]) })),
                ...(portValues.bestBuy ? [{ key: "buy", label: "best buy", color: INK4, dash: "4,3", points: [[EFF_GRID[0] * 100, portValues.bestBuy.gain], [EFF_GRID[EFF_GRID.length - 1] * 100, portValues.bestBuy.gain]] }] : [])]} />
          </Panel>

          <SectionLabel>Buys — what each chip is worth to us</SectionLabel>
          <Panel letter="D" title={`More capacity: +${capBlock} accelerators of each chip`}
            note={<>Gain = {monthLabel(inspect)} margin with {capBlock} more of the chip at its cheapest vendor price, minus margin today — zero where that chip's supply isn't what's binding. <b>Worth up to</b> = the highest $/hr at which the block still adds margin: below it, the chip earns a place in the plan, so a chip that looks poor at today's price may be a good buy at a lower one. Use it as the ceiling in a negotiation.</>}>
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Chip</th><th style={th("left")}>Cheapest offer</th><th style={th()}>Gain/mo</th><th style={th()}>Extra served/day</th><th style={th()}>Worth up to</th><th style={th()}>vs offer</th></tr></thead>
                <tbody>{portValues.buys.map((b, i) => (
                  <tr key={b.chip} style={{ background: zebra(i) }}>
                    <td style={td()}><ChipCell chip={b.chip} bold /></td>
                    <td style={td({ fontSize: 13 })}>{fmtHr(b.price)}<span style={{ color: INK3 }}> · {b.provider}</span></td>
                    <td style={td({ textAlign: "right", fontWeight: 700, color: b.gain > 1000 ? GOOD : INK4 })}>{b.gain > 1000 ? fmtUSD(b.gain) : "—"}</td>
                    <td style={td({ textAlign: "right", color: INK2 })}>{b.servedGain > 1 ? fmtTok(b.servedGain / DAYS_MO) : "—"}</td>
                    <td style={td({ textAlign: "right", fontWeight: 600 })}>{!b.usable ? <span style={{ color: INK4, fontWeight: 400 }}>needs compiling first</span> : b.worth == null ? <span style={{ color: INK4, fontWeight: 400 }}>not even at 20% of offer</span> : b.worth >= b.price * 4 - 1e-9 ? `> ${fmtHr(b.worth)}` : fmtHr(b.worth)}</td>
                    <td style={td({ textAlign: "right", color: b.worth == null ? INK4 : b.worth >= b.price ? GOOD : NEG })}>{b.worth == null ? "—" : fmtPct((b.worth / b.price - 1) * 100, 0)}</td>
                  </tr>))}</tbody>
              </table>
            </div>
          </Panel>

          <Panel letter="E" title="Supply curve — every source, cheapest first" style={{ marginTop: 16 }} note={<>Each block is one source: width = tokens/day it can serve, height = its $ per 1M tokens on the reference workload. Navy blocks are our positions; colored blocks are vendor offers. Dashed lines = our peak demand ({monthLabel(1)} and {monthLabel(12)}). Hover a block.</>}>
            <SupplyCurve steps={supplySteps} demands={[{ label: `peak ${monthLabel(1)}`, v: peakRefNext, dash: "5,4", dy: 0 }, { label: `peak ${monthLabel(12)}`, v: peakRefEnd, dash: "2,3", dy: 16 }]} />
          </Panel>

          <SectionLabel>Reference</SectionLabel>
          <Panel letter="F" title="Compile matrix — click a cell to add or remove a pair" note="✓ = compiled and serving; numbers are max tokens/sec per accelerator for that profile's workload. 'compile' = not compiled yet; — = the model doesn't fit on the chip.">
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Model</th>{ALL.map(c => <th key={c} style={th()}>{shortOf(c)}</th>)}</tr></thead>
                <tbody>{usedModels.map((m, i) => { const pr = repUnit(m), sh = shapeOf(pr);
                  return (<tr key={m} style={{ background: zebra(i) }}>
                    <td style={td()}>{MODELS[m].label}</td>
                    {ALL.map(c => { const fits = !!E.pickTp(CATALOG[c], sh), on = isPorted(m, c), t = TPC[pr.key][c];
                      return <td key={c} onClick={() => fits && setPorts(x => ({ ...x, [`${m}|${c}`]: !on }))} style={td({ textAlign: "center", cursor: fits ? "pointer" : "default", background: on ? GOOD_BG : undefined, color: on ? GOOD : INK4, fontSize: 12 })}>
                        {!fits ? "—" : on ? <><b>✓</b><div>{t ? Math.round(t.tps).toLocaleString() : ""}</div></> : "compile"}</td>; })}
                  </tr>); })}</tbody>
              </table>
            </div>
          </Panel>

          <Panel letter="G" title="Vendor offers — edit availability in place" style={{ marginTop: 16 }} note="Prices: each provider's public list price, scaled so the typical neocloud price matches what actually transacts (Ornn, Silicon Data). Availability is illustrative — edit it to match real quotes. Next month = base × tightness × (1 + supply growth). $/1M is on the reference workload.">
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 }}><Pill active={chipFilter === "all"} onClick={() => setChipFilter("all")}>All chips</Pill>{[...new Set(OFFERS.map(o => o.chip))].map(c => <Pill key={c} active={chipFilter === c} onClick={() => setChipFilter(c)}>{shortOf(c)}</Pill>)}</div>
            <div style={{ overflowX: "auto", maxHeight: 440, overflowY: "auto" }}>
              <table style={table}>
                <thead style={{ position: "sticky", top: 0, background: PANEL }}><tr><th style={th("left")}>Vendor</th><th style={th("left")}>Chip</th><th style={th()}>$/hr</th><th style={th()}>$/1M output</th><th style={th()}>Available (base)</th><th style={th()}>Next month</th><th style={th()}>Used in plan</th><th style={th("left")}>Regions</th></tr></thead>
                <tbody>{offerRows.filter(o => chipFilter === "all" || o.chip === chipFilter).map((o, i) => { const used = sum(insp.allocs.filter(a => a.pool.startsWith(`mkt:${o.id}@`)), a => a.gpus);
                  return (<tr key={o.id} style={{ background: zebra(i) }}>
                    <td style={td()}><b>{o.provider}</b><div style={{ fontSize: 12, color: INK3 }}>{o.segment}</div></td>
                    <td style={td()}><ChipCell chip={o.chip} /></td>
                    <td style={td({ textAlign: "right" })}>{fmtHr(o.price)}</td>
                    <td style={td({ textAlign: "right", fontWeight: 700 })}>{fmtPerM(o.perM)}</td>
                    <td style={td({ textAlign: "right" })}><NumIn value={avail[o.id]} step={8} onChange={v => setAvail(a => ({ ...a, [o.id]: v }))} /></td>
                    <td style={td({ textAlign: "right" })}>{o.availNow.toLocaleString()}</td>
                    <td style={td({ textAlign: "right", fontWeight: used >= o.availNow && used > 0 ? 700 : 400, color: used >= o.availNow && used > 0 ? GOLD : used > 0 ? INK : INK4 })}>{used > 0 ? (used >= o.availNow ? "all" : used.toLocaleString()) : "—"}</td>
                    <td style={td({ color: INK3, fontSize: 13 })}>{o.geos === "—" ? "global" : o.geos}</td>
                  </tr>); })}</tbody>
              </table>
            </div>
          </Panel>

          <Panel letter="H" title={`Another compiler lever — split prompt processing and generation across vendors (${TIER_NAME[splitTier]} tier)`} style={{ marginTop: 16 }}
            note={<>Prompt processing (prefill) runs where compute is cheapest; generation (decode) runs where memory bandwidth per dollar is best at the tier's speed. Moving the KV cache between them adds {kvOverhead}%. Cost per 1M output tokens. Owning the compiler is what makes cross-vendor splits practical.</>}>
            <table style={table}>
              <thead><tr><th style={th("left")}>Workload</th><th style={th("left")}>Best single chip</th><th style={th()}>Cost/1M</th><th style={th("left")}>Prefill on</th><th style={th("left")}>Decode on</th><th style={th()}>Split cost/1M</th><th style={th()}>Saving</th></tr></thead>
              <tbody>{splitRows.map((r, i) => (
                <tr key={r.p.key} style={{ background: zebra(i) }}>
                  <td style={td({ fontSize: 13 })}>{r.p.label}<div style={{ fontSize: 12, color: INK3 }}>{r.p.isl.toLocaleString()}/{r.p.osl} · {TIER_NAME[r.t]}</div></td>
                  <td style={td()}>{r.colo ? <ChipCell chip={r.colo.c} /> : "—"}</td>
                  <td style={td({ textAlign: "right" })}>{r.colo ? fmtPerM(r.colo.cost) : "—"}</td>
                  <td style={td()}>{r.pre ? <ChipCell chip={r.pre.c} /> : "—"}</td>
                  <td style={td()}>{r.dec ? <ChipCell chip={r.dec.c} /> : "—"}</td>
                  <td style={td({ textAlign: "right" })}>{r.split != null ? fmtPerM(r.split) : "—"}</td>
                  <td style={td({ textAlign: "right", fontWeight: 700, color: r.saving == null ? INK4 : r.saving > 0 ? GOOD : NEG })}>{r.saving != null ? fmtPct(r.saving, 0) : "—"}</td>
                </tr>))}</tbody>
            </table>
          </Panel>

          <SectionLabel>Inputs</SectionLabel>
          <InputGroup title="Compile cost">
            <InputCard><SliderField label="Cost per engineer-week" value={weekCost} onChange={setWeekCost} min={5} max={60} step={1} fmtFn={v => "$" + v + "K"} /></InputCard>
            <InputCard><SliderField label="Weeks: vendor we already support" value={weeksKnownStack} onChange={setWeeksKnownStack} min={0.5} max={12} step={0.5} fmtFn={v => v + " wk"} /></InputCard>
            <InputCard><SliderField label="Weeks: first model on a new vendor" value={weeksNewStack} onChange={setWeeksNewStack} min={1} max={26} step={1} fmtFn={v => v + " wk"} /></InputCard>
            <InputCard><SliderField label="Payback target" value={paybackMo} onChange={setPaybackMo} min={1} max={24} step={1} fmtFn={v => v + " months"} hint="Compiling a pair is worth doing if its monthly gain repays the engineering cost within this time." /></InputCard>
            <InputCard><Field label="Compiled pairs"><Pill onClick={() => setPorts(DEFAULT_PORT_SET)}>Reset to sample</Pill><Hint>Edit pairs in matrix F.</Hint></Field></InputCard>
          </InputGroup>
          <InputGroup title="Market supply">
            <InputCard><Field label="Vendor segments we'll buy from"><div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>{SEGMENTS.map(s => <Pill key={s} active={segs[s]} onClick={() => setSegs(x => ({ ...x, [s]: !x[s] }))}>{s}</Pill>)}</div><Hint>Marketplaces are off by default: capacity there is scattered across hosts and less reliable for production.</Hint></Field></InputCard>
            <InputCard><SliderField label="Market tightness" value={tight} onChange={setTight} min={10} max={200} step={10} fmtFn={v => v + "%"} hint="Scales every vendor's availability. 50% = half of what's in table G is really obtainable." /></InputCard>
            <InputCard><SliderField label="Supply growth" value={supplyGrowth} onChange={setSupplyGrowth} min={-5} max={10} step={0.5} fmtFn={v => fmtPct(v, 1) + "/mo"} hint="How fast vendors' sellable capacity grows (new data centers coming online)." /></InputCard>
            <InputCard><SliderField label="Size of a capacity buy" value={capBlock} onChange={setCapBlock} min={8} max={512} step={8} fmtFn={v => v + " accelerators"} hint="How many extra accelerators each 'buy' lever adds." /></InputCard>
          </InputGroup>
          <InputGroup title="Prefill/decode split (panel H)">
            <InputCard><Field label="Tier"><div style={{ display: "flex", gap: 6 }}>{TIERS3.map(t => <Pill key={t} active={splitTier === t} onClick={() => setSplitTier(t)}>{TIER_NAME[t]}</Pill>)}</div></Field></InputCard>
            <InputCard><SliderField label="KV-cache transfer overhead" value={kvOverhead} onChange={setKvOverhead} min={0} max={30} step={1} fmtFn={v => v + "%"} hint="Network and scheduling cost of moving each request's KV cache from the prefill chip to the decode chip." /></InputCard>
          </InputGroup>

          <Derivation steps={[
            ["Value of compiling a pair at efficiency e", <>Re-run the {monthLabel(inspect)} plan with the pair compiled, its throughput set to the calibrated estimate × e (e from {Math.round(EFF_GRID[0] * 100)}% to {Math.round(EFF_GRID[EFF_GRID.length - 1] * 100)}%; a slower kernel also reaches fewer speed tiers):<Eq>gain(e) = margin(plan with the pair at e) − margin(plan today)</Eq><Eq>efficiency needed = lowest e with gain(e) ≥ target        targets: cost ÷ payback months,  and the best buy's gain</Eq>Interpolated linearly between grid points. 100% = the efficiency the throughput model is calibrated to (NVIDIA's production stack on H100 / H200), so needing more than ~90% means the new kernels must be close to NVIDIA-grade. "Our fleet only" = gain at 100% using only accelerators we already hold.</>],
            ["Value of a buy, and what it's worth", <><Eq>buy gain(p) = margin(plan + {capBlock} more of the chip at $p/hr) − margin(plan today)</Eq><Eq>worth up to = highest p with buy gain(p) &gt; $1K/mo   (bisection between 20% and 4× the offer)</Eq>Gain is zero where that chip's existing offers aren't fully used. A chip with no compiled model can't be valued until it's compiled.</>],
            ["Vendor price and availability", <><Eq>price = list price × (reference rate ÷ median neocloud list price for that chip)        available in month m = base × tightness × (1 + supply growth)^m</Eq>Base availability is an illustrative rule (hyperscaler 48, neocloud 64 per chip, scaled by scarcity; ASIC capacity set directly) — replace with real quotes.</>],
            ["Prefill/decode split", <><Eq>split cost = [ prefill $/hr × prompt seconds per output token + decode $/hr ÷ (decode-only tokens/s at the tier speed) ] × (1 + KV transfer overhead)</Eq>The cheapest prefill chip and the cheapest decode chip are chosen independently.</>],
          ]} footnote="Levers are valued one at a time for the inspected month. They are not additive: two pairs compiled for the same scarce chip compete for the same accelerators, so re-rank after each one (click 'Compile it')." />
        </>)}

        {/* ═══════════════════════════ 5. RISK ═══════════════════════════ */}
        {tab === "risk" && rs && (<>
          <TabHeader title="Risk" sub="what if the workload changes?"
            question="If our customers' workloads shift — more agents, longer prompts, faster tiers, bigger models, lost customers — what happens to revenue, margin and the fleet we need?"
            bullets={[
              ["Re-plan, don't extrapolate", "every scenario changes the customer profiles and re-runs the full 12-month plan: different models fit different chips, longer prompts eat memory and compute, faster tiers cut tokens per accelerator, and scarce supply decides what can be served at all."],
              ["Sensitivity", "the tornado moves one workload driver at a time, both ways, and ranks them by how much 12-month margin swings."],
              ["Price risk", "below the workload scenarios: a Monte Carlo of GPU-hour prices with a futures hedge, and a backtest of switching rules on real daily prices."],
            ]} />
          <Using items={[[`${profiles.length} profiles`, "workload"], ["plan, price card, budget and limits", "plan"], ["compiled pairs and market supply", "grow"]]} />

          {(() => { const worst = [...rs.scens].sort((a, b) => a.r.margin - b.r.margin)[0], bestS = [...rs.scens].sort((a, b) => b.r.margin - a.r.margin)[0], top = rs.drivers[0];
            return (<>
              <SectionLabel>Result — 12-month gross margin under different workloads</SectionLabel>
              <KpiRow>
                <Metric label="Base case" value={fmtUSD(rs.base.margin)} sub={`${rs.base.revenue ? Math.round(rs.base.margin / rs.base.revenue * 100) : 0}% of ${fmtUSD(rs.base.revenue)} revenue`} />
                <Metric label="Most damaging scenario" value={sgnUSD(worst.r.margin - rs.base.margin)} accent={NEG} sub={worst.label} />
                <Metric label="Biggest upside" value={sgnUSD(bestS.r.margin - rs.base.margin)} accent={bestS.r.margin >= rs.base.margin ? GOOD : NEG} sub={bestS.label} />
                <Metric label="Most sensitive driver" value={top.label} sub={`margin swings ${fmtUSD(Math.abs(top.hi - top.lo))} across the range`} />
                <Metric label="Expected 12-month cost" value={fmtUSD(frontierH[0].mean)} sub={`GPU-price risk · P95 ${fmtUSD(frontierH[0].p95)}`} />
              </KpiRow>
            </>); })()}

          <Panel letter="A" title="Workload scenarios — the whole year re-planned" note={<>Each row changes the workload as described and re-runs the {SCENARIOS[scen][0].toLowerCase()} 12-month plan with today's supply, compiled pairs, budget and price card. Fleet = accelerators the plan runs in {monthLabel(FC)}, with the chip whose count changes most vs base. Served below 100% is demand no available chip can serve at a profit.</>}>
            <div style={{ overflowX: "auto" }}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Scenario</th><th style={th()}>Revenue</th><th style={th()}>Gross margin</th><th style={th()}>vs base</th><th style={th()}>Margin</th><th style={th()}>Served</th><th style={th()}>Fleet {monthLabel(FC)}</th></tr></thead>
                <tbody>{[{ key: "base", label: "Base case", what: "Workload as on the Workload tab", r: rs.base }, ...rs.scens].map((s, i) => { const d = s.r.margin - rs.base.margin, sh = fleetShift(rs.base, s.r);
                  return (<tr key={s.key} style={{ background: i === 0 ? "#e3edf6" : zebra(i) }}>
                    <td style={td()}><b>{s.label}</b><div style={{ fontSize: 12, color: INK3 }}>{s.what}</div></td>
                    <td style={td({ textAlign: "right" })}>{fmtUSD(s.r.revenue)}</td>
                    <td style={td({ textAlign: "right", fontWeight: 700, color: s.r.margin >= 0 ? INK : NEG })}>{fmtUSD(s.r.margin)}</td>
                    <td style={td({ textAlign: "right", fontWeight: 700, color: i === 0 ? INK4 : d >= 0 ? GOOD : NEG })}>{i === 0 ? "—" : sgnUSD(d)}</td>
                    <td style={td({ textAlign: "right", color: INK2 })}>{s.r.revenue ? Math.round(s.r.margin / s.r.revenue * 100) + "%" : "—"}</td>
                    <td style={td({ textAlign: "right", color: s.r.served < 0.95 ? GOLD : INK2 })}>{(s.r.served * 100).toFixed(0)}%</td>
                    <td style={td({ textAlign: "right" })}>{s.r.gpus.toLocaleString()}<div style={{ fontSize: 12, color: INK3, whiteSpace: "nowrap" }}>{i === 0 ? "accelerators" : sh}</div></td>
                  </tr>); })}</tbody>
              </table>
            </div>
          </Panel>

          <Panel letter="B" title="Which workload driver matters most — 12-month margin swing" style={{ marginTop: 16 }} note="Each driver is moved to its low and high value with everything else at base; bars show the change in 12-month gross margin (lighter bar = low value, darker = high). Sorted by total swing. Note the price card: cached input is billed at ~2% of the input price, so higher cache hit rates are a discount to customers that costs more revenue than the compute it saves. Prompt length cuts both ways: more billed input per request, but more prompt compute and KV memory per user, which can push a workload off the chips it fit on — so the effect isn't monotonic.">
            <Tornado rows={rs.drivers.map(d => ({ label: d.label, low: d.lo, high: d.hi, lowLabel: d.loL, highLabel: d.hiL }))} fmt={sgnUSD} />
          </Panel>

          <Panel letter="C" title="Build your own scenario" style={{ marginTop: 16 }} note="Change one profile or all of them; the year is re-planned live. Compare against the base case on the right.">
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(300px, 100%), 1fr))", gap: 22 }}>
              <div style={{ display: "grid", gap: 12 }}>
                <SelectField label="Apply to" value={cs.target} onChange={v => setCs(c => ({ ...c, target: v }))} options={[{ value: "all", label: "All profiles" }, ...profiles.map(p => ({ value: p.key, label: p.label }))]} />
                <SliderField label="Volume" value={cs.vol} onChange={v => setCs(c => ({ ...c, vol: v }))} min={25} max={300} step={5} fmtFn={v => v + "% of today"} />
                <SliderField label="Monthly growth" value={cs.growth} onChange={v => setCs(c => ({ ...c, growth: v }))} min={0} max={300} step={10} fmtFn={v => v + "% of forecast"} />
                <SliderField label="Prompt length" value={cs.isl} onChange={v => setCs(c => ({ ...c, isl: v }))} min={25} max={400} step={25} fmtFn={v => (v / 100).toFixed(2) + "× input tokens"} />
                <SliderField label="Shift to Fast tier" value={cs.fast} onChange={v => setCs(c => ({ ...c, fast: v }))} min={-30} max={40} step={5} fmtFn={v => (v > 0 ? "+" : "") + v + " pts"} />
                <SliderField label="Prompt-cache hit rate" value={cs.cache} onChange={v => setCs(c => ({ ...c, cache: v }))} min={-50} max={50} step={5} fmtFn={v => (v > 0 ? "+" : "") + v + " pts"} />
                <SliderField label="Tier prices" value={cs.price} onChange={v => setCs(c => ({ ...c, price: v }))} min={-50} max={50} step={5} fmtFn={v => fmtPct(v, 0)} />
                <SelectField label="Model" value={cs.model} onChange={v => setCs(c => ({ ...c, model: v }))} options={[{ value: "", label: "Keep each workload's model" }, ...Object.entries(MODELS).map(([k, m]) => ({ value: k, label: "Switch to " + m.label }))]} />
                <div><Pill onClick={() => setCs(CS0)}>Reset</Pill></div>
              </div>
              <div>
                <table style={table}>
                  <thead><tr><th style={th("left")}>12 months</th><th style={th()}>Base</th><th style={th()}>Scenario</th><th style={th()}>Change</th></tr></thead>
                  <tbody>{[["Revenue", "revenue", fmtUSD], ["Compute cost", "cost", fmtUSD], ["Gross margin", "margin", fmtUSD], ["Margin %", x => x.revenue ? x.margin / x.revenue * 100 : 0, v => v.toFixed(0) + "%"], ["Demand served", x => x.served * 100, v => v.toFixed(1) + "%"], [`Accelerators, ${monthLabel(FC)}`, "gpus", v => Math.round(v).toLocaleString()]].map(([lab, k, f], i) => {
                    const g = x => (typeof k === "function" ? k(x) : x[k]), a = g(rs.base), b = g(custom), d = b - a;
                    return (<tr key={lab} style={{ background: zebra(i) }}>
                      <td style={td({ fontWeight: 600 })}>{lab}</td>
                      <td style={td({ textAlign: "right", color: INK2 })}>{f(a)}</td>
                      <td style={td({ textAlign: "right", fontWeight: 700 })}>{f(b)}</td>
                      <td style={td({ textAlign: "right", color: Math.abs(d) < 1e-9 ? INK4 : (k === "cost" ? d < 0 : d > 0) ? GOOD : k === "gpus" ? INK2 : NEG })}>{Math.abs(d) < 1e-9 ? "—" : (d > 0 ? "+" : "−") + f(Math.abs(d))}</td>
                    </tr>); })}</tbody>
                </table>
                <div style={{ marginTop: 16 }}>
                  <Composition cols={[[`Base fleet, ${monthLabel(FC)}`, shares(Object.entries(rs.base.byChip), ([c]) => shortOf(c), ([, g]) => g)], [`Scenario fleet, ${monthLabel(FC)}`, shares(Object.entries(custom.byChip), ([c]) => shortOf(c), ([, g]) => g)]]} />
                </div>
              </div>
            </div>
          </Panel>

          <SectionLabel>Price risk — the GPU-hour market</SectionLabel>
          <Grid min={520}>
            <Panel letter="D" title="Monthly cost fan — unhedged vs hedged" note={`P10–P90 band of simulated monthly cost for the base plan. Navy = unhedged; green = ${hedge}% of GPU-hours locked with futures at a ${fwdPremium}% forward premium.`}>
              <LineChart xType="num" xFmt={v => monthLabel(Math.round(v))} yFmt={fmtUSD} height={250}
                series={[
                  { key: "u90", label: "unhedged P90", color: ACC, dash: "4,3", points: fanU.map((f, m) => [m + 1, f.p90]) },
                  { key: "u50", label: "unhedged P50", color: ACC, points: fanU.map((f, m) => [m + 1, f.p50]) },
                  { key: "u10", label: "unhedged P10", color: ACC, dash: "4,3", points: fanU.map((f, m) => [m + 1, f.p10]) },
                  { key: "h90", label: "hedged P90", color: GOOD, dash: "4,3", points: fanH.map((f, m) => [m + 1, f.p90]) },
                  { key: "h10", label: "hedged P10", color: GOOD, dash: "4,3", points: fanH.map((f, m) => [m + 1, f.p10]) },
                ]} />
            </Panel>
            <Panel letter="E" title="How much to hedge — expected cost vs tail risk" note={`Score = expected cost + ${riskAversion} × (CVaR − expected); the green row minimises it (recommended: ${bestH.h}%). More hedging narrows the tail until over-hedging bites when demand falls.`}>
              <table style={table}>
                <thead><tr><th style={th("left")}>Locked</th><th style={th()}>Expected</th><th style={th()}>P95</th><th style={th()}>CVaR 95</th><th style={th()}>Score</th></tr></thead>
                <tbody>{frontierH.map((r, i) => (
                  <tr key={r.h} style={{ background: r.h === bestH.h ? GOOD_BG : r.h === hedge ? "#e3edf6" : zebra(i) }}>
                    <td style={td({ fontWeight: r.h === bestH.h ? 700 : 400 })}>{r.h}%</td>
                    <td style={td({ textAlign: "right" })}>{fmtUSD(r.mean)}</td>
                    <td style={td({ textAlign: "right" })}>{fmtUSD(r.p95)}</td>
                    <td style={td({ textAlign: "right" })}>{fmtUSD(r.cvar95)}</td>
                    <td style={td({ textAlign: "right", fontWeight: 600 })}>{fmtUSD(r.score)}</td>
                  </tr>))}</tbody>
              </table>
            </Panel>
          </Grid>

          <Grid min={520} style={{ marginTop: 16 }}>
            <Panel letter="F" title={`Backtest — switching rules on real daily prices (${bt.days} days)`}
              note={<>Replays {fmtTok(bt.vol)} reference tokens/day of on-demand capacity on the daily price index, starting on {shortOf(bt.baseline)}. Each move costs ${fmtBig(fee)}. Savings are against staying put.</>}>
              <LineChart series={bt.pols.slice(1).map((p, k) => ({ key: p.name, label: p.name.split(" (")[0], color: [ACC, "#eb6834", INK4][k], dash: k === 2 ? "4,3" : undefined, points: p.rows.map(r => [r.date, r.cum]) }))} yFmt={fmtUSD} zeroLine height={220} />
              <table style={{ ...table, marginTop: 10 }}>
                <thead><tr><th style={th("left")}>Policy</th><th style={th()}>Moves</th><th style={th()}>vs staying put</th><th style={th()}>vs hindsight</th></tr></thead>
                <tbody>{bt.pols.map((p, i) => (
                  <tr key={p.name} style={{ background: zebra(i) }}>
                    <td style={td({ fontSize: 13 })}>{p.name}</td>
                    <td style={td({ textAlign: "right" })}>{p.switches}</td>
                    <td style={td({ textAlign: "right", fontWeight: 600, color: bt.pols[0].cost - p.cost > 0 ? GOOD : bt.pols[0].cost - p.cost < 0 ? NEG : INK })}>{fmtUSD(bt.pols[0].cost - p.cost)}</td>
                    <td style={td({ textAlign: "right", color: INK2 })}>{fmtUSD(p.cost - bt.pols[3].cost)}</td>
                  </tr>))}</tbody>
              </table>
            </Panel>
            <Panel letter="G" title={`Index price trend — ${TIER_LABEL[idxTier]} $/hr by chip`} note="Daily index (median across providers) that the backtest replays.">
              <LineChart series={MARKET.filter(c => DATA.prices[idxTier]?.[c]).map(c => ({ key: c, label: shortOf(c), color: colorOf(c), points: DATA.prices[idxTier][c] }))} yFmt={v => "$" + v.toFixed(2)} height={220} />
            </Panel>
          </Grid>

          <SectionLabel>Inputs</SectionLabel>
          <InputGroup title="Price uncertainty">
            <InputCard><SliderField label="Demand volatility" value={demandVol} onChange={setDemandVol} min={0} max={30} step={1} fmtFn={v => v + "%/mo"} hint="Monthly standard deviation of demand around the forecast." /></InputCard>
            <InputCard><SliderField label="Price volatility" value={pVol} onChange={setPriceVolPct} min={0} max={30} step={0.5} fmtFn={v => v + "%/mo"} hint={`Default = realized volatility of the Compute Desk daily index (${histVol.toFixed(1)}%/mo).`} /></InputCard>
            <InputCard><SliderField label="Price drift" value={priceDrift} onChange={setPriceDrift} min={-5} max={5} step={0.5} fmtFn={v => fmtPct(v, 1) + "/mo"} hint="Expected monthly change in GPU-hour prices." /></InputCard>
          </InputGroup>
          <InputGroup title="Hedging">
            <InputCard><SliderField label="Share of GPU-hours locked" value={hedge} onChange={setHedge} min={0} max={100} step={10} fmtFn={v => v + "%"} hint="Shown in panel D; panel E scans every level." /></InputCard>
            <InputCard><SliderField label="Forward premium" value={fwdPremium} onChange={setFwdPremium} min={-10} max={15} step={0.5} fmtFn={v => fmtPct(v, 1)} hint="Futures price vs today's spot." /></InputCard>
            <InputCard><SliderField label="Resale recovery" value={recovery} onChange={setRecovery} min={0} max={100} step={5} fmtFn={v => v + "%"} hint="Share of spot price recovered when reselling locked hours we don't need." /></InputCard>
            <InputCard><SliderField label="Risk aversion" value={riskAversion} onChange={setRiskAversion} min={0} max={3} step={0.25} fmtFn={v => v.toFixed(2)} hint="Weight on the tail (CVaR − expected) when picking the hedge." /></InputCard>
          </InputGroup>
          <InputGroup title="Backtest">
            <InputCard><SliderField label="Switching threshold" value={threshold} onChange={setThreshold} min={0} max={50} step={0.5} fmtFn={v => v + "%"} hint="Move only when another chip is this much cheaper." /></InputCard>
            <InputCard><SliderField label="Switching cost per move" value={fee} onChange={setFee} min={0} max={100000} step={500} fmtFn={v => "$" + fmtBig(v)} hint="With our compiler, re-targeting is cheap; the cost is mostly cutover and validation." /></InputCard>
            <InputCard><Field label="Index price type"><div style={{ display: "flex", gap: 6 }}>{TIERS.map(t => <Pill key={t} active={idxTier === t} onClick={() => setIdxTier(t)}>{TIER_LABEL[t]}</Pill>)}</div><Hint>For panel G.</Hint></Field></InputCard>
          </InputGroup>
          <Derivation steps={[
            ["Workload scenarios", <>A scenario edits the profiles (volume, growth, prompt length, tier mix, cache hit rate, model) and/or the price card, then repeats everything on the Economics & plan tab for months 1–12: new throughput per chip and tier, new demand bands, the same supply, ports, budget and limits.<Eq>Δ margin = Σ₁₂ margin(scenario) − Σ₁₂ margin(base)</Eq></>],
            ["Tier shift", <>Moving x points to Fast takes them from Economy first, then Standard (negative x moves Fast back to Standard). Only profiles that already sell a Fast tier are shifted.</>],
            ["Simulated price paths", <>Monthly log changes: <Eq>demand: σ_D·z₁ − σ_D²/2        price: μ + σ_P·(ρ z₁ + √(1−ρ²) z₂) − σ_P²/2</Eq>with ρ = 0.3. Cost in month m = plan cost × demand multiple × price multiple.</>],
            ["Hedged cost and hedge ratio", <>Lock a share h of the planned GPU-hours at forward price F = spot × (1 + premium):<Eq>cost = plan × [ h·F + max(D − h, 0)·P − max(h − D, 0)·P·recovery ]        score(h) = E[cost] + λ × (CVaR₉₅ − E[cost])</Eq></>],
            ["Switching policies", <>Threshold: move when today's cheapest is more than the threshold cheaper. Forecast: project each chip's cost 7 days ahead from its 7-day trend. Hindsight: always on the cheapest chip, never paying to switch.</>],
          ]} footnote="Scenarios hold supply, compiled pairs and prices fixed, so they isolate the workload effect. The Monte Carlo scales the base plan rather than re-optimizing every path, so it slightly overstates cost in bad paths." />
        </>)}
      </div>
    </div>
  );
}
