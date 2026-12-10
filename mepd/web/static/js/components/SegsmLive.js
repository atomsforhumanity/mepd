// Single-ended GSM, live (mepd.segsm_discover.LiveWalk, streams of kind "segsm"): one run's walk from its start
// toward the other end. Each string grows node by node along its driving coordinates (bonds to break, solid
// red; bonds to form, dashed blue), stops past one barrier, and splits at a minimum where the next string starts.
//
// One picture per question:
//   the walk strip    which strings ran, how many bond changes each still had to make, where each one split;
//   the molecule      the chosen node with its driven bonds and their lengths;
//   the gauges        each driven bond of the chosen string: where it started, where it is now, where it is done;
//   the profile       energy (top lane) and every driven bond's length (bottom lane) against the real path length
//                     in Angstrom, summed node to node along the whole walk: a growing string pushes the axis out,
//                     a node that moves far sits far from its neighbour, and each split point lies where its
//                     minimization took it (the dotted drop).
// A finished string replays its growth once (not under prefers-reduced-motion); the replay rebuilds the walk.
import { html, useEffect, useLayoutEffect, useMemo, useRef, useState } from '../lib.js';
import { cssVar } from './ReactorLive.js';

// Covalent radii (Angstrom): where a bond to form is made, and where one to break is gone.
const RADII = { H: 0.31, B: 0.84, C: 0.76, N: 0.71, O: 0.66, F: 0.57, Si: 1.11, P: 1.07, S: 1.05, Cl: 1.02, Br: 1.2, I: 1.39,
  Li: 1.28, Na: 1.66, Mg: 1.41, Al: 1.21, K: 2.03, Ca: 1.76, Fe: 1.32, Ni: 1.24, Cu: 1.32, Zn: 1.22, Pd: 1.39, Pt: 1.36 };
const bondLength = (a, b) => 1.15 * ((RADII[a] || 1.0) + (RADII[b] || 1.0));
const brokenAt = (a, b) => 1.3 * bondLength(a, b);

const STEP_MS = 110;      // one growth snapshot in a replay
const HOLD_MS = 650;      // the finished string, before the next one starts

function runsOf(progress) {
  const out = [];
  for (const [name, st] of Object.entries(progress?.streams || {})) {
    if (st.kind !== 'segsm' || !st.data) continue;
    out.push({ id: name, ...st.data, updated: st.updated || 0, finished: !!st.finished });
  }
  return out.sort((a, b) => String(a.tag).localeCompare(String(b.tag), undefined, { numeric: true }));
}

const fmt = (v, d = 1) => (v == null ? '–' : `${v >= 0 ? '' : '−'}${Math.abs(v).toFixed(d)}`);
const atomName = (sym, i) => `${sym[i]}${i + 1}`;
const pairName = (sym, key) => { const [i, j] = key.split('-').map(Number); return `${atomName(sym, i)}–${atomName(sym, j)}`; };
const splitWord = (sp, run) => (sp.conformer ? 'new conformer' : sp.label === 'A' ? 'back to start' : sp.label === 'B' ? run.target_label : (sp.smiles || 'intermediate'));

function stillPreferred() {
  try { return !window.matchMedia('(prefers-reduced-motion: no-preference)').matches; } catch (e) { return false; }
}

// Path length (Angstrom) at each node when the payload has none (older streams): consecutive frames, centred only.
function arcOf(st) {
  if (Array.isArray(st.arc) && st.arc.length) return st.arc;
  const fr = st.frames;
  if (!fr || !fr.length) return null;
  const out = [0];
  for (let k = 1; k < fr.length; k += 1) {
    const a = fr[k - 1], b = fr[k], n = a.length / 3;
    const ca = [0, 0, 0], cb = [0, 0, 0];
    for (let i = 0; i < n; i += 1) for (let c = 0; c < 3; c += 1) { ca[c] += a[3 * i + c] / n; cb[c] += b[3 * i + c] / n; }
    let s = 0;
    for (let i = 0; i < n; i += 1) for (let c = 0; c < 3; c += 1) s += ((b[3 * i + c] - cb[c]) - (a[3 * i + c] - ca[c])) ** 2;
    out.push(out[k - 1] + Math.sqrt(s));
  }
  return out;
}

// Eases a few numbers (the axes' ranges) toward new values, so a growing string pushes the axis out smoothly.
function useEased(target, ms = 260) {
  const [val, setVal] = useState(target);
  const cur = useRef(target);
  const raf = useRef(0);
  const key = target.map((x) => x.toFixed(3)).join(',');
  useEffect(() => {
    cancelAnimationFrame(raf.current);
    const from = cur.current;
    if (stillPreferred() || from.length !== target.length) { cur.current = target; setVal(target); return undefined; }
    const t0 = performance.now();
    const tick = (t) => {
      const k = Math.min(1, (t - t0) / ms), e = 1 - (1 - k) ** 3;
      const v = target.map((x, i) => from[i] + (x - from[i]) * e);
      cur.current = v; setVal(v);
      if (k < 1) raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf.current);
  }, [key]);
  return val;
}

function useWidth(ref, fallback) {
  const [w, setW] = useState(fallback);
  useLayoutEffect(() => {
    if (!ref.current) return undefined;
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, Math.round(e.contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return w;
}

const niceStep = (span, n) => {
  const raw = span / Math.max(1, n), p = 10 ** Math.floor(Math.log10(raw || 1));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) || 10 * p;
};

// ---------------------------------------------------------------- the walk laid out on the path length

// a polyline's points cut where node n to n + 1 is a jump (`jumps`, a Set of n): the computed pieces only
const pieces = (arr, jumps) => {
  const out = [[]];
  for (const p of arr) {
    out[out.length - 1].push(p);
    if (jumps.has(p.n)) out.push([]);
  }
  return out.filter((r) => r.length > 1);
};

// strings (as shown) -> [{s, x0, pts:[{s, n, x, e}], cut, endX, split, splitX, peak, dist:{key: [{x, d, n}]}, drive, jumps}]
function layoutWalk(strings) {
  const out = [];
  let off = 0;
  strings.forEach((st, s) => {
    const E = st.energies || [];
    let A = st.arcShown || arcOf(st);
    if (!A) A = E.map((_, n) => n * 0.5);
    if (A.length < E.length) {
      const step = A.length > 1 ? A[A.length - 1] / (A.length - 1) : 0.5;
      A = [...A];
      while (A.length < E.length) A.push(A[A.length - 1] + step);
    }
    const pts = E.map((e, n) => ({ s, n, x: off + A[n], e }));
    const cut = st.split ? Math.min(Math.max(0, st.split.image ?? E.length - 1), E.length - 1) : E.length - 1;
    const endX = pts.length ? pts[cut].x : off;
    const splitX = endX + (st.split?.relax || 0);
    let peak = null;
    for (const p of pts.slice(0, cut + 1)) if (p.e != null && (peak == null || p.e > peak.e)) peak = p;
    const dist = {};
    for (const [key, series] of Object.entries(st.dist || {})) {
      dist[key] = series.slice(0, pts.length).map((d, n) => ({ x: pts[n].x, d, n }));
    }
    // node n to n + 1 not computed (a conformer change before the climb): drawn as a gap, not as a path
    const jumps = new Set((st.jumps || []).filter((n) => n >= 0 && n < pts.length - 1));
    out.push({ s, x0: off, pts, cut, endX, split: st.split, splitX, peak, dist, drive: st.drive, jumps });
    off = st.split ? splitX : endX;
  });
  return out;
}

// ---------------------------------------------------------------- 3D

function Molecule({ symbols, frame, drive, runId }) {
  const host = useRef(null);
  const viewer = useRef(null);
  const fitted = useRef(null);
  useEffect(() => {
    if (!window.$3Dmol || !host.current) return undefined;
    viewer.current = window.$3Dmol.createViewer(host.current, { backgroundColor: cssVar('--viewer-bg', '#fff'), antialias: true });
    return () => { try { viewer.current?.clear(); } catch (e) { /* gone */ } viewer.current = null; };
  }, []);
  useEffect(() => {
    const v = viewer.current;
    if (!v || !frame) return;
    v.removeAllModels(); v.removeAllShapes(); v.removeAllLabels();
    const lines = [String(symbols.length), ''];
    for (let a = 0; a < symbols.length; a += 1) lines.push(`${symbols[a]} ${frame[3 * a]} ${frame[3 * a + 1]} ${frame[3 * a + 2]}`);
    const m = v.addModel(`${lines.join('\n')}\n`, 'xyz');
    m.setStyle({}, { stick: { radius: 0.12 }, sphere: { scale: 0.24 } });
    const at = (i) => ({ x: frame[3 * i], y: frame[3 * i + 1], z: frame[3 * i + 2] });
    const brk = cssVar('--danger', '#b23b3b'), frm = cssVar('--accent', '#3868b8');
    for (const [kind, color] of [['break', brk], ['add', frm]]) {
      for (const [i, j] of drive?.[kind] || []) {
        const a = at(i), b = at(j);
        v.addCylinder({ start: a, end: b, radius: kind === 'break' ? 0.075 : 0.06, color, dashed: kind === 'add',
          dashLength: 0.18, gapLength: 0.14, fromCap: 1, toCap: 1 });
      }
    }
    // No text on the molecule (Jan: the distance and atom labels were noise): the colored bonds say what is driven.
    if (fitted.current !== runId) { v.zoomTo(); v.zoom(1.1); fitted.current = runId; }   // once per string
    v.render();
  }, [symbols, frame, drive, runId]);
  return html`<div ref=${host} class="segsm-mol"></div>`;
}

// ---------------------------------------------------------------- energy and bonds against the path length

function WalkProfile({ run, strings, sel, onPick, growing, tip }) {
  const wrap = useRef(null);
  const W = useWidth(wrap, 560);
  const press = useRef(false);
  const phone = W < 480;
  const L = 40, R = phone ? 12 : 48, T = 20, HE = phone ? 150 : 190, GAP = 14, HD = phone ? 64 : 84, B = 30;
  const H = T + HE + GAP + HD + B;
  const sym = run.symbols || [];
  const lay = useMemo(() => layoutWalk(strings), [strings]);
  const pts = lay.flatMap((g) => g.pts);
  const es = [...pts.map((p) => p.e), ...lay.map((g) => g.split?.energy)].filter((e) => e != null);
  const ds = lay.flatMap((g) => Object.values(g.dist).flatMap((a) => a.map((q) => q.d)));
  let lo = es.length ? Math.min(...es) : 0, hi = es.length ? Math.max(...es) : 10;
  if (hi - lo < 10) { const m = (hi + lo) / 2; lo = m - 5; hi = m + 5; }
  const ep = (hi - lo) * 0.08;
  const xEnd = Math.max(0.5, ...lay.map((g) => Math.max(g.splitX, g.pts.length ? g.pts[g.pts.length - 1].x : 0)));
  const dlo = ds.length ? Math.max(0, Math.min(...ds) - 0.2) : 0.8, dhi = ds.length ? Math.max(...ds) + 0.2 : 3.5;
  const [xMax, eLo, eHi, dLo, dHi] = useEased([xEnd * 1.02, lo - ep, hi + ep * 2, dlo, dhi]);
  const X = (x) => L + (x / xMax) * (W - L - R);
  const Y = (e) => T + (1 - (e - eLo) / (eHi - eLo)) * HE;
  const D0 = T + HE + GAP;
  const YD = (d) => D0 + (1 - (d - dLo) / (dHi - dLo)) * HD;
  const xStep = niceStep(xMax, phone ? 4 : 7);
  const xTicks = []; for (let v = 0; v <= xMax + 1e-9; v += xStep) xTicks.push(+v.toFixed(6));
  const eStep = niceStep(eHi - eLo, 4);
  const eTicks = []; for (let v = Math.ceil(eLo / eStep) * eStep; v <= eHi; v += eStep) eTicks.push(v);
  const dStep = niceStep(dHi - dLo, 2);
  const dTicks = []; for (let v = Math.ceil(dLo / dStep) * dStep; v <= dHi; v += dStep) if (YD(v) > D0 + 10) dTicks.push(+v.toFixed(3));
  const selP = sel ? pts.find((p) => p.s === sel.s && p.n === sel.n) : null;
  const tipP = tip ? pts.find((p) => p.s === tip.s && p.n === tip.n) : null;
  const nearest = (ev) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const fx = ((ev.clientX - r.left) / r.width) * W;
    let best = null;
    for (const p of pts) if (best == null || Math.abs(X(p.x) - fx) < Math.abs(X(best.x) - fx)) best = p;
    return best;
  };
  const down = (ev) => {
    press.current = true;
    try { ev.currentTarget.setPointerCapture(ev.pointerId); } catch (e) { /* ok */ }
    const p = nearest(ev); if (p) onPick({ s: p.s, n: p.n });
  };
  const move = (ev) => {
    if (!press.current) return;
    const p = nearest(ev);
    if (p && !(selP && p.s === selP.s && p.n === selP.n)) onPick({ s: p.s, n: p.n });
  };
  const up = () => { press.current = false; };
  const key = (ev) => {
    const k = selP ? pts.indexOf(selP) : pts.length - 1;
    const to = { ArrowLeft: k - 1, ArrowRight: k + 1, Home: 0, End: pts.length - 1 }[ev.key];
    if (to == null) return;
    ev.preventDefault();
    const p = pts[Math.max(0, Math.min(pts.length - 1, to))];
    if (p) onPick({ s: p.s, n: p.n });
  };
  const line = (arr) => arr.filter((p) => p.e != null).map((p) => `${X(p.x).toFixed(1)},${Y(p.e).toFixed(1)}`).join(' ');
  const selS = tipP ? tipP.s : selP ? selP.s : lay.length - 1;
  // the chosen string's bond names at the right end of their lines, pushed apart so they do not overlap
  const names = {};
  if (!phone && lay[selS]) {
    const ends = Object.entries(lay[selS].dist).map(([k, arr]) => arr.length && { k, x: X(arr[arr.length - 1].x) + 4, y: YD(arr[arr.length - 1].d) + 3.5 }).filter(Boolean)
      .sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i += 1) if (ends[i].y - ends[i - 1].y < 11) ends[i].y = ends[i - 1].y + 11;
    for (const q of ends) names[q.k] = q;
  }
  if (!pts.length) return html`<div ref=${wrap} class="segsm-plot muted small">Waiting for the first string…</div>`;
  return html`<div ref=${wrap} class="segsm-plot">
    <svg viewBox=${`0 0 ${W} ${H}`} width=${W} height=${H} class="segsm-profile" tabIndex="0" role="img"
      aria-label=${`Energy and driven bond lengths along ${xEnd.toFixed(1)} Å of path. Arrow keys move between nodes.`}
      onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onKeyDown=${key}>
      ${lay.map((g) => {
        const x0 = X(g.x0), x1 = X(Math.max(g.splitX, g.pts.length ? g.pts[g.pts.length - 1].x : g.x0));
        return html`<g key=${`b${g.s}`}>
          <rect x=${x0} y=${T - 16} width=${Math.max(0, x1 - x0)} height=${HE + GAP + HD + 16} class=${`segsm-band ${g.s % 2 ? 'odd' : ''} ${g.s === selS ? 'on' : ''} ${lay.length === 1 ? 'only' : ''}`} />
          ${x1 - x0 > 12 && html`<text x=${(x0 + x1) / 2} y=${T - 5} text-anchor="middle" class=${`segsm-band-n ${g.s === selS ? 'on' : ''}`}>${g.s + 1}</text>`}
        </g>`;
      })}
      ${eTicks.map((v) => html`<g key=${`e${v}`}><line x1=${L} x2=${W - R} y1=${Y(v)} y2=${Y(v)} class="segsm-rule" />
        <text x=${L - 5} y=${Y(v) + 3.5} text-anchor="end" class="segsm-tick">${fmt(v, 0)}</text></g>`)}
      <text x=${4} y=${T - 5} class="segsm-unit">kcal/mol</text>
      ${dTicks.map((v) => html`<g key=${`d${v}`}><line x1=${L} x2=${W - R} y1=${YD(v)} y2=${YD(v)} class="segsm-rule" />
        <text x=${L - 5} y=${YD(v) + 3.5} text-anchor="end" class="segsm-tick">${v.toFixed(1)}</text></g>`)}
      <text x=${4} y=${D0 - 3} class="segsm-unit"><title>length of each driven bond, Å</title>bond, Å</text>
      ${xTicks.map((v) => html`<g key=${`x${v}`}><line x1=${X(v)} x2=${X(v)} y1=${H - B} y2=${H - B + 4} class="segsm-axis" />
        <text x=${X(v)} y=${H - B + 15} text-anchor="middle" class="segsm-tick">${+v.toFixed(2)}</text></g>`)}
      <line x1=${L} x2=${W - R} y1=${H - B} y2=${H - B} class="segsm-axis" />
      <text x=${W - R} y=${H - 2} text-anchor="end" class="segsm-unit"><title>summed distance between consecutive nodes (all atoms, Cartesian, each pair superposed)</title>path length, Å</text>

      ${lay.map((g) => Object.entries(g.dist).map(([k, arr]) => {
        const kind = (g.drive?.break || []).some(([i, j]) => `${i}-${j}` === k) ? 'break' : 'add';
        return html`<g key=${`dl${g.s}-${k}`} class=${`segsm-dl ${kind} ${g.s === selS ? 'on' : ''}`}>
          <title>${kind === 'break' ? 'break' : 'form'} ${pairName(sym, k)}</title>
          ${pieces(arr, g.jumps).map((r, i) => html`<polyline key=${i} points=${r.map((q) => `${X(q.x).toFixed(1)},${YD(q.d).toFixed(1)}`).join(' ')} />`)}
          ${g.s === selS && names[k] && html`<text x=${names[k].x} y=${names[k].y} class="segsm-dl-name">${pairName(sym, k)}</text>`}
        </g>`;
      }))}

      ${lay.map((g) => {
        const live = growing && g.s === lay.length - 1 && !g.split;
        const kept = g.pts.slice(0, g.cut + 1), over = g.pts.slice(g.cut);
        const last = g.pts[g.cut];
        return html`<g key=${`l${g.s}`} class=${`segsm-e ${g.s === selS ? 'on' : ''} ${live ? 'live' : ''}`}>
          ${over.length > 1 && pieces(over, g.jumps).map((r, i) => html`<polyline key=${`o${i}`} points=${line(r)} class="segsm-e-over" />`)}
          ${pieces(kept, g.jumps).map((r, i) => html`<polyline key=${`k${i}`} points=${line(r)} class="segsm-e-line" />`)}
          ${[...g.jumps].map((n) => {
            const a = g.pts[n], b = g.pts[n + 1];
            return a && b && a.e != null && b.e != null && html`<line key=${`j${n}`} x1=${X(a.x)} y1=${Y(a.e)} x2=${X(b.x)} y2=${Y(b.e)} class="segsm-e-jump"><title>not computed: another conformer of the start</title></line>`;
          })}
          ${g.pts.map((p) => p.e != null && html`<circle key=${p.n} cx=${X(p.x)} cy=${Y(p.e)} r=${g.s === selS ? 2.6 : 1.8} class="segsm-e-node" />`)}
          ${g.peak && g.peak.n > 0 && g.peak.n < g.pts.length - 1 && X(g.endX) - X(g.x0) > 26 && html`<text x=${X(g.peak.x)} y=${Y(g.peak.e) - 8} text-anchor="middle" class="segsm-peak">${fmt(g.peak.e)}</text>`}
          ${g.split && g.split.energy != null && last && last.e != null && html`<line x1=${X(g.endX)} y1=${Y(last.e)} x2=${X(g.splitX)} y2=${Y(g.split.energy)} class="segsm-relax" />`}
        </g>`;
      })}
      ${pts[0] && pts[0].e != null && html`<rect x=${X(0) - 4} y=${Y(pts[0].e) - 4} width="8" height="8" class="segsm-start-mark"><title>${run.start_label}</title></rect>`}
      ${lay.map((g) => {
        if (!g.split || g.split.energy == null) return null;
        const cx = X(g.splitX), cy = Y(g.split.energy), r = 6;
        const cls = g.split.label === 'A' && !g.split.conformer ? 'ret' : g.split.label === 'B' ? 'end' : '';
        return html`<g key=${`sp${g.s}`} class=${`segsm-split ${cls}`}><title>${splitWord(g.split, run)} · ${fmt(g.split.energy)} kcal/mol${g.split.relax ? ` · minimized ${g.split.relax.toFixed(2)} Å from the string's node` : ''}</title>
          <polygon points=${`${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`} /></g>`;
      })}
      ${tipP && tipP.e != null && html`<g class="segsm-tipg">
        <line x1=${X(tipP.x)} x2=${X(tipP.x)} y1=${T} y2=${D0 + HD} class="segsm-front" />
        <circle cx=${X(tipP.x)} cy=${Y(tipP.e)} r="9" class="segsm-tip-halo" />
        <circle cx=${X(tipP.x)} cy=${Y(tipP.e)} r="4.5" class="segsm-tip" /></g>`}
      ${selP && selP.e != null && !tipP && html`<g class="segsm-sel">
        <line x1=${X(selP.x)} x2=${X(selP.x)} y1=${T} y2=${D0 + HD} />
        <circle cx=${X(selP.x)} cy=${Y(selP.e)} r="7.5" class="segsm-sel-e" />
        ${Object.entries(lay[selP.s]?.dist || {}).map(([k, arr]) => arr[selP.n] && html`<circle key=${k} cx=${X(arr[selP.n].x)} cy=${YD(arr[selP.n].d)} r="3" class="segsm-sel-d" />`)}
      </g>`}
    </svg></div>`;
}

// ---------------------------------------------------------------- gauges: one per driven bond

function Gauges({ symbols, st, n }) {
  const rows = [];
  for (const kind of ['break', 'add']) {
    for (const [i, j] of st.drive?.[kind] || []) {
      const key = `${i}-${j}`;
      const series = st.dist?.[key] || [];
      if (!series.length) continue;
      rows.push({ kind, key, series, goal: kind === 'add' ? bondLength(symbols[i], symbols[j]) : brokenAt(symbols[i], symbols[j]) });
    }
  }
  if (!rows.length) return null;
  const all = rows.flatMap((r) => [...r.series, r.goal]);
  const lo = Math.max(0, Math.min(...all) - 0.25), hi = Math.max(...all) + 0.25;
  const P = (d) => `${(((d - lo) / (hi - lo)) * 100).toFixed(2)}%`;
  return html`<div class="segsm-gauges" role="list" aria-label="Driven bonds">
    ${rows.map((r) => {
      const k = Math.min(n, r.series.length - 1);
      const now = r.series[k], d0 = r.series[0];
      const moved = r.kind === 'break' ? now - d0 : d0 - now;
      const done = r.kind === 'add' ? now <= r.goal : now >= r.goal;
      const verdict = done ? (r.kind === 'add' ? 'formed' : 'broken')
        : moved < -0.05 ? 'wrong way' : moved < 0.05 ? 'still' : `${r.kind === 'add' ? '−' : '+'}${moved.toFixed(2)}`;
      const tone = done ? 'ok' : moved < -0.05 ? 'bad' : moved < 0.05 ? 'still' : '';
      const tip = r.kind === 'add' ? `counts as formed below ${r.goal.toFixed(2)} Å` : `counts as broken above ${r.goal.toFixed(2)} Å`;
      const a = Math.min(d0, now), b = Math.max(d0, now);
      return html`<div class=${`segsm-gauge ${r.kind}`} role="listitem" title=${tip}>
        <span class="segsm-gauge-name"><i class="segsm-glyph"></i><b>${r.kind === 'break' ? 'Break' : 'Form'}</b> ${pairName(symbols, r.key)}</span>
        <span class="segsm-track" aria-hidden="true">
          <span class="segsm-goal" style=${r.kind === 'add' ? `left:0;width:${P(r.goal)}` : `left:${P(r.goal)};right:0`}></span>
          <span class="segsm-rail"></span>
          <span class="segsm-moved" style=${`left:${P(a)};width:calc(${P(b)} - ${P(a)})`}></span>
          <span class="segsm-from" style=${`left:${P(d0)}`}></span>
          <span class="segsm-knob" style=${`left:${P(now)}`}></span>
        </span>
        <span class="segsm-read">${d0.toFixed(2)} → <b>${now.toFixed(2)}</b> Å</span>
        <span class=${`segsm-verdict ${tone}`}>${verdict}</span>
      </div>`;
    })}
  </div>`;
}

// ---------------------------------------------------------------- the walk strip

function DriveGlyphs({ drive }) {
  const b = (drive?.break || []).length, a = (drive?.add || []).length;
  return html`<span class="segsm-dg" aria-hidden="true">${Array.from({ length: b }, (_, k) => html`<i key=${`b${k}`} class="b"></i>`)}${Array.from({ length: a }, (_, k) => html`<i key=${`a${k}`} class="a"></i>`)}</span>`;
}

function driveText(sym, drive) {
  const pr = ([i, j]) => `${atomName(sym, i)}–${atomName(sym, j)}`;
  const b = (drive?.break || []).map(pr), a = (drive?.add || []).map(pr);
  return [b.length && `break ${b.join(', ')}`, a.length && `form ${a.join(', ')}`].filter(Boolean).join(' · ');
}

function Walk({ run, strings, s, live, onPick }) {
  const sym = run.symbols || [];
  const last = strings.length - 1;
  return html`<div class="segsm-walk" role="list" aria-label="The walk">
    <span class="segsm-stop start" role="listitem">${run.start_label}</span>
    ${strings.map((x, k) => {
      const peak = Math.max(...(x.energies || []).filter((e) => e != null));
      const tip = `String ${k + 1}: ${driveText(sym, x.drive) || 'no bond change'}${Number.isFinite(peak) ? ` · highest ${fmt(peak)} kcal/mol` : ''}${x.gsm ? (x.gsm === 'TS + IRC' ? ' · down by TS + IRC' : ` · GSM ${x.gsm}`) : ''}${x.check ? ` · check: ${x.check}` : ''}${x.remap ? ' · re-mapped to the end after it' : ''}`;
      const growing = k === last && live && !x.split;
      const cls = x.split ? (x.split.label === 'A' && !x.split.conformer ? 'ret' : x.split.label === 'B' ? 'end' : 'new') : 'pending';
      const chk = x.check ? (/elementary/.test(x.check) ? 'ok' : /not connected|fallback/.test(x.check) ? 'bad' : 'mid') : null;
      return html`<span class="segsm-leg" key=${k} role="listitem">
        <span class=${`segsm-wire ${growing ? 'live' : ''}`} aria-hidden="true"></span>
        <button type="button" class=${`segsm-hop ${k === s ? 'on' : ''} ${growing ? 'live' : ''}`} title=${tip} aria-pressed=${k === s}
          aria-label=${tip} onClick=${() => onPick({ s: k, n: (x.energies || []).length - 1 })}>
          <span class="segsm-hop-n">${k + 1}</span><${DriveGlyphs} drive=${x.drive} />
          ${chk && html`<span class=${`segsm-check ${chk}`} aria-hidden="true"></span>`}
        </button>
        <span class=${`segsm-wire ${growing ? 'live' : ''}`} aria-hidden="true"></span>
        ${x.split
          ? html`<span class=${`segsm-stop ${cls}`} title=${`${x.split.smiles || splitWord(x.split, run)} · ${fmt(x.split.energy)} kcal/mol`}>
              <span class="segsm-stop-name">${splitWord(x.split, run)}</span><span class="segsm-stop-e">${fmt(x.split.energy)}</span></span>`
          : html`<span class=${`segsm-stop pending ${growing ? 'live' : ''}`}>${growing ? 'growing' : (x.outcome || '…')}</span>`}
      </span>`;
    })}
    ${!(strings[last]?.split?.label === 'B') && html`<span class="segsm-leg ghost" role="listitem"><span class="segsm-wire ghost" aria-hidden="true"></span><span class="segsm-stop ghost" title="the other end">${run.target_label}</span></span>`}
  </div>`;
}

// ---------------------------------------------------------------- the panel

// What a replay shows of one string: its growth only, one frame per node added (molecularGSM's later requests
// re-optimize every node in turn, and playing them made the newest-node mark jump back and forth), then one eased
// settle from the grown string into the final one.
const SETTLE_FRAMES = 8;
function replayFrames(st) {
  const g = st?.growth || [];
  const out = [];
  let n = 0;
  for (const snap of g) {
    if ((snap.e || []).length > n) { n = snap.e.length; out.push({ ...snap, tip: n - 1 }); }
  }
  const fin = st?.energies || [];
  const last = out[out.length - 1];
  if (last && fin.length === last.e.length && fin.every((v) => v != null) && last.e.every((v) => v != null)) {
    const arcF = st.arc && st.arc.length === fin.length ? st.arc : null;
    for (let k = 1; k <= SETTLE_FRAMES; k += 1) {
      const t = k / SETTLE_FRAMES, w = t * t * (3 - 2 * t);      // smoothstep
      out.push({ e: last.e.map((v, i) => v + (fin[i] - v) * w),
        arc: last.arc && arcF ? last.arc.map((v, i) => v + (arcF[i] - v) * w) : (arcF || last.arc),
        tip: fin.length - 1, settling: true });
    }
  }
  return out;
}

export function SegsmLive({ job, progress }) {
  const runs = useMemo(() => runsOf(progress), [progress]);
  const [chosen, setChosen] = useState(null);
  const [pick, setPick] = useState(null);       // {s, n}; null = follow the newest node
  const [replay, setReplay] = useState(null);   // {s, k}: string s growing, snapshot k of its growth
  const played = useRef(new Set());             // strings already replayed on their own (following the run)
  const running = ['running', 'queued'].includes(job.status);
  // Not chosen: follow the run that grows now, and stay on it once it ends until another one starts.
  const followed = useRef(null);
  const growingRun = runs.find((r) => !r.finished && r.status !== 'done');
  if (growingRun && running) followed.current = growingRun.id;
  const run = runs.find((r) => r.id === chosen) || runs.find((r) => r.id === followed.current) || runs[0];
  useEffect(() => { setPick(null); setReplay(null); played.current = new Set(); }, [run?.id]);
  const strings = run?.strings || [];
  const last = strings.length - 1;
  // Following the run: every string that finishes (with its growth recorded) is played once, node by node.
  useEffect(() => {
    if (pick || replay || !run || stillPreferred()) return;
    for (let k = 0; k <= last; k += 1) {
      const key = `${run.id}/${k}`;
      if (replayFrames(strings[k]).length > 1 && !played.current.has(key)) {
        played.current.add(key);
        setReplay({ s: k, k: 0 });
        return;
      }
    }
  }, [run?.id, last, strings[last]?.growth?.length, pick, replay]);
  useEffect(() => {
    if (!replay) return undefined;
    const g = replayFrames(strings[replay.s]);
    const t = setTimeout(() => setReplay((r) => (r && r.k + 1 < g.length ? { ...r, k: r.k + 1 } : null)),
      replay.k + 1 < g.length ? STEP_MS : HOLD_MS);
    return () => clearTimeout(t);
  }, [replay]);
  const rframes = useMemo(() => (replay ? replayFrames(strings[replay.s]) : []), [strings, replay?.s]);
  const snap = replay ? rframes[replay.k] || null : null;
  const shownStrings = useMemo(() => (snap
    ? strings.slice(0, replay.s + 1).map((x, i) => (i === replay.s ? { ...x, energies: snap.e, arcShown: snap.arc || null, split: null, jumps: null } : x))
    : strings), [strings, snap, replay?.s]);
  if (!run) return null;
  const live = running && !run.finished && run.status !== 'done';
  const s = snap ? replay.s : pick ? Math.min(pick.s, last) : last;
  const st = strings[s] || {};
  const frames = st.frames || [];
  const nNodes = (st.energies || []).length;
  const n = snap ? snap.tip : pick ? Math.min(pick.n, Math.max(0, nNodes - 1)) : Math.max(0, nNodes - 1);
  const frame = frames[Math.min(n, frames.length - 1)] || null;
  const e = snap ? snap.e[snap.tip] : st.energies?.[n];
  const lay = layoutWalk(shownStrings);
  const xAt = lay[s]?.pts?.[n]?.x;
  const total = lay.length ? Math.max(lay[lay.length - 1].splitX, lay[lay.length - 1].pts.at(-1)?.x || 0) : 0;
  const sym = run.symbols || [];
  const growing = live && !snap && !strings[last]?.split;
  const tip = snap ? { s, n: snap.tip } : growing ? { s: last, n: (strings[last]?.energies || []).length - 1 } : null;
  const reached = !!run.reached || strings[last]?.split?.label === 'B';
  const headline = snap ? (snap.settling ? `String ${s + 1} relaxing` : `String ${s + 1} growing`)
    : live ? (growing ? `String ${last + 1} growing` : `String ${last + 1} splitting`)
      : reached ? `Reached ${run.target_label}` : 'Stopped short';
  const startReplay = () => { setPick(null); played.current = new Set(strings.map((_, k) => `${run.id}/${k}`)); setReplay({ s: 0, k: 0 }); };
  const goTo = (p) => { setReplay(null); setPick(p); };
  return html`
    <div class="card-block segsm-live">
      <div class="segsm-head">
        ${runs.length > 1 && html`<div class="segsm-runs" role="group" aria-label="Runs">
          ${runs.map((r) => html`<button type="button" aria-pressed=${r.id === run.id}
            class=${`segsm-run ${r.id === run.id ? 'on' : ''} ${r.finished || r.status === 'done' ? (r.reached ? 'reached' : 'ended') : 'growing'}`}
            title=${`${r.direction} from the ${r.start_label}, mechanism ${r.mechanism + 1} · ${(r.strings || []).length} string(s)${r.stop ? ` · ${r.stop}` : ''}`}
            onClick=${() => setChosen(r.id)}><span class="segsm-run-dot"></span>${r.direction === 'forward' ? '→' : '←'} ${r.tag}</button>`)}
        </div>`}
        <div class=${`segsm-status ${snap ? 'replay' : live ? 'live' : reached ? 'ok' : 'short'}`} title=${run.stop || ''}>
          <b>${headline}</b><span class="muted">${strings.length} string${strings.length === 1 ? '' : 's'} · ${total.toFixed(1)} Å</span>
        </div>
      </div>
      <${Walk} run=${run} strings=${strings} s=${s} live=${live} onPick=${goTo} />
      <div class="segsm-stage">
        <div class="segsm-left">
          ${frame ? html`<${Molecule} symbols=${sym} frame=${frame} drive=${st.drive} runId=${`${run.id}/${s}`} />` : html`<div class="segsm-mol segsm-empty muted small">No geometry yet</div>`}
          <div class="segsm-bar">
            ${snap
              ? html`<button type="button" class="segsm-key" onClick=${() => setReplay(null)} title="Stop the replay">■ Stop</button>`
              : html`<button type="button" class="segsm-key" onClick=${startReplay} disabled=${!strings.some((x) => replayFrames(x).length > 1)} title="Replay how each string grew">▶ Replay</button>`}
            ${!snap && pick && html`<button type="button" class="segsm-key" onClick=${() => setPick(null)} title="Jump to the newest node">Newest</button>`}
            <span class="segsm-now">
              <span class=${`segsm-now-s ${snap || growing ? 'live' : ''}`} title="string">${s + 1}</span>
              <span title="node of this string">node ${n + 1}/${snap ? snap.e.length : nNodes || 1}</span>
              ${e != null && html`<span><b>${fmt(e, 1)}</b> kcal/mol</span>`}
              ${xAt != null && html`<span class="muted" title="path length from the start of the walk">${xAt.toFixed(2)} Å</span>`}
            </span>
          </div>
        </div>
        <div class="segsm-right">
          <${WalkProfile} run=${run} strings=${shownStrings} sel=${snap ? null : { s, n }} tip=${tip} growing=${live}
            onPick=${goTo} />
          <div class="segsm-legend small muted">
            <span><i class="lg-break"></i>break</span><span><i class="lg-form"></i>form</span>
            <span title="the minimum where the next string starts"><i class="lg-split"></i>split</span>
            <span title="the string's node, minimized to the split point"><i class="lg-relax"></i>minimized</span>
            <span title="part of the string past its split point, not kept"><i class="lg-over"></i>not kept</span>
          </div>
        </div>
      </div>
    </div>`;
}
