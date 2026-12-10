// The guided Reaction channels setup (#/channels/new; Jan, 2026-12-02: "taking someone step by step"). One question
// per step, the answer drawn in a 3D scene (reactant conformers left, product conformers right, height = energy
// above that end's lowest conformer) and, under it, the selected reactant and product conformer side by side.
//   1 What reacts?          a reaction SMILES (or an .xyz per end); nothing runs yet
//   2 Conformers            "Find conformers": a --pools-only job (sample + minimize both ends). Look at them (the
//                           two viewers, the strips sorted by energy, or the scene), leave some out, then "Compare
//                           N pairs": a --conformers-only --pairs-per-mechanism 0 job on those pools
//                           (pools_from + keep_conformers) that scores every kept pair under every mechanism. Stop
//                           while comparing keeps the conformers (Jan: "realized I kept too many pairs").
//   3 Which bonds change?   the mechanisms, drawn (bonds that break red, that form green); untick to skip one
//   4 Which paths to run?   per mechanism, the pairs whose atoms move least first ("closest fit": a search order,
//                           not a barrier estimate); Swap, Lock, or add the selected pair under any mechanism
// "Run N paths" runs exactly those (pools_from + the comparison's keep_conformers + search_pairs) and the page stays
// with it (Jan: "see live updates of those chains relaxing in 3D space"): each path search is a chain between its two
// conformers in the scene, redrawn as it relaxes; clicking one opens that search on the run's Live tab. Every job
// the page starts carries params.guide, so its own page links back here (Jan: "a friendlier place").
// Conformers are numbered here by the first job's pools (A); the comparison (B) numbers its kept subset, and the
// page converts (keep lists are sorted: B's k-th is A's keep[k]). Design review by Fable (2026-12-02).
import { html, useEffect, useMemo, useRef, useState } from '../lib.js';
import { api, attempt } from '../api.js';
import { guideView, openJob, prefs, set, state, update, useStore } from '../store.js';
import { depictUrl, fmtAgo, fmtKcal } from '../util.js';
import { ProfilePicker, defaultProfile } from './Actions.js';
import { FurtherReading } from './FurtherReading.js';
import { Field, rememberedValues, requirementMet } from './ParamForm.js';
import { spinName, usePreview } from './ReactorSetup.js';
import { chainOf } from './PathsOverview.js';
import { TsTally } from './JobView.js';

const EXAMPLE = 'C=CCOC=C>>C=CCCC=O';
const HARTREE_KCAL = 627.5094740631;
const STEPS = ['Reaction', 'Conformers', 'Mechanisms', 'Paths'];
const CAT_FALLBACK = ['#3868b8', '#c06a24', '#2f7d4f', '#8a4fb0', '#b8344f', '#5b7a8c'];
// the k-th category colour (mechanisms, routes), from the theme's tokens
const catColor = (k) => css(`--cat-${(k % 6) + 1}`, CAT_FALLBACK[k % 6]);
const ORD = (n) => `${n}${[, 'st', 'nd', 'rd'][n % 100 > 10 && n % 100 < 14 ? 0 : n % 10] || 'th'}`;
const signed = (q) => (q < 0 ? `−${-q}` : q > 0 ? `+${q}` : '0');
const kcal = (x) => (x == null ? '–' : signed(+x.toFixed(1)));   // – : no energy

// 'C=CCOC=C>>C=CCCC=O' (or 'reactants>agents>products'): each side's molecules; null when not a reaction.
export function parseReaction(text) {
  const parts = String(text || '').trim().split(/\s+/)[0].split('>');
  if (parts.length !== 3) return null;
  const side = (s) => s.split('.').map((x) => x.trim()).filter(Boolean);
  return { reactants: side(parts[0]), products: side(parts[2]), agents: parts[1].trim() };
}
function atomDifference(a, b) {
  const more = [], fewer = [];
  for (const el of [...new Set([...Object.keys(a), ...Object.keys(b)])].sort()) {
    const d = (b[el] || 0) - (a[el] || 0);
    if (d > 0) more.push(`${d} more ${el}`);
    if (d < 0) fewer.push(`${-d} fewer ${el}`);
  }
  return [...more, ...fewer].join(', ');
}
const key3 = (s, p, m) => `${s}-${p}-${m}`;
// a mechanism key ('break C13-O8 | form C10-C9') in words, for screen readers
export function mechWords(key) {
  const part = (s, verb) => { const x = String(s || '').trim().replace(/^(break|form)\s*/, ''); return `${verb} ${!x || x === 'none' ? 'nothing' : x.split(',').join(', ').replace(/-/g, '–')}`; };
  const [b, f] = String(key || '').split('|');
  return `${part(b, 'breaks')}; ${part(f, 'forms')}`;
}
// How a comparison ranks each mechanism's pairs, by --atom-mapping-metric (mepd.atom_mapping_metrics; the score it
// writes to pair_mechanisms.json): what it measures, in plain words, and the unit of its score.
const SCORING = {
  'snap-gi-xtb': { short: 'how far the atoms move between the two conformers', unit: 'Å', measure: 'RMSD',
    what: 'Ranks pairs by how far the atoms move (endpoint RMSD after a symmetry-aware alignment). Each pair’s atom numbering is the one whose interpolated path peaks lowest on GFN2-xTB. The default.' },
  'endpoint-rmsd': { short: 'how far the atoms move between the two conformers', unit: 'Å', measure: 'RMSD',
    what: 'Ranks pairs by how far the atoms move (aligned endpoint RMSD), nothing else. The fastest, and the weakest guide.' },
  'geodesic-distance': { short: 'the length of the path the atoms take', unit: '', measure: 'path length',
    what: 'Ranks pairs by the length of a smooth (geodesic) interpolation between them: how far the atoms travel. Slower.' },
  'rmsd-geodesic': { short: 'the length of the path the atoms take', unit: '', measure: 'path length',
    what: 'Endpoint RMSD first, then smooth interpolations only for the pairs near each mechanism’s lowest, ranked by their length. Pairs far from the lowest are not ranked.' },
};
const css = (v, fb) => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || fb;
const xyzBlock = (symbols, coords) => `${symbols.length}\n\n${coords.map((p, k) => `${symbols[k]} ${p[0].toFixed(4)} ${p[1].toFixed(4)} ${p[2].toFixed(4)}`).join('\n')}`;
function shifted(xyz, at) {
  const c = xyz.reduce((a, p) => [a[0] + p[0] / xyz.length, a[1] + p[1] / xyz.length, a[2] + p[2] / xyz.length], [0, 0, 0]);
  return xyz.map((p) => [p[0] - c[0] + at.x, p[1] - c[1] + at.y, p[2] - c[2] + at.z]);
}

// ---- where conformers sit, and their numbers (by energy, 1 = lowest) --------------------------------------
// A path search's chain: images placed along the line between its two conformers by their path coordinate, lifted by
// their energy above that line: about 0.4 Å per kcal/mol low down, levelling off towards 24 Å, so a first guess
// hundreds of kcal/mol high stays in view and a relaxing chain visibly comes down (the numbers are in the tooltips
// and cards).
const hump = (h) => (h > 0 ? 24 * Math.tanh(h / 60) : 0.4 * h);
function useThrottled(value, ms) {
  const [v, setV] = useState(value);
  const last = useRef(0), timer = useRef(null);
  useEffect(() => {
    clearTimeout(timer.current);
    timer.current = setTimeout(() => { last.current = Date.now(); setV(value); }, Math.max(0, last.current + ms - Date.now()));
    return () => clearTimeout(timer.current);
  }, [value]);
  return v;
}
// A channels run started here: its path searches (stream -> conformers, mechanism) and, once classified, where each
// one's TSs went (channel_guide.run_view); polled while it runs. Its live streams come with every job's progress
// updates (deltas), seeded once with a full snapshot as the Live tab does.
function useRunView(jobId) {
  const status = useStore((s) => (jobId ? s.jobs[jobId]?.status : null));
  const [v, setV] = useState(null);
  useEffect(() => {
    if (!jobId) { setV(null); return undefined; }
    api.get(`/api/jobs/${encodeURIComponent(jobId)}`).then((d) => {
      if (d.progress) set({ progress: { ...state.progress, [jobId]: { ...(state.progress[jobId] || {}), ...d.progress } } });
    }).catch(() => {});
    return undefined;
  }, [jobId]);
  useEffect(() => {
    if (!jobId) return undefined;
    let alive = true, timer = null;
    const poll = async () => {
      try {
        const d = await api.get(`/api/jobs/${encodeURIComponent(jobId)}/channel-guide/run`);
        if (alive) setV({ ...d, id: jobId });
      } catch { /* the next poll */ }
      const st = state.jobs[jobId]?.status;
      if (alive && (!st || ['queued', 'running'].includes(st))) timer = setTimeout(poll, 3000);
    };
    poll();
    return () => { alive = false; clearTimeout(timer); };
  }, [jobId, status]);
  return v && v.id === jobId ? v : null;
}
// A finished run's result (the Results tab's own), fetched once it is done.
function useRunResult(jobId, done, rev) {
  const [r, setR] = useState(null);
  useEffect(() => {
    if (!jobId || !done) return undefined;
    let alive = true;
    api.get(`/api/jobs/${encodeURIComponent(jobId)}/result`).then((d) => { if (alive) setR({ ...d, _id: jobId }); }).catch(() => {});
    return () => { alive = false; };
  }, [jobId, done, rev]);
  return r && r._id === jobId ? r : null;
}
// Its routes to the product, as the Results tab has them: each direct channel (one step) and each verified route
// through intermediates (result.routes), its steps by chainOf (PathsOverview: the levels between steps, the
// intermediates' names), as high as its highest TS; lowest first. Energies in kcal/mol from the run's floor. Each
// step also carries its distinct TS conformers (results.py ts_conformers, lowest first; Jan: "per channel, if we have
// multiple unique conformers we should also show them").
const sgn = (x) => (x == null ? '–' : `${x > 0.05 ? '+' : ''}${x.toFixed(1)}`.replace('-', '−'));
function routesOf(result) {
  if (!result) return [];
  const groups = (result.groups || []).filter(Boolean);
  const entries = new Map(groups.flatMap((g) => g.entries || []).map((e) => [e.id, e]));
  const tsOf = (id) => { const e = entries.get(id); return e && e.ts_index != null ? e.frames?.[e.ts_index]?.xyz || null : null; };
  const out = [];
  for (const g of groups.filter((x) => x.kind === 'channel')) {
    for (const e of g.entries || []) {
      const fr = e.frames || [];
      if (e.ts_index == null || fr.length < 2) continue;
      out.push({ key: e.id, label: e.label, kind: 'channel', steps: [{ id: e.id, label: e.label, from: 'start', to: 'end',
        from_kcal: fr[0].energy_kcal, ts_kcal: fr[e.ts_index].energy_kcal, to_kcal: fr[fr.length - 1].energy_kcal, barrier_kcal: e.barrier_kcal }] });
    }
  }
  for (const r of result.routes || []) {
    if (r.verified !== false && (r.steps || []).length > 1) out.push({ key: r.label, label: r.label, kind: 'route', steps: r.steps });
  }
  // Conformer changes (--conformer-changes): a step's two ends are the conformers its note names
  const ccEnds = (e) => {
    const m = String(e?.note || '').split(' · ')[0].split(' <-> ');
    return m.length === 2 ? m.map((x) => x.replace(/^.*?(conformer \d+).*$/, '$1')) : null;
  };
  return out.map((r) => {
    const { chain, mids } = chainOf(r);
    const ce = result.conformer_changes && r.kind === 'channel' ? ccEnds(entries.get(r.key)) : null;
    if (ce) Object.assign(chain[0], { fromName: ce[0], toName: ce[1] });
    const tops = chain.map((x) => x.ts_kcal).filter((v) => v != null);
    return { ...r, chain, mids, top: tops.length ? Math.max(...tops) : null, end: chain[chain.length - 1].hi, ts: chain.map((x) => tsOf(x.id)),
      confs: chain.map((x) => entries.get(x.id)?.ts_conformers || []) };
  }).sort((a, b) => (a.top ?? 1e9) - (b.top ?? 1e9)).map((r, i) => ({ ...r, n: i + 1, color: catColor(i) }));
}

const fmtTime = (s) => (s == null ? '' : s < 90 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s`);

const SP = 9, LIFT = 3, BASE = 3.2, GAP = 16;   // Å between conformers; Å per kcal/mol; lowest's height; between ends
function placeConformers(data) {
  const out = {};
  const sides = { R: data.start, P: data.end };
  const cols = { R: Math.max(1, Math.ceil(Math.sqrt(sides.R.length))), P: Math.max(1, Math.ceil(Math.sqrt(sides.P.length))) };
  const width = { R: cols.R * SP, P: cols.P * SP };
  const cx = { R: -(GAP / 2 + width.R / 2), P: GAP / 2 + width.P / 2 };
  for (const side of ['R', 'P']) {
    const list = sides[side];
    const es = list.map((c) => (c.energy == null ? Infinity : c.energy));
    const finite = es.filter(Number.isFinite);
    const lo = finite.length ? Math.min(...finite) : 0;
    const order = list.map((_, i) => i).sort((a, b) => es[a] - es[b]);
    const rows = Math.ceil(list.length / cols[side]);
    out[side] = [];
    order.forEach((i, k) => {
      const r = Math.floor(k / cols[side]), c = k % cols[side];
      const rel = Number.isFinite(es[i]) ? (es[i] - lo) * HARTREE_KCAL : null;      // null: no energy (shown as –)
      out[side][i] = { x: cx[side] + (c - (cols[side] - 1) / 2) * SP, z: ((rows - 1) / 2 - r) * SP, y: BASE + (rel ?? 0) * LIFT, rel, n: k + 1 };
    });
    out[side].order = order;
    out[side].missing = es.filter((e) => !Number.isFinite(e)).length;
    out[side].center = cx[side]; out[side].width = width[side]; out[side].depth = rows * SP;
  }
  return out;
}

// ---- conformer pictures: one long-lived offscreen viewer, filled lazily (a new WebGL context per batch would
// push the scene's out: browsers keep only a few) ---------------------------------------------------------------
const thumbs = { cache: new Map(), queue: [], queued: new Set(), viewer: null, busy: false, listeners: new Set() };
function pumpThumbs() {
  if (thumbs.busy || !thumbs.queue.length || !window.$3Dmol) return;
  thumbs.busy = true;
  setTimeout(() => {
    if (!thumbs.viewer) {
      const div = document.createElement('div');
      div.style.cssText = 'position:fixed;left:-10000px;top:0;width:128px;height:92px';
      document.body.appendChild(div);
      thumbs.viewer = window.$3Dmol.createViewer(div, { backgroundColor: css('--viewer-bg', '#ffffff'), antialias: true });
    }
    const v = thumbs.viewer;
    for (const job of thumbs.queue.splice(0, 6)) {
      v.removeAllModels();
      v.addModel(xyzBlock(job.symbols, shifted(job.xyz, { x: 0, y: 0, z: 0 })), 'xyz');
      v.setStyle({}, { stick: { radius: 0.17 }, sphere: { scale: 0.24 } });
      v.zoomTo(); v.render();
      thumbs.cache.set(job.key, v.pngURI());
      thumbs.queued.delete(job.key);
    }
    thumbs.busy = false;
    thumbs.listeners.forEach((f) => f());
    pumpThumbs();
  }, 0);
}
function thumbOf(key, symbols, xyz) {
  const hit = thumbs.cache.get(key);
  if (hit) return hit;
  if (!thumbs.queued.has(key)) { thumbs.queued.add(key); thumbs.queue.push({ key, symbols, xyz }); pumpThumbs(); }
  return null;
}
function useThumbsVersion() {
  const [, bump] = useState(0);
  useEffect(() => { const f = () => bump((n) => n + 1); thumbs.listeners.add(f); return () => thumbs.listeners.delete(f); }, []);
}

// ---- one conformer, large: rotate and zoom; stepping keeps the view (the conformers are turned onto each other)
function MolView({ symbols, xyz, bonds, empty }) {
  const host = useRef(null), viewer = useRef(null), shown = useRef(false);
  useEffect(() => {
    if (!window.$3Dmol || !host.current) return undefined;
    const v = window.$3Dmol.createViewer(host.current, { backgroundColor: css('--viewer-bg', '#ffffff'), antialias: true });
    viewer.current = v; host.current._v = v;
    const ro = new ResizeObserver(() => { v.resize(); v.render(); });
    ro.observe(host.current);
    return () => { ro.disconnect(); v.clear(); viewer.current = null; };
  }, []);
  const key = xyz ? `${xyz.length}:${xyz[0]?.join()}:${xyz[xyz.length - 1]?.join()}` : '';
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    const view = shown.current ? v.getView() : null;
    v.removeAllModels(); v.removeAllShapes();
    if (xyz) {
      v.addModel(xyzBlock(symbols, xyz), 'xyz');
      v.setStyle({}, { stick: { radius: 0.16 }, sphere: { scale: 0.26 } });
      const cyl = (a, b, color) => v.addCylinder({ start: { x: xyz[a][0], y: xyz[a][1], z: xyz[a][2] }, end: { x: xyz[b][0], y: xyz[b][1], z: xyz[b][2] },
        radius: 0.12, color, dashed: true, dashLength: 0.22, gapLength: 0.14 });
      (bonds?.break || []).forEach(([a, b]) => cyl(a, b, '#d1453b'));
      (bonds?.form || []).forEach(([a, b]) => cyl(a, b, '#2f8f55'));
      if (view) v.setView(view); else { v.zoomTo(); v.zoom(1.15); shown.current = true; }
    }
    v.render();
  }, [key, JSON.stringify(bonds || null)]);
  return html`<div class="chg-mol"><div class="chg-mol-v" ref=${host}></div>${!xyz && html`<span class="chg-mol-empty">${empty}</span>`}</div>`;
}

// ---- the 3D overview ---------------------------------------------------------------------------------------
function Scene({ data, place, dropped, step, arcs, chains = [], chainTip, routes = [], selRoute = null, selStep = null, selConf = 0, routeTip,
  focus, bonds, hint, onHover, onPick, tall = false }) {
  const host = useRef(null), viewer = useRef(null), byModel = useRef({}), mouse = useRef([0, 0]), chainPts = useRef([]), routePts = useRef([]);
  const tsModels = useRef([]);
  const [tip, setTip] = useState(null);
  const hoverRef = useRef(onHover), pickRef = useRef(onPick);
  hoverRef.current = onHover; pickRef.current = onPick;
  useEffect(() => {
    if (!window.$3Dmol || !host.current) return undefined;
    const v = window.$3Dmol.createViewer(host.current, { backgroundColor: css('--viewer-bg', '#ffffff'), antialias: true });
    viewer.current = v; host.current._v = v;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onTheme = () => { v.setBackgroundColor(css('--viewer-bg', '#ffffff')); v.render(); };
    mq.addEventListener('change', onTheme);
    const ro = new ResizeObserver(() => { v.resize(); v.render(); });
    ro.observe(host.current);
    return () => { mq.removeEventListener('change', onTheme); ro.disconnect(); v.clear(); viewer.current = null; };
  }, []);
  const poolKey = data ? `${data.id}:${data.start.length}:${data.end.length}` : '';
  const tell = (id) => {
    if (id.chain != null) { setTip({ x: mouse.current[0], y: mouse.current[1], text: chainTip?.(id.chain) || '' }); return; }
    if (id.route != null) { setTip({ x: mouse.current[0], y: mouse.current[1], text: routeTip?.(id.route) || '' }); return; }
    const at = place[id.side][id.i];
    setTip({ x: mouse.current[0], y: mouse.current[1], text: `${id.side === 'R' ? 'Reactant' : 'Product'} ${at.n} · ${kcal(at.rel)} kcal/mol` });
  };
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    v.removeAllModels(); byModel.current = {};
    if (!data) { v.removeAllShapes(); v.removeAllLabels(); v.render(); return; }
    for (const [side, list] of [['R', data.start], ['P', data.end]]) {
      list.forEach((c, i) => {
        const m = v.addModel(xyzBlock(data.symbols, shifted(c.xyz, place[side][i])), 'xyz');
        byModel.current[m.getID()] = { side, i };
      });
    }
  }, [poolKey]);
  const hasChains = chains.length > 0 || routes.length > 0;
  useEffect(() => {
    const v = viewer.current;
    if (!v || !data) return;
    // from the front, a little above, so heights read as energies (the view reset first: turns would add up)
    // zoomTo fits the whole into the box's shorter side; the two ends sit side by side, so a wide box zooms in;
    // path searches rise above the conformers, so with them it zooms in less and looks a little higher
    const box = host.current.getBoundingClientRect();
    const aspect = box.height > 0 ? box.width / box.height : 1.5;
    v.setView([0, 0, 0, 0, 0, 0, 0, 1]); v.zoomTo(); v.rotate(18, 'x');
    if (hasChains) v.translate(0, -box.height * 0.12);
    v.zoom(Math.min(3, Math.max(hasChains ? 0.95 : 1.12, aspect * (hasChains ? 0.62 : 0.8)))); v.render();
  }, [poolKey, hasChains, tall]);
  useEffect(() => {
    const v = viewer.current;
    if (!v || !data || !place) return;
    const isFocus = (side, i) => focus.has(`${side}${i}`);
    const inArcs = new Set([...arcs, ...chains].flatMap((a) => [`R${a.s}`, `P${a.p}`]));
    for (const [id, { side, i }] of Object.entries(byModel.current)) {
      const m = v.getModel(+id);
      if (!m) continue;
      const out = dropped[side].has(i);
      const dim = routes.length > 0 || (!out && step >= 3 && (arcs.length || chains.length) && !inArcs.has(`${side}${i}`) && !isFocus(side, i));
      const big = isFocus(side, i);
      const op = out ? 0.15 : routes.length ? 0.3 : dim ? 0.45 : 1;
      m.setStyle({}, { stick: { radius: big ? 0.22 : 0.15, opacity: op, ...(out ? { color: '#9a958a' } : {}) },
        sphere: { scale: big ? 0.3 : 0.22, opacity: op, ...(out ? { color: '#9a958a' } : {}) } });
    }
    v.removeAllShapes(); v.removeAllLabels();
    const plat = css('--border', '#dcd8cc'), stem = css('--border-strong', '#c3beb0'), text = css('--muted', '#5d6b78');
    for (const side of ['R', 'P']) {
      const pl = place[side];
      v.addBox({ center: { x: pl.center, y: 0, z: 0 }, dimensions: { w: pl.width + 2, h: 0.25, d: pl.depth + 2 }, color: plat, opacity: 0.55 });
      v.addLabel(`${side === 'R' ? 'Reactant' : 'Product'} conformers`, { position: { x: pl.center, y: -1.5, z: pl.depth / 2 + 3 },
        fontSize: 13, fontColor: text, backgroundOpacity: 0, alignment: 'center' });
      (side === 'R' ? data.start : data.end).forEach((_, i) => {
        const at = pl[i];
        if (!dropped[side].has(i)) {
          v.addCylinder({ start: { x: at.x, y: 0.15, z: at.z }, end: { x: at.x, y: Math.max(0.3, at.y - 2.3), z: at.z }, radius: 0.07, color: stem, fromCap: 1, toCap: 1 });
        }
        if (isFocus(side, i) && !routes.length) v.addSphere({ center: { x: at.x, y: at.y, z: at.z }, radius: 3.8, color: css('--accent', '#3868b8'), opacity: 0.16 });
      });
      const top = Math.max(0, ...pl.filter(Boolean).map((a) => a.rel));
      for (let k = 0; k <= Math.min(10, Math.ceil(top)); k += top > 6 ? 2 : 1) {
        v.addLabel(k ? `+${k}` : '0 kcal/mol', { position: { x: pl.center - pl.width / 2 - 2, y: BASE + k * LIFT, z: pl.depth / 2 }, fontSize: 10,
          fontColor: text, backgroundOpacity: 0, alignment: 'centerRight' });
      }
    }
    arcs.forEach((a) => {
      const A = place.R[a.s], B = place.P[a.p];
      if (!A || !B) return;
      const mid = { x: (A.x + B.x) / 2, y: Math.max(A.y, B.y) + 10 + (a.lift || 0), z: (A.z + B.z) / 2 };
      v.addCurve({ points: [{ x: A.x, y: A.y, z: A.z }, mid, { x: B.x, y: B.y, z: B.z }], smooth: 16, radius: a.on ? 0.42 : 0.22,
        color: a.color, opacity: a.faint ? 0.35 : 0.95, fromArrow: false, toArrow: false });
    });
    // each path search: its chain of images as it relaxes (queued ones a low faint arc); the running and the
    // selected ones bold, with their images as beads; the highest image marked
    const pts = [];
    chains.forEach((c, ci) => {
      const A = place.R[c.s], B = place.P[c.p];
      if (!A || !B) return;
      const side = ((ci % 5) - 2) * 1.3;              // chains that share their ends fan out sideways
      const at = (t, h) => ({ x: A.x + (B.x - A.x) * t, y: Math.max(0.6, A.y + (B.y - A.y) * t + h),
        z: A.z + (B.z - A.z) * t + Math.sin(Math.PI * t) * side });
      let P, top = -1;
      if (c.xs) {
        const e0 = c.ys[0] ?? 0, eN = c.ys[c.ys.length - 1] ?? 0;
        P = c.xs.map((t, k) => at(t, c.ys[k] == null ? 0 : hump(c.ys[k] - (e0 + (eN - e0) * t))));
        c.ys.forEach((y, k) => { if (k > 0 && k < c.ys.length - 1 && y != null && (top < 0 || y > c.ys[top])) top = k; });
      } else {
        P = [0, 0.5, 1].map((t) => at(t, t === 0.5 ? 5 : 0));
      }
      pts.push({ ci, P });
      const running = c.state === 'running', faint = !c.xs, quiet = !c.on && !running;
      v.addCurve({ points: P, smooth: 8, radius: c.on ? 0.42 : running ? 0.28 : faint ? 0.1 : 0.14, color: c.color,
        opacity: faint ? 0.3 : quiet ? 0.45 : 1, fromArrow: false, toArrow: false });
      if (c.xs && (running || c.on)) P.slice(1, -1).forEach((q) => v.addSphere({ center: q, radius: c.on ? 0.45 : 0.34, color: c.color }));
      if (top > 0) v.addSphere({ center: P[top], radius: c.on ? 0.85 : quiet ? 0.4 : 0.55, color: c.color, opacity: quiet ? 0.6 : 1 });
      if (top > 0 && c.on && (c.state === 'running' || c.state === 'idle')) {   // a search's own highest point, while it runs
        v.addLabel(`+${c.ys[top].toFixed(1)}`, { position: { ...P[top], y: P[top].y + 1.6 }, fontSize: 12, fontColor: c.color,
          backgroundColor: css('--panel', '#ffffff'), backgroundOpacity: 0.85, alignment: 'bottomCenter' });
      }
    });
    chainPts.current = pts;
    // A finished run: its routes to the product, side by side in depth (the lowest in front), each at its energies
    // (kcal/mol from the run's floor, on one scale, above the conformers): levels as bars, TSs as beads. The selected
    // one bold, with its numbers and its TS structures.
    tsModels.current.forEach((m) => v.removeModel(m)); tsModels.current = [];
    const rpts = [], fitPts = [];
    if (routes.length) {
      const PLR = 0.3;
      const top = Math.max(...['R', 'P'].flatMap((sd) => place[sd].filter(Boolean).map((a) => a.y)));
      const lo = Math.min(0, ...routes.flatMap((r) => r.chain.flatMap((x) => [x.lo, x.hi]).filter((q) => q != null)));
      const Y0 = top + 5 - lo * PLR;
      const xL = place.R.center, xR = place.P.center, n = routes.length;
      routes.forEach((r, ri) => {
        const on = ri === selRoute, z = ((n - 1) / 2 - ri) * 7;
        const m = r.chain.length, J = 2 * m, w = Math.min(4, (xR - xL) / J * 0.8);
        const X = (j) => xL + (xR - xL) * j / J;
        const level = (i) => (i === 0 ? r.chain[0].lo ?? 0 : r.chain[i - 1].hi ?? 0);
        const Y = (e) => Y0 + e * PLR;
        const pts = [];
        const rad = on ? 0.32 : 0.12, op = on || selRoute == null ? 0.95 : 0.35;
        for (let i = 0; i <= m; i += 1) {
          const x = X(2 * i), yv = Y(level(i));
          v.addCylinder({ start: { x: x - w / 2, y: yv, z }, end: { x: x + w / 2, y: yv, z }, radius: on ? 0.3 : 0.16, color: r.color, opacity: op, fromCap: 1, toCap: 1 });
          pts.push({ x, y: yv, z });
          if (on) v.addLabel(sgn(level(i)), { position: { x, y: yv - 1.6, z }, fontSize: 11, fontColor: r.color, backgroundOpacity: 0, alignment: 'topCenter' });
        }
        r.chain.forEach((st, i) => {
          if (st.ts_kcal == null) return;
          const a = { x: X(2 * i) + w / 2, y: Y(level(i)), z }, t = { x: X(2 * i + 1), y: Y(st.ts_kcal), z }, b = { x: X(2 * i + 2) - w / 2, y: Y(level(i + 1)), z };
          v.addCurve({ points: [a, t, b], smooth: 6, radius: rad, color: r.color, opacity: op, fromArrow: false, toArrow: false });
          const active = on && (selStep ?? (r.chain.length === 1 ? 0 : null)) === i;
          v.addSphere({ center: t, radius: on && selStep === i ? 0.9 : on ? 0.6 : 0.35, color: r.color, opacity: active && selConf > 0 ? 0.55 : op });
          pts.push(t);
          // the step's other TS conformers: beads up the same line at their own energies
          const cs = r.confs?.[i] || [];
          const others = cs.slice(1).filter((c) => c.barrier_kcal != null);
          let stackTop = t.y;
          if (on && others.length) {
            const yTop = Y(Math.max(...others.map((c) => c.barrier_kcal)));
            v.addCylinder({ start: t, end: { ...t, y: yTop }, radius: 0.06, color: r.color, opacity: 0.6, dashed: true, dashLength: 0.3, gapLength: 0.2 });
            others.forEach((c, k) => v.addSphere({ center: { ...t, y: Y(c.barrier_kcal) }, radius: active && selConf === k + 1 ? 0.75 : 0.42,
              color: r.color, opacity: active && selConf === k + 1 ? 1 : 0.7 }));
            stackTop = Math.max(t.y, yTop);
          }
          if (on) {
            v.addLabel(sgn(st.ts_kcal), { position: others.length ? { ...t, x: t.x + 1.1 } : { ...t, y: t.y + 1.2 }, fontSize: 12, fontColor: r.color,
              backgroundColor: css('--panel', '#ffffff'), backgroundOpacity: 0.85, alignment: others.length ? 'centerLeft' : 'bottomCenter' });
            if (others.length) {
              v.addLabel(others.map((c) => sgn(c.barrier_kcal)).join(' · '), { position: { ...t, x: t.x + 1.1, y: stackTop + 0.2 }, fontSize: 11,
                fontColor: r.color, backgroundColor: css('--panel', '#ffffff'), backgroundOpacity: 0.85, alignment: 'bottomLeft' });
            }
            const xyz = active && cs[selConf] ? cs[selConf].xyz : r.ts[i];
            if (xyz) {        // the TS itself (the chosen conformer of the step in view), above its bead
              const mdl = v.addModel(xyz, 'xyz');
              const atoms = mdl.selectedAtoms({});
              const c = atoms.reduce((s0, at) => [s0[0] + at.x, s0[1] + at.y, s0[2] + at.z], [0, 0, 0]).map((q) => q / Math.max(1, atoms.length));
              atoms.forEach((at) => { at.x += t.x - c[0]; at.y += stackTop + 5.5 - c[1]; at.z += t.z - c[2]; });
              const ys = atoms.map((at) => at.y);
              fitPts.push({ x: t.x, y: Math.max(...ys) + 0.8, z: t.z });
              // its bonds being made and broken (heavy atoms under 2.45 Å, not bonded and not two bonds apart), dashed:
              // undrawn, a TS reads as loose fragments, and two TS conformers can't be told apart
              const nb = atoms.map((at) => new Set(at.bonds || []));
              for (let a = 0; a < atoms.length; a += 1) {
                for (let b2 = a + 1; b2 < atoms.length; b2 += 1) {
                  const A = atoms[a], B = atoms[b2];
                  if (A.elem === 'H' || B.elem === 'H' || nb[a].has(b2)) continue;
                  const d = Math.hypot(A.x - B.x, A.y - B.y, A.z - B.z);
                  if (d > 2.45 || [...nb[a]].some((k) => nb[b2].has(k))) continue;
                  v.addCylinder({ start: { x: A.x, y: A.y, z: A.z }, end: { x: B.x, y: B.y, z: B.z }, radius: 0.07, color: '#7a8796',
                    dashed: true, dashLength: 0.18, gapLength: 0.14, fromCap: 1, toCap: 1 });
                }
              }
              mdl.setStyle({}, { stick: { radius: selStep === i ? 0.17 : 0.12 }, sphere: { scale: selStep === i ? 0.24 : 0.18 } });
              tsModels.current.push(mdl);
            }
          }
        });
        rpts.push({ ri, P: pts });
        fitPts.push(...pts);
      });
    }
    routePts.current = rpts;
    // A finished run's routes, and the TS shown above the chosen one, kept in view with the conformers: recentred and
    // zoomed out as far as needed (never in), so a high route's peak and its structure don't leave the frame.
    if (routes.length && fitPts.length && host.current) {
      const box = host.current.getBoundingClientRect();
      const L = box.left + window.scrollX, T = box.top + window.scrollY, pad = 26;
      const all = [...fitPts, ...['R', 'P'].flatMap((sd) => place[sd].filter(Boolean).flatMap((a) => [{ x: a.x, y: a.y + 4, z: a.z }, { x: a.x, y: a.y - 9, z: a.z }]))];
      for (let k = 0; k < 6 && box.width > 0 && box.height > 0; k += 1) {
        const sc = all.map((q) => v.modelToScreen(q));
        const x0 = Math.min(...sc.map((q) => q.x)) - L, x1 = Math.max(...sc.map((q) => q.x)) - L;
        const y0 = Math.min(...sc.map((q) => q.y)) - T, y1 = Math.max(...sc.map((q) => q.y)) - T;
        if (x0 >= pad && y0 >= pad && x1 <= box.width - pad && y1 <= box.height - pad) break;
        v.translate(box.width / 2 - (x0 + x1) / 2, (y0 + y1) / 2 - box.height / 2);   // (3Dmol's y runs up the screen)
        const f = Math.min((box.width - 2 * pad) / Math.max(1, x1 - x0), (box.height - 2 * pad) / Math.max(1, y1 - y0));
        if (f < 1) v.zoom(f * 0.96);
      }
    }
    if (bonds) {
      data.start.forEach((c, i) => {
        if (dropped.R.has(i)) return;
        const xyz = shifted(c.xyz, place.R[i]);
        const cyl = (a, b, color) => v.addCylinder({ start: { x: xyz[a][0], y: xyz[a][1], z: xyz[a][2] }, end: { x: xyz[b][0], y: xyz[b][1], z: xyz[b][2] },
          radius: 0.16, color, dashed: true, dashLength: 0.25, gapLength: 0.15 });
        (bonds.break || []).forEach(([a, b]) => cyl(a, b, '#d1453b'));
        (bonds.form || []).forEach(([a, b]) => cyl(a, b, '#2f8f55'));
      });
    }
    v.render();
  }, [poolKey, place, dropped, step, JSON.stringify(arcs), JSON.stringify(chains), routes.map((r) => r.key).join(), selRoute, selStep, selConf, [...focus].join(), JSON.stringify(bonds), hint]);
  // Picking by the nearest conformer centre on screen, within its drawn size: atoms alone are small targets (half
  // the clicks on a conformer missed), and 3Dmol's transparent shapes still hide what is behind them.
  const nearest = (ev) => {
    const v = viewer.current;
    if (!v || !data || !place) return null;
    let best = null, bd = Infinity;
    for (const side of ['R', 'P']) {
      (side === 'R' ? data.start : data.end).forEach((_, i) => {
        const at = place[side][i];
        const s = v.modelToScreen({ x: at.x, y: at.y, z: at.z }), e = v.modelToScreen({ x: at.x + 4, y: at.y, z: at.z });
        const r = Math.max(12, Math.hypot(e.x - s.x, e.y - s.y));
        const d = Math.hypot(ev.pageX - s.x, ev.pageY - s.y);
        if (d < r && d < bd) { bd = d; best = { side, i }; }
      });
    }
    if (best) return best;
    // a route of a finished run, near a level or a TS
    for (const { ri, P } of routePts.current) {
      for (const q of P) {
        const s = v.modelToScreen(q);
        const d = Math.hypot(ev.pageX - s.x, ev.pageY - s.y);
        if (d < 14 && d < bd) { bd = d; best = { route: ri }; }
      }
    }
    if (best) return best;
    // a path search's chain, near any of its images or the middle of a segment (conformers win when both are near)
    for (const { ci, P } of chainPts.current) {
      for (let k = 0; k < P.length; k += 1) {
        const q = k + 1 < P.length ? [P[k], { x: (P[k].x + P[k + 1].x) / 2, y: (P[k].y + P[k + 1].y) / 2, z: (P[k].z + P[k + 1].z) / 2 }] : [P[k]];
        for (const r of q) {
          const s = v.modelToScreen(r);
          const d = Math.hypot(ev.pageX - s.x, ev.pageY - s.y);
          if (d < 10 && d < bd) { bd = d; best = { chain: ci }; }
        }
      }
    }
    return best;
  };
  const down = useRef(null), lastHover = useRef('');
  const onMove = (e) => {
    const r = host.current.getBoundingClientRect(); mouse.current = [e.clientX - r.left, e.clientY - r.top];
    if (e.buttons) return;
    const id = nearest(e), k = id ? (id.chain != null ? `C${id.chain}` : id.route != null ? `T${id.route}` : `${id.side}${id.i}`) : '';
    if (k !== lastHover.current) { lastHover.current = k; hoverRef.current?.(id); if (!id) setTip(null); }
    if (id) tell(id);
  };
  const wide = host.current?.clientWidth || 0;
  return html`<div class=${`chg-scene ${tall ? 'tall' : ''} ${data ? '' : 'empty'}`} onMouseMove=${onMove} onMouseLeave=${() => { lastHover.current = ''; hoverRef.current?.(null); setTip(null); }}
      onPointerDown=${(e) => { down.current = [e.pageX, e.pageY]; }}
      style=${`cursor:${lastHover.current ? 'pointer' : 'default'}`}
      onPointerUp=${(e) => { const d = down.current; down.current = null; if (!d || Math.hypot(e.pageX - d[0], e.pageY - d[1]) > 5) return; const id = nearest(e); if (id) pickRef.current?.(id); }}>
    <div class="chg-viewer" ref=${host}></div>
    ${!data && html`<div class="chg-empty">${hint}</div>`}
    ${tip && html`<div class=${`chg-tip ${tip.x > wide / 2 ? 'left' : ''}`} style=${tip.x > wide / 2 ? `right:${wide - tip.x}px;top:${tip.y}px` : `left:${tip.x}px;top:${tip.y}px`}>${tip.text}</div>`}
    ${data && html`<div class="chg-hint small">${hint}</div>`}
  </div>`;
}

// ---- the two selected conformers, side by side, each with its strip of all conformers by energy --------------
function Compare({ data, place, dropped, sel, setSel, onToggle, compared, bonds }) {
  useThumbsVersion();
  const col = (side) => {
    const list = side === 'R' ? data.start : data.end, pl = place[side], i = sel[side];
    const order = pl.order;
    const at = i != null ? pl[i] : null;
    const step = (d) => { const k = order.indexOf(i); const n = order[Math.min(order.length - 1, Math.max(0, k + d))]; setSel(side, n); };
    const out = i != null && dropped[side].has(i);
    return html`<div class="chg-cmp-col">
      <div class="chg-cmp-head">
        <b>${side === 'R' ? 'Reactant' : 'Product'} ${at ? at.n : ''}</b>${at && html`<span class="chg-cmp-e">${kcal(at.rel)} kcal/mol</span>`}
        ${out && html`<span class="chg-tag">left out</span>`}${compared && i != null && !out && !compared[side].has(i) && html`<span class="chg-tag">not compared</span>`}
        <span class="chg-cmp-nav">
          <button class="btn small" aria-label="Lower energy" title="Next lower in energy" disabled=${order.indexOf(i) <= 0} onClick=${() => step(-1)}>‹</button>
          <button class="btn small" aria-label="Higher energy" title="Next higher in energy" disabled=${order.indexOf(i) >= order.length - 1} onClick=${() => step(1)}>›</button>
          ${onToggle && i != null && html`<button class="btn small" onClick=${() => onToggle(side, i)}>${out ? 'Put back' : 'Leave out'}</button>`}
        </span>
      </div>
      <${MolView} symbols=${data.symbols} xyz=${i != null ? list[i].xyz : null} bonds=${side === 'R' ? bonds : null} empty="Pick one below" />
      <div class="chg-rail" role="group" aria-label=${`${side === 'R' ? 'Reactant' : 'Product'} conformers by energy`}>
        ${order.map((k) => {
          const url = thumbOf(`${data.id}:${side}${k}`, data.symbols, list[k].xyz);
          const gone = dropped[side].has(k);
          return html`<button type="button" aria-pressed=${k === i}
              class=${`chg-tile ${k === i ? 'on' : ''} ${gone ? 'out' : ''} ${compared && !gone && !compared[side].has(k) ? 'new' : ''}`}
              title=${`${side === 'R' ? 'Reactant' : 'Product'} ${pl[k].n} · ${kcal(pl[k].rel)} kcal/mol${gone ? ' · left out' : ''}`}
              onClick=${() => setSel(side, k)}>
            ${url ? html`<img src=${url} alt="" />` : html`<span class="chg-ph"></span>`}
            <span class="chg-tile-n"><span class="sr-only">${side === 'R' ? 'Reactant' : 'Product'} </span>${pl[k].n}</span><span class="chg-tile-e">${kcal(pl[k].rel)}<span class="sr-only"> kcal/mol${gone ? ', left out' : ''}</span></span>
          </button>`;
        })}
      </div>
    </div>`;
  };
  return html`<div class="chg-compare">${col('R')}${col('P')}</div>`;
}

// Where each end's number of conformers comes from: every stage its pool went through (stats.json), side by side.
function Funnel({ funnel }) {
  const R = funnel.start || {}, P = funnel.end || {};
  const how = (f) => (f.selection === 'lowest' ? 'lowest energy' : 'most different');
  const rows = [
    ['embedded', 'n_generated', (f) => f.n_generated, (f) => (f.backend === 'crest' ? 'from CREST' : 'RDKit embeddings')],
    ['in the energy window', 'n_in_window', (f) => f.n_in_window, null],
    ['distinct', 'n_distinct', (f) => f.n_distinct, () => 'duplicates (by snap-RMSD) removed'],
    ['kept', 'n_kept', (f) => f.n_kept, (f) => (f.n_distinct != null && f.n_kept != null && f.n_kept < f.n_distinct ? `the ${how(f)} of the distinct ones` : 'all the distinct ones')],
    ['reused', 'n_reused', (f) => f.n_reused, () => 'from an earlier run with the same settings'],
    ['lost in minimization', 'n_same_minimum', (f) => (f.n_same_minimum ? -f.n_same_minimum : null), () => 'relaxed into the same minimum as a kept one (kept once), or into another molecule'],
    ['merged as one molecule', 'n_complex_degenerate_merged', (f) => (f.n_complex_degenerate_merged ? -f.n_complex_degenerate_merged : null), () => 'the same molecules, only placed differently'],
    ['mirror images merged', 'n_mirror_images_merged', (f) => (f.n_mirror_images_merged ? -f.n_mirror_images_merged : null), () => 'their paths would mirror kept ones'],
    ['mirror images added', 'n_mirror_images_added', (f) => (f.n_mirror_images_added ? +f.n_mirror_images_added : null), () => 'this end is achiral and the other is not: each conformer of the other end meets a conformer and its mirror image differently'],
    ['left out by choice', 'n_kept_by_choice', (f) => f.n_kept_by_choice, null],
    ['final', 'n_final', (f) => f.n_final, null],
  ].filter(([, , get]) => get(R) != null || get(P) != null);
  if (!rows.length) return null;
  const capped = [R, P].filter((f) => f.n_distinct != null && f.n_kept != null && f.n_kept < f.n_distinct);   // only a cap chooses
  const cell = (v) => (v == null ? '' : v < 0 ? `−${-v}` : String(v));
  return html`<details class="chg-more chg-funnel" open><summary>Where these numbers come from</summary>
    <table class="chg-ftab"><thead><tr><th></th><th>Reactant</th><th>Product</th></tr></thead><tbody>
      ${rows.map(([label, key, get, why]) => html`<tr title=${why ? (why(R) === why(P) ? why(R) : `${why(R)} · ${why(P)}`) : ''} class=${key === 'n_final' ? 'fin' : ''}>
        <td>${label}${key === 'n_kept' && capped.length ? html` <span class="muted">(${how(capped[0])})</span>` : ''}</td>
        <td>${key === 'n_mirror_images_added' && get(R) ? `+${get(R)}` : cell(get(R))}</td><td>${key === 'n_mirror_images_added' && get(P) ? `+${get(P)}` : cell(get(P))}</td></tr>`)}
    </tbody></table></details>`;
}

// polls a job's view until it settles
function useGuide(jobId) {
  const status = useStore((s) => (jobId ? s.jobs[jobId]?.status : null));
  const [view, setView] = useState(null);
  useEffect(() => {
    setView(null);
    if (!jobId) return undefined;
    let alive = true, timer = null;
    const pull = async () => {
      try {
        const v = await api.get(`/api/jobs/${encodeURIComponent(jobId)}/channel-guide`);
        if (!alive) return;
        setView({ ...v, id: jobId });
        if (!['ready', 'failed', 'pools'].includes(v.stage)) timer = setTimeout(pull, 2500);
      } catch (err) {
        if (!alive) return;
        if (/unknown job|404/i.test(String(err?.message || err))) { setView({ stage: 'missing', id: jobId, start: [], end: [] }); return; }
        timer = setTimeout(pull, 5000);
      }
    };
    pull();
    return () => { alive = false; clearTimeout(timer); };
  }, [jobId, status]);
  return view && view.id === jobId ? view : null;     // never the previous job's, for the render before the reset
}

// ---- the page -------------------------------------------------------------------------------------------
export function ChannelsSetup() {
  const view = useStore((s) => s.view);
  const demo = useStore((s) => s.demo);
  const op = useStore((s) => (s.operations || []).find((o) => o.key === 'channels'));
  const levels = useStore((s) => s.levels);
  const pathSummaries = useStore((s) => s.pathSummaries);
  const jobA = view.job || null, jobB = view.cmp || null, jobC = view.chrun || null;
  const recA = useStore((s) => (jobA ? s.jobs[jobA] : null));
  const recB = useStore((s) => (jobB ? s.jobs[jobB] : null));
  const recC = useStore((s) => (jobC ? s.jobs[jobC] : null));
  const allJobs = useStore((s) => s.jobs);
  const [text, setText] = useState(view.rx || EXAMPLE);
  useEffect(() => { if (view.rx) setText(view.rx); }, [view.rx]);
  const [touched, setTouched] = useState(false);   // step 1 edited since this setup was opened
  const aFiles = useRef(null);                      // the uploaded ends this page's setup was made from
  const ownRx = useRef(null);                       // a reaction this page put in the address itself
  const [step, setStep] = useState(jobC ? 3 : jobA ? 1 : 0);
  // the address changed from outside (a link, Back, a fresh #/channels/new): follow it
  useEffect(() => { if (jobC) setStep(3); else if (!jobA) setStep((s) => (s > 1 ? 0 : s)); else setStep((s) => (s === 0 ? 1 : s)); }, [jobA, jobC]);
  useEffect(() => { if (!jobA && view.rx && view.rx !== ownRx.current) setStep(0); }, [view.rx]);     // a new reaction's address: start at its first step
  const [profile, setProfile] = useState(() => defaultProfile());
  const [spinMode, setSpinMode] = useState('species');
  const [otherMult, setOtherMult] = useState(1);
  const [files, setFiles] = useState({ R: null, P: null });
  const [charge, setCharge] = useState(0);
  const [values, setValues] = useState(() => (op ? rememberedValues(op) : {}));
  useEffect(() => { if (op && !Object.keys(values).length) setValues(rememberedValues(op)); }, [op?.key]);
  const [busy, setBusy] = useState(null);
  const [note, setNote] = useState('');
  // Conformer changes (Jan, 2026-12-07: "a flag override so that people who do want to study conformer
  // rearrangements can"): both ends one molecule, searched between its conformers (mepd channels
  // --conformer-changes). Off by default; a setup keeps the choice its first job was made with.
  const [ccOn, setCcOn] = useState(false);
  useEffect(() => { if (recA?.params) setCcOn(!!recA.params.conformer_changes); }, [jobA, !!recA?.params]);

  // ---- step 1: the reaction
  const parsed = parseReaction(text);
  const mols = parsed ? [...parsed.reactants, ...parsed.products] : [];
  const info = usePreview(mols.map((smiles) => ({ smiles })));
  const ok = (m) => info[m] && !info[m].error;
  const useFiles = !!(files.R && files.P);
  const sum = (side, f) => side.reduce((t, m) => t + (ok(m) ? f(info[m]) : 0), 0);
  const R = parsed?.reactants || [], Pr = parsed?.products || [];
  const smilesReady = !!parsed && R.length > 0 && Pr.length > 0 && mols.every(ok);
  const elements = (side) => { const t = {}; for (const m of side) if (ok(m)) for (const [el, k] of Object.entries(info[m].elements || {})) t[el] = (t[el] || 0) + k; return t; };
  const atoms = sum(R, (x) => x.atoms);
  const chargeR = sum(R, (x) => x.charge), chargeP = sum(Pr, (x) => x.charge);
  const electrons = sum(R, (x) => x.electrons);
  const fromSpecies = 1 + sum(R, (x) => Math.max(0, x.multiplicity - 1));
  const lowest = electrons % 2 ? 2 : 1;
  const mult = useFiles ? Math.max(1, otherMult | 0) : spinMode === 'species' ? fromSpecies : spinMode === 'lowest' ? lowest : Math.max(1, otherMult | 0);
  const missing = smilesReady ? atomDifference(elements(R), elements(Pr)) : '';
  const chargeOff = smilesReady && chargeR !== chargeP;
  const spinOk = !smilesReady || (electrons + mult - 1) % 2 === 0;
  const smilesOf = (side) => side.map((m) => info[m]?.smiles || m).join('.');
  const reaction = smilesReady ? `${smilesOf(R)}>>${smilesOf(Pr)}` : '';
  const same = smilesReady && smilesOf(R) === smilesOf(Pr);
  const oneMol = same && R.length === 1 && Pr.length === 1;      // conformer changes: one molecule at both ends
  const names = (side) => side.map((m) => info[m]?.name || info[m]?.canonical || m).join(' + ');
  const step1Ok = useFiles || (smilesReady && !missing && !chargeOff && spinOk && (!same || (oneMol && ccOn))
    && !(demo && reaction.length > demo.max_smiles_length));
  // The setup on the page belongs to one reaction, spin and pair of ends. Step 1 edited to another makes Next start a
  // new setup instead of reopening this one's conformers (Jan: a new SMILES + Next after a Claisen run showed the
  // Claisen's); the old one stays under Or continue one.
  const filesKey = useFiles ? [files.R, files.P].map((f) => `${f.name}:${f.size}:${f.lastModified}`).join('|') : '';
  const changed = !!jobA && step1Ok && touched && ((useFiles ? filesKey !== aFiles.current : reaction !== (view.rx || ''))
    || (recA?.multiplicity != null && mult !== recA.multiplicity));

  // ---- step 2: the conformers (job A) and their comparison (job B)
  const A = useGuide(jobA), B = useGuide(jobB);
  const sampled = A && A.start.length && A.end.length ? A : null;
  // Partners built (Jan, 2026-12-03: "build product/reactant structures in the frame of the other"): the comparison
  // is its ranked built pairs, pair k = its reactant k with its product k; from the mechanisms step on, the scene,
  // the viewers and the paths show those pairs, numbered by rank.
  const builtMode = !!(B && B.stage === 'ready' && B.built);
  const data = builtMode && step >= 2 ? B : sampled;
  const place = useMemo(() => (data ? placeConformers(data) : null), [data?.id, data?.start?.length]);
  const placeA = useMemo(() => (sampled ? placeConformers(sampled) : null), [sampled?.id, sampled?.start?.length]);
  const [droppedA, setDropped] = useState({ R: new Set(), P: new Set() });
  const NONE = useMemo(() => ({ R: new Set(), P: new Set() }), []);
  const dropped = builtMode ? NONE : droppedA;          // built pairs come from the conformers kept when compared
  const [pairMode, setPairMode] = useState('all');     // 'all': every reactant with every product; 'built'
  // a comparison opened again (a reload, Or continue one) keeps the choice it was made with
  const pairFromB = useStore((st) => (jobB ? st.jobs[jobB]?.params?.pair_from : null));
  useEffect(() => { if (pairFromB) setPairMode(pairFromB !== 'both' ? 'built' : 'all'); }, [jobB, pairFromB]);
  const [sel, setSelState] = useState({ R: null, P: null });
  useEffect(() => {   // each end's lowest conformer to start with (again when the pools shown change)
    if (place) setSelState((s) => (s.of === data?.id && s.R != null ? s : { of: data?.id, R: place.R.order[0], P: place.P.order[0] }));
  }, [place]);
  const setSel = (side, i) => setSelState((s) => ({ ...s, [side]: i }));
  const [hover, setHover] = useState(null);
  const numOf = (side, i) => place?.[side]?.[i]?.n ?? i + 1;
  const total = (side) => (sampled ? (side === 'R' ? sampled.start : sampled.end).length : 0);
  const kept = (side) => total(side) - droppedA[side].size;
  // The comparison: its pairs in A's numbering (B numbers the conformers it kept: B's k-th is A's keep[k]).
  const cmp = B && B.stage === 'ready' ? B : null;
  const toA = (side, k) => (cmp?.keep?.[side === 'R' ? 'start' : 'end'] ? cmp.keep[side === 'R' ? 'start' : 'end'][k] : k);
  const toB = (side, i) => { const ks = cmp?.keep?.[side === 'R' ? 'start' : 'end']; return ks ? ks.indexOf(i) : i; };
  const pairsA = useMemo(() => (cmp ? cmp.pairs.map(([s, p, m, sc, wf]) => [toA('R', s), toA('P', p), m, sc, wf]) : []), [cmp?.id]);
  const compared = useMemo(() => {
    if (!cmp || !data || cmp.built) return null;
    const all = (n) => new Set([...Array(n).keys()]);
    return { R: cmp.keep?.start ? new Set(cmp.keep.start) : all(data.start.length), P: cmp.keep?.end ? new Set(cmp.keep.end) : all(data.end.length) };
  }, [cmp?.id, data?.id]);
  const notCompared = compared ? [...['R', 'P']].reduce((n, side) => n + [...Array(total(side)).keys()].filter((i) => !droppedA[side].has(i) && !compared[side].has(i)).length, 0) : 0;
  // a pair in words: a built one by what was built from what (the sampled pools' numbering), else its conformers
  const pairName = (s0, p0) => (cmp?.built && s0 === p0 && cmp.built[s0] ? builtText(s0) : `Reactant ${numOf('R', s0)} → Product ${numOf('P', p0)}`);
  const builtText = (k) => {
    const b = cmp?.built?.[k];
    if (!b) return '';
    const n = (side) => placeA?.[side]?.[b.conformer]?.n ?? b.conformer + 1;
    return b.from === 'start' ? `Product built from reactant ${n('R')}` : `Reactants built from product ${n('P')}`;
  };

  // ---- step 3: mechanisms
  const mechanisms = cmp?.mechanisms || [];
  const nMech = mechanisms.length;
  const [mechOff, setMechOff] = useState(new Set());
  const [hoverMech, setHoverMech] = useState(null);
  const [explore, setExplore] = useState(5);

  // ---- step 4: paths
  const [K, setK] = useState(3);
  const [cap, setCap] = useState(0);
  const [paths, setPaths] = useState([]);              // {s, p, m, locked, own}, A's numbering
  const [discarded, setDiscarded] = useState(new Set());
  const [selPath, setSelPath] = useState(null);
  // A mechanism's pairs in the order they would be searched: wrong-face starts last (as --pairs-per-mechanism
  // ranks them), then the smallest endpoint RMSD first.
  const queue = (m, drop = dropped) => pairsA.filter((x) => x[2] === m && !drop.R.has(x[0]) && !drop.P.has(x[1]))
    .sort((a, b) => (a[4] - b[4]) || (a[3] - b[3]));
  const rankOf = (s, p, m) => queue(m).findIndex((x) => x[0] === s && x[1] === p) + 1;
  const suggest = (base = paths, k = K, c = cap, off = mechOff, gone = discarded, drop = dropped) => {
    const out = [];
    for (let m = 0; m < nMech; m += 1) {
      if (off.has(m)) continue;
      const mine = base.filter((p) => p.m === m && (p.locked || p.own) && !drop.R.has(p.s) && !drop.P.has(p.p));
      out.push(...mine);
      const taken = new Set(mine.map((p) => key3(p.s, p.p, m)));
      let n = mine.length;
      for (const x of queue(m, drop)) {
        if (n >= k) break;
        const kk = key3(x[0], x[1], m);
        if (taken.has(kk) || gone.has(kk)) continue;
        out.push({ s: x[0], p: x[1], m }); taken.add(kk); n += 1;
      }
    }
    if (c > 0) while (out.length > c) { const i = out.map((p) => !p.locked && !p.own).lastIndexOf(true); if (i < 0) break; out.splice(i, 1); }
    return out;
  };
  useEffect(() => { if (pairsA.length) { setPaths(suggest([], cmp?.built ? 1e9 : K)); setSelPath(null); } }, [cmp?.id]);

  const swap = (idx) => {
    const p = paths[idx], gone = new Set(discarded); gone.add(key3(p.s, p.p, p.m));
    const taken = new Set(paths.map((q) => key3(q.s, q.p, q.m)));
    const next = queue(p.m).find((x) => !taken.has(key3(x[0], x[1], p.m)) && !gone.has(key3(x[0], x[1], p.m)));
    const out = [...paths];
    if (next) out[idx] = { s: next[0], p: next[1], m: p.m, fresh: true }; else out.splice(idx, 1);
    setDiscarded(gone); setPaths(out);
    if (next) { setSelPath(idx); setSelState({ R: next[0], P: next[1] }); } else { setSelPath(null); setNote('No more pairs for this mechanism'); }
  };
  const toggleDrop = (side, i) => {
    const d = { R: new Set(droppedA.R), P: new Set(droppedA.P) };
    if (d[side].has(i)) d[side].delete(i);
    else {
      if (total(side) - d[side].size <= 1) { setNote('Each end keeps at least one conformer'); return; }
      d[side].add(i);
    }
    const lost = paths.filter((p) => (side === 'R' ? p.s : p.p) === i && (p.locked || p.own) && d[side].has(i)).length;
    setNote(lost ? `${lost} locked path${lost > 1 ? 's' : ''} used that conformer and ${lost > 1 ? 'were' : 'was'} removed` : '');
    setDropped(d);
    if (pairsA.length && !builtMode) setPaths(suggest(paths, K, cap, mechOff, discarded, d));
  };
  const [above, setAbove] = useState('');
  const leaveOutAbove = () => {
    const x = parseFloat(above);
    if (!(x >= 0) || !placeA) return;
    const d = { R: new Set(droppedA.R), P: new Set(droppedA.P) };
    for (const side of ['R', 'P']) {
      placeA[side].forEach((at, i) => { if (at.rel > x + 1e-9) d[side].add(i); });
      if (d[side].size >= total(side)) d[side].delete(placeA[side].order[0]);   // the lowest always stays
    }
    setDropped(d); setNote('');
    if (pairsA.length && !builtMode) setPaths(suggest(paths, K, cap, mechOff, discarded, d));
  };

  // ---- the run (job C): each path search's chain, live
  const RUN = useRunView(jobC);
  const progC = useStore((s) => (jobC ? s.progress[jobC] : null));
  const runningC = !!(recC && ['queued', 'running'].includes(recC.status));
  const [stopAsked, setStopAsked] = useState(false);
  useEffect(() => { setStopAsked(false); }, [jobC]);
  const stopping = !!recC?.stopping || stopAsked;
  const [selChain, setSelChain] = useState(null), [hoverChain, setHoverChain] = useState(null);
  const mechIndex = useMemo(() => Object.fromEntries(mechanisms.map((mc, m) => [mc.key, m])), [cmp?.id]);
  const chainsKey = useMemo(() => {
    if (!RUN || !cmp) return '[]';
    const now = Date.now() / 1000;
    const final = recC && !['queued', 'running'].includes(recC.status);
    const usable = (pl) => pl?.y?.length > 1 && pl.x?.length === pl.y.length && pl.x.every(Number.isFinite);
    const num = (mid) => parseInt(String(mid).split('-')[1], 10) || 0;
    return JSON.stringify(RUN.pairs.map((rp) => {
      const st = progC?.streams?.[rp.stream];
      const mons = st?.monitors || {};
      // the pieces with geometry, as the Live tab lists them (several: one entry each, `${stream}/${piece}`)
      const pieces = Object.entries(mons).filter(([, m]) => m.geometry?.frames?.length && m.plot?.y?.length > 1);
      const newest = [...pieces].sort((a, b) => (!!b[1].active - !!a[1].active) || num(b[0]) - num(a[0]))[0];
      // drawn: a search split at intermediates shows its whole path so far (the pieces stitched: energies only),
      // else the string being relaxed
      const plot = usable(mons['path-so-far']?.plot) ? mons['path-so-far'].plot
        : usable(mons['branch-0']?.plot) ? mons['branch-0'].plot : usable(newest?.[1]?.plot) ? newest[1].plot : usable(st?.plot) ? st.plot : null;
      const ys = plot ? plot.y.map((q) => (Number.isFinite(q) ? Math.round(q * 10) / 10 : null)) : null;
      const inner = ys ? ys.slice(1, -1).filter((q) => q != null) : [];
      const state = !st ? (final ? 'none' : 'queued') : st.finished ? (st.status === 'failed' ? 'failed' : 'done')
        : final ? 'stopped' : st.updated && now - st.updated < 30 ? 'running' : 'idle';
      return { stream: rp.stream, s: toA('R', rp.start), p: toA('P', rp.end), m: mechIndex[rp.mechanism] ?? 0, mech: rp.mechanism,
        xs: plot ? plot.x.map((q) => Math.round(q * 1000) / 1000) : null, ys, peak: inner.length ? Math.max(...inner) : null,
        state, liveId: pieces.length > 1 && newest ? `${rp.stream}/${newest[0]}` : rp.stream, outcomes: rp.outcomes || [] };
    }));
  }, [RUN, progC, cmp?.id, recC?.status]);
  // once done: what it found, as on its Results tab
  const result = useRunResult(jobC, recC?.status === 'done', recC?.result_rev);
  const routes = useMemo(() => routesOf(result), [result]);
  const [selRoute, setSelRoute] = useState(null), [selStep, setSelStep] = useState(null), [selConf, setSelConf] = useState(0);
  useEffect(() => { setSelRoute(routes.length ? 0 : null); setSelStep(null); }, [routes.map((r) => r.key).join()]);
  useEffect(() => setSelConf(0), [selRoute, selStep]);
  // the step whose TS conformers are listed: the chosen one, or a direct channel's only step
  const confStep = (r) => selStep ?? (r.chain.length === 1 ? 0 : null);
  const routeTip = (ri) => {
    const r = routes[ri];
    return r ? `${r.kind === 'channel' ? r.label : `Route ${r.n}`} · ${r.chain.length} step${r.chain.length > 1 ? 's' : ''} · highest TS ${fmtKcal(r.top)} kcal/mol · click to see its steps` : '';
  };
  const openEntry = (id) => openJob(jobC, null, id);
  const chainsT = useThrottled(chainsKey, 1000);        // redrawn at most once a second
  const chains = useMemo(() => JSON.parse(chainsT), [chainsT]);
  const openSearch = (c) => {
    update((s) => { s.liveSelection = { ...(s.liveSelection || {}), [jobC]: c.liveId }; });
    openJob(jobC, 'live');
  };
  const stopRun = () => attempt(async () => { await api.post(`/api/jobs/${encodeURIComponent(jobC)}/stop-analyze`); setStopAsked(true); });
  const chooseAgain = () => {
    if (chains.length) setPaths(chains.map((c) => ({ s: c.s, p: c.p, m: c.m, locked: true })));
    setSelChain(null);
    set({ view: { ...state.view, chrun: null } });
  };
  const outcomeText = (c) => {
    if (!c.outcomes.length) return 'no TS kept from it';
    const o = [...c.outcomes].sort((a, b) => (a.barrier_kcal ?? 1e9) - (b.barrier_kcal ?? 1e9))[0];
    return `→ ${o.title}${o.barrier_kcal != null ? ` · ${o.barrier_kcal.toFixed(1)} kcal/mol` : ''}${c.outcomes.length > 1 ? ` (+${c.outcomes.length - 1} more)` : ''}`;
  };
  const chainStatus = (c) => (c.state === 'queued' ? 'waiting'
    : RUN?.classified && !runningC ? outcomeText(c)
      : `${c.state === 'done' ? 'searched' : c.state === 'failed' ? 'failed' : c.state === 'none' ? 'not searched' : c.state === 'stopped' ? 'stopped before it finished' : 'searching'}${c.peak != null ? ` · highest +${c.peak.toFixed(1)}` : ''}`);
  const chainTip = (ci) => {
    const c = chains[ci];
    if (!c) return '';
    return `${pairName(c.s, c.p)} · ${chainStatus(c)}${c.peak != null && !(RUN?.classified && !runningC) ? ' kcal/mol over its start' : ''} · click to open it`;
  };

  // ---- jobs
  // The guided flow pairs sampled conformers all against all, maps every pair, and stands each conformer at its
  // energy: choices the channels form remembers that would change that (partners built from conformers, no atom
  // mapping, no minimization: Jan's first local run inherited --pair-from start+end and showed every conformer at
  // 0 kcal/mol) do not apply here.
  const params = (extra) => ({ ...Object.fromEntries(Object.entries(values).filter(([k]) => k in (op?.schema?.properties || {}))),
    search: 'all', pair_from: 'both', atom_mapping: true, minimize_ends: true,
    conformer_changes: !!recA?.params?.conformer_changes, ...extra });
  // What the jobs run on: the reaction's edge, or with Conformer changes one structure twice (a conformer per end)
  const addEnds = async () => {
    if (useFiles) {
      const up = async (f) => {
        const fd = new FormData(); fd.append('files', f); fd.append('optimize', 'false');
        fd.append('charge', String(charge)); fd.append('multiplicity', String(mult));
        const [rec] = await api.post('/api/structures/upload', fd);
        return rec;
      };
      const a = await up(files.R), b = await up(files.P);
      if (a.id === b.id) {
        if (!ccOn) throw new Error('Both files are the same molecule: turn on Conformer changes to search between its conformers');
        return { structures: [a.id, a.id], conformers: [a.added_conformer || null, b.added_conformer || null] };
      }
      const e = await api.post('/api/edges', { source: a.id, target: b.id });
      return { edges: [e.id] };
    }
    const added = await api.post('/api/structures', { text: reaction, multiplicity: mult, optimize: false });
    const edge = (added || []).find((x) => x.edge)?.edge;
    if (edge) return { edges: [edge] };
    if (ccOn && oneMol && added?.length) return { structures: [added[0].id, added[added.length - 1].id] };
    throw new Error('Both sides of the reaction are the same structure');
  };
  const label = useFiles ? `${files.R.name} → ${files.P.name}` : names(R) && names(Pr) ? `${names(R)} → ${names(Pr)}` : 'reaction';
  const findConformers = async () => {
    setBusy('find');
    await attempt(async () => {
      const target = await addEnds();
      const jobs = await api.post('/api/jobs', { op: 'channels', ...target, profile,
        params: params({ conformers_only: true, pools_only: true, conformer_changes: ccOn && (oneMol || useFiles), guide: { rx: useFiles ? '' : reaction, role: 'conformers' } }),
        label: `Reaction channels setup: conformers, ${label}` });
      prefs.set('profile', profile);
      setDropped({ R: new Set(), P: new Set() }); setSelState({ R: null, P: null }); setPaths([]); setDiscarded(new Set()); setMechOff(new Set()); setNote('');
      aFiles.current = filesKey; setTouched(false); ownRx.current = useFiles ? '' : reaction;
      set({ view: { ...state.view, job: jobs[0].id, cmp: null, chrun: null, rx: useFiles ? '' : reaction } });
    });
    setBusy(null);
  };
  // the first job's target again: its edge, or (Conformer changes) its one structure twice with the same conformers
  const targetOf = () => (recA?.targets?.edges?.length ? { edges: [recA.targets.edges[0]] }
    : { structures: recA?.targets?.structures || [], ...(recA?.target_conformers ? { conformers: recA.target_conformers } : {}) });
  const keepNow = () => {
    const k = {};
    if (droppedA.R.size) k.start = [...Array(total('R')).keys()].filter((i) => !droppedA.R.has(i));
    if (droppedA.P.size) k.end = [...Array(total('P')).keys()].filter((i) => !droppedA.P.has(i));
    return Object.keys(k).length ? k : null;
  };
  const compare = async (exploreN = values.explore_mechanisms ?? 0) => {
    setBusy('compare');
    await attempt(async () => {
      const keep = keepNow();
      const jobs = await api.post('/api/jobs', { op: 'channels', ...targetOf(), profile: recA?.profile ?? profile,
        params: params({ conformers_only: true, pairs_per_mechanism: 0, explore_mechanisms: exploreN, pools_from: jobA,
          ...(pairMode === 'built' ? { pair_from: 'start+end', build_keep_apart: true } : {}),
          ...(keep ? { keep_conformers: keep } : {}), guide: { rx: state.view.rx || '', job: jobA, role: 'compare' } }),
        label: pairMode === 'built' ? `Reaction channels setup: partners built for ${kept('R')} + ${kept('P')} conformers, ${label}`
          : `Reaction channels setup: ${kept('R')} × ${kept('P')} pairs, ${label}` });
      setNote('');
      set({ view: { ...state.view, cmp: jobs[0].id, chrun: null } });
    });
    setBusy(null);
  };
  const run = async () => {
    setBusy('run');
    await attempt(async () => {
      const explored = recB?.params?.explore_mechanisms ?? (values.explore_mechanisms ?? 0);
      const guide = { rx: state.view.rx || '', job: jobA, cmp: jobB, role: 'run' };
      let what;
      if (cmp?.built) {
        // the chosen built pairs, by label, from the comparison's ranked list (--built-pairs, --search-built)
        what = { pair_from: recB?.params?.pair_from || 'start+end', built_pairs_from: jobB,
          search_built: paths.map((p) => cmp.built[p.s].label),
          ...(cmp.pool_keep ? { keep_conformers: cmp.pool_keep } : {}) };
      } else {
        const entries = paths.map((p) => ({ start: toB('R', p.s), end: toB('P', p.p), mechanism: mechanisms[p.m].key }));
        if (entries.some((e) => e.start < 0 || e.end < 0)) throw new Error('A path uses a conformer that was not compared: compare again first');
        what = { search_pairs: entries, ...(cmp?.keep ? { keep_conformers: cmp.keep } : {}) };
      }
      const jobs = await api.post('/api/jobs', { op: 'channels', ...targetOf(), profile: recA?.profile ?? profile,
        params: params({ pools_from: jobA, pairs_per_mechanism: 0, explore_mechanisms: explored, ...what, guide }),
        label: `Reaction channels: ${label} (${paths.length} chosen paths)` });
      setSelChain(null);
      set({ view: { ...state.view, chrun: jobs[0].id } });
    });
    setBusy(null);
  };
  const cancel = (id) => attempt(() => api.post(`/api/jobs/${encodeURIComponent(id)}/cancel`));
  const runningA = !!(jobA && A && A.stage === 'sampling');
  const runningB = !!(jobB && B && B.stage === 'scoring') || !!(jobB && recB && ['queued', 'running'].includes(recB.status));
  const elapsed = (rec) => (rec?.started ? Math.max(0, Math.round(Date.now() / 1000 - rec.started)) : null);
  const [, tick] = useState(0);
  useEffect(() => { if (!runningA && !runningB && !runningC) return undefined; const t = setInterval(() => tick((n) => n + 1), 1000); return () => clearInterval(t); }, [runningA, runningB, runningC]);

  // ---- the scene's arcs, focus and hint for this step
  const color = (m) => catColor(m);
  const arcs = [], focus = new Set();
  let bonds = null, hint = '';
  if (sel.R != null) focus.add(`R${sel.R}`);
  if (sel.P != null) focus.add(`P${sel.P}`);
  if (step === 2 && pairsA.length) {
    for (let m = 0; m < nMech; m += 1) {
      if (mechOff.has(m)) continue;
      const faint = hoverMech != null && hoverMech !== m;
      queue(m).slice(0, 3).forEach((x, k) => arcs.push({ s: x[0], p: x[1], color: color(m), faint, lift: m * 3 + k }));
    }
    const hm = hoverMech ?? [...Array(nMech).keys()].find((m) => !mechOff.has(m));
    if (hm != null) bonds = mechanisms[hm]?.atoms;
    hint = 'Arcs: each mechanism’s closest pairs';
  } else if (step === 3 && jobC && routes.length) {
    hint = 'Routes at their energies, lowest in front';
  } else if (step === 3 && jobC) {
    hint = chains.length ? 'Each path search as it relaxes'
      : 'The path searches appear here as they start';
  } else if (step === 3) {
    paths.forEach((p, i) => arcs.push({ s: p.s, p: p.p, color: color(p.m), on: selPath === i, lift: (i % 4) * 1.5 }));
    hint = 'Select a conformer to add its pair';
  } else if (step === 1) {
    hint = 'Height: energy above each end’s lowest';
  }
  if (hover) focus.add(`${hover.side}${hover.i}`);
  const pick = (id) => {
    if (id.route != null) { setSelRoute(id.route); setSelStep(null); return; }
    if (id.chain != null) { if (chains[id.chain]) openSearch(chains[id.chain]); return; }
    setSel(id.side, id.i); setSelPath(null);
  };
  const showRoutes = step === 3 && !!jobC && routes.length > 0;
  const sceneChains = step === 3 && jobC && !showRoutes ? chains.map((c) => ({ ...c, color: color(c.m), on: c.stream === selChain || c.stream === hoverChain })) : [];

  // ---- the stepper: each finished step's result
  const results = [
    useFiles ? `${files.R.name} → ${files.P.name}` : smilesReady ? `${atoms} atoms` : '',
    sampled ? `${kept('R')} + ${kept('P')} conformers` : '',
    nMech ? `${nMech - mechOff.size} mechanism${nMech - mechOff.size === 1 ? '' : 's'}` : '',
    jobC && chains.length ? `${chains.length} path${chains.length === 1 ? '' : 's'}${runningC ? ' · running' : ''}` : paths.length ? `${paths.length} path${paths.length === 1 ? '' : 's'}` : '',
  ];
  const reachable = [true, step1Ok || !!jobA, !!(cmp && nMech), !!(cmp && nMech > mechOff.size)];
  const field = (k) => (op?.schema?.properties?.[k] ? html`<${Field} key=${k} op="channels" name=${k} prop=${op.schema.properties[k]}
    value=${values[k]} onChange=${(x) => setValues({ ...values, [k]: x })} />` : null);
  const help = (anchor, what) => html`<a class="chg-help" href=${`/manual/channels#${anchor}`} target="_blank" rel="noopener" title=${what} aria-label=${what}>?</a>`;
  const mechSrc = (m, w = 200, h = 140) => `/api/jobs/${encodeURIComponent(jobB)}/channel-guide/mechanism/${m}.svg?w=${w}&h=${h}`;
  const pairCount = kept('R') * kept('P');
  const vv = { ...values, search: 'all', pair_from: 'both', atom_mapping: true };      // as the runs take them
  const fieldsOf = (keys) => keys.filter((k) => op?.schema?.properties?.[k] && requirementMet(vv, op.schema.properties[k].requires)).map(field);
  // each step shows what decides a run; everything else waits in one "More settings" fold, which counts what was changed
  const offDefault = (keys) => keys.filter((k) => { const p = op?.schema?.properties?.[k]; return p && k in values && JSON.stringify(values[k]) !== JSON.stringify(p.default ?? null); }).length;
  const moreSettings = (keys, { extra = null, changedExtra = 0, open = false } = {}) => {
    const n = offDefault(keys) + changedExtra;
    return html`<details class="chg-more" open=${open}><summary>More settings${n ? html` <span class="badge">${n} changed</span>` : ''}</summary>${extra}${fieldsOf(keys)}</details>`;
  };
  const metricProp = op?.schema?.properties?.atom_mapping_metric;
  const metricNow = values.atom_mapping_metric ?? metricProp?.default ?? 'snap-gi-xtb';
  const metricUsed = recB?.params?.atom_mapping_metric ?? metricNow;
  const scoring = SCORING[metricUsed] || SCORING['snap-gi-xtb'];
  const metricLabel = (m) => metricProp?.labels?.[m] || m;
  const scoreText = (v) => (v == null ? '' : scoring.unit ? `${v.toFixed(2)} ${scoring.unit}` : `${scoring.measure} ${v.toFixed(2)}`);
  const scoreOf = (s0, p0, m) => pairsA.find((x) => x[0] === s0 && x[1] === p0 && x[2] === m)?.[3];
  // a comparison made with other settings than the form now shows: compare again before going on
  const modeUsed = recB?.params?.pair_from && recB.params.pair_from !== 'both' ? 'built' : 'all';
  const mapperProp = op?.schema?.properties?.atom_mapper;
  const mapperNow = values.atom_mapper ?? mapperProp?.default ?? 'slap';
  const mapperUsed = recB?.params?.atom_mapper ?? mapperProp?.default ?? 'slap';
  const stale = !!cmp && (metricNow !== metricUsed || mapperNow !== mapperUsed || (values.explore_mechanisms ?? 0) !== (recB?.params?.explore_mechanisms ?? 0)
    || pairMode !== modeUsed
    // built pairs come from the conformers kept when they were built: leaving out others means building again
    || (!!cmp.built && JSON.stringify(cmp.pool_keep || null) !== JSON.stringify(keepNow())));
  const profileUsed = recA?.profile ?? profile;

  // earlier setups of this session, newest first, each at the furthest job it reached (every job the page starts
  // carries params.guide)
  const setups = useMemo(() => {
    const out = [], seen = new Set();
    for (const j of Object.values(allJobs || {}).filter((x) => x.op === 'channels' && x.params?.guide)
      .sort((a, b) => (b.created || 0) - (a.created || 0))) {
      const g = j.params.guide, root = g.role === 'conformers' ? j.id : g.job;
      if (!root || seen.has(root) || root === jobA) continue;
      seen.add(root); out.push(j);
      if (out.length >= 5) break;
    }
    return out;
  }, [allJobs, jobA]);
  const setupTitle = (j) => (j.label || j.title || '').replace(/^Reaction channels( setup)?: (conformers, |\d+ × \d+ pairs, )?/, '').replace(/ \(\d+ chosen paths\)$/, '');
  const setupStage = (j) => {
    const g = j.params.guide, st = { queued: 'waiting', running: 'running', failed: 'failed', cancelled: 'stopped' }[j.status];
    const what = g.role === 'run' ? `${j.params.search_pairs?.length ?? ''} paths` : g.role === 'compare' ? 'pairs compared' : 'conformers';
    return st ? `${what} · ${st}` : what;
  };
  const resume = (j) => {
    const v = guideView(j);
    if (!v) return;
    setDropped({ R: new Set(), P: new Set() }); setSelState({ R: null, P: null }); setPaths([]); setDiscarded(new Set()); setMechOff(new Set()); setNote('');
    setTouched(false); aFiles.current = null;
    setCcOn(!!j.params?.conformer_changes);
    if (v.rx) setText(v.rx);
    set({ view: v });
    setStep(v.chrun ? 3 : 1);
  };
  // a new setup for what step 1 now holds (its conformers not found yet); the old one is kept, under Or continue one
  const startOver = () => {
    setDropped({ R: new Set(), P: new Set() }); setSelState({ R: null, P: null }); setPaths([]); setDiscarded(new Set()); setMechOff(new Set()); setNote('');
    setTouched(false); aFiles.current = null;
    ownRx.current = useFiles ? '' : reaction;
    set({ view: { ...state.view, job: null, cmp: null, chrun: null, rx: useFiles ? '' : reaction } });
    setStep(1);
  };
  const toStep = (i) => (changed && i >= 1 ? startOver() : setStep(i));
  // a new step: its heading takes focus (not on the page's first render)
  const panelRef = useRef(null), firstStep = useRef(true);
  useEffect(() => {
    if (firstStep.current) { firstStep.current = false; return; }
    const h = panelRef.current?.querySelector('h2');
    if (h) { h.setAttribute('tabindex', '-1'); h.focus({ preventScroll: true }); }
  }, [step]);

  let panel;
  if (step === 0) {
    panel = html`
      <h2>What reacts?${help('what-goes-in', 'What goes in')}</h2>
      <label class="chg-rx"><span class="sr-only">Reaction SMILES</span>
        <input class=${`mono ${text.trim() && !useFiles && (!parsed || mols.some((m) => info[m]?.error)) ? 'bad' : ''}`} spellcheck="false" autocomplete="off"
          placeholder=${`reactants>>products, e.g. ${EXAMPLE}`} value=${text} disabled=${useFiles} onInput=${(e) => { setText(e.target.value); setTouched(true); }} /></label>
      ${!useFiles && smilesReady && html`<div class="chg-scheme">
        <img src=${depictUrl(smilesOf(R), 260, 110)} alt=${names(R)} /><span aria-hidden="true">→</span><img src=${depictUrl(smilesOf(Pr), 260, 110)} alt=${names(Pr)} /></div>`}
      ${!useFiles && smilesReady && html`<p class="chg-facts">${atoms} atoms · charge ${signed(chargeR).replace('+', '')} · ${spinName(mult)}${!missing && !chargeOff && !same ? html` · <span class="chg-ok">same atoms on both sides</span>` : ''}</p>`}
      ${useFiles && html`<p class="chg-facts">${files.R.name} → ${files.P.name} · charge ${charge} · ${spinName(mult)}</p>`}
      ${!useFiles && text.trim() && !parsed && html`<p class="chg-warn">Write it as reactants>>products, e.g. ${EXAMPLE}</p>`}
      ${!useFiles && mols.filter((m) => info[m]?.error).map((m) => html`<p class="chg-warn">${m}: ${info[m].error}</p>`)}
      ${!useFiles && missing && html`<p class="chg-warn">The two sides have different atoms: the products have ${missing}.</p>`}
      ${!useFiles && chargeOff && html`<p class="chg-warn">The two sides' charges differ (${signed(chargeR)} and ${signed(chargeP)}).</p>`}
      ${!useFiles && !spinOk && html`<p class="chg-warn">${electrons} electrons cannot be a ${spinName(mult)}.</p>`}
      ${!useFiles && same && !oneMol && html`<p class="chg-warn">Both sides are the same molecules.</p>`}
      ${(oneMol && !useFiles) || useFiles ? html`<label class="chg-cc"><input type="checkbox" checked=${ccOn}
        onChange=${(e) => { setCcOn(e.target.checked); setTouched(true); }} />Conformer changes${help('conformer-changes', 'Conformer changes')}</label>` : ''}
      ${!useFiles && oneMol && !ccOn && html`<p class="chg-warn">Both sides are the same molecule: turn on Conformer changes to search between its conformers.</p>`}
      <details class="chg-more"><summary>More settings</summary>
        <label class="field"><span class="field-label">Spin</span>
          ${!useFiles && html`<select value=${spinMode} onChange=${(e) => { setSpinMode(e.target.value); setTouched(true); if (e.target.value === 'other') setOtherMult(mult); }}>
            <option value="species">From the reactants: ${spinName(fromSpecies)}</option>
            <option value="lowest">Lowest: ${spinName(lowest)}</option>
            <option value="other">Other…</option>
          </select>`}
          ${(spinMode === 'other' || useFiles) && html`<input type="number" min="1" step="1" aria-label="Multiplicity" value=${otherMult} onInput=${(e) => { setOtherMult(parseInt(e.target.value, 10) || 1); setTouched(true); }} />`}</label>
        <div class="field"><span class="field-label">Use my own structures (.xyz)</span>
          <label class="chg-file">Reactant <input type="file" accept=".xyz" onChange=${(e) => { setFiles({ ...files, R: e.target.files[0] || null }); setTouched(true); }} /></label>
          <label class="chg-file">Product <input type="file" accept=".xyz" onChange=${(e) => { setFiles({ ...files, P: e.target.files[0] || null }); setTouched(true); }} /></label>
          ${useFiles && html`<label class="chg-file">Charge <input type="number" step="1" value=${charge} onInput=${(e) => setCharge(parseInt(e.target.value, 10) || 0)} /></label>`}</div>
      </details>
      <div class="chg-go"><button class="btn primary" disabled=${!step1Ok} onClick=${() => toStep(1)}>Next ›</button></div>
      ${changed && html`<p class="small muted">The previous setup stays under Continue a setup.</p>`}
      ${setups.length > 0 && html`<section class="chg-sec chg-continue"><h3>Continue a setup</h3>
        ${setups.map((j) => html`<button type="button" class="chg-cont" onClick=${() => resume(j)}>
          <span class="chg-cont-t">${setupTitle(j)}</span><span class="chg-cont-s">${setupStage(j)} · ${fmtAgo(j.created)}</span></button>`)}</section>`}`;
  } else if (step === 1 && (!jobA || !A || ['failed', 'missing'].includes(A.stage))) {
    panel = html`
      <h2>Find each end's conformers${help('conformers', 'How conformers are found')}</h2>
      <section class="chg-sec"><h3>How they are found</h3>
        ${fieldsOf(['n_conformers'])}
        <${ProfilePicker} value=${profile} onChange=${setProfile} />
        ${moreSettings(['backend', 'conformer_selection', values.backend === 'crest' ? 'crest_ewin' : 'rdkit_ewin', 'n_embed', 'rmsd_cutoff', 'random_seed', 'crest_method', 'crest_timeout', 'workers'])}
      </section>
      ${A?.stage === 'failed' && html`<p class="chg-warn">That search stopped before its conformers were ready.</p>`}
      ${A?.stage === 'missing' && html`<p class="chg-warn">That search is not in this session. Find conformers starts a new one.</p>`}
      <div class="chg-go"><button class="btn primary" disabled=${busy === 'find' || !step1Ok} onClick=${findConformers}>${busy === 'find' ? 'Starting…' : 'Find conformers'}</button></div>
      <p class="chg-note">Seconds to minutes.</p>`;
  } else if (step === 1 && runningA) {
    panel = html`
      <h2>Finding conformers…${help('conformers', 'How conformers are found')}</h2>
      <p class="chg-run"><span class="chg-spin" aria-hidden="true"></span>Sampling and minimizing each end${elapsed(recA) != null ? ` · ${elapsed(recA)} s` : ''}
        <button class="btn small" onClick=${() => cancel(jobA)}>Stop</button></p>
      <p class="chg-note">You can leave; this address brings you back.</p>`;
  } else if (step === 1) {
    panel = html`
      <h2>${kept('R')} reactant, ${kept('P')} product conformers${help('conformers', 'How conformers are found')}</h2>
      ${!runningB && !cmp && html`<p class="chg-note">Leave out any you don't want compared.</p>`}
      ${A?.funnel && html`<${Funnel} funnel=${A.funnel} />`}
      ${place && (place.R.missing + place.P.missing) > 0 && html`<p class="chg-warn">${place.R.missing + place.P.missing} conformer${place.R.missing + place.P.missing > 1 ? 's have' : ' has'} no energy (shown as –, at the floor): ${place.R.missing + place.P.missing > 1 ? 'they were' : 'it was'} not minimized. Search again to get them.</p>`}
      ${(droppedA.R.size + droppedA.P.size) > 0 && html`<p class="chg-note">${droppedA.R.size + droppedA.P.size} left out · <button class="btn-link" onClick=${() => { const d = { R: new Set(), P: new Set() }; setDropped(d); if (pairsA.length && !builtMode) setPaths(suggest(paths, K, cap, mechOff, discarded, d)); }}>Put all back</button></p>`}
      <div class="chg-row"><label class="field"><span class="field-label">Leave out conformers above (kcal/mol over their end's lowest)</span>
        <input type="number" min="0" step="0.5" value=${above} placeholder="e.g. 3" onInput=${(e) => setAbove(e.target.value)} onKeyDown=${(e) => { if (e.key === 'Enter') leaveOutAbove(); }} /></label>
        <button class="btn small" disabled=${!(parseFloat(above) >= 0)} onClick=${leaveOutAbove}>Leave out</button></div>
      ${note && html`<p class="chg-note">${note}</p>`}
      ${runningB && html`<p class="chg-run"><span class="chg-spin" aria-hidden="true"></span>${modeUsed === 'built' ? `Building each conformer's partner, mechanism by mechanism`
        : `Comparing ${B?.start?.length && B?.end?.length ? B.start.length * B.end.length : pairCount} pairs, mechanism by mechanism`}${elapsed(recB) != null ? ` · ${elapsed(recB)} s` : ''}
        <button class="btn small" onClick=${() => cancel(jobB)}>Stop</button></p>`}
      ${jobB && B?.stage === 'failed' && !runningB && html`<p class="chg-warn">The comparison stopped. Leave out more conformers, or compare again.</p>`}
      ${cmp && !runningB && html`<p class="chg-note">${cmp.built ? `${cmp.pairs.length} built pair${cmp.pairs.length === 1 ? '' : 's'}.` : cmp.pairs.length ? `${cmp.start.length} × ${cmp.end.length} pairs compared.` : ''}${notCompared ? ` ${notCompared} conformer${notCompared > 1 ? 's' : ''} put back since ${notCompared > 1 ? 'were' : 'was'} not compared.` : ''}</p>`}
      <section class="chg-sec"><h3>How pairs are compared${help('mechanisms', 'How pairs are compared')}</h3>
        ${fieldsOf(['atom_mapper', 'explore_mechanisms'])}
        ${moreSettings(['atom_mapping_rmsd_window', 'relax_mechanisms', 'relax_margin', 'workers'], {
          open: pairMode === 'built',
          changedExtra: (metricNow !== (metricProp?.default ?? 'snap-gi-xtb') ? 1 : 0) + (pairMode === 'built' ? 1 : 0),
          extra: html`
            <fieldset class="chg-metrics"><legend class="field-label">Rank pairs by</legend>${Object.keys(SCORING).filter((m) => !metricProp?.enum || metricProp.enum.includes(m)).map((m) => html`
              <label class=${`stage-card ${metricNow === m ? 'on' : ''}`} title=${SCORING[m].what}><input type="radio" class="sr-only" name="chg-metric" checked=${metricNow === m}
                onChange=${() => setValues({ ...values, atom_mapping_metric: m })} /><b>${metricLabel(m)}</b><span>${SCORING[m].what}</span></label>`)}</fieldset>
            <label class="nrs-toggle" title="The product built in each reactant conformer's frame, and the reactants in each product conformer's (each atom where it is, the new bonds pulled to length, minimized; bonds that break kept apart while it first relaxes). Instead of every reactant with every product. For ends sampled far from reacting; results vary from run to run.">
              <input type="checkbox" class="switch" checked=${pairMode === 'built'} onChange=${(e) => setPairMode(e.target.checked ? 'built' : 'all')} />
              <span>Build each conformer's partner<span class="small muted"> · ${kept('R') + kept('P')} conformers</span></span></label>` })}
      </section>
      ${stale && !runningB && html`<p class="chg-warn">Compared with other settings (${mapperProp?.labels?.[mapperUsed] || mapperUsed}, ${metricLabel(metricUsed)}): compare again.</p>`}
      <details class="chg-more"><summary>Search again with other conformer settings…</summary>
        <button class="btn small" disabled=${runningB} onClick=${() => { set({ view: { ...state.view, job: null, cmp: null } }); setPaths([]); }}>Back to finding conformers</button>
        <p class="chg-note">Clears these conformers, the comparison and the paths.</p></details>
      <div class="chg-go">${cmp && !runningB && !notCompared && !stale
        ? html`<button class="btn primary" onClick=${() => setStep(2)}>Next ›</button>`
        : html`<button class="btn primary" disabled=${runningB || busy === 'compare'} onClick=${() => compare()}>${busy === 'compare' ? 'Starting…'
          : pairMode === 'built' ? `Build ${kept('R') + kept('P')} partners ›` : `Compare ${pairCount} pair${pairCount === 1 ? '' : 's'} ›`}</button>`}</div>
      ${!cmp && !runningB && html`<p class="chg-note">Seconds for tens of pairs, minutes for hundreds.</p>`}`;
  } else if (step === 2) {
    panel = html`
      <h2>Which bonds change?${help('mechanisms', 'What a mechanism is')}</h2>
      <div class="chg-mechs">${mechanisms.map((mc, m) => html`<label class=${`chg-mech ${mechOff.has(m) ? 'off' : ''}`}
          onMouseEnter=${() => setHoverMech(m)} onMouseLeave=${() => setHoverMech(null)}>
        <input type="checkbox" checked=${!mechOff.has(m)} onChange=${(e) => { const o = new Set(mechOff); if (e.target.checked) o.delete(m); else o.add(m); setMechOff(o); setPaths(suggest(paths, K, cap, o)); }} />
        <span class="chg-dot" style=${`background:${color(m)}`}></span>
        <img class="chg-mech-pic" src=${mechSrc(m)} alt=${mechWords(mc.key)} title=${mc.key} />
        <span class="chg-mech-n">${queue(m).length} pairs</span></label>`)}</div>
      <p class="chg-legend"><span class="chg-break">breaks</span> · <span class="chg-form">forms</span></p>
      <details class="chg-more"><summary>More</summary>
        <div class="chg-row"><label class="field"><span class="field-label">Mechanisms to look for</span><input type="number" min="1" step="1" value=${explore} onInput=${(e) => setExplore(Math.max(1, parseInt(e.target.value, 10) || 1))} /></label>
          <button class="btn small" disabled=${busy === 'compare' || runningB} onClick=${() => compare(explore)}>Look for more mechanisms</button></div>
        <p class="chg-note">Runs the comparison again.</p></details>
      ${runningB && html`<p class="chg-run"><span class="chg-spin" aria-hidden="true"></span>Comparing pairs again…${elapsed(recB) != null ? ` · ${elapsed(recB)} s` : ''}
        <button class="btn small" onClick=${() => cancel(jobB)}>Stop</button></p>`}
      <div class="chg-go"><button class="btn primary" disabled=${nMech <= mechOff.size} onClick=${() => { setStep(3); if (!paths.length) setPaths(suggest([])); }}>Next ›</button></div>`;
  } else if (step === 3 && jobC) {
    const nDone = chains.filter((c) => ['done', 'failed', 'none', 'stopped'].includes(c.state)).length;
    const total = chains.length || RUN?.pairs?.length || recC?.params?.search_pairs?.length || 0;
    const finished = recC && !runningC;
    const ms = [...new Set(chains.map((c) => c.m))].sort((a, b) => a - b);
    // while it runs, the searches are the page; once its routes are in, they wait behind a fold
    const searchCards = (cards) => (routes.length ? html`<details class="chg-more"><summary>The ${chains.length} path searches, and where each led</summary>${cards}</details>` : cards);
    panel = html`
      <h2>${runningC ? `Searching ${total} path${total === 1 ? '' : 's'}` : result ? 'What the run found' : `${total} path search${total === 1 ? '' : 'es'}`}${help('paths', 'How paths are searched')}</h2>
      ${runningC && html`<p class="chg-run"><span class="chg-spin" aria-hidden="true"></span>${stopping ? 'Stopping: optimizing and checking the TSs found so far…'
        : recC.status === 'queued' ? 'Waiting for a free slot…' : nDone >= total && total ? 'Optimizing each TS and following its IRC…' : `${nDone} of ${total} searched`}${elapsed(recC) != null ? ` · ${fmtTime(elapsed(recC))}` : ''}
        ${!stopping && recC.status === 'running' && html`<button class="btn small" title="Ends the path searches at their next step; the TSs found so far are still optimized and checked by IRC" onClick=${stopRun}>Stop and keep what's found</button>`}</p>`}
      ${recC?.status === 'failed' && html`<p class="chg-warn">The run failed; <button type="button" class="btn-link" onClick=${() => openJob(jobC, 'log')}>its log</button> says why.</p>`}
      ${recC?.status === 'cancelled' && html`<p class="chg-warn">The run was cancelled.</p>`}
      ${!recC && html`<p class="chg-warn">That run is not in this session.</p>`}
      ${finished && result && !result.conformer_changes && html`<${TsTally} t=${result.ts_tally || {}} />`}
      ${finished && result && routes.length > 0 && html`<div class="chg-stats">
        <div><span>${result.conformer_changes ? 'Lowest barrier' : 'Lowest route'}</span><b>${fmtKcal(routes[0].top)} kcal/mol</b></div>
        <div><span>${result.conformer_changes ? 'Conformer changes' : 'Routes to the product'}</span><b>${routes.length}</b></div>
        ${!result.conformer_changes && html`<div><span>Reaction energy</span><b>${sgn(routes[0].end)} kcal/mol</b></div>`}</div>
      <div class="chg-routes">${routes.map((r, ri) => html`<div class=${`chg-route ${ri === selRoute ? 'on' : ''}`}>
        <button type="button" class="chg-route-h" aria-expanded=${ri === selRoute} onClick=${() => { setSelRoute(ri === selRoute ? null : ri); setSelStep(null); }}>
          <i style=${`background:${r.color}`}></i><b>${r.kind === 'channel' ? r.label : `Route ${r.n}`}</b>
          <span class="muted">${r.kind === 'channel' ? 'one step' : `${r.chain.length} steps, ${r.mids.filter((x) => x.name.startsWith('intermediate')).length} intermediate${r.mids.filter((x) => x.name.startsWith('intermediate')).length === 1 ? '' : 's'}`}</span>
          <b class="chg-route-e" title="Its highest TS, from the lowest reactant structure: the route is as hard as that">${fmtKcal(r.top)}</b></button>
        ${ri === selRoute && html`<table class="po-table chg-steps-t">
          <thead><tr><th>Step</th><th>From → to</th><th class="num" title="TS minus the species the step starts from">ΔE‡</th><th class="num" title="TS, from the start">TS</th><th></th></tr></thead>
          <tbody>${r.chain.map((x, i) => html`<tr class=${selStep === i ? 'on' : ''} onClick=${() => setSelStep(selStep === i ? null : i)}>
            <td><button type="button" class="chg-step-b" aria-pressed=${selStep === i} aria-label=${`Step ${i + 1}: show its TS in 3D`}
              onClick=${(e) => { e.stopPropagation(); setSelStep(selStep === i ? null : i); }}>${i + 1}</button></td><td><span title=${x.fromSmiles}>${x.fromName}</span> → <span title=${x.toSmiles}>${x.toName}</span></td>
            <td class="num">${x.step != null ? fmtKcal(x.step) : '–'}</td><td class="num">${sgn(x.ts_kcal)}${(r.confs[i] || []).length > 1
              && html`<span class="chg-nconf" title=${`${r.confs[i].length} distinct TS conformers for this step`}>${r.confs[i].length}</span>`}</td>
            <td><button class="btn-link" title=${`${x.label}: its TS and IRC on the Results tab`} onClick=${(e) => { e.stopPropagation(); openEntry(x.id); }}>Open</button></td></tr>`)}</tbody></table>
          ${(() => {
            const i = confStep(r), cs = i != null ? r.confs[i] || [] : [];
            if (cs.length < 2) return null;
            const pick = cs[selConf] || cs[0];
            return html`<div class="chg-confs">
              <span class="chg-confs-h">${cs.length} TS conformers${r.chain.length > 1 ? `, step ${i + 1}` : ''}</span>
              <span class="chg-confs-row">${cs.map((c, k) => html`<button type="button" class=${`chg-conf ${k === selConf ? 'on' : ''}`} onClick=${() => setSelConf(k)}
                title=${`${c.label}${c.members.length > 1 ? `, and ${c.members.length - 1} more path search${c.members.length > 2 ? 'es' : ''} that reached it` : ''}: shown in 3D`}>
                ${sgn(c.barrier_kcal)}${c.members.length > 1 && html`<small>×${c.members.length}</small>`}</button>`)}
                <button type="button" class="btn-link" title=${`${pick.label}: its TS and IRC on the Results tab`} onClick=${() => openEntry(pick.id)}>Open</button></span>
              </div>`;
          })()}
          ${r.kind === 'route' && html`<p class="small muted">${r.label} on the Results tab.</p>`}`}
      </div>`)}</div>
      <p class="chg-note">kcal/mol from the lowest reactant structure; every TS checked by IRC.</p>`}
      ${finished && result && !routes.length && recC?.status === 'done' && html`<p class="chg-warn">No route to the product: no TS here has an IRC that joins it, step by step, to the two ends.</p>`}
      ${finished && recC?.status === 'done' && RUN && !RUN.classified && html`<p class="chg-warn">No TS was kept: none had an IRC that reached two minima.</p>`}
      ${searchCards(html`<div class="chg-cards">${ms.map((m) => html`<div class="chg-group">
        <div class="chg-group-head"><span class="chg-dot" style=${`background:${color(m)}`}></span>${mechanisms[m] && html`<img class="chg-mech-mini" src=${mechSrc(m, 120, 70)} alt=${mechWords(mechanisms[m].key)} title=${mechanisms[m].key} />`}</div>
        ${chains.filter((c) => c.m === m).map((c) => {
          const tR = data?.start?.[c.s] && thumbOf(`${data.id}:R${c.s}`, data.symbols, data.start[c.s].xyz);
          const tP = data?.end?.[c.p] && thumbOf(`${data.id}:P${c.p}`, data.symbols, data.end[c.p].xyz);
          return html`<div class=${`chg-card ${selChain === c.stream ? 'on' : ''} chg-st-${c.state}`} data-stream=${c.stream}
              onMouseEnter=${() => setHoverChain(c.stream)} onMouseLeave=${() => setHoverChain(null)}
              onClick=${() => { setSelChain(selChain === c.stream ? null : c.stream); setSelState({ R: c.s, P: c.p }); }}>
            <span class="chg-thumbs">${tR ? html`<img src=${tR} alt="" />` : html`<span class="chg-ph"></span>`}${tP ? html`<img src=${tP} alt="" />` : html`<span class="chg-ph"></span>`}</span>
            <button type="button" class="chg-card-t" aria-pressed=${selChain === c.stream}
              onClick=${(e) => { e.stopPropagation(); setSelChain(selChain === c.stream ? null : c.stream); setSelState({ R: c.s, P: c.p }); }}>${pairName(c.s, c.p)}</button>
            <span class="chg-card-s">${c.state === 'running' && html`<span class="chg-spin sm" aria-hidden="true"></span>`}${chainStatus(c)}</span>
            <span class="chg-card-a"><button class="btn small" disabled=${c.state === 'queued'} title="This path search on the run's Live tab" onClick=${(e) => { e.stopPropagation(); openSearch(c); }}>Open</button></span>
          </div>`;
        })}</div>`)}</div>`)}
      ${!chains.length && runningC && html`<p class="chg-note">Each path search appears here, and in the scene, as it starts.</p>`}
      <div class="chg-go">
        ${finished && recC?.status === 'done' && html`<button class="btn primary" onClick=${() => openJob(jobC, 'result')}>All results ›</button>`}
        ${!runningC && html`<button class="btn" onClick=${chooseAgain}>Choose other paths</button>`}
        ${runningC && html`<button class="btn" onClick=${() => openJob(jobC)}>The run's page</button>`}</div>`;
  } else {
    const groups = [...Array(nMech).keys()].filter((m) => !mechOff.has(m));
    const pairBox = sel.R != null && sel.P != null && html`<div class="chg-pair">
      <p class="chg-pair-t"><b>Selected pair:</b> Reactant ${numOf('R', sel.R)} → Product ${numOf('P', sel.P)}</p>
      ${groups.map((m) => {
        const row = pairsA.find((x) => x[0] === sel.R && x[1] === sel.P && x[2] === m);
        const listed = paths.findIndex((p) => p.s === sel.R && p.p === sel.P && p.m === m);
        const out = dropped.R.has(sel.R) || dropped.P.has(sel.P);
        const why = out ? 'a conformer here is left out' : !row ? 'no atom mapping for this mechanism' : listed >= 0 ? 'in your paths' : '';
        return html`<div class="chg-pair-row"><span class="chg-dot" style=${`background:${color(m)}`}></span>
          <img class="chg-mech-mini" src=${mechSrc(m, 90, 54)} alt=${mechWords(mechanisms[m].key)} title=${mechanisms[m].key} />
          <span class="chg-pair-r">${row && !out ? `${ORD(rankOf(sel.R, sel.P, m))} · ${scoreText(row[3])}` : ''}${why ? html`<span class="muted">${row && !out ? ' · ' : ''}${why}</span>` : ''}</span>
          <button class="btn small" disabled=${!!why} onClick=${() => { setPaths([...paths, { s: sel.R, p: sel.P, m, own: true, locked: true, fresh: true }]); setSelPath(paths.length); }}>Add</button></div>`;
      })}</div>`;
    panel = html`
      <h2>Which paths to run?${help('paths', 'How paths are ordered')}</h2>
      <p class="chg-order" title=${scoring.what}>Closest fit first (${metricLabel(metricUsed)}), not by barrier.${' '}<button class="btn-link" onClick=${() => setStep(1)}>Change</button></p>
      <div class="chg-cards">${groups.map((m) => html`<div class="chg-group">
        <div class="chg-group-head"><span class="chg-dot" style=${`background:${color(m)}`}></span><img class="chg-mech-mini" src=${mechSrc(m, 120, 70)} alt=${mechWords(mechanisms[m].key)} title=${mechanisms[m].key} /></div>
        ${paths.map((p, i) => [p, i]).filter(([p]) => p.m === m).map(([p, i]) => {
          const r = rankOf(p.s, p.p, p.m);
          const tR = thumbOf(`${data.id}:R${p.s}`, data.symbols, data.start[p.s].xyz), tP = thumbOf(`${data.id}:P${p.p}`, data.symbols, data.end[p.p].xyz);
          return html`<div class=${`chg-card ${selPath === i ? 'on' : ''} ${p.locked ? 'locked' : ''} ${p.fresh ? 'fresh' : ''}`}
              onClick=${() => { setSelPath(selPath === i ? null : i); setSelState({ R: p.s, P: p.p }); }}>
            <span class="chg-thumbs">${tR ? html`<img src=${tR} alt="" />` : html`<span class="chg-ph"></span>`}${tP ? html`<img src=${tP} alt="" />` : html`<span class="chg-ph"></span>`}</span>
            <button type="button" class="chg-card-t" aria-pressed=${selPath === i}
              onClick=${(e) => { e.stopPropagation(); setSelPath(selPath === i ? null : i); setSelState({ R: p.s, P: p.p }); }}>${pairName(p.s, p.p)}</button>
            <span class="chg-card-s" title=${scoring.what}>${p.own ? `added by you${r ? ` · ${ORD(r)}` : ''}` : r ? `${ORD(r)}` : ''}${scoreOf(p.s, p.p, p.m) != null ? ` · ${scoreText(scoreOf(p.s, p.p, p.m))}` : ''}${p.locked && !p.own ? ' · locked' : ''}</span>
            <span class="chg-card-a">${selPath === i && !p.own && html`<button class="btn small" aria-pressed=${!!p.locked} onClick=${(e) => { e.stopPropagation(); setPaths(paths.map((q, k) => (k === i ? { ...q, locked: !q.locked } : q))); }}>${p.locked ? 'Unlock' : 'Lock'}</button>`}
              <button class="btn small" title=${p.own ? 'Remove it' : 'Replace it with the next closest fit'} onClick=${(e) => { e.stopPropagation(); if (p.own) { setPaths(paths.filter((_, k) => k !== i)); setSelPath(null); } else swap(i); }}>${p.own ? 'Remove' : 'Swap'}</button></span>
          </div>`;
        })}
      </div>`)}</div>
      ${pairBox}
      ${note && html`<p class="chg-note">${note}</p>`}
      <section class="chg-sec"><h3>Path searches</h3>
        <label class="field" title="The closest-fitting pairs proposed for each mechanism; swap or add any above"><span class="field-label">Searches per mechanism</span><input type="number" min="1" step="1" value=${K}
          onInput=${(e) => { const k = Math.max(1, parseInt(e.target.value, 10) || 1); setK(k); setPaths(suggest(paths, k, cap)); }} /></label>
        <p class="chg-note">Level of theory: <b>${levels?.[profileUsed ?? '']?.label ?? 'default'}</b>${pathSummaries?.[profileUsed ?? '']?.text ? html` · path search <b>${pathSummaries[profileUsed ?? ''].text}</b>` : ''}</p>
        ${moreSettings(['max_path_searches', 'search_budget_min', 'direct_only', 'validate_minima_with_hessian', 'hessian_minimum_frequency_cutoff', 'hessian_minima_rescue_displacement', 'workers'], {
          changedExtra: cap ? 1 : 0,
          extra: html`<label class="field"><span class="field-label">Proposed in all, at most (0 = no cap)</span><input type="number" min="0" step="1" value=${cap}
            onInput=${(e) => { const c = Math.max(0, parseInt(e.target.value, 10) || 0); setCap(c); setPaths(suggest(paths, K, c)); }} /></label>` })}
      </section>
      ${paths.length > 30 && html`<p class="chg-warn">${paths.length} paths: this will take a while.</p>`}
      <div class="chg-go"><button class="btn primary" disabled=${!paths.length || busy === 'run' || runningB} onClick=${run}>${busy === 'run' ? 'Starting…' : `Run ${paths.length} path${paths.length === 1 ? '' : 's'} ›`}</button></div>`;
  }

  // what a screen reader hears while something runs: one short line, without the ticking seconds
  const liveStatus = runningA ? 'Finding conformers' : runningB ? 'Comparing pairs' : runningC ? (stopping ? 'Stopping the run' : 'Searching paths')
    : recC?.status === 'done' && step === 3 ? 'The run finished' : '';
  useEffect(() => {
    const before = document.title;
    document.title = `${STEPS[step]} · Reaction channels · mepd`;
    return () => { document.title = before; };
  }, [step]);
  const sceneHint = !data ? (runningA ? 'Sampling and minimizing each end…' : 'Both ends’ conformers will appear here') : hint;
  useThumbsVersion();
  return html`<div class="chg">
    <h1 class="sr-only">Reaction channels</h1>
    <div class="chg-top"><ol class="chg-steps" aria-label="Steps">${STEPS.map((t, i) => html`<li><button aria-current=${i === step ? 'step' : null} class=${`${i === step ? 'on' : ''} ${i < step ? 'done' : ''}`}
      disabled=${i !== step && (!reachable.slice(0, i + 1).every(Boolean) || (changed && i >= 2))} onClick=${() => toStep(i)}>
      <span class="chg-n">${i + 1}</span><span class="chg-t">${t}</span>${results[i] && i !== step && !(changed && i >= 1) && html`<span class="chg-r">${results[i]}</span>`}</button></li>`)}</ol>
      <${FurtherReading} topic="channels" /></div>
    <div class="chg-body">
      <section class="chg-panel" ref=${panelRef} aria-label="This step">${panel}<p class="sr-only" role="status">${liveStatus}</p></section>
      <div class="chg-view">
        <${Scene} data=${step === 0 ? null : data} place=${place} dropped=${data === sampled ? droppedA : NONE} step=${step} arcs=${arcs} chains=${sceneChains} chainTip=${chainTip}
          routes=${showRoutes ? routes : []} selRoute=${selRoute} selStep=${selStep} selConf=${selConf} routeTip=${routeTip}
          focus=${focus} bonds=${bonds} hint=${sceneHint} onPick=${pick} tall=${step === 3 && !!jobC}
          onHover=${(id) => { if (id?.route != null) { setHover(null); setHoverChain(null); return; } if (id?.chain != null) { setHover(null); setHoverChain(chains[id.chain]?.stream ?? null); } else { setHoverChain(null); setHover(id); } }} />
        ${step > 0 && data && place && !(step === 3 && jobC) && html`<${Compare} data=${data} place=${place} dropped=${data === sampled ? droppedA : NONE} sel=${sel} setSel=${(side, i) => { setSel(side, i); setSelPath(null); }}
          onToggle=${step === 1 ? toggleDrop : null} compared=${compared} bonds=${step === 2 ? bonds : null} />`}
      </div>
    </div>
  </div>`;
}
