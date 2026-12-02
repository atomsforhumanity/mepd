// The guided Reaction channels setup (#/channels/new; Jan, 2026-12-02: "taking someone step by step"). One question
// per step, the answer drawn in a 3D scene: reactant conformers on the left, product conformers on the right,
// height = energy above that end's lowest conformer.
//   1 What reacts?          a reaction SMILES (or an .xyz per end); nothing runs yet
//   2 Conformers            one job (`channels --conformers-only --pairs-per-mechanism 0`): both ends' conformer
//                           pools, then every reactant x product pair scored under every mechanism; click a
//                           conformer to leave it out
//   3 Which bonds change?   the mechanisms, drawn (bonds that break red, that form green); untick to skip one
//   4 Which paths to run?   per mechanism, the pairs whose atoms move least first ("closest fit": a search order,
//                           not a barrier estimate); Swap one for the next, lock one, or pick your own
// "Run N paths" runs exactly those (pools_from + search_pairs: one channels job, TS + IRC, pooled into channels)
// and opens its page. Only "Find conformers", "Look for more mechanisms" and the run start jobs; everything else
// is instant. Design review by Fable (2026-12-02): no explanatory paragraphs (help sits behind "?"), each finished
// step's result on the stepper, conformers numbered by energy and always shown as pictures.
import { html, useEffect, useMemo, useRef, useState } from '../lib.js';
import { api, attempt } from '../api.js';
import { openJob, prefs, set, state, useStore } from '../store.js';
import { depictUrl } from '../util.js';
import { ProfilePicker, defaultProfile } from './Actions.js';
import { Field, rememberedValues } from './ParamForm.js';
import { spinName, usePreview } from './ReactorSetup.js';

const EXAMPLE = 'C=CCOC=C>>C=CCCC=O';
const HARTREE_KCAL = 627.5094740631;
const STEPS = ['Reaction', 'Conformers', 'Mechanisms', 'Paths'];
const MECH_COLORS = ['#3868b8', '#c06a24', '#2f7d4f', '#8a4fb0', '#b8344f', '#5b7a8c'];
const ORD = (n) => `${n}${[, 'st', 'nd', 'rd'][n % 100 > 10 && n % 100 < 14 ? 0 : n % 10] || 'th'}`;
const signed = (q) => (q < 0 ? `−${-q}` : q > 0 ? `+${q}` : '0');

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

// ---- the scene ------------------------------------------------------------------------------------------
const SP = 9;          // Å between conformers on a platform
const LIFT = 3;        // Å per kcal/mol
const BASE = 3.2;      // the lowest conformer's height (Å) above its platform
const GAP = 16;        // Å between the two platforms

// Where each conformer sits: [side][pool index] -> {x, y, z, rel (kcal/mol), n (number by energy, 1 = lowest)}.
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
      const rel = Number.isFinite(es[i]) ? (es[i] - lo) * HARTREE_KCAL : 0;
      out[side][i] = { x: cx[side] + (c - (cols[side] - 1) / 2) * SP, z: ((rows - 1) / 2 - r) * SP, y: BASE + rel * LIFT, rel, n: k + 1 };
    });
    out[side].center = cx[side]; out[side].width = width[side]; out[side].depth = rows * SP;
  }
  return out;
}
function shifted(xyz, at) {
  const c = xyz.reduce((a, p) => [a[0] + p[0] / xyz.length, a[1] + p[1] / xyz.length, a[2] + p[2] / xyz.length], [0, 0, 0]);
  return xyz.map((p) => [p[0] - c[0] + at.x, p[1] - c[1] + at.y, p[2] - c[2] + at.z]);
}
const xyzBlock = (symbols, coords) => `${symbols.length}\n\n${coords.map((p, k) => `${symbols[k]} ${p[0].toFixed(4)} ${p[1].toFixed(4)} ${p[2].toFixed(4)}`).join('\n')}`;
const css = (v, fb) => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || fb;

function Scene({ data, place, dropped, step, arcs, focus, bonds, armed, hint, onHover, onClick }) {
  const host = useRef(null), viewer = useRef(null), byModel = useRef({}), mouse = useRef([0, 0]);
  const [tip, setTip] = useState(null);
  const hoverRef = useRef(onHover), clickRef = useRef(onClick);
  hoverRef.current = onHover; clickRef.current = onClick;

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

  // The conformers, once per pool (not per poll of a running job): one model each, placed by energy.
  const poolKey = data ? `${data.id}:${data.start.length}:${data.end.length}` : '';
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
    v.setHoverable({}, true, (atom) => {
      const id = byModel.current[atom.model];
      if (!id) return;
      hoverRef.current?.(id);
      const at = place[id.side][id.i];
      setTip({ x: mouse.current[0], y: mouse.current[1], text: `${id.side === 'R' ? 'Reactant' : 'Product'} ${at.n} · ${signed(+at.rel.toFixed(1))} kcal/mol` });
    }, () => { hoverRef.current?.(null); setTip(null); });
    v.setClickable({}, true, (atom) => { const id = byModel.current[atom.model]; if (id) clickRef.current?.(id); });
    // from the front, a little above, so heights read as energies (the view reset first: turns would add up)
    v.setView([0, 0, 0, 0, 0, 0, 0, 1]); v.zoomTo(); v.rotate(18, 'x'); v.zoom(1.12); v.render();
  }, [poolKey]);

  // Looks, platforms, stems, arcs and bonds: redrawn on every change (cheap: shapes only).
  useEffect(() => {
    const v = viewer.current;
    if (!v || !data || !place) return;
    const isFocus = (side, i) => focus.has(`${side}${i}`);
    const inArcs = new Set(arcs.flatMap((a) => [`R${a.s}`, `P${a.p}`]));
    for (const [id, { side, i }] of Object.entries(byModel.current)) {
      const m = v.getModel(+id);
      if (!m) continue;
      const out = dropped[side].has(i);
      const dim = !out && step >= 3 && arcs.length && !inArcs.has(`${side}${i}`) && !isFocus(side, i);
      const big = isFocus(side, i) || (armed && side === 'P' && !out);
      const op = out ? 0.15 : dim ? 0.45 : 1;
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
      const list = side === 'R' ? data.start : data.end;
      list.forEach((_, i) => {
        const at = pl[i];
        if (dropped[side].has(i)) return;
        v.addCylinder({ start: { x: at.x, y: 0.15, z: at.z }, end: { x: at.x, y: Math.max(0.3, at.y - 2.3), z: at.z }, radius: 0.07, color: stem, fromCap: 1, toCap: 1 });
        if (isFocus(side, i) || (armed && side === 'P')) {
          v.addSphere({ center: { x: at.x, y: at.y, z: at.z }, radius: 3.8, color: css('--accent', '#3868b8'), opacity: isFocus(side, i) ? 0.16 : 0.07 });
        }
      });
      // the energy scale, beside the platform's left edge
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
    // a mechanism's bonds on the reactant conformers: breaking red, forming green (dashed)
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
  }, [poolKey, place, dropped, step, JSON.stringify(arcs), [...focus].join(), JSON.stringify(bonds), armed]);

  return html`<div class="chg-scene" onMouseMove=${(e) => { const r = host.current.getBoundingClientRect(); mouse.current = [e.clientX - r.left, e.clientY - r.top]; }}>
    <div class="chg-viewer" ref=${host}></div>
    ${!data && html`<div class="chg-empty">${hint}</div>`}
    ${tip && html`<div class="chg-tip" style=${`left:${tip.x}px;top:${tip.y}px`}>${tip.text}</div>`}
    ${data && html`<div class="chg-hint small">${hint}</div>`}
  </div>`;
}

// Conformer pictures for the path cards, rendered once each in a small offscreen 3Dmol viewer.
const thumbCache = new Map();
function useThumbs(data, wanted) {
  const [, bump] = useState(0);
  const key = wanted.join(',');
  useEffect(() => {
    if (!data || !window.$3Dmol || !wanted.length) return undefined;
    const todo = wanted.filter((k) => !thumbCache.has(`${data.id}:${k}`));
    if (!todo.length) return undefined;
    const div = document.createElement('div');
    div.style.cssText = 'position:fixed;left:-10000px;top:0;width:120px;height:84px';
    document.body.appendChild(div);
    const v = window.$3Dmol.createViewer(div, { backgroundColor: css('--viewer-bg', '#ffffff'), antialias: true });
    let alive = true;
    (async () => {
      for (const k of todo) {
        if (!alive) break;
        const side = k[0], i = +k.slice(1);
        const c = (side === 'R' ? data.start : data.end)[i];
        if (!c) continue;
        v.removeAllModels();
        v.addModel(xyzBlock(data.symbols, shifted(c.xyz, { x: 0, y: 0, z: 0 })), 'xyz');
        v.setStyle({}, { stick: { radius: 0.17 }, sphere: { scale: 0.24 } });
        v.zoomTo(); v.render();
        thumbCache.set(`${data.id}:${k}`, v.pngURI());
        await new Promise((r) => setTimeout(r, 0));
      }
      if (alive) bump((n) => n + 1);
      v.clear(); div.remove();
    })();
    return () => { alive = false; };
  }, [data?.id, key]);
  return (k) => thumbCache.get(`${data?.id}:${k}`) || null;
}

// ---- the page -------------------------------------------------------------------------------------------
export function ChannelsSetup() {
  const view = useStore((s) => s.view);
  const demo = useStore((s) => s.demo);
  const op = useStore((s) => (s.operations || []).find((o) => o.key === 'channels'));
  const jobId = view.job || null;
  const job = useStore((s) => (jobId ? s.jobs[jobId] : null));
  const [text, setText] = useState(view.rx || EXAMPLE);
  useEffect(() => { if (view.rx) setText(view.rx); }, [view.rx]);
  const [step, setStep] = useState(jobId ? 1 : 0);
  const [profile, setProfile] = useState(() => defaultProfile());
  const [spinMode, setSpinMode] = useState('species');
  const [otherMult, setOtherMult] = useState(1);
  const [files, setFiles] = useState({ R: null, P: null });
  const [charge, setCharge] = useState(0);
  const [values, setValues] = useState(() => (op ? rememberedValues(op) : {}));
  useEffect(() => { if (op && !Object.keys(values).length) setValues(rememberedValues(op)); }, [op?.key]);
  const [busy, setBusy] = useState(null);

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
  const names = (side) => side.map((m) => info[m]?.name || info[m]?.canonical || m).join(' + ');
  const step1Ok = useFiles || (smilesReady && !missing && !chargeOff && spinOk && !same
    && !(demo && reaction.length > demo.max_smiles_length));

  // ---- step 2: the conformers-and-scoring job, and what it found
  const [mapJobId, setMapJobId] = useState(null);           // "Look for more mechanisms": a second scoring job
  const [data, setData] = useState(null);                   // the data the page shows (the newest ready job's)
  const [stage, setStage] = useState(null);
  const sourceId = mapJobId || jobId;
  const sourceStatus = useStore((s) => (sourceId ? s.jobs[sourceId]?.status : null));
  useEffect(() => {
    if (!sourceId) return undefined;
    let alive = true, timer = null;
    const pull = async () => {
      try {
        const v = await api.get(`/api/jobs/${encodeURIComponent(sourceId)}/channel-guide`);
        if (!alive) return;
        setStage(v.stage);
        if (v.start.length && v.end.length) {
          setData((old) => ({ ...v, id: sourceId, mechanisms: v.stage === 'ready' ? v.mechanisms : old?.mechanisms || [],
            pairs: v.stage === 'ready' ? v.pairs : old?.pairs || [] }));
        }
        if (v.stage !== 'ready' && v.stage !== 'failed') timer = setTimeout(pull, 2500);
      } catch (err) {
        if (!alive) return;
        if (/not found|unknown job|404/i.test(String(err?.message || err))) { setStage('missing'); return; }
        timer = setTimeout(pull, 5000);
      }
    };
    pull();
    return () => { alive = false; clearTimeout(timer); };
  }, [sourceId, sourceStatus]);
  const place = useMemo(() => (data ? placeConformers(data) : null), [data?.id, data?.start?.length]);
  const [dropped, setDropped] = useState({ R: new Set(), P: new Set() });
  const [picked, setPicked] = useState(null);       // the conformer clicked on step 2 ({side, i})
  const [hover, setHover] = useState(null);
  const numOf = (side, i) => place?.[side]?.[i]?.n ?? i + 1;
  const kept = (side) => (data ? (side === 'R' ? data.start : data.end).length - dropped[side].size : 0);

  // ---- step 3: mechanisms
  const nMech = data?.mechanisms?.length || 0;
  const [mechOff, setMechOff] = useState(new Set());
  const [hoverMech, setHoverMech] = useState(null);
  const [explore, setExplore] = useState(5);

  // ---- step 4: paths
  const [K, setK] = useState(3);
  const [cap, setCap] = useState(0);
  const [paths, setPaths] = useState([]);              // {s, p, m, locked, own}
  const [discarded, setDiscarded] = useState(new Set());
  const [sel, setSel] = useState(null);
  const [armed, setArmed] = useState(null);            // pick-your-own: null | {m} | {m, s}
  const [note, setNote] = useState('');
  // A mechanism's pairs in the order they would be searched: wrong-face starts last (as --pairs-per-mechanism
  // ranks them), then the smallest endpoint RMSD first.
  const queue = (m, drop = dropped) => (data?.pairs || []).filter((x) => x[2] === m && !drop.R.has(x[0]) && !drop.P.has(x[1]))
    .sort((a, b) => (a[4] - b[4]) || (a[3] - b[3]));
  const rankOf = (p) => queue(p.m).findIndex((x) => x[0] === p.s && x[1] === p.p) + 1;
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
  useEffect(() => { if (data?.pairs?.length) { setPaths(suggest([])); setSel(null); } }, [data?.id, data?.pairs?.length]);

  const swap = (idx) => {
    const p = paths[idx], gone = new Set(discarded); gone.add(key3(p.s, p.p, p.m));
    const taken = new Set(paths.map((q) => key3(q.s, q.p, q.m)));
    const next = queue(p.m).find((x) => !taken.has(key3(x[0], x[1], p.m)) && !gone.has(key3(x[0], x[1], p.m)));
    const out = [...paths];
    if (next) out[idx] = { s: next[0], p: next[1], m: p.m, fresh: true }; else out.splice(idx, 1);
    setDiscarded(gone); setPaths(out); setSel(next ? idx : null);
    if (!next) setNote('No more pairs for this mechanism');
  };
  const toggleDrop = (side, i) => {
    const d = { R: new Set(dropped.R), P: new Set(dropped.P) };
    if (d[side].has(i)) d[side].delete(i);
    else {
      if ((side === 'R' ? data.start : data.end).length - d[side].size <= 1) return;   // keep at least one
      d[side].add(i);
    }
    const lost = paths.filter((p) => (side === 'R' ? p.s : p.p) === i && (p.locked || p.own) && d[side].has(i)).length;
    setNote(lost ? `${lost} locked path${lost > 1 ? 's' : ''} used that conformer and ${lost > 1 ? 'were' : 'was'} removed` : '');
    setDropped(d);
    if (data?.pairs?.length) setPaths(suggest(paths, K, cap, mechOff, discarded, d));
  };

  // ---- jobs
  const params = (extra) => ({ ...Object.fromEntries(Object.entries(values).filter(([k]) => k in (op?.schema?.properties || {}))),
    search: 'all', ...extra });
  const addEnds = async () => {
    if (useFiles) {
      const up = async (f) => {
        const fd = new FormData(); fd.append('files', f); fd.append('optimize', 'false');
        fd.append('charge', String(charge)); fd.append('multiplicity', String(mult));
        const [rec] = await api.post('/api/structures/upload', fd);
        return rec.id;
      };
      const a = await up(files.R), b = await up(files.P);
      const e = await api.post('/api/edges', { source: a, target: b });
      return e.id;
    }
    const added = await api.post('/api/structures', { text: reaction, multiplicity: mult, optimize: false });
    const edge = (added || []).find((x) => x.edge)?.edge;
    if (!edge) throw new Error('Both sides of the reaction are the same structure');
    return edge;
  };
  const label = useFiles ? `${files.R.name} → ${files.P.name}` : `${names(R)} → ${names(Pr)}`;
  const findConformers = async () => {
    setBusy('find');
    await attempt(async () => {
      const edge = await addEnds();
      const jobs = await api.post('/api/jobs', { op: 'channels', edges: [edge], profile,
        params: params({ conformers_only: true, pairs_per_mechanism: 0 }), label: `Reaction channels setup: ${label}` });
      prefs.set('profile', profile);
      setMapJobId(null); setData(null); setStage('sampling');
      setDropped({ R: new Set(), P: new Set() }); setPaths([]); setDiscarded(new Set()); setMechOff(new Set()); setPicked(null);
      set({ view: { ...state.view, job: jobs[0].id, rx: useFiles ? '' : reaction } });
    });
    setBusy(null);
  };
  const edgeOf = () => (job?.targets?.edges || [])[0];
  const lookForMore = async () => {
    setBusy('explore');
    await attempt(async () => {
      const jobs = await api.post('/api/jobs', { op: 'channels', edges: [edgeOf()], profile: job?.profile ?? profile,
        params: params({ conformers_only: true, pairs_per_mechanism: 0, explore_mechanisms: explore, pools_from: jobId }),
        label: `Reaction channels setup: more mechanisms, ${label}` });
      setMapJobId(jobs[0].id); setStage('scoring');
    });
    setBusy(null);
  };
  const run = async () => {
    setBusy('run');
    await attempt(async () => {
      const entries = paths.map((p) => ({ start: p.s, end: p.p, mechanism: data.mechanisms[p.m].key }));
      const jobs = await api.post('/api/jobs', { op: 'channels', edges: [edgeOf()], profile: job?.profile ?? profile,
        params: params({ pools_from: sourceId, search_pairs: entries, pairs_per_mechanism: 0,
          explore_mechanisms: mapJobId ? explore : (values.explore_mechanisms ?? 0) }),
        label: `Reaction channels: ${label} (${paths.length} chosen paths)` });
      openJob(jobs[0].id);
    });
    setBusy(null);
  };
  const stop = () => attempt(() => api.post(`/api/jobs/${encodeURIComponent(sourceId)}/cancel`));

  // ---- the scene's arcs, focus and hint for this step
  const color = (m) => MECH_COLORS[m % MECH_COLORS.length];
  const arcs = [], focus = new Set();
  let bonds = null, hint = '';
  if (step === 2 && data?.pairs?.length) {
    for (let m = 0; m < nMech; m += 1) {
      if (mechOff.has(m)) continue;
      const faint = hoverMech != null && hoverMech !== m;
      queue(m).slice(0, 3).forEach((x, k) => arcs.push({ s: x[0], p: x[1], color: color(m), faint, lift: m * 3 + k }));
    }
    const hm = hoverMech ?? [...Array(nMech).keys()].find((m) => !mechOff.has(m));
    if (hm != null) bonds = data.mechanisms[hm]?.atoms;
    hint = 'Arcs: each mechanism’s three closest-fit pairs · dashed on the reactants: red breaks, green forms';
  }
  if (step === 3) {
    paths.forEach((p, i) => arcs.push({ s: p.s, p: p.p, color: color(p.m), on: sel === i, lift: (i % 4) * 1.5 }));
    if (sel != null && paths[sel]) { focus.add(`R${paths[sel].s}`); focus.add(`P${paths[sel].p}`); }
    if (armed?.s != null) focus.add(`R${armed.s}`);
    hint = armed ? (armed.s == null ? 'Click a reactant conformer' : 'Now click a product conformer') : 'Click a card, or a conformer, to see its path';
  }
  if (step === 1) {
    if (picked) focus.add(`${picked.side}${picked.i}`);
    hint = 'Height: energy above each end’s lowest conformer · click one to leave it out';
  }
  if (hover) focus.add(`${hover.side}${hover.i}`);
  const onClickConf = (id) => {
    if (step === 1) { setPicked(picked && picked.side === id.side && picked.i === id.i ? null : id); return; }
    if (step === 3 && armed) {
      if (dropped[id.side].has(id.i)) return;
      if (id.side === 'R') { setArmed({ ...armed, s: id.i }); return; }
      if (armed.s == null) return;
      const k = key3(armed.s, id.i, armed.m);
      const at = paths.findIndex((p) => key3(p.s, p.p, p.m) === k);
      if (at >= 0) { setSel(at); setArmed(null); return; }
      if (!(data.pairs || []).some((x) => x[0] === armed.s && x[1] === id.i && x[2] === armed.m)) {
        setNote('That pair has no atom mapping for this mechanism'); setArmed(null); return;
      }
      setPaths([...paths, { s: armed.s, p: id.i, m: armed.m, own: true, locked: true, fresh: true }]);
      setSel(paths.length); setArmed(null); setNote('');
      return;
    }
    if (step === 3) {
      const at = paths.findIndex((p) => (id.side === 'R' ? p.s : p.p) === id.i);
      if (at >= 0) setSel(at);
    }
  };

  // ---- the stepper: each finished step's result
  const results = [
    useFiles ? `${files.R.name} → ${files.P.name}` : smilesReady ? `${atoms} atoms` : '',
    data ? `${kept('R')} + ${kept('P')} conformers` : '',
    nMech ? `${nMech - mechOff.size} mechanism${nMech - mechOff.size === 1 ? '' : 's'}` : '',
    paths.length ? `${paths.length} path${paths.length === 1 ? '' : 's'}` : '',
  ];
  const reachable = [true, step1Ok || !!jobId, !!(data && nMech), !!(data && nMech > mechOff.size)];
  const wanted = step === 3 ? [...new Set(paths.flatMap((p) => [`R${p.s}`, `P${p.p}`]))] : [];
  const thumbs = useThumbs(step === 3 ? data : null, wanted);
  const running = !!(sourceId && stage && stage !== 'ready' && stage !== 'failed');
  const srcJob = sourceId ? state.jobs[sourceId] : null;
  const elapsed = srcJob?.started ? Math.max(0, Math.round(Date.now() / 1000 - srcJob.started)) : null;
  const [, tick] = useState(0);
  useEffect(() => { if (!running) return undefined; const t = setInterval(() => tick((n) => n + 1), 1000); return () => clearInterval(t); }, [running]);

  const field = (k) => (op?.schema?.properties?.[k] ? html`<${Field} key=${k} op="channels" name=${k} prop=${op.schema.properties[k]}
    value=${values[k]} onChange=${(x) => setValues({ ...values, [k]: x })} />` : null);
  const help = (anchor, what) => html`<a class="chg-help" href=${`/manual/channels#${anchor}`} target="_blank" rel="noopener" title=${what} aria-label=${what}>?</a>`;
  const mechSrc = (m, w = 200, h = 140) => `/api/jobs/${encodeURIComponent(sourceId)}/channel-guide/mechanism/${m}.svg?w=${w}&h=${h}`;

  let panel;
  if (step === 0) {
    panel = html`
      <h2>What reacts?${help('what-goes-in', 'What goes in')}</h2>
      <label class="chg-rx"><span class="sr-only">Reaction SMILES</span>
        <input class=${`mono ${text.trim() && !useFiles && (!parsed || mols.some((m) => info[m]?.error)) ? 'bad' : ''}`} spellcheck="false" autocomplete="off"
          placeholder=${`reactants>>products, e.g. ${EXAMPLE}`} value=${text} disabled=${useFiles} onInput=${(e) => setText(e.target.value)} /></label>
      ${!useFiles && smilesReady && html`<div class="chg-scheme">
        <img src=${depictUrl(smilesOf(R), 260, 110)} alt=${names(R)} /><span aria-hidden="true">→</span><img src=${depictUrl(smilesOf(Pr), 260, 110)} alt=${names(Pr)} /></div>`}
      ${!useFiles && smilesReady && html`<p class="chg-facts">${atoms} atoms · charge ${signed(chargeR).replace('+', '')} · ${spinName(mult)}${!missing && !chargeOff && !same ? html` · <span class="chg-ok">same atoms on both sides</span>` : ''}</p>`}
      ${useFiles && html`<p class="chg-facts">${files.R.name} → ${files.P.name} · charge ${charge} · ${spinName(mult)}</p>`}
      ${!useFiles && text.trim() && !parsed && html`<p class="chg-warn">Write it as reactants>>products, e.g. ${EXAMPLE}</p>`}
      ${!useFiles && mols.filter((m) => info[m]?.error).map((m) => html`<p class="chg-warn">${m}: ${info[m].error}</p>`)}
      ${!useFiles && missing && html`<p class="chg-warn">The two sides have different atoms: the products have ${missing}.</p>`}
      ${!useFiles && chargeOff && html`<p class="chg-warn">The two sides' charges differ (${signed(chargeR)} and ${signed(chargeP)}).</p>`}
      ${!useFiles && !spinOk && html`<p class="chg-warn">${electrons} electrons cannot be a ${spinName(mult)}.</p>`}
      ${!useFiles && same && html`<p class="chg-warn">Both sides are the same molecules.</p>`}
      <details class="chg-more"><summary>More</summary>
        <label class="field"><span class="field-label">Spin</span>
          ${!useFiles && html`<select value=${spinMode} onChange=${(e) => { setSpinMode(e.target.value); if (e.target.value === 'other') setOtherMult(mult); }}>
            <option value="species">From the reactants: ${spinName(fromSpecies)}</option>
            <option value="lowest">Lowest: ${spinName(lowest)}</option>
            <option value="other">Other…</option>
          </select>`}
          ${(spinMode === 'other' || useFiles) && html`<input type="number" min="1" step="1" aria-label="Multiplicity" value=${otherMult} onInput=${(e) => setOtherMult(parseInt(e.target.value, 10) || 1)} />`}</label>
        <div class="field"><span class="field-label">Use my own structures (.xyz)</span>
          <label class="chg-file">Reactant <input type="file" accept=".xyz" onChange=${(e) => setFiles({ ...files, R: e.target.files[0] || null })} /></label>
          <label class="chg-file">Product <input type="file" accept=".xyz" onChange=${(e) => setFiles({ ...files, P: e.target.files[0] || null })} /></label>
          ${useFiles && html`<label class="chg-file">Charge <input type="number" step="1" value=${charge} onInput=${(e) => setCharge(parseInt(e.target.value, 10) || 0)} /></label>`}</div>
      </details>
      <div class="chg-go"><button class="btn primary" disabled=${!step1Ok} onClick=${() => setStep(1)}>Next ›</button></div>`;
  } else if (step === 1 && (!sourceId || stage === 'failed' || stage === 'missing')) {
    panel = html`
      <h2>Find each end's conformers${help('conformers', 'How conformers are found')}</h2>
      ${field('backend')}
      <details class="chg-more"><summary>More</summary>${field('n_conformers')}${field(values.backend === 'crest' ? 'crest_ewin' : 'rdkit_ewin')}${field('workers')}
        <${ProfilePicker} value=${profile} onChange=${setProfile} /></details>
      ${stage === 'failed' && html`<p class="chg-warn">That search stopped before it finished; its log is on its calculation's page.</p>`}
      ${stage === 'missing' && html`<p class="chg-warn">That search is not in this session. Find conformers starts a new one.</p>`}
      <div class="chg-go"><button class="btn primary" disabled=${busy === 'find' || !step1Ok} onClick=${findConformers}>${busy === 'find' ? 'Starting…' : 'Find conformers'}</button></div>
      <p class="chg-note">Seconds to minutes; up to an hour for flexible molecules. Every reactant–product pair is then compared, mechanism by mechanism.</p>`;
  } else if (step === 1) {
    panel = html`
      <h2>${data ? `${kept('R')} reactant, ${kept('P')} product conformers` : 'Finding conformers…'}${help('conformers', 'How conformers are found')}</h2>
      ${running && html`<p class="chg-run"><span class="chg-spin" aria-hidden="true"></span>${stage === 'sampling' ? 'Sampling and minimizing each end' : `Comparing ${data ? data.start.length * data.end.length : ''} pairs, mechanism by mechanism`}${elapsed != null ? ` · ${elapsed} s` : ''}
        <button class="btn small" onClick=${stop}>Stop</button></p>`}
      ${running && html`<p class="chg-note">You can leave this page; its address brings you back to this search.</p>`}
      ${data && !picked && html`<p class="chg-note">Click a conformer to leave it out.</p>`}
      ${picked && data && html`<div class="chg-picked"><b>${picked.side === 'R' ? 'Reactant' : 'Product'} ${numOf(picked.side, picked.i)}</b> · ${signed(+place[picked.side][picked.i].rel.toFixed(1))} kcal/mol
        <button class="btn small" onClick=${() => toggleDrop(picked.side, picked.i)}>${dropped[picked.side].has(picked.i) ? 'Put back' : 'Leave out'}</button></div>`}
      ${(dropped.R.size + dropped.P.size) > 0 && html`<p class="chg-note">${dropped.R.size + dropped.P.size} left out · <button class="btn-link" onClick=${() => { const d = { R: new Set(), P: new Set() }; setDropped(d); setPaths(suggest(paths, K, cap, mechOff, discarded, d)); }}>Put all back</button></p>`}
      ${note && html`<p class="chg-note">${note}</p>`}
      <details class="chg-more"><summary>More</summary>
        <button class="btn small" disabled=${running} onClick=${() => { set({ view: { ...state.view, job: null } }); setData(null); setStage(null); setMapJobId(null); setPaths([]); }}>Search again with other settings…</button>
        <p class="chg-note">Clears the mechanisms and paths.</p></details>
      <div class="chg-go"><button class="btn primary" disabled=${!nMech} onClick=${() => setStep(2)}>${nMech ? 'Next ›' : 'Comparing pairs…'}</button></div>`;
  } else if (step === 2) {
    panel = html`
      <h2>Which bonds change?${help('mechanisms', 'What a mechanism is')}</h2>
      <div class="chg-mechs">${(data?.mechanisms || []).map((mc, m) => html`<label class=${`chg-mech ${mechOff.has(m) ? 'off' : ''}`}
          onMouseEnter=${() => setHoverMech(m)} onMouseLeave=${() => setHoverMech(null)}>
        <input type="checkbox" checked=${!mechOff.has(m)} onChange=${(e) => { const o = new Set(mechOff); if (e.target.checked) o.delete(m); else o.add(m); setMechOff(o); setPaths(suggest(paths, K, cap, o)); }} />
        <span class="chg-dot" style=${`background:${color(m)}`}></span>
        <img class="chg-mech-pic" src=${mechSrc(m)} alt=${mc.key} title=${mc.key} />
        <span class="chg-mech-n">${queue(m).length} pairs</span></label>`)}</div>
      <p class="chg-legend"><span class="chg-break">breaks</span> · <span class="chg-form">forms</span></p>
      <details class="chg-more"><summary>More</summary>
        <div class="chg-row"><label class="field"><span class="field-label">Look for up to</span><input type="number" min="1" step="1" value=${explore} onInput=${(e) => setExplore(Math.max(1, parseInt(e.target.value, 10) || 1))} /></label>
          <button class="btn small" disabled=${busy === 'explore' || running} onClick=${lookForMore}>Look for more mechanisms</button></div>
        <p class="chg-note">Relays and exchanges through other molecules, compared the same way. Runs the comparison again.</p></details>
      ${running && html`<p class="chg-run"><span class="chg-spin" aria-hidden="true"></span>Comparing pairs again…${elapsed != null ? ` · ${elapsed} s` : ''}</p>`}
      <div class="chg-go"><button class="btn primary" disabled=${nMech <= mechOff.size} onClick=${() => { setStep(3); if (!paths.length) setPaths(suggest([])); }}>Next ›</button></div>`;
  } else {
    const groups = [...Array(nMech).keys()].filter((m) => !mechOff.has(m));
    panel = html`
      <h2>Which paths to run?${help('paths', 'How paths are ordered')}</h2>
      <div class="chg-cards">${groups.map((m) => html`<div class="chg-group">
        <div class="chg-group-head"><span class="chg-dot" style=${`background:${color(m)}`}></span><img class="chg-mech-mini" src=${mechSrc(m, 120, 70)} alt="" title=${data.mechanisms[m].key} /></div>
        ${paths.map((p, i) => [p, i]).filter(([p]) => p.m === m).map(([p, i]) => {
          const r = rankOf(p);
          return html`<div class=${`chg-card ${sel === i ? 'on' : ''} ${p.locked ? 'locked' : ''} ${p.fresh ? 'fresh' : ''}`} onClick=${() => setSel(sel === i ? null : i)}>
            <span class="chg-thumbs">${thumbs(`R${p.s}`) ? html`<img src=${thumbs(`R${p.s}`)} alt="" />` : html`<span class="chg-ph"></span>`}${thumbs(`P${p.p}`) ? html`<img src=${thumbs(`P${p.p}`)} alt="" />` : html`<span class="chg-ph"></span>`}</span>
            <span class="chg-card-t">Reactant ${numOf('R', p.s)} → Product ${numOf('P', p.p)}</span>
            <span class="chg-card-s" title="Pairs are tried in order of how little the atoms move between the two conformers: a search order, not a barrier estimate">${p.own ? 'picked by you' : r ? `${ORD(r)} closest fit` : ''}${p.locked && !p.own ? ' · locked' : ''}</span>
            <span class="chg-card-a">${sel === i && !p.own && html`<button class="btn small" aria-pressed=${!!p.locked} onClick=${(e) => { e.stopPropagation(); setPaths(paths.map((q, k) => (k === i ? { ...q, locked: !q.locked } : q))); }}>${p.locked ? 'Unlock' : 'Lock'}</button>`}
              <button class="btn small" title="Replace it with the next closest fit" onClick=${(e) => { e.stopPropagation(); swap(i); }}>Swap</button></span>
          </div>`;
        })}
        <button class=${`btn-link chg-own ${armed?.m === m ? 'on' : ''}`} onClick=${() => setArmed(armed?.m === m ? null : { m })}>${armed?.m === m ? 'Cancel picking' : '+ Pick my own'}</button>
      </div>`)}</div>
      ${note && html`<p class="chg-note">${note}</p>`}
      <details class="chg-more"><summary>More</summary><div class="chg-row">
        <label class="field"><span class="field-label">Per mechanism</span><input type="number" min="1" step="1" value=${K}
          onInput=${(e) => { const k = Math.max(1, parseInt(e.target.value, 10) || 1); setK(k); setPaths(suggest(paths, k, cap)); }} /></label>
        <label class="field"><span class="field-label">At most in all (0 = no cap)</span><input type="number" min="0" step="1" value=${cap}
          onInput=${(e) => { const c = Math.max(0, parseInt(e.target.value, 10) || 0); setCap(c); setPaths(suggest(paths, K, c)); }} /></label></div>
        ${field('validate_minima_with_hessian')}</details>
      ${paths.length > 30 && html`<p class="chg-warn">${paths.length} paths: this will take a while.</p>`}
      <div class="chg-go"><button class="btn primary" disabled=${!paths.length || busy === 'run' || running} onClick=${run}>${busy === 'run' ? 'Starting…' : `Run ${paths.length} path${paths.length === 1 ? '' : 's'} ›`}</button></div>
      <p class="chg-note">Each path: a path search, then every TS optimized and checked by an IRC; the TSs are pooled into channels.</p>`;
  }

  const sceneHint = !data ? (running ? 'Sampling and minimizing each end…' : 'Both ends’ conformers will appear here') : hint;
  return html`<div class="chg">
    <ol class="chg-steps">${STEPS.map((t, i) => html`<li><button class=${`${i === step ? 'on' : ''} ${i < step ? 'done' : ''}`}
      disabled=${i !== step && !reachable.slice(0, i + 1).every(Boolean)} onClick=${() => setStep(i)}>
      <span class="chg-n">${i + 1}</span><span class="chg-t">${t}</span>${results[i] && i !== step && html`<span class="chg-r">${results[i]}</span>`}</button></li>`)}</ol>
    <div class="chg-body">
      <${Scene} data=${step === 0 ? null : data} place=${place} dropped=${dropped} step=${step} arcs=${arcs} focus=${focus} bonds=${bonds}
        armed=${!!(armed && armed.s != null)} hint=${sceneHint} onHover=${setHover} onClick=${onClickConf} />
      <aside class="chg-panel" aria-live="polite">${panel}</aside>
    </div>
  </div>`;
}
