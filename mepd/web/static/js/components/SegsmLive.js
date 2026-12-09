// Single-ended GSM, live (mepd.segsm_discover.LiveWalk, streams of kind "segsm"): one run's walk from its start
// toward the other end. Each string grows node by node along its driving coordinates (bonds to break, solid
// red; bonds to form, dashed blue), stops past one barrier, and splits at a new intermediate where the next string
// starts. Three views of the same moment: the walk as a strip of the intermediates reached, the molecule at the
// chosen node with its driven bonds, the energy of the whole walk with the string growing at its end, and one
// gauge per driven bond showing how far it has moved.
import { html, useEffect, useMemo, useRef, useState } from '../lib.js';
import { cssVar } from './ReactorLive.js';

// Covalent radii (Angstrom): where a bond to form is "made" (gauge's target band).
const RADII = { H: 0.31, B: 0.84, C: 0.76, N: 0.71, O: 0.66, F: 0.57, Si: 1.11, P: 1.07, S: 1.05, Cl: 1.02, Br: 1.2, I: 1.39,
  Li: 1.28, Na: 1.66, Mg: 1.41, Al: 1.21, K: 2.03, Ca: 1.76, Fe: 1.32, Ni: 1.24, Cu: 1.32, Zn: 1.22, Pd: 1.39, Pt: 1.36 };
const bondLength = (a, b) => 1.15 * ((RADII[a] || 1.0) + (RADII[b] || 1.0));

function runsOf(progress) {
  const out = [];
  for (const [name, st] of Object.entries(progress?.streams || {})) {
    if (st.kind !== 'segsm' || !st.data) continue;
    out.push({ id: name, ...st.data, updated: st.updated || 0, finished: !!st.finished });
  }
  return out.sort((a, b) => (a.finished - b.finished) || (b.updated - a.updated));
}

const fmt = (v, d = 1) => (v == null ? '–' : `${v >= 0 ? '' : '−'}${Math.abs(v).toFixed(d)}`);
const pairName = (sym, key) => { const [i, j] = key.split('-').map(Number); return `${sym[i]}${i + 1}–${sym[j]}${j + 1}`; };

// ---------------------------------------------------------------- 3D

function Molecule({ symbols, frame, drive, height = 300 }) {
  const host = useRef(null);
  const viewer = useRef(null);
  const fitted = useRef(false);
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
    m.setStyle({}, { stick: { radius: 0.11 }, sphere: { scale: 0.22 } });
    const at = (i) => ({ x: frame[3 * i], y: frame[3 * i + 1], z: frame[3 * i + 2] });
    const brk = cssVar('--danger', '#b23b3b'), frm = cssVar('--accent', '#3868b8');
    const marked = new Set();
    for (const [kind, color] of [['break', brk], ['add', frm]]) {
      for (const [i, j] of drive?.[kind] || []) {
        const a = at(i), b = at(j);
        v.addCylinder({ start: a, end: b, radius: kind === 'break' ? 0.07 : 0.06, color, dashed: kind === 'add',
          fromCap: 1, toCap: 1 });
        const d = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
        v.addLabel(`${d.toFixed(2)} Å`, { position: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, z: (a.z + b.z) / 2 },
          fontSize: 11, fontColor: color, backgroundOpacity: 0.0, inFront: true });
        marked.add(i); marked.add(j);
      }
    }
    for (const i of marked) {
      v.addLabel(`${symbols[i]}${i + 1}`, { position: at(i), fontSize: 10, fontColor: cssVar('--heading', '#17324a'),
        backgroundColor: cssVar('--panel', '#fff'), backgroundOpacity: 0.7, inFront: true, alignment: 'bottomLeft' });
    }
    if (!fitted.current) { v.zoomTo(); fitted.current = true; }
    v.render();
  }, [symbols, frame, drive]);
  return html`<div ref=${host} class="segsm-mol" style=${`height:${height}px;position:relative`}></div>`;
}

// ---------------------------------------------------------------- energy of the whole walk

function WalkProfile({ strings, pick, onPick, live, tipAt = null }) {
  const W = 520, H = 230, L = 40, R = 10, T = 14, B = 26;
  const pts = [];      // {s, n, x, e}
  let x = 0;
  strings.forEach((st, s) => {
    (st.energies || []).forEach((e, n) => {
      if (n === 0 && s > 0) return;        // a string starts where the last one split: one point
      pts.push({ s, n, x, e }); x += 1;
    });
  });
  const es = pts.map((p) => p.e).filter((e) => e != null);
  if (es.length < 1) return html`<div class="muted small">Waiting for the first string…</div>`;
  let lo = Math.min(...es), hi = Math.max(...es);
  if (hi - lo < 5) { hi += 2.5; lo -= 2.5; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const X = (i) => L + (pts.length > 1 ? (i / (pts.length - 1)) * (W - L - R) : 0);
  const Y = (e) => T + (1 - (e - lo) / (hi - lo)) * (H - T - B);
  const ticks = []; const step = [1, 2, 5, 10, 20, 50].find((s) => (hi - lo) / s <= 5) || 100;
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) ticks.push(v);
  const brk = cssVar('--danger', '#b23b3b'), acc = cssVar('--accent', '#3868b8'), mut = cssVar('--muted', '#5e6d78');
  const segs = strings.map((st, s) => pts.filter((p) => p.s === s || (p.s === s - 1 && p.n === (strings[s - 1].energies || []).length - 1)));
  const tip = tipAt ? (pts.find((p) => p.s === tipAt.s && p.n === tipAt.n) || pts[pts.length - 1]) : pts[pts.length - 1];
  const sel = pick ? pts.find((p) => p.s === pick.s && p.n === pick.n) : null;
  const click = (ev) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const fx = ((ev.clientX - r.left) / r.width) * W;
    let best = null;
    for (const p of pts) if (best == null || Math.abs(X(p.x) - fx) < Math.abs(X(best.x) - fx)) best = p;
    if (best) onPick({ s: best.s, n: best.n });
  };
  return html`
    <svg viewBox=${`0 0 ${W} ${H}`} class="segsm-profile" onClick=${click} role="img" aria-label="Energy along the walk">
      ${ticks.map((v) => html`<g><line x1=${L} x2=${W - R} y1=${Y(v)} y2=${Y(v)} class="segsm-grid" />
        <text x=${L - 6} y=${Y(v) + 4} text-anchor="end" class="segsm-tick">${v}</text></g>`)}
      <text x=${12} y=${(T + H - B) / 2} transform=${`rotate(-90 12 ${(T + H - B) / 2})`} text-anchor="middle" class="segsm-tick">kcal/mol</text>
      ${strings.map((st, s) => {
        const seg = segs[s]; if (!seg.length) return null;
        const x0 = X(seg[0].x), x1 = X(seg[seg.length - 1].x);
        return html`<g>
          <rect x=${x0} y=${T} width=${Math.max(0, x1 - x0)} height=${H - T - B} class=${`segsm-band ${s % 2 ? 'odd' : ''}`} />
          <text x=${Math.min(W - R - 24, Math.max(L + 24, (x0 + x1) / 2))} y=${H - 8} text-anchor="middle" class="segsm-tick">${`string ${s + 1}`}</text>
          <polyline points=${seg.filter((p) => p.e != null).map((p) => `${X(p.x)},${Y(p.e)}`).join(' ')}
            fill="none" stroke=${s === strings.length - 1 && live ? acc : mut} stroke-width=${s === strings.length - 1 ? 2.2 : 1.6} stroke-linejoin="round" />
        </g>`;
      })}
      ${strings.map((st, s) => {
        if (!st.split) return null;
        const p = pts.find((q) => q.s === s && q.n === (st.energies || []).length - 1) || segs[s][segs[s].length - 1];
        if (!p || st.split.energy == null) return null;
        const cx = X(p.x), cy = Y(st.split.energy), r = 6;
        const ret = st.split.label === 'A';
        return html`<g><title>${ret ? 'came back to its start' : st.split.label === 'B' ? 'reached the other end' : `new intermediate${st.split.smiles ? ` ${st.split.smiles}` : ''}`} · ${fmt(st.split.energy)} kcal/mol</title>
          <polygon points=${`${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`}
            class=${`segsm-split ${ret ? 'ret' : st.split.label === 'B' ? 'end' : ''}`} /></g>`;
      })}
      ${tip && tip.e != null && (live || tipAt) && html`<circle cx=${X(tip.x)} cy=${Y(tip.e)} r="5" class="segsm-tip" />`}
      ${sel && sel.e != null && html`<g><line x1=${X(sel.x)} x2=${X(sel.x)} y1=${T} y2=${H - B} stroke=${brk} stroke-dasharray="3 3" />
        <circle cx=${X(sel.x)} cy=${Y(sel.e)} r="4" fill=${brk} /></g>`}
    </svg>`;
}

// ---------------------------------------------------------------- gauges: one per driven bond

function Gauges({ symbols, st, n }) {
  const rows = [];
  for (const kind of ['break', 'add']) {
    for (const [i, j] of st.drive?.[kind] || []) {
      const key = `${i}-${j}`;
      const series = st.dist?.[key] || [];
      if (!series.length) continue;
      rows.push({ kind, key, series, target: kind === 'add' ? bondLength(symbols[i], symbols[j]) : null });
    }
  }
  if (!rows.length) return null;
  const all = rows.flatMap((r) => [...r.series, r.target || 0]).filter((v) => v);
  const lo = Math.max(0, Math.min(...all) - 0.3), hi = Math.max(...all) + 0.3;
  const W = 300, X = (d) => ((d - lo) / (hi - lo)) * W;
  return html`<div class="segsm-gauges">
    ${rows.map((r) => {
      const k = Math.min(n, r.series.length - 1);
      const now = r.series[k], d0 = r.series[0];
      const moved = r.kind === 'break' ? now - d0 : d0 - now;
      const done = r.kind === 'add' ? now <= r.target : now >= d0 + 0.8;
      const spark = r.series.map((d, m) => `${(m / Math.max(1, r.series.length - 1)) * 60},${16 - ((d - lo) / (hi - lo)) * 14}`).join(' ');
      return html`<div class=${`segsm-gauge ${r.kind}`}>
        <span class="segsm-gauge-name"><b>${r.kind === 'break' ? 'Break' : 'Form'}</b> ${pairName(symbols, r.key)}</span>
        <svg viewBox=${`0 0 ${W} 18`} class="segsm-track" preserveAspectRatio="none">
          <line x1="0" x2=${W} y1="9" y2="9" class="segsm-rail" />
          ${r.target && html`<rect x=${0} y="3" width=${X(r.target)} height="12" class="segsm-target" />`}
          <line x1=${X(d0)} x2=${X(d0)} y1="2" y2="16" class="segsm-start" />
          <line x1=${X(d0)} x2=${X(now)} y1="9" y2="9" class="segsm-moved" />
          <circle cx=${X(now)} cy="9" r="5" class="segsm-knob" />
        </svg>
        <svg viewBox="0 0 60 18" class="segsm-spark"><polyline points=${spark} fill="none" /></svg>
        <span class="mono small">${d0.toFixed(2)} → ${now.toFixed(2)} Å</span>
        <span class=${`small ${done ? 'segsm-ok' : moved < 0.05 ? 'segsm-stuck' : 'muted'}`}>${done ? (r.kind === 'add' ? 'formed' : 'broken')
          : moved < -0.05 ? 'moving away' : moved < 0.05 ? 'not moving' : `${r.kind === 'add' ? '−' : '+'}${moved.toFixed(2)} Å`}</span>
      </div>`;
    })}
  </div>`;
}

// ---------------------------------------------------------------- the panel

export function SegsmLive({ job, progress }) {
  const runs = useMemo(() => runsOf(progress), [progress]);
  const [chosen, setChosen] = useState(null);
  const [pick, setPick] = useState(null);       // {s, n}; null = follow the newest node
  const [replay, setReplay] = useState(null);   // {s, k}: string s growing, snapshot k of its growth
  const played = useRef(new Set());             // strings already replayed on their own (following the run)
  const running = ['running', 'queued'].includes(job.status);
  const run = runs.find((r) => r.id === chosen) || runs[0];
  useEffect(() => { setPick(null); setReplay(null); played.current = new Set(); }, [run?.id]);
  const strings = run?.strings || [];
  const last = strings.length - 1;
  // Following the run: every string that finishes (with its growth recorded) is played once, node by node.
  useEffect(() => {
    if (pick || replay || !run) return;
    for (let k = 0; k <= last; k += 1) {
      const key = `${run.id}/${k}`;
      if (strings[k]?.growth?.length > 1 && !played.current.has(key)) {
        played.current.add(key);
        setReplay({ s: k, k: 0 });
        return;
      }
    }
  }, [run?.id, last, strings[last]?.growth?.length, pick, replay]);
  useEffect(() => {
    if (!replay) return undefined;
    const g = strings[replay.s]?.growth || [];
    const t = setTimeout(() => setReplay((r) => (r && r.k + 1 < g.length ? { ...r, k: r.k + 1 } : null)), replay.k + 1 < g.length ? 90 : 600);
    return () => clearTimeout(t);
  }, [replay]);
  if (!run) return null;
  const live = running && !run.finished && run.status !== 'done';   // a path method's walk has no end of its own: the job's
  const snap = replay ? strings[replay.s]?.growth?.[replay.k] : null;
  const shownStrings = snap ? strings.slice(0, replay.s + 1).map((x, i) => (i === replay.s ? { ...x, energies: snap.e, split: null } : x)) : strings;
  const s = snap ? replay.s : pick ? Math.min(pick.s, last) : last;
  const st = strings[s] || {};
  const frames = st.frames || [];
  const n = snap ? Math.min(snap.tip, Math.max(0, frames.length - 1))
    : pick ? Math.min(pick.n, Math.max(0, frames.length - 1)) : Math.max(0, frames.length - 1);
  const frame = frames[n] || null;
  const e = snap ? snap.e[snap.tip] : st.energies?.[n];
  const sym = run.symbols || [];
  return html`
    <div class="card-block segsm-live">
      <div class="segsm-runs">
        ${runs.map((r) => html`<button type="button" class=${`segsm-run ${r.id === run.id ? 'on' : ''} ${r.finished || r.status === 'done' ? (r.reached ? 'reached' : 'ended') : 'growing'}`}
          title=${`${r.direction} from the ${r.start_label}, mechanism ${r.mechanism + 1}${r.stop ? ` · ${r.stop}` : ''}`}
          onClick=${() => setChosen(r.id)}>${r.direction === 'forward' ? '→' : '←'} ${r.tag} <span class="muted">${(r.strings || []).length}</span></button>`)}
      </div>
      <div class="segsm-walk">
        <span class="segsm-stop start">${run.start_label}</span>
        ${strings.map((x, k) => html`
          <span class=${`segsm-hop ${k === s ? 'on' : ''}`} onClick=${() => setPick({ s: k, n: (x.frames || x.energies || []).length - 1 })}>
            <span class=${`segsm-arrow ${k === last && live ? 'live' : ''}`}>string ${k + 1}${x.remap ? html` <span class="muted" title="re-mapped to the other end before the next string">↻</span>` : ''}</span>
            ${x.split
              ? html`<span class=${`segsm-stop ${x.split.label === 'A' ? 'ret' : x.split.label === 'B' ? 'end' : 'new'}`} title=${x.split.smiles || ''}>
                  ${x.split.label === 'A' ? 'back to start' : x.split.label === 'B' ? run.target_label : (x.split.smiles || 'intermediate')}
                  <span class="mono small"> ${fmt(x.split.energy)}</span></span>`
              : html`<span class="segsm-stop pending">${x.outcome || (k === last && live ? 'growing…' : '…')}</span>`}
          </span>`)}
        ${!(strings[last]?.split?.label === 'B') && html`<span class="segsm-stop ghost">${run.target_label}</span>`}
      </div>
      <div class="segsm-grid2">
        <div>
          ${frame ? html`<${Molecule} symbols=${sym} frame=${frame} drive=${st.drive} />` : html`<div class="muted small">No geometry yet.</div>`}
          <div class="small muted segsm-caption">${snap ? html`<b class="segsm-growing">growing</b> string ${s + 1}: ${snap.e.length} node(s), newest ${snap.tip + 1}` : `string ${s + 1}, node ${n + 1}/${frames.length || 1}`}${e != null ? html` · <b>${fmt(e, 2)}</b> kcal/mol` : ''}${!snap && st.gsm ? ` · GSM ${st.gsm}` : ''}
            ${!snap && st.growth?.length > 1 && html` · <a href="#" onClick=${(ev) => { ev.preventDefault(); setPick(null); setReplay({ s, k: 0 }); }}>▶ replay its growth</a>`}
            ${snap && html` · <a href="#" onClick=${(ev) => { ev.preventDefault(); setReplay(null); }}>skip</a>`}
            ${!snap && pick && html` · <a href="#" onClick=${(ev) => { ev.preventDefault(); setPick(null); }}>follow the newest node</a>`}</div>
        </div>
        <div>
          <${WalkProfile} strings=${shownStrings} pick=${snap ? null : { s, n }} onPick=${(p) => { setReplay(null); setPick(p); }}
            live=${live && running && !snap} tipAt=${snap ? { s, n: snap.tip } : null} />
          <div class="small muted">Energy along the whole walk, from the lowest reactant conformer. ◆ where a string split: filled, a new intermediate; hollow, back to its start. Click to look at any node.</div>
        </div>
      </div>
      <${Gauges} symbols=${sym} st=${st} n=${n} />
      ${run.stop && html`<p class="small muted">Run ended: ${run.stop}.</p>`}
    </div>`;
}
