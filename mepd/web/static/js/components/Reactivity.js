// Reactivity, the main page (Jan, 2026-12-10, second design): a flask, a map around it.
//   the flask      an Erlenmeyer drawn faint, a grey sphere in its base holding the molecules, moving (the
//                  interactive reactor, mepd.web.sandbox, at room temperature). Example molecules sit down the
//                  left as glass circles: drag one in, or tap it. + opens the builder over everything.
//   Open reactor   a click on the flask: everything else fades, the reactor's forces show (Collide, Piston); the
//                  wall is never drawn wider than the flask's base. A back arrow returns.
//   Open map       a click outside the flask: the workspace's minima on a dark plane, lit where they are, set
//                  apart by how different their geometries are (mepd/web/flat_map.py); a step whose TS was found
//                  is a lit arc as high as its IRC's energies. Find mechanism there takes reactants and products
//                  and runs Reaction channels on them; the map fills in as the run finds things.
import { html, useEffect, useRef, useState } from '../lib.js';
import { api, attempt } from '../api.js';
import { openJob, set, state, toast, useStore } from '../store.js';
import { cls, depictUrl, isSpecies } from '../util.js';
import { FULL, cssVar, useStage, xyzText } from './ReactorLive.js';
import { DesignView } from './Design.js';
import { RESHIKI, RESHIKI_VERSION, withoutMaps } from './DrawTool.js';

const AMBIENT_K = 300, REACTOR_K = 800;
const PICK_PX = 18;
// The examples down the left: [name, SMILES].
const EXAMPLES = [['Water', 'O'], ['Ethanol', 'CCO'], ['Acetic acid', 'CC(=O)O'], ['Benzene', 'c1ccccc1'],
  ['Aspirin', 'CC(=O)Oc1ccccc1C(=O)O'], ['Caffeine', 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'],
  ['LSD', 'CCN(CC)C(=O)[C@H]1CN(C)[C@@H]2Cc3c[nH]c4cccc(C2=C1)c34']];
const EMPTY = { mode: 'home', mols: [], sb: null, mech: null };

// ---------------------------------------------------------------- the page's state (kept for the browser tab)
const keyOf = () => `mepd.flask.${state.workspace?.root || ''}`;
function kept() {
  try { return { ...EMPTY, ...(JSON.parse(sessionStorage.getItem(keyOf()) || 'null') || {}) }; } catch { return { ...EMPTY }; }
}
const now = () => state.react || EMPTY;
function put(patch) {
  const next = { ...now(), ...(typeof patch === 'function' ? patch(now()) : patch) };
  set({ react: next });
  try { sessionStorage.setItem(keyOf(), JSON.stringify({ ...next, sb: next.sb ? { id: next.sb.id } : null })); } catch { /* full or private */ }
  return next;
}
const looksXyz = (t) => /^\s*\d+\s*\n/.test(t);
const counts = (ids) => ids.reduce((m, id) => ({ ...m, [id]: (m[id] || 0) + 1 }), {});

// ---------------------------------------------------------------- the reactor behind the flask
async function startReactor(mols, temperature = AMBIENT_K) {
  if (!mols.length) return null;
  const sb = await attempt(() => api.post('/api/sandbox', { counts: counts(mols), temperature }));
  put({ sb: sb || null });
  return sb;
}
// A reactor this page stops or swaps itself ends without a word (its last frame request fails).
const ended = new Set();
async function stopReactor() {
  const sb = now().sb;
  if (!sb) return;
  ended.add(sb.id);
  put({ sb: null });
  await api.del(`/api/sandbox/${sb.id}`).catch(() => {});
}
// More molecules into the flask: the running reactor goes on with them; none running: a new one.
async function intoFlask(ids) {
  const r = put((s) => ({ mols: [...s.mols, ...ids] }));
  const sb = r.sb;
  if (sb) {
    ended.add(sb.id);
    const next = await attempt(() => api.post(`/api/sandbox/${sb.id}/add`, { structures: ids }));
    if (next) { put({ sb: next }); return; }
    ended.delete(sb.id);
  }
  await startReactor(r.mols, r.mode === 'reactor' ? REACTOR_K : AMBIENT_K);
}
async function addText(text, name = null) {
  const t = text.trim();
  if (!t) return [];
  const body = looksXyz(t) ? { text: t, name } : { text: withoutMaps(t).split(/[.\s]+/).filter(Boolean).join('\n'), name };
  const added = await attempt(() => api.post('/api/structures', { ...body, optimize: true }));
  return (added || []).map((a) => a.id);
}
async function setMode(mode) {
  const s = put({ mode });
  if (mode === 'map') return;
  if (!s.sb) { if (s.mols.length) await startReactor(s.mols, mode === 'reactor' ? REACTOR_K : AMBIENT_K); return; }
  const send = (cmd) => api.post(`/api/sandbox/${s.sb.id}/command`, cmd).catch(() => {});
  if (mode === 'reactor') { send({ op: 'temperature', value: REACTOR_K }); send({ op: 'auto_collide', value: true }); } else {
    send({ op: 'auto_collide', value: false }); send({ op: 'piston', value: false }); send({ op: 'temperature', value: AMBIENT_K });
  }
}
async function takeOut(id) {
  const s = now(), k = s.mols.indexOf(id);
  const mols = s.mols.filter((_, i) => i !== k);
  await stopReactor();
  put({ mols, mode: mols.length ? s.mode : 'home' });
  if (mols.length) startReactor(mols, s.mode === 'reactor' ? REACTOR_K : AMBIENT_K);
}

// ---------------------------------------------------------------- the stage: live MD
// Frames by long poll; an atom pressed is pulled toward the pointer (a finger too). The wall shows in Reactor only.
function ReactorStage({ sb, reactor, onGone, onEvents, hud, onWide }) {
  const host = useRef(null);
  const stage = useStage(host);
  const frame = useRef(null), drag = useRef(null), sentAt = useRef(0), wallOn = useRef(reactor), wide = useRef(null), clear = useRef(false);
  wallOn.current = reactor;
  const send = (cmd) => api.post(`/api/sandbox/${sb.id}/command`, cmd).catch(() => {});
  const draw = () => {
    const f = frame.current;
    if (!f?.pos) return;
    const pulls = { ...(f.pulls || {}) };
    if (drag.current) pulls[drag.current.atom] = drag.current.target;
    const marks = Object.keys(pulls).length > 0 || f.collide?.i != null;
    stage.draw((v) => {
      v.addModel(xyzText(sb.symbols, f.pos.flat()), 'xyz');
      v.setStyle({}, FULL);
      if (drag.current) v.setStyle({ index: drag.current.atom }, { stick: { radius: 0.12 }, sphere: { scale: 0.35, color: cssVar('--warn', '#b7791f') } });
      if (f.collide?.a) {
        v.setStyle({ index: f.collide.a }, { stick: { radius: 0.12, color: cssVar('--chart-1', '#3868b8') }, sphere: { scale: 0.26 } });
        v.setStyle({ index: f.collide.b }, { stick: { radius: 0.12, color: cssVar('--chart-2', '#c26a1f') }, sphere: { scale: 0.26 } });
      }
    }, { extent: (wide.current ||= f.radius) * 1.04, shapes: marks || !wallOn.current });
    if (!clear.current && stage.viewer()) { stage.viewer().setBackgroundColor(0xffffff, 0); clear.current = true; }   // the sphere shows through
    if (wallOn.current) stage.setWall(f.piston && f.wall_now != null ? f.wall_now : f.radius, cssVar('--accent', '#3868b8'));
    const v = stage.viewer();
    if (!v || !marks) return;
    const line = (p, q, color) => v.addCylinder({ start: { x: p[0], y: p[1], z: p[2] }, end: { x: q[0], y: q[1], z: q[2] }, radius: 0.065, dashed: true, color, fromCap: 1, toCap: 1 });
    if (f.collide?.i != null) line(f.pos[f.collide.i], f.pos[f.collide.j], cssVar('--accent', '#3868b8'));
    for (const [atom, t] of Object.entries(pulls)) line(f.pos[+atom], t, cssVar('--warn', '#b7791f'));
    v.render();
  };
  useEffect(() => { stage.refit(); }, [sb.id]);
  useEffect(() => { draw(); }, [reactor]);
  useEffect(() => {
    let alive = true, seq = 0, rev = 0, last = 0;
    (async () => {
      while (alive) {
        try {
          const f = await api.get(`/api/sandbox/${sb.id}/frame?since=${seq}`);
          if (!alive) break;
          if (f.error || !f.alive) { onGone(f.error || null); break; }
          if ((f.events_rev || 0) > rev) { rev = f.events_rev; api.get(`/api/sandbox/${sb.id}/events`).then((ev) => alive && onEvents(ev.events)).catch(() => {}); }
          if (f.seq > seq) {
            seq = f.seq; frame.current = f; draw();
            if (host.current) host.current._sandbox = { viewer: stage.viewer(), frame: f };   // for tests
            if (Date.now() - last > 400 && hud.current) { last = Date.now(); hud.current.textContent = f.relaxing ? 'settling…' : `${(f.t_fs / 1000).toFixed(1)} ps`; }
            if (onWide && wide.current) onWide(wide.current);
          }
        } catch (e) { if (alive) onGone(String(e.message || e)); break; }
      }
    })();
    // A hidden tab holds the MD still (it is a process on the server).
    const vis = () => send({ op: 'pause', value: document.hidden });
    document.addEventListener('visibilitychange', vis);
    return () => { alive = false; document.removeEventListener('visibilitychange', vis); };
  }, [sb.id]);
  useEffect(() => {
    const el = host.current;
    if (!el) return undefined;
    const at = (e) => [e.clientX + window.scrollX, e.clientY + window.scrollY];
    const screen = (v, p) => { const s = v.modelToScreen({ x: p[0], y: p[1], z: p[2] }); return [s.x, s.y]; };
    const target = (v, atom, e) => {
      const p = frame.current.pos[atom], [ax, ay] = screen(v, p), [mx, my] = at(e);
      const off = v.screenOffsetToModel(mx - ax, my - ay, p[2]);
      return [p[0] + off.x, p[1] + off.y, p[2] + off.z];
    };
    const down = (e) => {
      const v = stage.viewer(), f = frame.current;
      if (!v || !f?.pos || e.button !== 0 || !e.isPrimary) return;
      const [mx, my] = at(e);
      let best = -1, d0 = e.pointerType === 'touch' ? PICK_PX * 1.6 : PICK_PX;
      f.pos.forEach((p, i) => { const [sx, sy] = screen(v, p); const d = Math.hypot(sx - mx, sy - my); if (d < d0) { d0 = d; best = i; } });
      if (best < 0) return;
      e.stopPropagation(); e.preventDefault();
      drag.current = { atom: best, target: f.pos[best].slice() };
      draw();
    };
    const move = (e) => {
      if (!drag.current) return;
      e.stopPropagation(); e.preventDefault();
      drag.current.target = target(stage.viewer(), drag.current.atom, e);
      if (Date.now() - sentAt.current > 40) { sentAt.current = Date.now(); send({ op: 'pull', atom: drag.current.atom, target: drag.current.target, k: e.shiftKey ? 120 : 25 }); }
      draw();
    };
    const up = (e) => {
      if (!drag.current) return;
      e.stopPropagation(); e.preventDefault();
      send({ op: 'release', atom: drag.current.atom });
      drag.current = null; draw();
    };
    const hold = (e) => { if (drag.current) { e.stopPropagation(); e.preventDefault(); } };
    el.addEventListener('pointerdown', down, true);
    window.addEventListener('pointermove', move, true);
    window.addEventListener('pointerup', up, true);
    window.addEventListener('pointercancel', up, true);
    el.addEventListener('touchstart', hold, { capture: true, passive: false });
    el.addEventListener('touchmove', hold, { capture: true, passive: false });
    return () => {
      el.removeEventListener('pointerdown', down, true);
      window.removeEventListener('pointermove', move, true);
      window.removeEventListener('pointerup', up, true);
      window.removeEventListener('pointercancel', up, true);
      el.removeEventListener('touchstart', hold, true);
      el.removeEventListener('touchmove', hold, true);
    };
  }, [sb.id]);
  return html`<div class="fl-3d" ref=${host} role="img" aria-label="The molecules, moving. Drag an atom to pull it."></div>`;
}

// How Find mechanism runs Reaction channels: 4 conformers a side, every conformer pair of every mechanism searched
// (with the operation's own 3 pairs a mechanism the Claisen's lowest TS, 32.8 kcal/mol, is missed: 62.2).
const CHANNELS = { n_conformers: 4, pairs_per_mechanism: 0 };
const search = (edge, label) => attempt(() => api.post('/api/jobs', { op: 'channels', edges: [edge], params: CHANNELS, label: label || 'reaction' }));
// What the reactor made: the molecules on the right of each settled event, added to the workspace once (so they
// are on the map). Their geometries are built from the SMILES the event was read as, then minimized.
const asked = new Set();
const madeIn = (events) => [...new Set(events.filter((e) => !e.tentative && e.reaction != null)
  .flatMap((e) => ((e.label || '').split(' -> ')[1] || '').split(' + ').map((x) => x.replace(/^\d+ /, '').trim()).filter(Boolean)))];
function keepFound(events) {
  const have = new Set(Object.values(state.workspace.structures).map((x) => x.smiles));
  madeIn(events).filter((smi) => !have.has(smi) && !asked.has(smi)).forEach((smi) => { asked.add(smi); addText(smi); });
}

// ---------------------------------------------------------------- glass circles
// A molecule as a circle: its drawing, its name under it. A tap does what a drag does.
function Glass({ smiles, name, onPick, drag, small = false, title = '' }) {
  return html`<button type="button" class=${cls('fl-glass', small && 'small')} draggable=${drag ? 'true' : 'false'} title=${title || name}
    onDragStart=${(e) => { e.dataTransfer.setData('text/x-mepd-mol', JSON.stringify(drag)); e.dataTransfer.effectAllowed = 'copy'; }}
    onClick=${onPick}>
    <span class="fl-disc"><img src=${depictUrl(smiles, 200, 200)} alt="" draggable="false" /></span>
    <span class="fl-label">${name}</span></button>`;
}
const nameOf = (s) => (s.name && s.name !== s.smiles ? s.name : s.formula || '');

// ---------------------------------------------------------------- the builder, over everything
function Builder({ onClose }) {
  const [which, setWhich] = useState('mepd');
  const [msg, setMsg] = useState('');
  const host = useRef(null), ed = useRef(null);
  useEffect(() => {
    const esc = (e) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', esc);
    return () => window.removeEventListener('keydown', esc);
  }, []);
  useEffect(() => {
    if (which !== 'reshiki') { setMsg(''); return undefined; }
    let gone = false;
    setMsg('Starting…');
    (async () => {
      if (window.innerWidth < 1040 || window.innerHeight < 680) { setMsg('ReShiki’s editor needs a window of at least 1040 × 680.'); return; }
      let info = await api.get('/api/reshiki').catch(() => null);
      if (info && !info.available && info.fetchable) {
        setMsg('Getting ReShiki’s editor, once…');
        await api.post('/api/reshiki/fetch').catch(() => {});
        for (let k = 0; k < 120 && !gone && !info?.available; k += 1) { await new Promise((r) => setTimeout(r, 1000)); info = await api.get('/api/reshiki').catch(() => null); }
      }
      if (gone) return;
      if (!info?.available) { setMsg('ReShiki’s editor is not on this server.'); return; }
      try {
        const { embed } = await import(`/vendor/reshiki/${RESHIKI_VERSION}/src/embed.js`);
        const e = embed(host.current, { title: 'ReShiki drawing editor', cjkFont: false });
        ed.current = e;
        await e.ready;
        if (!gone) setMsg('');
      } catch (err) { if (!gone) setMsg(`The editor did not start: ${err?.message || err}`); }
    })();
    return () => { gone = true; try { ed.current?.destroy(); } catch { /* gone */ } ed.current = null; };
  }, [which]);
  // What was built, as molecules of the workspace.
  const built = async () => {
    if (which === 'reshiki') {
      const smiles = ed.current ? await ed.current.save('smiles').catch(() => '') : '';
      if (!smiles.trim()) { setMsg('Draw a molecule first.'); return []; }
      return addText(smiles);
    }
    const rec = await attempt(() => api.post('/api/design/to-graph'));
    if (!rec) return [];
    return rec.reaction ? [...new Set(rec.species.flat())] : [rec.id];
  };
  const go = async (mode) => {
    const ids = await built();
    if (!ids.length) return;
    onClose();
    if (mode === 'reactor') await intoFlask(ids);
    setMode(mode);
  };
  return html`<div class="fl-build" role="dialog" aria-modal="true" aria-label="Build a molecule">
    <div class="fl-build-bar">
      <div class="segmented" role="group" aria-label="Editor">
        <button class=${which === 'mepd' ? 'on' : ''} aria-pressed=${which === 'mepd'} onClick=${() => setWhich('mepd')}>3D builder</button>
        <button class=${which === 'reshiki' ? 'on' : ''} aria-pressed=${which === 'reshiki'} onClick=${() => setWhich('reshiki')}
          title=${`ReShiki's 2D editor (${RESHIKI.by})`}>ReShiki</button></div>
      ${which === 'reshiki' && html`<span class="fl-credit"><b>ReShiki</b> by ${RESHIKI.by} · <a href=${RESHIKI.site} target="_blank" rel="noopener noreferrer">reshiki.com</a></span>`}
      <span class="fl-build-msg" role="status">${msg}</span>
      <button class="btn primary key" onClick=${() => go('reactor')}>To reactor</button>
      <button class="btn key" onClick=${() => go('map')}>To map</button>
      <button class="btn-icon" aria-label="Close" title="Close" onClick=${onClose}>×</button>
    </div>
    ${which === 'mepd' ? html`<div class="fl-build-body"><${DesignView} /></div>` : html`<div class="fl-build-body rsk" ref=${host}></div>`}
  </div>`;
}

function Forces({ sb, wide }) {
  const [wall, setWall] = useState(1);
  const [auto, setAuto] = useState(true);   // Reactor opens colliding (setMode)
  const [piston, setPiston] = useState(false);
  const [temp, setTemp] = useState(REACTOR_K);
  const send = (cmd) => api.post(`/api/sandbox/${sb.id}/command`, cmd).catch(() => {});
  useEffect(() => { setAuto(true); setPiston(false); send({ op: 'auto_collide', value: true }); }, [sb.id]);
  return html`<div class="rv-forces" role="group" aria-label="Forces">
    <span class="rv-forces-h">Forces</span>
    <button class="btn primary key" onClick=${() => send({ op: 'collide' })} title="Push two molecules together once">Collide</button>
    <label class="rv-sw"><input type="checkbox" checked=${auto} onChange=${(e) => { setAuto(e.target.checked); send({ op: 'auto_collide', value: e.target.checked }); }} /> keep colliding</label>
    <label class="rv-sw"><input type="checkbox" checked=${piston} onChange=${(e) => { setPiston(e.target.checked); send({ op: 'piston', value: e.target.checked, period_ps: 1, compress: 0.7, duty: 0.75 }); }} /> Piston</label>
    ${wide && html`<label class="rv-temp" title="The wall: as wide as the flask at most"><span>Wall</span><input type="range" min="0.25" max="1" step="0.01" value=${wall} aria-label="Wall size"
      onInput=${(e) => { setWall(+e.target.value); send({ op: 'radius', value: wide * +e.target.value }); }} /></label>`}
    <label class="rv-temp" title="Temperature"><input type="range" min="100" max="3000" step="50" value=${temp} aria-label="Temperature in kelvin"
      onInput=${(e) => setTemp(+e.target.value)} onChange=${(e) => send({ op: 'temperature', value: +e.target.value })} /><span>${temp} K</span></label>
  </div>`;
}

// ---------------------------------------------------------------- the map
const MAP_BG = '#07111c';
const KIND = { molecule: '#7df0d0', reactant: '#6fb6ff', product: '#ffb347', intermediate: '#d7e3ee' };
const SEARCH = '#7af4ff', WAIT = '#4a6a88';     // a path being searched; one waiting its turn
const smallest = () => (window.innerWidth > 760 ? 6.5 : 8.5);     // px to the Angstrom: below this a molecule cannot be read (a large screen shows more at once)
const ROW = 90;     // Angstrom of map before islands wrap to the next row
const Z_PER_KCAL = 0.12;     // Angstrom of height per kcal/mol
function moved(xyz, x, y, z = 0) {
  const lines = xyz.trim().split('\n'), atoms = lines.slice(2).map((l) => l.trim().split(/\s+/));
  const c = [0, 1, 2].map((k) => atoms.reduce((s, a) => s + +a[k + 1], 0) / atoms.length);
  return `${atoms.length}\n\n${atoms.map((a) => `${a[0]} ${(+a[1] - c[0] + x).toFixed(4)} ${(+a[2] - c[1] + y).toFixed(4)} ${(+a[3] - c[2] + z).toFixed(4)}`).join('\n')}\n`;
}
const hex = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16) / 255);
const mix = (a, b, t) => a.map((q, k) => q + (b[k] - q) * t);
// A lit spot on the plane: a bright core, and a halo around it that fades out (see-through, so neighbours' halos
// add up instead of hiding each other).
let lift = 0;
function disc(v, x, y, z, radii, cols, opacity) {
  const N = 36, vertexArr = [], normalArr = [], faceArr = [], colors = [];
  radii.forEach((R, r) => {
    for (let k = 0; k < N; k += 1) {
      const a = (2 * Math.PI * k) / N;
      vertexArr.push({ x: x + R * Math.cos(a), y: y + R * Math.sin(a), z }); normalArr.push({ x: 0, y: 0, z: 1 });
      colors.push(new window.$3Dmol.Color(cols[r][0], cols[r][1], cols[r][2]));
      if (r > 0) { const p = (r - 1) * N + k, q = (r - 1) * N + ((k + 1) % N), s = r * N + k, t = r * N + ((k + 1) % N); faceArr.push(p, s, t, p, t, q); }
    }
  });
  v.addCustom({ vertexArr, normalArr, faceArr, color: colors, opacity });
}
function glow(v, x, y, color, R, z = -2.3) {
  const bg = hex(MAP_BG), c = hex(color), core = Math.min(2.3, R * 0.42);
  lift = (lift + 1) % 40;      // no two spots at one height: they would flicker where they overlap
  disc(v, x, y, z - 0.1 - lift * 0.002, [core, core + (R - core) * 0.5, R], [c, mix(bg, c, 0.55), bg], 0.45);
  disc(v, x, y, z + lift * 0.002, [0, core * 0.45, core], [mix(c, [1, 1, 1], 0.7), mix(c, [1, 1, 1], 0.35), mix(bg, c, 0.8)], 1);
}
// A channel's path as frames from reactant to product, fetched once: what the map's travelling molecule is made of.
const GHOSTS = new Map();
const LOOP = 4600;     // ms for one crossing, its rests at either end included
function ghostOf(c, a, b, onCome) {
  if (!c.job || !c.name) return null;
  const key = `${c.job}|${c.name}|${c.rev ? 1 : 0}|${a}|${b}`;
  if (!GHOSTS.has(key)) {
    GHOSTS.set(key, null);
    api.post('/api/flat-map/ghost', { job: c.job, name: c.name, rev: !!c.rev, a, b }).then((d) => { GHOSTS.set(key, d); onCome(); }).catch(() => {});
  }
  return GHOSTS.get(key);
}
// where along its path the molecule is at a time: it rests on the reactant, crosses, rests on the product
const along = (now) => { const u = (now % LOOP) / LOOP, s = Math.min(1, Math.max(0, (u - 0.1) / 0.74)); return s * s * (3 - 2 * s); };
const still = () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

// CCHHHHO -> C2H4O (carbon, hydrogen, then the rest by letter)
function hill(atoms) {
  const n = {};
  (atoms.match(/[A-Z][a-z]?/g) || []).forEach((a) => { n[a] = (n[a] || 0) + 1; });
  const order = [...(n.C ? ['C', 'H'] : []), ...Object.keys(n).filter((a) => !(n.C && (a === 'C' || a === 'H'))).sort()].filter((a) => n[a]);
  return order.map((a) => a + (n[a] > 1 ? n[a] : '')).join('');
}
const GOLD = '#ffcf7a', SPOT = '#6fb6ff', FAINT = '#3d5873';
const MANY = 5;      // channels drawn between two species; the rest are in the link's card

// The map: looked at like a map. Drag moves it, the wheel (or a pinch) zooms, Shift + drag turns and tilts it.
// One spot per species, one pale molecule travelling between a pair along its lowest channel; a tap opens
// what is behind a spot or an arc.
function MapStage({ data, picked, sel, chan = 0, focus = null, onFocusItem, onPick, onHint, backdrop = false, flat2 = false, live = true, pending = '' }) {
  const [, redraw] = useState(0);
  const host = useRef(null), viewer = useRef(null), touched = useRef(false), cam = useRef({ az: 0, tilt: 52 });
  const where = useRef([]), extent = useRef([]), pulses = useRef([]), last = useRef('');
  const again = () => redraw((n) => n + 1);
  const [narrow, setNarrow] = useState(0);      // the screen's shape, coarsely: the rows are laid out for it
  const [came, setCame] = useState(0), movers = useRef([]);      // paths fetched so far; the molecules travelling along them
  const fitRef = useRef(null), tags = useRef([]), handles = useRef([]);
  // the reaction being searched: while it runs, the map is on it
  // what the map is narrowed to: a card's reaction; a picked molecule with every molecule of its formula (any of them may be
  // asked about next); else `other` (a search running)
  const scope = (other) => {
    if (backdrop) return null;
    if (sel) return new Set([+sel.slice(1).split(':')[0]]);
    const all = data?.islands || [];
    if (picked.length) { const f = all[+picked[0].split(':')[0]]?.formula; return new Set(all.map((i, k) => (i.formula === f ? k : -1)).filter((k) => k >= 0)); }
    return other === null || other === undefined || other < 0 ? null : new Set([other]);
  };
  const running = () => { const k = live && !backdrop ? (data?.islands || []).findIndex((i) => i.nodes.some((n) => n.running)) : -1; return k < 0 ? null : k; };
  // The words on the map, as many as fit: a barrier or a status before a name, and never one over another.
  const words = () => {
    const v = viewer.current;
    if (!v) return;
    v.removeAllLabels();
    const only = scope(running());      // a card open: its reaction's words alone
    // no word under a button or a card
    const kept = backdrop ? [] : [...host.current.parentElement.querySelectorAll('.fl-map-top > *, .fl-map-nav, .fl-side, .fl-card, .fl-mech')].map((c) => { const r = c.getBoundingClientRect(); return { x: r.left + window.scrollX, y: r.top + window.scrollY, w: r.width, h: r.height }; });
    [...tags.current].filter((t) => only === null || only.has(t.k)).sort((p, q) => ((q.pick && (picked.includes(q.pick) || q.pick === sel || q.pick === focus)) - (p.pick && (picked.includes(p.pick) || p.pick === sel || p.pick === focus))) || (q.o.fontSize || 13) - (p.o.fontSize || 13)).forEach((t) => {
      // a barrier with its channel count is cut to the barrier alone before it is given up
      [...new Set(t.text.includes(' kcal/mol') ? [t.text, t.text.split(' · ')[0], t.text.split(' ')[0]] : [t.text])].some((text) => {
      const s = v.modelToScreen(t.o.position), w = text.length * t.o.fontSize * 0.47 + 10, h = t.o.fontSize + 9, al = t.o.alignment;
      const x0 = al.endsWith('Right') ? s.x - w : al.endsWith('Left') ? s.x : s.x - w / 2, y = al.startsWith('bottom') ? s.y - h : al.startsWith('top') ? s.y : s.y - h / 2;
      const edge = host.current.getBoundingClientRect();
      const lo = edge.left + window.scrollX + 4, hi = edge.right + window.scrollX - 4, x = t.name && hi - lo > w ? Math.max(lo, Math.min(hi - w, x0)) : x0;      // a name is moved in from the edge
      if (x < lo - 2 || x + w > hi + 2) return false;      // never a word cut by the edge
      // a name that meets another word steps one line down before it is given up
      const down = (t.name ? [0, h + 4, 2 * (h + 4)] : [0]).map((d) => d + (t.line ? h + 6 : 0)).find((d) => !kept.some((k) => x < k.x + k.w + 4 && k.x < x + w + 4 && y + d < k.y + k.h + 2 && k.y < y + d + h + 2));
      if (down === undefined) return false;
      kept.push({ x, y: y + down, w, h, pick: t.pick }); v.addLabel(text, down || x !== x0 ? { ...t.o, screenOffset: new window.$3Dmol.Vector2(x - x0, -down) } : t.o);
      return true;
      });
    });
    handles.current = kept.filter((k) => k.pick);      // a word is a handle for what it names
  };
  const aim = () => {
    const v = viewer.current;
    if (!v) return;
    const tiltNow = flat2 ? 0 : cam.current.tilt;
    const view = v.getView(), t = (-tiltNow * Math.PI) / 360, a = (cam.current.az * Math.PI) / 360;
    view[4] = Math.sin(t) * Math.cos(a); view[5] = -Math.sin(t) * Math.sin(a); view[6] = Math.cos(t) * Math.sin(a); view[7] = Math.cos(t) * Math.cos(a);
    v.setView(view); v.render(); again();
  };
  // Everything on the map, framed in the space the bars and the open card leave. The map frames itself until it
  // is moved by hand; Fit hands it back.
  // The map itself is moved, by screen pixels. (The viewer's own translate turns the camera towards the spot instead,
  // which tilts the whole map.)
  const shift = (dx, dy) => {
    const v = viewer.current, o = v.modelToScreen({ x: 0, y: 0, z: 0 });
    const col = (p) => { const q = v.modelToScreen(p); return [q.x - o.x, q.y - o.y]; };
    const a = col({ x: 1, y: 0, z: 0 }), b = col({ x: 0, y: 1, z: 0 }), c = col({ x: 0, y: 0, z: 1 });
    const g00 = a[0] ** 2 + b[0] ** 2 + c[0] ** 2, g01 = a[0] * a[1] + b[0] * b[1] + c[0] * c[1], g11 = a[1] ** 2 + b[1] ** 2 + c[1] ** 2, det = g00 * g11 - g01 * g01;
    if (!(Math.abs(det) > 1e-9)) return;
    const u = (g11 * dx - g01 * dy) / det, w = (g00 * dy - g01 * dx) / det, view = v.getView();
    view[0] += a[0] * u + a[1] * w; view[1] += b[0] * u + b[1] * w; view[2] += c[0] * u + c[1] * w;
    v.setView(view);
  };
  const fit = () => {
    const v = viewer.current, el = host.current;
    if (!v || !el || !where.current.length) return;
    const W = el.clientWidth, H = el.clientHeight, box = el.getBoundingClientRect();
    // behind the flask page the map is a glimpse in the top right corner, under the Map button and clear of the flask
    const safe = backdrop ? { l: W * 0.66, r: W - 16, t: 64, b: H * 0.4 } : { l: 24, r: W - 24, t: Math.max(72, (document.querySelector('.fl-map-top')?.getBoundingClientRect().bottom || 0) - host.current.getBoundingClientRect().top + 8), b: H - 76 };
    const card = backdrop ? null : el.parentElement.querySelector('.fl-card, .fl-mech');
    if (card) { const c = card.getBoundingClientRect(); if (c.width > W * 0.7) safe.b = Math.min(safe.b, c.top - box.top - 12); else safe.l = Math.max(safe.l, c.right - box.left + 16); }
    const only = scope(running());      // a card open: its reaction alone is framed
    if (!backdrop) {      // the bars as they really are: the top one wraps on a small screen, the zoom keys move under it
      const bar = el.parentElement.querySelector('.fl-map-top'), nav = el.parentElement.querySelector('.fl-map-nav')?.getBoundingClientRect();
      if (bar) safe.t = Math.max(safe.t, Math.max(...[...bar.children].map((c) => c.getBoundingClientRect().bottom)) - box.top + 14);
      if (nav && nav.top - box.top < H / 2) safe.t = Math.max(safe.t, nav.bottom - box.top + 14);
    }
    const seen = () => { const q = [...where.current, ...extent.current].filter((w) => only === null || only.has(w.k)).map((w) => v.modelToScreen({ x: w.x, y: w.y, z: w.z })); const xs = q.map((p) => p.x - window.scrollX - box.left), ys = q.map((p) => p.y - window.scrollY - box.top);
      return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]; };
    v.zoomTo(); aim();
    const many = only !== null && only.size > 1, one = only !== null && !many;      // a picked molecule's formula: several reactions, shown like the whole map
    const room = one ? 30 : 56, sides = one ? Math.min(150, 0.2 * W) : Math.min(170, 0.34 * W);      // breathing space; at the sides, room for the names
    let most = 60;
    for (let k = 0; k < 3; k += 1) {
      const [x0, x1, y0, y1] = seen(), f = Math.max(0.2, Math.min(most, (safe.r - safe.l - sides) / Math.max(x1 - x0, 1), (safe.b - safe.t - room) / Math.max(y1 - y0, 1)));
      v.zoom(f); most /= f;
    }
    const scale = () => { const p = v.modelToScreen({ x: 0, y: 0, z: -2.2 }), q = v.modelToScreen({ x: 1, y: 0, z: -2.2 }); return Math.hypot(q.x - p.x, q.y - p.y); };
    const closest = backdrop ? 9 : one ? 30 : 24;      // px to the Angstrom: never so close that one molecule fills the map
    if (scale() > closest) v.zoom(closest / scale());
    // never smaller than can be read: a map too large for the screen starts at its top and is moved by hand
    const small = !backdrop && !one && scale() < smallest();
    if (small) { v.zoom(smallest() / scale()); const [p0, p1] = seen(); if (p1 - p0 > safe.r - safe.l - 40) v.zoom((safe.r - safe.l - 40) / (p1 - p0)); }
    for (let k = 0; k < 4; k += 1) {      // measured again each time: a move is not exact to the pixel under every camera
      let [x0, x1, y0, y1] = seen();
      const lead = small ? (many && picked.length ? where.current.find((w) => w.kind === 'node' && w.id === picked[picked.length - 1]) : where.current.find((w) => w.kind === 'node' && w.known === false)) : null;      // side products just shown: the map goes to them
      if (lead) { const q = [...where.current, ...extent.current].filter((w) => w.k === lead.k).map((w) => v.modelToScreen({ x: w.x, y: w.y, z: w.z })); const xs = q.map((p) => p.x - window.scrollX - box.left); x0 = Math.min(...xs); x1 = Math.max(...xs); y0 = Math.min(...q.map((p) => p.y - window.scrollY - box.top)); }
      const dx = (safe.l + safe.r) / 2 - (x0 + x1) / 2, dy = small && (lead || y1 - y0 > safe.b - safe.t) ? safe.t + 44 - y0 : (safe.t + safe.b) / 2 - (y0 + y1) / 2 + (flat2 ? 0 : 14);
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1) break;
      shift(dx, dy);
    }
    words(); v.render(); again();
  };
  useEffect(() => {
    const v = viewer.current, el = host.current, w = focus && where.current.find((x) => x.id === focus);
    if (!v || !el || !w || backdrop) return;
    const p = v.modelToScreen({ x: w.x, y: w.y, z: w.z }), box = el.getBoundingClientRect(), x = p.x - window.scrollX - box.left, y = p.y - window.scrollY - box.top;
    const t = 170, b = el.clientHeight - 120, dx = x < 70 ? 70 - x : x > el.clientWidth - 70 ? el.clientWidth - 70 - x : 0, dy = y < t ? t - y : y > b ? b - y : 0;
    if (dx || dy) { touched.current = true; shift(dx, dy); words(); v.render(); again(); }
  }, [focus]);
  const settle = useRef(0);
  // the words are laid out again once the map rests: doing it at every step of a gesture is what made it stutter
  const rest = () => { clearTimeout(settle.current); settle.current = setTimeout(() => { words(); viewer.current?.render(); again(); }, 140); };
  const zoom = (f) => { touched.current = true; viewer.current?.zoom(f); viewer.current?.render(); again(); rest(); };
  const pan = (dx, dy) => { touched.current = true; if (viewer.current) { shift(dx, dy); const v = viewer.current, el = host.current, box = el.getBoundingClientRect(), q = where.current.map((w) => v.modelToScreen({ x: w.x, y: w.y, z: w.z })); if (q.length) { const xs = q.map((p) => p.x - window.scrollX - box.left), ys = q.map((p) => p.y - window.scrollY - box.top), W = el.clientWidth, H = el.clientHeight, m = 140; const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), bar = document.querySelector('.fl-map-top')?.getBoundingClientRect(), top = Math.max(150, bar ? bar.bottom - box.top + 60 : 0), bot = H - 110;      // below the top bar, also when it wraps
      // what fits is held in place; what does not stops at its first and last edge
      const bx = x1 - x0 <= W - 60 ? (W - x0 - x1) / 2 : x0 > 40 ? 40 - x0 : x1 < W - 40 ? W - 40 - x1 : 0;
      const by = y1 - y0 <= bot - top ? ((top + bot) - (y0 + y1)) / 2 : y0 > top ? top - y0 : y1 < bot ? bot - y1 : 0;
      if (bx || by) shift(bx, by); } } viewer.current?.render(); again(); clearTimeout(settle.current); settle.current = setTimeout(() => { words(); viewer.current?.render(); }, 140); };      // the words and their handles follow once it rests      // the viewer counts y upward
  useEffect(() => {
    if (!window.$3Dmol || !host.current) return undefined;
    const v = window.$3Dmol.createViewer(host.current, { backgroundColor: MAP_BG, antialias: true, orthographic: true });
    v.setSlab(-2000, 2000);
    viewer.current = v;
    // the viewer's flat camera keeps the shape it was made with: after a resize its height is put right by hand
    const square = () => { const c = v.camera; if (c?.ortho && c.aspect > 0) { c.top = c.right / c.aspect; c.bottom = -c.top; c.updateProjectionMatrix(); } };
    square();
    const ro = new ResizeObserver(() => { v.resize(); square(); v.render(); setNarrow(Math.round((5 * host.current.clientWidth) / Math.max(1, host.current.clientHeight))); if (!touched.current) fitRef.current?.(); again(); });
    ro.observe(host.current);
    let raf = 0, dots = [], then = 0;
    const tick = (now) => {      // a light runs along every path being searched, and round a species being sampled
      raf = requestAnimationFrame(tick);
      let turned = false;      // each found reaction's molecule, moved on along its path
      const s = along(now);
      movers.current.forEach((g) => {      // resting on either molecule it is not drawn: the molecule itself is there
        const f = Math.round(s * (g.n - 1)), away = f > 0 && f < g.n - 1;
        if (f !== g.at) { g.at = f; if (away) g.model.setFrame(f); turned = true; }
        if (away !== g.away) { g.away = away; if (away) g.model.show(); else g.model.hide(); turned = true; }
      });
      if (now - then < 40 || (!pulses.current.length && !dots.length)) { if (turned) v.render(); return; }
      then = now;
      dots.forEach((d) => v.removeShape(d)); dots = [];
      const t = (now % 2200) / 2200;
      pulses.current.forEach((pts, k) => {
        const u = ((t + k * 0.37) % 1) * (pts.length - 1), i = Math.min(pts.length - 2, Math.floor(u)), f = u - i;
        dots.push(v.addSphere({ center: { x: pts[i].x + (pts[i + 1].x - pts[i].x) * f, y: pts[i].y + (pts[i + 1].y - pts[i].y) * f, z: pts[i].z + (pts[i + 1].z - pts[i].z) * f }, radius: 0.26, color: '#c9fbff' }));      // a light, too small to be an atom
      });
      v.render();
    };
    if (!still()) raf = requestAnimationFrame(tick);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); v.clear(); viewer.current = null; };
  }, []);
  fitRef.current = fit;
  // a card opening or closing changes the room: framed again once it has
  const before = useRef(null), seen = useRef(false), hold = useRef(false);
  const shape = () => (data?.islands || []).map((i) => `${i.nodes.length}.${i.links.length}`).join();
  const alone = !!(live && !backdrop && (data?.islands || []).some((i) => (i.live || []).length));      // a search drawn alone is framed like a card's reaction
  useEffect(() => { const t = setTimeout(() => {
    const v = viewer.current;
    if (!v || backdrop) return;
    if (sel || picked.length || alone) fitRef.current?.();
    else if (before.current && !before.current.held && before.current.shape !== shape()) { before.current = null; touched.current = false; fitRef.current?.(); }      // the map changed meanwhile: everything again
    else if (before.current) { v.setView(before.current.view); touched.current = before.current.held; before.current = null; hold.current = true; words(); v.render(); again(); }      // given back exactly
    else { touched.current = false; fitRef.current?.(); }      // no overview to give back: everything
  }, 120); return () => clearTimeout(t); }, [sel, picked.join(), alone]);
  useEffect(() => { touched.current = false; fit(); }, [flat2]);
  useEffect(() => {
    const v = viewer.current;
    if (!v || !data) return;
    const stamp = JSON.stringify([data, picked, sel, chan, focus, flat2, live, pending, narrow]);
    if (stamp === last.current) return;      // nothing changed: nothing redrawn
    last.current = stamp;
    const view = v.getView();
    // the overview as it stood before a card (or a search drawn alone) took the map: given back when that ends
    if (!backdrop && (sel || picked.length || alone)) { if (!before.current && seen.current) before.current = { view, held: touched.current, shape: shape() }; } else seen.current = true;
    v.removeAllModels(); v.removeAllShapes(); v.removeAllLabels();
    where.current = []; extent.current = []; pulses.current = []; movers.current = [];
    tags.current = [];
    const label = (text, position, o = {}, pick = null) => { if (!backdrop) tags.current.push({ text, pick, o: { position, fontSize: 13, fontColor: '#e6edf4', backgroundColor: MAP_BG, backgroundOpacity: 0.6, inFront: true, alignment: 'topCenter', ...o } }); };
    const highest = Math.max(1, ...data.islands.flatMap((i) => i.links.flatMap((l) => l.channels.slice(0, 12).map((c) => c.barrier))));
    const zk = Math.min(Z_PER_KCAL, 13 / highest);      // one scale for the whole map; the highest arc stays on it
    const order = data.islands.map((isl, k) => [isl, k]).sort((a, b) => (b[0].links.length > 0) - (a[0].links.length > 0));
    // Reactions first, lone molecules after them, in rows; the row width that lets the whole map be drawn largest
    // in the room this screen has.
    const sizes = order.map(([isl]) => {
      const xs = isl.nodes.map((n) => n.x), ys = isl.nodes.map((n) => n.y), lo = Math.min(...xs), hi = Math.max(...xs), ylo = Math.min(...ys), yhi = Math.max(...ys);
      return { half: (hi - lo) / 2 + 8, tall: (yhi - ylo) / 2 + 8, mx: (hi + lo) / 2, my: (yhi + ylo) / 2, lone: !isl.links.length };
    });
    const rows = (row) => {
      let x0 = 0, y0 = 0, deep = 0, wasLone = false, wide = 0, line = 0;
      const long = [0];
      const raw = sizes.map((d) => {
        if (x0 > 0 && (x0 + 2 * d.half > row || (d.lone && !wasLone))) { x0 = 0; y0 -= 2 * deep + 2 + (!d.lone && !flat2 ? 28 : 12); deep = 0; line += 1; long.push(0); }      // room for the arcs of the row in front
        wasLone = d.lone; deep = Math.max(deep, d.tall);
        const c = [x0 + d.half, y0 - d.tall, line]; x0 += 2 * d.half + 2; wide = Math.max(wide, x0); long[line] = x0;
        return c;
      });
      const at = raw.map(([x, y, q]) => [x + (wide - long[q]) / 2, y]);      // every row centred
      return { at, wide, high: 2 * deep - y0 + (flat2 ? 0 : 19) };      // room for two lines of names
    };
    const el = host.current, roomW = el.clientWidth - 48 - Math.min(120, 0.2 * el.clientWidth), roomH = Math.max(160, el.clientHeight - (backdrop ? 60 : 190));
    const fits = (r) => Math.min(roomW / r.wide, roomH / (r.high * (flat2 ? 1 : 0.72)));
    const tries = [20, 40, 60, 80, 100, 130, 170, 230, 320].map(rows), across = tries.filter((r) => roomW / r.wide >= smallest());      // rows no wider than can be read
    const placed = (across.length ? across : tries.slice(0, 1)).reduce((best, r) => { const sc = (q) => Math.max(smallest(), Math.min(24, fits(q))); return sc(r) > sc(best) * 1.02 || (sc(r) >= sc(best) * 0.98 && r.wide > best.wide) ? r : best; });
    const shownOnly = scope(alone ? data.islands.findIndex((q) => (q.live || []).length) : null);      // a card open, or a search running: its reaction alone
    order.forEach(([isl, k], oi) => {
      if (shownOnly !== null && !shownOnly.has(k)) return;
      const w0 = where.current.length, e0 = extent.current.length, t0 = tags.current.length;
      const d = sizes[oi], [cx, cy] = placed.at[oi];
      const at = (n) => [cx + n.x - d.mx, cy + n.y - d.my];
      // an intermediate says how far above the reaction's start it lies
      const name = (n) => (n.name || (n.via ? 'Intermediate' : hill(isl.formula))) + (n.via && n.above != null ? ` ${n.above >= 0 ? '+' : '−'}${Math.abs(n.above).toFixed(1)}` : '');
      const li0 = !backdrop && sel && +sel.slice(1).split(':')[0] === k ? +sel.split(':')[1] : -1, l0 = isl.links[li0];
      const way0 = l0 && (isl.routes || []).find((w) => w.some((x, q) => q && ((x === l0.a && w[q - 1] === l0.b) || (x === l0.b && w[q - 1] === l0.a))));
      // a search running and nothing picked: the reaction being searched alone, with what it is coming by
      const liveN = !backdrop && !l0 && !picked.length && live && (isl.live || []).length ? new Set([...isl.live.flat(), ...isl.nodes.filter((n) => n.running).map((n) => n.id)]) : null;
      const keepN = l0 ? new Set(way0 || [l0.a, l0.b]) : liveN;
      const keepL = liveN ? new Set(isl.links.map((l, q) => q).filter((q) => liveN.has(isl.links[q].a) && liveN.has(isl.links[q].b))) : l0 ? new Set(isl.links.map((l, q) => q).filter((q) => q === li0 || (way0 && way0.some((x, i) => i && ((x === isl.links[q].a && way0[i - 1] === isl.links[q].b) || (x === isl.links[q].b && way0[i - 1] === isl.links[q].a)))))) : null;
      const up = (n) => (flat2 || n.above == null ? 0 : zk * n.above);
      isl.nodes.forEach((n) => {
        if (keepN && !keepN.has(n.id)) return;
        const [x, y] = at(n), id = `${k}:${n.id}`, on = picked.includes(id), zb = -2.2 + up(n);      // a molecule on a route stands at its energy
        if (on || focus === id) glow(v, x, y, '#ffffff', 9, zb - 0.16);
        glow(v, x, y, n.known ? SPOT : FAINT, n.known ? 6 : 3, zb - 0.1);
        if (!flat2 || !n.smiles) v.addModel(moved(n.xyz, x, y, up(n)), 'xyz').setStyle({}, n.known ? { stick: { radius: 0.2 }, sphere: { scale: 0.3 } } : { stick: { radius: 0.1, opacity: 0.7 } });
        if (n.known) {      // its name, turned away from its nearest neighbour so two names never run into each other
          const near = isl.nodes.filter((o) => o !== n && o.known).map((o) => at(o)).filter((o) => Math.abs(o[1] - y) < 6).sort((p, q) => Math.abs(p[0] - x) - Math.abs(q[0] - x))[0];
          const close = near && Math.abs(near[0] - x) < 22, left = close && near[0] > x;
          const row = isl.links.some((q) => q.channels.length && !q.extra && (q.a === n.id || q.b === n.id)), xs = isl.nodes.filter((o) => o.known && Math.abs(at(o)[1] - y) < 1).map((o) => at(o)[0]),      // its own row's
          first = x <= Math.min(...xs), last = x >= Math.max(...xs);
          if (row && xs.length > 1) { label(name(n), { x: first ? x - 5 : last ? x + 5 : x, y: y - 4.6, z: -2.2 }, { alignment: first ? 'topLeft' : last ? 'topRight' : 'topCenter' }, id); if (!backdrop && !first && (xs.length === 2 || !last)) tags.current[tags.current.length - 1].line = 1; }
          else label(name(n), { x: close ? x + (left ? 3 : -3) : x, y: y - 4.6, z: zb }, close ? { alignment: left ? 'topRight' : 'topLeft' } : {}, id); if (!backdrop) tags.current[tags.current.length - 1].name = true;
        }
        // its conformers: one small light each, in a ring
        if (n.known && n.conformers > 1 && !backdrop && l0) {
          const c = Math.min(n.conformers, 24);
          for (let q = 0; q < c; q += 1) { const a = (2 * Math.PI * q) / c; v.addSphere({ center: { x: x + 4.3 * Math.cos(a), y: y + 4.3 * Math.sin(a), z: zb }, radius: 0.17, color: '#bfe0ff' }); }
        }
        if (n.sampling) pulses.current.push(Array.from({ length: 33 }, (_, q) => ({ x: x + 4.3 * Math.cos((2 * Math.PI * q) / 32), y: y + 4.3 * Math.sin((2 * Math.PI * q) / 32), z: zb })));
        where.current.push({ id, kind: 'node', x, y, z: zb + 1.2, r: 50, name: name(n), smiles: n.smiles, on, known: n.known });
        if (n.known) [-4, 0, 4].forEach((dx) => where.current.push({ id, kind: 'tag', x: x + dx, y: y - 5.4, z: zb, r: 26 }));
        const ex = n.known ? 6.5 : 3;      // the room a molecule and its glow take, for the framing
        extent.current.push({ x: x - ex, y, z: zb }, { x: x + ex, y, z: zb }, { x, y: y - ex - 1, z: zb }, { x, y: y + ex, z: zb }, { x, y, z: zb + (n.known ? 6.7 : 3.2) });      // its name is its handle too
      });
      // an arc from a to b, bowed sideways by `side` so several between one pair fan out; as high as its energies
      // Both ends rest on their species; the top is `height` (the barrier), the path's own shape either side of it.
      const arc = (a, b, ys2, side, height = 0, za = 0, zb = 0) => {
        const m = Math.max(24, ys2.length), L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, peak = ys2.length ? Math.max(...ys2) : 0, ip = ys2.indexOf(peak);
        const px = -(b[1] - a[1]) / L, py = (b[0] - a[0]) / L;
        return Array.from({ length: m }, (_, q) => {
          const t = q / (m - 1), i = Math.round(t * (ys2.length - 1)), foot = ys2.length ? ys2[i <= ip ? 0 : ys2.length - 1] : 0, bow = side * Math.sin(Math.PI * t);
          const base = i <= ip ? za : zb, tall = height + (i <= ip || !zk ? 0 : (za - zb) / zk);      // one summit, seen from either end's level
          const h = ys2.length && peak > foot ? tall * Math.max(0, (ys2[i] - foot) / (peak - foot)) : 0;
          return { x: a[0] + (b[0] - a[0]) * t + px * bow, y: a[1] + (b[1] - a[1]) * t + py * bow, z: -2.2 + (ys2.length ? base : za + (zb - za) * t) + zk * h };
        });
      };
      const tube = (pts, radius, color, opacity = 1) => { for (let q = 1; q < pts.length; q += 1) v.addCylinder({ start: pts[q - 1], end: pts[q], radius, color, opacity, fromCap: 2, toCap: 2 }); };
      isl.links.forEach((l, li) => {
        const a = at(isl.nodes[l.a]), b = at(isl.nodes[l.b]), main = isl.nodes[l.a].known && isl.nodes[l.b].known && (!l.extra || sel === `L${k}:${li}`), lid = `L${k}:${li}`, open = sel === lid;      // a channel nobody asked for stays faint until it is picked
        if (backdrop && !main) return;
        if (keepL && !keepL.has(li)) return;
        // a side product's channels are drawn when it or its partner is picked: fifty at once are a web
        if (!main && !open && !backdrop && ![l.a, l.b].some((q) => picked.includes(`${k}:${q}`) || focus === `${k}:${q}`)) return;      // a channel nobody asked for: with the side products
        const shown = l.channels.slice(0, backdrop ? 1 : open ? 12 : main ? MANY : 1), nAll = l.channels.length;
        shown.forEach((c, ci) => {
          const side = ci === 0 ? 0 : (ci % 2 ? 1 : -1) * Math.ceil(ci / 2) * 0.55;      // a slight fan: their heights tell them apart
          const nf = isl.nodes[c.from === l.b ? l.b : l.a], nt = isl.nodes[c.from === l.b ? l.a : l.b];
          const pts = arc(c.from === l.b ? b : a, c.from === l.b ? a : b, c.profile, side, c.barrier, up(nf), up(nt));
          const best = main && (open ? ci === chan : ci === 0);      // the lowest channel, or the one chosen in the card
          const step = (isl.routes || []).some((w) => w.some((x, i) => i && ((x === l.a && w[i - 1] === l.b) || (x === l.b && w[i - 1] === l.a)))), aside = keepL && l0 && !open;
          const top1 = step && (isl.routes || []).some((w) => w.some((x, i) => i && [x, w[i - 1]].includes(l.a) && [x, w[i - 1]].includes(l.b)) && c.barrier >= Math.max(...w.slice(1).map((x, i) => (isl.links.find((q) => [x, w[i]].includes(q.a) && [x, w[i]].includes(q.b))?.channels[0]?.barrier ?? 0))));      // the route's highest step carries the unit
          const top = pts.reduce((m, q) => (q.z > m.z ? q : m), pts[0]);
          if (best || (ci === 0 && !main)) extent.current.push({ x: top.x, y: top.y, z: top.z + 4 });
          // the reaction itself: one see-through molecule that leaves the reactant, passes the transition state, and arrives on the product
          const g = (best || (ci === 0 && !main)) && ghostOf(c, nf.xyz, nt.xyz, () => setCame((q) => q + 1));
          if (g) {
            // twice the frames it came with (the ones between are halfway), each set down on its point of the arc
            const fr2 = g.frames.flatMap((fr, i) => (i ? [fr.map((r, q) => r.map((x, d) => (x + g.frames[i - 1][q][d]) / 2)), fr] : [fr])), n = fr2.length;
            const P = (t) => { const u = t * (pts.length - 1), i = Math.min(pts.length - 2, Math.floor(u)), f = u - i; return [pts[i].x + (pts[i + 1].x - pts[i].x) * f, pts[i].y + (pts[i + 1].y - pts[i].y) * f, -2.2 + up(nf) + (up(nt) - up(nf)) * t]; };      // level with the two molecules: straight across
            const text = fr2.map((fr, i) => { const o = P(i / (n - 1)); return `${fr.length}\n\n${fr.map((r, q) => `${g.symbols[q]} ${(r[0] + o[0]).toFixed(3)} ${(r[1] + o[1]).toFixed(3)} ${(r[2] + o[2] + 2.2).toFixed(3)}`).join('\n')}\n`; }).join('');
            const model = v.addModelsAsFrames(text, 'xyz'), see = aside || !main ? 0.4 : 0.7;      // the molecules' own colours, seen through
            model.setStyle({}, { stick: { radius: 0.2, opacity: see }, sphere: { scale: 0.3, opacity: see } });
            const ip = c.profile.indexOf(Math.max(...c.profile)), at = still() ? Math.round((ip / Math.max(1, c.profile.length - 1)) * (n - 1)) : Math.round(along(performance.now()) * (n - 1));      // motion off: it stands at the transition state
            const away = still() || (at > 0 && at < n - 1);
            model.setFrame(away ? at : 1);
            if (!away) model.hide();
            if (!still()) movers.current.push({ model, n, at, away });
          }
          if (best) {
            [-4, 0, 4].forEach((dx) => where.current.push({ id: lid, kind: 'link', known: main, x: top.x + dx, y: top.y, z: top.z + 1.2, r: 40 }));      // the number is the arc's handle too
            label(`${c.barrier.toFixed(1)}${' kcal/mol'}${!open && !step && nAll > 1 ? ` · ${nAll} channels` : ''}`, flat2 ? { x: top.x, y: top.y + 4.4, z: top.z } : open ? { x: top.x, y: top.y, z: top.z + 2.6 } : { x: top.x, y: top.y, z: -2.2 + up(isl.nodes[shown[0].from === l.b ? l.b : l.a]) + zk * c.barrier + 3.2 }, { fontSize: 15, fontColor: '#fff3d6', alignment: 'bottomCenter' }, lid);
          }
          if (best || (ci === 0 && !main)) for (let q = 2; q < pts.length - 2; q += 3) where.current.push({ id: lid, kind: 'link', known: main, x: pts[q].x, y: pts[q].y, z: pts[q].z, r: main ? 26 : 18, name: `${isl.nodes[c.from === l.b ? l.b : l.a].name || hill(isl.formula)} to ${isl.nodes[c.from === l.b ? l.a : l.b].name || hill(isl.formula)}, ${nAll} channel${nAll > 1 ? 's' : ''}`, first: q === 2 });
        });
        const going = live ? l.searching + l.waiting : 0;      // nothing is searched once the runs have ended
        if (live && !backdrop && isl.nodes[l.a].running && isl.nodes[l.b].running) label(l.searching ? `Searching ${l.searching} path${l.searching > 1 ? 's' : ''}` : going ? 'Paths waiting' : 'Checking transition states', { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 - 2.6, z: -2.2 }, { fontSize: 14, fontColor: SEARCH, backgroundColor: '#0b2230', backgroundOpacity: 0.95, alignment: 'center' });
        for (let q = 0; q < Math.min(going, 8); q += 1) {      // being searched: cold and thin, a light along each one going
          const pts = arc(a, b, [], (q % 2 ? 1 : -1) * (Math.floor(q / 2) + 1) * 1.1 + 0.4), run = q < l.searching;
          tube(pts, 0.07, run ? SEARCH : WAIT, run ? 0.95 : 0.6);
          if (run) pulses.current.push(pts);
        }
      });
      // two named molecules of the same atoms and nothing between them yet: an open question, one tap to ask it
      if (!backdrop) {
        const named = l0 ? [] : isl.nodes.filter((n) => n.sid && n.role !== 'complex' && (!liveN || liveN.has(n.id)));
        const linked = new Set(isl.links.map((l) => `${Math.min(l.a, l.b)}-${Math.max(l.a, l.b)}`));
        let hints = 0;
        named.forEach((na, p) => named.slice(p + 1).forEach((nb) => {
          if (hints >= 3 || linked.has(`${Math.min(na.id, nb.id)}-${Math.max(na.id, nb.id)}`)) return;
          const joined = (n) => isl.links.some((l) => (l.a === n.id || l.b === n.id) && l.channels.length);
          const a = at(na), b = at(nb), mid = { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, z: -2.2 };
          const state = live && na.running && nb.running ? (isl.searching ? `Searching ${isl.searching} path${isl.searching > 1 ? 's' : ''}` : isl.waiting ? 'Paths waiting' : isl.checking ? 'Checking transition states' : 'Sampling conformers') : [`${na.sid}|${nb.sid}`, `${nb.sid}|${na.sid}`].includes(pending) ? 'Starting' : '';
          if (state) {      // asked already: the line says what is being done
            v.addCylinder({ start: { x: a[0], y: a[1], z: -2.2 }, end: { x: b[0], y: b[1], z: -2.2 }, radius: 0.07, color: SEARCH, dashed: true, dashLength: 0.6, gapLength: 0.6, fromCap: 1, toCap: 1 });
            label(state, mid, { fontSize: 14, fontColor: SEARCH, backgroundColor: '#0b2230', backgroundOpacity: 0.95, alignment: 'center' });
            return;
          }
          if (na.running || nb.running) return;
          const was = (list) => (list || []).some(([p, q]) => (p === na.id && q === nb.id) || (p === nb.id && q === na.id));
          if (was(isl.asked) && !was(isl.nothing)) return;      // searched already: its route is on the map
          if ((isl.nothing || []).some(([p, q]) => (p === na.id && q === nb.id) || (p === nb.id && q === na.id))) {      // searched, and nothing between them
            v.addCylinder({ start: { x: a[0], y: a[1], z: -2.2 }, end: { x: b[0], y: b[1], z: -2.2 }, radius: 0.05, color: '#4a6a88', dashed: true, dashLength: 0.6, gapLength: 0.6, fromCap: 1, toCap: 1 });
            label('No channel found', mid, { fontSize: 13, fontColor: '#8fa6bd', backgroundOpacity: 0.9, alignment: 'center' });
            return;
          }
          if (joined(na) || joined(nb)) return;      // a molecule with a channel already is asked about by picking two
          hints += 1;
          v.addCylinder({ start: { x: a[0], y: a[1], z: -2.2 }, end: { x: b[0], y: b[1], z: -2.2 }, radius: 0.07, color: '#9fd0ff', dashed: true, dashLength: 0.6, gapLength: 0.6, fromCap: 1, toCap: 1 });
          label('Find mechanism', mid, { fontSize: 14, fontColor: '#ffffff', backgroundColor: '#3868b8', backgroundOpacity: 1, alignment: 'center' });
          where.current.push({ id: `H${k}:${na.id}:${nb.id}`, kind: 'hint', x: mid.x, y: mid.y, z: -2.2, r: 56, a: na, b: nb, name: `Find mechanism: ${na.name} to ${nb.name}` });
        }));
      }
      where.current.slice(w0).forEach((w) => { w.k = k; }); extent.current.slice(e0).forEach((w) => { w.k = k; }); tags.current.slice(t0).forEach((w) => { w.k = k; });
    });
    if (!touched.current && !hold.current) fit(); else { v.setView(view); words(); v.render(); }
    hold.current = false;
    again();
  }, [data, picked.join(), sel, chan, focus, flat2, live, pending, narrow, came]);
  // the pad over the picture: every gesture is the map's own
  const drag = useRef(null), fingers = useRef(new Map());
  // A gesture's steps are gathered and applied once a frame; a swipe let go of glides on and slows down.
  const todo = useRef({ dx: 0, dy: 0, f: 1, at: null, raf: 0 }), glide = useRef(0);
  const flush = () => {
    const q = todo.current, { dx, dy, f, at } = q;
    q.dx = 0; q.dy = 0; q.f = 1; q.at = null; q.raf = 0;
    if (!viewer.current) return;
    let ex = 0, ey = 0;
    if (f !== 1) {      // a pinch grows the map about the fingers, not about the middle of the screen
      viewer.current.zoom(f);
      const b = host.current.getBoundingClientRect();
      if (at) { ex = (at[0] - b.left - b.width / 2) * (1 - f); ey = (at[1] - b.top - b.height / 2) * (1 - f); }
    }
    pan(dx + ex, dy + ey);
  };
  const nudge = (dx, dy, f = 1, at = null) => { const q = todo.current; q.dx += dx; q.dy += dy; q.f *= f; if (at) q.at = at; if (!q.raf) q.raf = requestAnimationFrame(flush); };
  const down = (e) => {
    cancelAnimationFrame(glide.current);
    e.currentTarget.setPointerCapture(e.pointerId); fingers.current.set(e.pointerId, [e.clientX, e.clientY]);
    if (fingers.current.size === 1) drag.current = { x: e.clientX, y: e.clientY, far: 0, vx: 0, vy: 0, t: e.timeStamp };
    else if (drag.current) drag.current.far = 99;      // a second finger: no tap
  };
  const move = (e) => {
    if (!fingers.current.has(e.pointerId) || !drag.current) return;
    const d = drag.current, was = fingers.current.get(e.pointerId), dx = e.clientX - was[0], dy = e.clientY - was[1];
    if (fingers.current.size === 2) {
      const other = [...fingers.current.entries()].find(([id]) => id !== e.pointerId)[1];
      const d0 = Math.hypot(was[0] - other[0], was[1] - other[1]), d1 = Math.hypot(e.clientX - other[0], e.clientY - other[1]);
      nudge(dx / 2, dy / 2, d0 > 20 && d1 > 20 ? d1 / d0 : 1, [(e.clientX + other[0]) / 2, (e.clientY + other[1]) / 2]);      // the point between the fingers stays under them
      d.vx = 0; d.vy = 0;
    } else if (fingers.current.size === 1) {
      d.far = Math.max(d.far, Math.hypot(e.clientX - d.x, e.clientY - d.y));      // how far from where it was put down: a finger that only trembles is a tap
      if (d.far > 8) {
        nudge(dx, dy);
        const dt = Math.max(1, e.timeStamp - d.t);
        d.vx = 0.7 * d.vx + 0.3 * (dx / dt); d.vy = 0.7 * d.vy + 0.3 * (dy / dt);
      }
      d.t = e.timeStamp;
    }
    if (d.far > 8 || fingers.current.size === 2) fingers.current.set(e.pointerId, [e.clientX, e.clientY]);
  };
  const screen = (w) => { const q = viewer.current.modelToScreen({ x: w.x, y: w.y, z: w.z }); return { x: q.x - window.scrollX, y: q.y - window.scrollY }; };      // page -> window
  const up = (e) => {
    fingers.current.delete(e.pointerId);
    const d = drag.current, v = viewer.current;
    if (!d || fingers.current.size) return;
    drag.current = null;
    if (d.far > 8 && e.type !== 'pointercancel' && e.timeStamp - d.t < 80 && Math.hypot(d.vx, d.vy) > 0.25 && !still()) {      // let go while moving: it glides on
      let vx = d.vx, vy = d.vy, then = performance.now();
      const step = (now) => {
        const dt = Math.min(40, now - then); then = now;
        pan(vx * dt, vy * dt);
        const k = 0.994 ** dt; vx *= k; vy *= k;
        if (Math.hypot(vx, vy) > 0.03) glide.current = requestAnimationFrame(step);
      };
      glide.current = requestAnimationFrame(step);
    }
    if (d.far > 8 || !v || e.type === 'pointercancel') return;
    const word = handles.current.find((k) => e.pageX >= k.x - 4 && e.pageX <= k.x + k.w + 4 && e.pageY >= k.y - 6 && e.pageY <= k.y + k.h + 6);
    if (word) { onPick(word.pick); return; }
    let best = null;
    where.current.forEach((w) => {
      const q = screen(w), r = Math.hypot(q.x - e.clientX, q.y - e.clientY);
      if (r < w.r && (!best || r / w.r < best.s)) best = { s: r / w.r, w };
    });
    if (best?.w.kind === 'hint') onHint?.(best.w.a, best.w.b); else onPick(best ? best.w.id : null);
  };
  const keys = (e) => {
    const k = { ArrowLeft: () => pan(40, 0), ArrowRight: () => pan(-40, 0), ArrowUp: () => pan(0, 40), ArrowDown: () => pan(0, -40), '+': () => zoom(1.2), '=': () => zoom(1.2), '-': () => zoom(1 / 1.2) }[e.key];
    if (k) { e.preventDefault(); k(); }
  };
  if (backdrop) return html`<div class="fl-map3d backdrop" ref=${host} aria-hidden="true"></div>`;
  const box = host.current?.getBoundingClientRect();
  return html`<div class="fl-map3d" ref=${host} role="img" aria-label="The map: species as lit spots, the channels found between them as arcs"></div>
    <div class="fl-map-pad" tabindex="0" role="application" aria-label="Map: drag to move it, pinch or use the wheel to zoom; arrow keys, plus and minus do the same"
      onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onContextMenu=${(e) => e.preventDefault()}
      onWheel=${(e) => { e.preventDefault(); zoom(e.deltaY < 0 ? 1.12 : 1 / 1.12); }} onKeyDown=${keys}></div>
    ${flat2 && viewer.current && box && html`<div class="fl-map2d" aria-hidden="true">${where.current.filter((w) => w.kind === 'node' && w.smiles).map((w) => {
      const q = screen(w), d = Math.max(26, Math.min(104, 7.4 * Math.abs(screen({ x: w.x + 1, y: w.y, z: w.z }).x - q.x)));      // as large as the spot under it
      return html`<span key=${w.id} class=${cls('fl-disc', w.on && 'on', !w.known && 'minor')} style=${`left:${q.x - box.left}px;top:${q.y - box.top}px;width:${d}px;height:${d}px;margin:${-d / 2}px 0 0 ${-d / 2}px`}><img src=${depictUrl(w.smiles, 160, 160)} alt="" draggable="false" /></span>`;
    })}</div>`}
    ${(() => { const f = focus && viewer.current && where.current.find((w) => w.id === focus && w.kind !== 'tag'); if (!f) return null; const q = screen(f), box = host.current.getBoundingClientRect(); return html`<i class="fl-focus" aria-hidden="true" style=${`left:${q.x - box.left}px;top:${q.y - box.top}px`}></i>`; })()}
    <ul class="fl-sr">${where.current.filter((w) => w.kind === 'node' || w.kind === 'hint' || w.first).map((w) => html`<li key=${w.id}><button
      onFocus=${() => onFocusItem?.(w.id)} onBlur=${() => onFocusItem?.(null)} onClick=${() => (w.kind === 'hint' ? onHint?.(w.a, w.b) : onPick(w.id))}
      tabindex=${w.known === false || (w.kind === 'node' && !w.known) ? -1 : 0} aria-pressed=${picked.includes(w.id) || sel === w.id}>${w.name}</button></li>`)}</ul>
    <div class="fl-map-nav" role="group" aria-label="Map view">
      <button class="btn key" onClick=${() => zoom(1 / 1.3)} aria-label="Zoom out" title="Zoom out">−</button>
      <button class="btn key" onClick=${() => zoom(1.3)} aria-label="Zoom in" title="Zoom in">+</button>
      <button class="btn key" onClick=${() => { touched.current = false; fit(); }} title="Show everything">Fit</button>
    </div>`;
}

// 3D structures, or their 2D drawings.
function Dim({ two }) {
  return html`<div class="segmented fl-dim" role="group" aria-label="Structures">
    <button class=${two ? '' : 'on'} aria-pressed=${!two} onClick=${() => put({ two: false })}>3D</button>
    <button class=${two ? 'on' : ''} aria-pressed=${two} onClick=${() => put({ two: true })}>2D</button></div>`;
}

// Reactants and products for a search: tap a side, then tap molecules (or drag them in).
function Mechanism({ mech, onClose }) {
  const structures = useStore((s) => s.workspace.structures);
  const [side, setSide] = useState('R');
  const [busy, setBusy] = useState(false);
  const species = Object.values(structures).filter((s) => isSpecies(s) && !s.qmmm && s.smiles).sort((a, b) => a.natoms - b.natoms);
  const have = new Set(species.flatMap((s) => [s.smiles, s.name]));
  const add = async (to, item) => {
    const ids = item.id ? [item.id] : await addText(item.smiles, item.name);
    if (ids.length) put((s) => (s.mech ? { mech: { ...s.mech, ...(to === 'P' ? { idea: null } : {}), [to]: [...s.mech[to], ...ids] } } : {}));
  };
  const drop = (to) => (e) => { e.preventDefault(); try { add(to, JSON.parse(e.dataTransfer.getData('text/x-mepd-mol'))); } catch { /* not a molecule */ } };
  // What the reactants could become (bond rules, simplest first): candidates for the Products box.
  const [ideas, setIdeas] = useState(null);
  const rKey = [...mech.R].sort().join();
  useEffect(() => { setIdeas(null); if (mech.idea) put((s) => ({ mech: { ...s.mech, idea: null } })); }, [rKey]);
  // What the two sides need to balance, worked out as they are filled: more of a molecule, or the small one given
  // off or taken up (water, hydrogen, ...). Shown faint in its box; Find mechanism searches with it.
  const [bal, setBal] = useState(null);
  const pKey = [...mech.P].sort().join();
  useEffect(() => {
    setBal(null);
    if (!mech.R.length || !mech.P.length || mech.idea) return undefined;
    let live = true;
    api.post('/api/reactions/balance', { reactants: mech.R, products: mech.P }).then((d) => { if (live) setBal(d); }).catch(() => {});
    return () => { live = false; };
  }, [rKey, pKey, !!mech.idea]);
  const extra = (to) => {
    if (!bal?.ok || !bal.changed) return [];
    const given = counts(mech[to]), want = bal[to === 'R' ? 'reactants' : 'products'];
    return [...Object.entries(want).flatMap(([id, n]) => Array(Math.max(0, n - (given[id] || 0))).fill({ smiles: structures[id]?.smiles, name: nameOf(structures[id] || {}) })),
      ...bal.add.filter((a) => a.side === to).flatMap((a) => Array(a.n).fill({ smiles: a.smiles, name: a.name }))];
  };
  const propose = async () => {
    setBusy(true);
    const d = await attempt(() => api.post('/api/reactions/propose', { reactants: mech.R }));
    setBusy(false);
    if (!d) return;
    if (!d.proposals.length) toast('Nothing within two bonds broken and two formed.', 'info');
    setIdeas(d.proposals.map((x) => ({ ...x, complex_xyz: d.complex_xyz, charge: d.charge, multiplicity: d.multiplicity })));
    setSide('P');
  };
  const find = async () => {
    setBusy(true);
    let R = mech.R, P = mech.P;
    if (!mech.idea && bal?.ok && bal.changed) {      // balanced: the counts worked out, and the small molecule added
      const all = (want) => Object.entries(want).flatMap(([id, n]) => Array(n).fill(id));
      R = all(bal.reactants); P = all(bal.products);
      for (const a of bal.add) {
        const ids = await addText(a.smiles, a.name);
        if (!ids.length) { setBusy(false); return; }
        (a.side === 'R' ? R : P).push(...Array(a.n).fill(ids[0]));
      }
    }
    const r = await attempt(() => api.post('/api/reactions/compose', mech.idea ? { reactants: mech.R, proposal: mech.idea } : { reactants: R, products: P }));
    const made = r && await search(r.edge, r.label);
    setBusy(false);
    if (made) put({ mech: null });
  };
  const zone = (to, label) => html`<div class=${cls('fl-zone', side === to && 'on')} role="group" aria-label=${label}
      onDragOver=${(e) => e.preventDefault()} onDrop=${drop(to)}>
    <button class="fl-zone-h" aria-pressed=${side === to} onClick=${() => setSide(to)}>${label}</button>
    <div class="fl-zone-mols">${mech[to].map((id, i) => html`<${Glass} key=${`${id}${i}`} small=${true} smiles=${structures[id]?.smiles} name=${nameOf(structures[id] || {})}
      title="Take out" onPick=${() => put((s) => ({ mech: { ...s.mech, [to]: s.mech[to].filter((_, k) => k !== i) } }))} />`)}
      ${to === 'P' && mech.idea && html`<${Glass} small=${true} smiles=${mech.idea.smiles} name="proposed" title="Take out" onPick=${() => put((s) => ({ mech: { ...s.mech, idea: null } }))} />`}
      ${extra(to).map((x, i) => html`<span key=${`auto${i}`} class="fl-auto" title="Added to balance the atoms"><${Glass} small=${true} smiles=${x.smiles} name=${x.name} onPick=${() => {}} /></span>`)}</div></div>`;
  return html`<div class="fl-mech" role="group" aria-label="Find a mechanism">
    <div class="fl-mech-row">${zone('R', 'Reactants')}<span class="fl-arrow" aria-hidden="true">→</span>${zone('P', 'Products')}
      <button class="btn key" disabled=${busy || !mech.R.length} onClick=${propose} title="What the reactants could become: up to two bonds broken and two formed">Propose</button>
      <button class="btn primary key" disabled=${busy || !mech.R.length || !(mech.P.length || mech.idea) || (bal && !bal.ok)} onClick=${find}>${busy ? 'Starting…' : 'Find mechanism'}</button>
      ${bal && !bal.ok && html`<span class="fl-mech-note" role="status">Atoms do not balance</span>`}
      <button class="btn-icon" aria-label="Close" title="Close" onClick=${onClose}>×</button></div>
    ${ideas && ideas.length > 0 && html`<div class="fl-tray ideas" aria-label="Proposed products">
      ${ideas.map((x) => html`<${Glass} key=${x.smiles} small=${true} smiles=${x.smiles} name=${`−${x.broken.length} +${x.formed.length}`}
        title=${`${x.smiles}: breaks ${x.broken.length}, forms ${x.formed.length}`} onPick=${() => put((s) => ({ mech: { ...s.mech, P: [], idea: x } }))} />`)}</div>`}
    <div class="fl-tray">
      ${species.map((s) => html`<${Glass} key=${s.id} small=${true} smiles=${s.smiles} name=${nameOf(s)} drag=${{ id: s.id }} onPick=${() => add(side, { id: s.id })} />`)}
      ${EXAMPLES.filter(([name, smi]) => !have.has(smi) && !have.has(name)).map(([name, smi]) => html`<${Glass} key=${smi} small=${true} smiles=${smi} name=${name}
        drag=${{ smiles: smi, name }} onPick=${() => add(side, { smiles: smi, name })} />`)}
    </div>
  </div>`;
}

function useFlatMap(side = false, eager = 0) {
  const jobs = useStore((s) => s.jobs);
  const [data, setData] = useState(null);
  const count = useStore((s) => Object.values(s.workspace.structures).filter((x) => x.status === 'ready').length);
  const busy = Object.values(jobs).filter((j) => j.op === 'channels' && ['running', 'queued'].includes(j.status)).length;
  const done = Object.values(jobs).filter((j) => j.status === 'done').length;
  useEffect(() => {
    let live = true;
    const load = () => api.get(`/api/flat-map${side ? '?side=1' : ''}`).then((d) => { if (live) setData(d); }).catch(() => {});
    load();
    const t = busy || eager ? setInterval(load, 2000) : null, after = busy ? null : setTimeout(load, 3000);      // once more when a run has just ended
    return () => { live = false; if (t) clearInterval(t); clearTimeout(after); };
  }, [busy, done, count, side, eager]);
  return { data, busy };
}

// A TS, small, turning slowly: what a channel goes through.
function Mini({ xyz, path = '' }) {
  const host = useRef(null);
  useEffect(() => {
    if (!window.$3Dmol || !host.current) return undefined;
    const v = window.$3Dmol.createViewer(host.current, { backgroundColor: '#0f2233', antialias: true });
    if (path) v.addModelsAsFrames(path, 'xyz'); else v.addModel(xyz, 'xyz');
    v.setStyle({}, { stick: { radius: 0.16 }, sphere: { scale: 0.26 } });
    v.zoomTo(); v.zoom(path ? 1.25 : 1.5); v.render();
    let t = 0;
    if (path) { v.animate({ loop: 'backAndForth', reps: 6, interval: 55 }); return () => { v.stopAnimate(); v.clear(); }; }      // asked for: there and back, three times
    if (!still()) { v.spin('y', 0.6); t = setTimeout(() => v.spin(false), 4500); }      // one look round, then still
    return () => { clearTimeout(t); v.spin(false); v.clear(); };
  }, [xyz, path]);
  return html`<div class="fl-mini" ref=${host} role="img" aria-label=${path ? 'The reaction path, playing' : 'The transition state'}></div>`;
}

function MapView({ r, onBuild }) {
  const [owing, setOwing] = useState(0);      // a search was asked for and its card is not open yet: the map keeps asking
  useEffect(() => { if (!owing) return undefined; const t = setTimeout(() => setOwing(0), 45000); return () => clearTimeout(t); }, [owing]);
  const { data, busy } = useFlatMap(!!r.side, owing);
  const jobs = useStore((s) => s.jobs);
  const reactions = useStore((s) => s.workspace.reactions) || {};
  const [picked, setPicked] = useState([]);       // species tapped, two at most
  const [sel, setSel] = useState(null);           // the link whose card is open
  const [chan, setChan] = useState(0);
  const [starting, setStarting] = useState('');      // the pair a search is being started for
  const [focus, setFocus] = useState(null);
  const [more, setMore] = useState(false);          // every channel listed, not the first five
  const [movie, setMovie] = useState('');           // the chosen channel's path, while it plays
  useEffect(() => { setMovie(''); }, [sel, chan]);
  useEffect(() => { setMore(false); }, [sel]);
  const all = data?.islands || [];
  // The channels show without being asked for: when a search ends, and when the map opens on a single result.
  const withChans = all.flatMap((isl, k) => isl.links.map((l, q) => [l, `L${k}:${q}`, isl])).filter(([l, , isl]) => l.channels.length && !l.extra && isl.nodes[l.a].known && isl.nodes[l.b].known);
  const auto = useRef({ first: true, busy: 0, jobs: [] });
  useEffect(() => {
    if (!data) return;
    const ended = auto.current.busy > 0 && busy === 0, first = auto.current.first;
    const was = auto.current.jobs;      // the runs going at the last look: what has just ended is theirs
    const owed = ended ? Date.now() : busy ? 0 : auto.current.owed || 0;      // a run has ended and its card is not open yet: the map may hear of its result a moment later
    auto.current = { first: false, busy, owed, jobs: busy ? Object.values(jobs).filter((j) => j.op === 'channels' && ['running', 'queued'].includes(j.status)).map((j) => j.id) : was };
    if (picked.length) return;
    const mine = all.flatMap((isl, k) => isl.links.map((l, q) => [l, `L${k}:${q}`, isl])).filter(([l]) => l.channels.some((c) => was.includes(c.job)));
    const found = owed && Date.now() - owed < 45000 ? (mine.find(([l, , isl]) => !l.extra && isl.nodes[l.a].known && isl.nodes[l.b].known && isl.nodes[l.a].sid && isl.nodes[l.b].sid) || mine[0]) : first && withChans.length === 1 ? withChans[0] : null;
    if (found) {
      const isl = found[2], k = found[1].slice(1).split(':')[0], w = (isl.routes || []).find((r) => r.some((x, i) => i && [x, r[i - 1]].includes(found[0].a) && [x, r[i - 1]].includes(found[0].b)));
      const q = w ? isl.links.findIndex((l) => [w[0], w[1]].includes(l.a) && [w[0], w[1]].includes(l.b) && l.channels.length) : -1;      // a reaction in steps opens on its first
      auto.current.owed = 0; setOwing(0); setSel(q >= 0 ? `L${k}:${q}` : found[1]); setChan(0);
    }
  }, [data, busy]);
  useEffect(() => {
    const esc = (e) => { if (e.key === 'Escape' && !state.reactBuild) { if (document.activeElement?.closest?.('.fl-card, .fl-mech')) document.querySelector('.fl-map-pad')?.focus(); setSel(null); setPicked([]); if (now().mech) put({ mech: null }); } };
    window.addEventListener('keydown', esc);
    return () => window.removeEventListener('keydown', esc);
  }, []);
  useEffect(() => { if (document.activeElement?.closest?.('.fl-sr')) document.querySelector('.fl-card button')?.focus(); }, [sel, picked.join()]);      // the keyboard follows into the card
  const pick = (id) => {
    if (id === null) { setPicked([]); setSel(null); return; }
    if (id[0] === 'L') { setSel((x) => (x === id ? null : id)); setChan(0); setPicked([]); return; }
    const next = picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id].slice(-2);
    if (next.length === 2) {      // asked about already: its card, not a second search
      const [sa, sb] = next.map((x) => nodeOf(x)?.sid);
      for (let k = 0; sa && sb && k < all.length; k += 1) {
        const q = all[k].links.findIndex((l) => l.channels.length && !l.extra && [all[k].nodes[l.a].sid, all[k].nodes[l.b].sid].sort().join() === [sa, sb].sort().join());
        if (q >= 0) { setPicked([]); setSel(`L${k}:${q}`); setChan(0); return; }
      }
    }
    setSel(null); setPicked(next);
  };
  const nodeOf = (id) => { const [k, n] = id.split(':').map(Number); return all[k]?.nodes[n]; };
  const linkOf = (id) => { const [k, n] = id.slice(1).split(':').map(Number); return all[k] ? { isl: all[k], l: all[k].links[n] } : null; };
  const nameOfNode = (n, isl) => n?.name || (n?.via ? 'Intermediate' : hill(isl?.formula || ''));
  // a search between two species, the first as the reactant
  const between = async (na, nb) => {
    if (starting) return;
    const a = na.sid, b = nb.sid, one = (x, y) => x?.length === 1 && x[0] === y;
    setStarting(`${a}|${b}`);
    const known = Object.values(reactions).find((x) => (one(x.reactants, a) && one(x.products, b)) || ((x.complexes || [])[0] === a && (x.complexes || [])[1] === b));
    const rx = known || await attempt(() => api.post('/api/reactions/compose', { reactants: [a], products: [b] }));
    const job = rx && await search(rx.edge, rx.label);
    // a run can end before the page has seen it running: its card is owed from the moment it is asked for
    if (job?.id) auto.current = { ...auto.current, busy: Math.max(1, auto.current.busy), jobs: [...new Set([...(auto.current.jobs || []), job.id])] };
    if (job) { setOwing(Date.now()); setPicked([]); await new Promise((ok) => setTimeout(ok, 2500)); }      // until the map has heard of the run
    setStarting('');
  };
  const pair = picked.length === 2 ? picked.map(nodeOf) : null, one = picked.length === 1 ? nodeOf(picked[0]) : null;
  const ready = pair && pair.every((n) => n?.sid) && all[+picked[0].split(':')[0]]?.formula === all[+picked[1].split(':')[0]]?.formula;
  const live = new Set(Object.values(jobs).filter((j) => ['running', 'queued'].includes(j.status)).map((j) => j.id));
  const links = all.flatMap((i) => i.links.filter((l) => i.nodes[l.a].known && i.nodes[l.b].known)), nRun = all.reduce((n, i) => n + (i.searching || 0), 0), nWait = all.reduce((n, i) => n + (i.waiting || 0), 0);
  const nSide = all.reduce((n, i) => n + (i.side || 0), 0);
  const nNew = links.reduce((n, l) => n + l.channels.filter((c) => live.has(c.job)).length, 0);
  const stage = !busy ? '' : nRun ? `Searching ${nRun} path${nRun > 1 ? 's' : ''}` : nWait ? 'Paths waiting' : nNew ? 'Checking transition states' : 'Sampling conformers';
  const open = sel ? linkOf(sel) : null;
  const few = window.matchMedia('(max-width: 760px)').matches ? (window.innerHeight < 620 ? 2 : 4) : 6;      // rows shown before "All N"
  // the reaction this link is a step of, when it took more than one
  const way = (() => {
    if (!open?.l) return null;
    const k = +sel.slice(1).split(':')[0], hit = (w) => w.map((x, i) => (i ? open.isl.links.findIndex((l) => (l.a === x && l.b === w[i - 1]) || (l.b === x && l.a === w[i - 1])) : -2)).slice(1);
    const nodes = (open.isl.routes || []).find((w) => hit(w).includes(+sel.split(':')[1]));
    if (!nodes) return null;
    const steps = hit(nodes);
    if (steps.some((q) => q < 0 || !open.isl.links[q].channels.length)) return null;
    return { nodes, steps: steps.map((q) => `L${k}:${q}`), high: Math.max(...steps.map((q) => { const c = open.isl.links[q].channels[0]; return c.barrier + (open.isl.nodes[c.from]?.above || 0); })) };      // the highest point, from the reaction's start
  })();
  const nothing = data && !all.length;
  return html`<div class="fl-mapview">
    <${MapStage} data=${data} picked=${picked} sel=${sel} chan=${chan} focus=${focus} onFocusItem=${setFocus} live=${busy > 0} pending=${starting} onPick=${pick} onHint=${between} flat2=${!!r.two} />
    <div class="fl-map-top">
      <button class="btn key fl-back" onClick=${() => setMode('home')} aria-label="Back to the flask">← Flask</button>
      ${busy > 0 && html`<span class="fl-running" role="status"><i class="fl-dot" aria-hidden="true"></i>${stage}${nNew ? ` · ${nNew} channel${nNew > 1 ? 's' : ''}` : ''}</span>`}
      <${Dim} two=${!!r.two} />
      ${!r.mech && html`<button class=${cls('btn key', !withChans.length && !all.some((i) => i.nodes.filter((n) => n.sid && n.role !== 'complex').length > 1) && 'primary')} onClick=${() => put({ mech: { R: [], P: [] } })} title="Choose reactants and products, then find the mechanism">New reaction</button>`}
      ${r.mech && html`<button class="btn key" onClick=${onBuild} title="Build your own molecule">+ Molecule</button>`}
    </div>
    ${nSide > 0 && !r.mech && html`<button class="btn key fl-side" aria-pressed=${!!r.side} aria-label="Side products" onClick=${() => put({ side: !r.side })} title="What else the searches came by">${r.side ? 'Hide side products' : `${nSide} side product${nSide > 1 ? 's' : ''}`}</button>`}
    ${nothing && !r.mech && !busy && html`<p class="fl-map-empty">Nothing yet: put a molecule in the flask</p>`}
    ${one && !r.mech && html`<aside class="fl-card" aria-label="Species">
      <h3>${one.name || (one.via ? 'Intermediate' : hill(all[+picked[0].split(':')[0]].formula))}</h3>
      ${one.smiles && html`<span class="fl-disc"><img src=${depictUrl(one.smiles, 200, 200)} alt="" /></span>`}
      <p>${one.conformers} conformer${one.conformers > 1 ? 's (the small lights)' : ''}</p>
      ${!one.known ? html`<p class="fl-tip">A side product: a path ended here</p>`
        : one.sid && all.filter((i) => i.formula === all[+picked[0].split(':')[0]].formula).flatMap((i) => i.nodes).filter((n) => n.sid && n.role !== 'complex').length > 1 ? html`<p class="fl-tip">Tap another molecule to find a mechanism between them</p>`
        : one.sid && html`<button class="btn key" onClick=${async () => { if (!now().mols.includes(one.sid)) await intoFlask([one.sid]); setMode('home'); }} title="Into the flask, where its products are proposed">To the flask</button>`}
      <button class="btn-icon fl-x" aria-label="Close" title="Close" onClick=${() => setPicked([])}>×</button></aside>`}
    ${pair && !r.mech && html`<aside class="fl-card" aria-label="Two species">
      <h3>${pair[0]?.name || '?'} → ${pair[1]?.name || '?'}</h3>
      <button class="btn primary key" disabled=${!ready || starting} onClick=${() => between(pair[0], pair[1])}>${starting ? 'Starting…' : 'Find mechanism'}</button>
      ${!ready && html`<p class="fl-tip">Pick two named molecules of the same atoms</p>`}</aside>`}
    ${open?.l && !r.mech && html`<aside class="fl-card wide" aria-label="Channels">
      <h3>${(() => { const f = open.l.channels[0]?.from, at = way ? way.nodes.findIndex((n, i) => i && [n, way.nodes[i - 1]].includes(open.l.a) && [n, way.nodes[i - 1]].includes(open.l.b)) : -1, x = at > 0 ? [way.nodes[at - 1], way.nodes[at]] : f === open.l.b ? [open.l.b, open.l.a] : [open.l.a, open.l.b]; return `${nameOfNode(open.isl.nodes[x[0]], open.isl)} → ${nameOfNode(open.isl.nodes[x[1]], open.isl)}`; })()}</h3>
      ${way && html`<div class="fl-route" role="group" aria-label="Steps of this reaction"><span>${nameOfNode(open.isl.nodes[way.nodes[0]], open.isl)} → ${nameOfNode(open.isl.nodes[way.nodes[way.nodes.length - 1]], open.isl)}: ${way.steps.length} steps, highest point ${way.high.toFixed(1)}</span>
        ${way.steps.map((q, i) => html`<button key=${q} class=${cls('btn key', sel === q && 'on')} aria-pressed=${sel === q} onClick=${() => { setSel(q); setChan(0); }}>Step ${i + 1}</button>`)}</div>`}
      <p>${open.l.channels.length} channel${open.l.channels.length > 1 ? 's' : ''}, lowest barrier first (kcal/mol)</p>
      <div class="fl-card-body"><ol class="fl-chans" aria-label="Channels, lowest barrier first">${open.l.channels.slice(0, more || open.l.channels.length <= few ? 12 : Math.max(window.matchMedia('(max-width: 760px)').matches ? 3 : 5, chan + 1)).map((c, q) => {
        const most = Math.max(...open.l.channels.map((x) => x.searches));
        return html`<li key=${q}><button class=${q === chan ? 'on' : ''} aria-pressed=${q === chan} onClick=${() => setChan(q)}
          aria-label=${`${c.barrier.toFixed(1)} kcal/mol, found ${c.searches} time${c.searches > 1 ? 's' : ''}`}>
          <b>${c.barrier.toFixed(1)}</b><i style=${`width:${Math.round((56 * c.searches) / most)}px`}></i><span>found ${c.searches}×</span></button></li>`;
      })}</ol>
      ${!more && open.l.channels.length > few && html`<button class="btn key fl-more" onClick=${() => { setMore(true); setTimeout(() => document.querySelector('.fl-chans li:nth-child(6) button, .fl-chans li:nth-child(4) button')?.focus(), 60); }}>All ${Math.min(12, open.l.channels.length)}</button>`}
      ${more && open.l.channels.length > 12 && html`<p class="fl-tip">${open.l.channels.length - 12} more in the full results</p>`}
      ${open.l.channels[chan] && html`<figure class="fl-ts"><${Mini} xyz=${open.l.channels[chan].ts} path=${movie} /><figcaption>${movie ? 'Reaction path' : `Transition state, ${open.l.channels[chan].barrier.toFixed(1)} kcal/mol`}</figcaption></figure>`}</div>
      <div class="fl-card-foot">${open.l.channels[chan] && html`<button class="btn key" onClick=${() => (movie ? setMovie('') : api.get(`/api/flat-map/path?job=${encodeURIComponent(open.l.channels[chan].job)}&name=${encodeURIComponent(open.l.channels[chan].name)}`).then((d) => setMovie(d.xyz)).catch(() => {}))}>${movie ? 'Show the TS' : 'Play path'}</button>`}
        ${open.l.channels[chan] && html`<button class="btn key" onClick=${() => openJob(open.l.channels[chan].job)}>Full results</button>`}
        <button class="btn-icon" aria-label="Close" title="Close" onClick=${() => setSel(null)}>×</button></div></aside>`}
    ${r.mech && html`<${Mechanism} mech=${r.mech} onClose=${() => put({ mech: null })} />`}
  </div>`;
}

// ---------------------------------------------------------------- the page
// A round-bottom flask (viewBox 1000 x 1100): the bulb's centre (500, 700), radius 330. The glass is a picture
// rendered in Blender on the same box (img/src/flask.py); the path under it is what is pressed. The sphere inside it:
// the same centre, radius 290, set in reactivity.css too.
const FLASK = 'M410 40 H590 a14 14 0 0 1 0 28 H572 V378 A330 330 0 1 1 428 378 V68 H410 a14 14 0 0 1 0 -28 Z';

export function Reactivity() {
  const root = useStore((s) => s.workspace.root);
  const r = useStore((s) => s.react) || EMPTY;
  const structures = useStore((s) => s.workspace.structures);
  const building = useStore((s) => !!s.reactBuild);
  const setBuilding = (on) => set({ reactBuild: on });
  const map = useFlatMap();
  const [hot, setHot] = useState(false);
  const [over, setOver] = useState(false);
  const [adding, setAdding] = useState('');
  const [wide, setWide] = useState(null);
  const [events, setEvents] = useState([]);
  const [ideas, setIdeas] = useState(null), [keptIdeas, setKept] = useState({}), [proposing, setProposing] = useState(false);
  const molKey = [...r.mols].sort().join();
  useEffect(() => { setIdeas(null); setKept({}); }, [molKey]);
  const propose = async () => {
    setProposing(true);
    const d = await attempt(() => api.post('/api/reactions/propose', { reactants: r.mols }));
    setProposing(false);
    if (!d) return;
    if (!d.proposals.length) toast('Nothing within two bonds broken and two formed.', 'info');
    setIdeas(d.proposals.map((x) => ({ ...x, complex_xyz: d.complex_xyz, charge: d.charge, multiplicity: d.multiplicity })));
  };
  // A proposal kept: its reaction is made (both ends go on the map), ready to search there.
  const keep = async (x) => {
    if (keptIdeas[x.smiles]) return;
    setKept((k) => ({ ...k, [x.smiles]: 'busy' }));
    const rx = await attempt(() => api.post('/api/reactions/compose', { reactants: r.mols, proposal: x }));
    setKept((k) => ({ ...k, [x.smiles]: rx ? rx : undefined }));
  };
  const found = madeIn(events);
  const hud = useRef(null);
  useEffect(() => {
    let live = true;
    // this workspace's own state; molecules that are no longer in the workspace drop out of it
    const mine = state.react && state.reactRoot === root ? now() : kept();
    set({ reactRoot: root });
    const here = (ids) => (ids || []).filter((id) => state.workspace.structures[id]);
    const s = put({ ...mine, mols: here(mine.mols), mech: mine.mech ? { ...mine.mech, R: here(mine.mech.R), P: here(mine.mech.P) } : null,
      ...(here(mine.mols).length === (mine.mols || []).length ? {} : { sb: null }) });
    (async () => {
      const had = s.sb?.id ? await api.get(`/api/sandbox/${s.sb.id}`).catch(() => null) : null;
      if (!live) return;
      if (had?.alive) put({ sb: had });
      else { put({ sb: null }); if (s.mols.length && s.mode !== 'map') startReactor(s.mols, s.mode === 'reactor' ? REACTOR_K : AMBIENT_K); }
    })();
    return () => { live = false; };
  }, [root]);
  const reactor = r.mode === 'reactor';
  const pour = async (name, smiles) => { setAdding(smiles); const ids = await addText(smiles, name); if (ids.length) await intoFlask(ids); setAdding(''); };
  const onDrop = async (e) => {
    e.preventDefault(); setOver(false);
    let m = null;
    try { m = JSON.parse(e.dataTransfer.getData('text/x-mepd-mol') || 'null'); } catch { m = null; }
    if (m?.smiles) { pour(m.name, m.smiles); return; }
    if (m?.id) { intoFlask([m.id]); return; }
    for (const f of e.dataTransfer.files || []) { const ids = await addText(await f.text(), f.name.replace(/\.[^.]+$/, '')); if (ids.length) await intoFlask(ids); }
  };
  if (r.mode === 'map') return html`<div class="fl map"><${MapView} r=${r} onBuild=${() => setBuilding(true)} />${building && html`<${Builder} onClose=${() => setBuilding(false)} />`}</div>`;
  const has = r.mols.length > 0;
  const c = counts(r.mols);
  return html`<div class=${cls('fl', reactor && 'reactor')}>
    ${map.data && map.data.islands.length > 0 && html`<${MapStage} data=${map.data} picked=${[]} sel=${null} onPick=${() => {}} backdrop=${true} />`}
    <button class="fl-mapzone" disabled=${reactor} onClick=${() => setMode('map')} aria-label="Open the map"><span class="fl-zone-label">Open map</span></button>
    <aside class="fl-shelf" aria-label="Molecules" inert=${reactor}>
      ${EXAMPLES.map(([name, smi]) => html`<${Glass} key=${smi} smiles=${smi} name=${adding === smi ? 'adding…' : name} drag=${{ smiles: smi, name }} onPick=${() => pour(name, smi)} />`)}
      <button type="button" class="fl-glass fl-plus" onClick=${() => setBuilding(true)} aria-label="Build your own molecule" title="Build your own">
        <span class="fl-disc" aria-hidden="true">+</span></button>
    </aside>
    <div class="fl-scene">
      <div class=${cls('fl-flask', over && 'over')} onDragOver=${(e) => { e.preventDefault(); setOver(true); }} onDragLeave=${() => setOver(false)} onDrop=${onDrop}>
        <svg class=${cls('fl-glassware', hot && 'hot')} viewBox="0 0 1000 1100">
          <path class="fl-body" d=${FLASK} role="button" tabindex=${reactor ? -1 : 0} aria-label=${has ? 'Open the reactor' : 'The flask: put a molecule in first'}
            onMouseEnter=${() => setHot(true)} onMouseLeave=${() => setHot(false)} onFocus=${() => setHot(true)} onBlur=${() => setHot(false)}
            onClick=${() => { if (has && !reactor) setMode('reactor'); }} onKeyDown=${(e) => { if ((e.key === 'Enter' || e.key === ' ') && has && !reactor) { e.preventDefault(); setMode('reactor'); } }} />
        </svg>
        <img class="fl-glass-img" src="/static/img/reactivity-flask.webp" alt="" draggable="false" />
        <span class=${cls('fl-zone-label fl-open-label', hot && 'on')}>${has ? 'Open reactor' : 'Drop a molecule in'}</span>
        <div class="fl-sphere">
          ${r.two && !reactor && html`<div class="fl-flat">${Object.entries(c).map(([id, n]) => html`<span key=${id} class="fl-flat-mol">
            <img src=${depictUrl(structures[id]?.smiles, 240, 240)} alt=${nameOf(structures[id] || {})} draggable="false" />${n > 1 && html`<b>× ${n}</b>`}</span>`)}</div>`}
          ${r.sb?.symbols && !(r.two && !reactor) && html`<${ReactorStage} key=${r.sb.id} sb=${r.sb} reactor=${reactor} hud=${hud} onEvents=${(ev) => { setEvents(ev); keepFound(ev); }} onWide=${setWide}
            onGone=${(why) => { if (ended.has(r.sb.id)) return; if (why) toast(why, 'error'); put({ sb: null }); }} />`}
        </div>
        <div class="fl-hud" ref=${hud} hidden=${!reactor}></div>
      </div>
    </div>
    ${has && html`<ul class="fl-in" aria-label="In the flask">${Object.entries(c).map(([id, n]) => html`<li key=${id}>
      <${Glass} small=${true} smiles=${structures[id]?.smiles} name=${`${n > 1 ? `${n} × ` : ''}${nameOf(structures[id] || {})}`} title="Take out" onPick=${() => takeOut(id)} /></li>`)}</ul>`}
    ${!reactor && html`<div class="fl-top"><button class="btn primary key" onClick=${() => setMode('map')}>Map</button><${Dim} two=${!!r.two} />
      ${has && html`<button class="btn key" disabled=${proposing} onClick=${propose} title="What these molecules could become: up to two bonds broken and two formed">${proposing ? 'Proposing…' : 'Propose products'}</button>`}</div>`}
    ${!reactor && ideas && ideas.length > 0 && html`<aside class="fl-ideas" aria-label="Proposed products: tap to keep one on the map">
      ${ideas.map((x) => html`<${Glass} key=${x.smiles} small=${true} smiles=${x.smiles} name=${keptIdeas[x.smiles] === 'busy' ? '…' : keptIdeas[x.smiles] ? 'on the map' : `−${x.broken.length} +${x.formed.length}`}
        title=${`${x.smiles}: breaks ${x.broken.length}, forms ${x.formed.length}. Tap to put it on the map.`} onPick=${() => keep(x)} />`)}</aside>`}
    ${reactor && found.length > 0 && html`<aside class="fl-ideas found" aria-label="Made in the reactor (on the map)">
      ${found.map((smi) => html`<${Glass} key=${smi} small=${true} smiles=${smi} name="made" title=${`${smi}: seen in the reactor, now on the map`} onPick=${() => setMode('map')} />`)}</aside>`}
    ${reactor && html`<button class="btn key fl-back" onClick=${() => setMode('home')} aria-label="Back">← Back</button>`}
    ${reactor && r.sb?.symbols && html`<${Forces} sb=${r.sb} wide=${wide} />`}
    ${building && html`<${Builder} onClose=${() => setBuilding(false)} />`}
  </div>`;
}
