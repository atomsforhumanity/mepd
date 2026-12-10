// Draw (#/draw): mepd's own editor (Design, as before ReShiki) by default, and a button for ReShiki's editor (Jan,
// 2026-12-10: "keep the default drawing option mepd web used to have, and have some button that switches to the
// Reshiki mode"). ReShiki (https://reshiki.com, by Ameyanagi and ReShiki contributors, MIT OR Apache-2.0) was made a
// tool of its own on 2026-12-07 (Jan: "a tab thats just Draw. and from there you can select where to export it to"). Their editor is embedded unchanged: mepd serves the published npm package from its own origin
// (/vendor/reshiki/<version>/, mepd/reshiki.py) and drives it only through its embed API (embed, ready, load, save,
// onChange, destroy). The drawing is kept (as ReShiki's own .rsk) in the store and the browser while you go
// elsewhere. Send to:
//   Reaction channels  the drawing's one reaction, without drawn atom maps, into step 1
//   Nanoreactor        every drawn molecule as the feed, identical ones as a count
//   Reaction networks  the scheme's starting molecules as the molecule to grow from; mepd finds its own steps
//                      (the drawn steps are not added: a network expansion takes no given pairs yet)
import { html, useEffect, useRef, useState } from '../lib.js';
import { api } from '../api.js';
import { set, state, useStore } from '../store.js';
import { DesignView } from './Design.js';
import { Why } from './Why.js';

export const RESHIKI_VERSION = '0.17.1';
const BASE = `/vendor/reshiki/${RESHIKI_VERSION}`;
export const RESHIKI = {
  name: 'ReShiki', by: 'Ameyanagi and contributors', site: 'https://reshiki.com',
  repo: 'https://github.com/Ameyanagi/ReShiki', license: 'MIT OR Apache-2.0', licenses: `${BASE}/dist/licenses/LICENSE`,
};
const MIN_W = 1040, MIN_H = 680;     // the smallest editor ReShiki is made for
const STORE_KEY = 'mepd.draw.rsk';
const MB = (b) => `${Math.round(b / 1e6)} MB`;

// Drawn atom maps out ([CH2:1] -> [CH2]): mepd maps atoms itself. ReShiki writes mapped atoms with their hydrogens,
// so the bracket stays exact without its number.
export const withoutMaps = (rsmi) => String(rsmi || '').replace(/(\[[^\]:]*):\d+\]/g, '$1]');

// The kept drawing: the store this visit, the browser across reloads (either may be missing).
function keptDrawing() {
  if (state.drawRsk) return state.drawRsk;
  try { return localStorage.getItem(STORE_KEY) || ''; } catch { return ''; }
}
function keepDrawing(rsk) {
  state.drawRsk = rsk;
  try { localStorage.setItem(STORE_KEY, rsk); } catch { /* private window: the store keeps it this visit */ }
}

// 'C=C.O.O' -> '1 C=C, 2 O' (first-seen order): the Nanoreactor's feed.
export function feedOf(smiles) {
  const n = new Map();
  for (const m of String(smiles || '').split('.').map((s) => s.trim()).filter(Boolean)) n.set(m, (n.get(m) || 0) + 1);
  return [...n].map(([m, k]) => `${k} ${m}`).join(', ');
}

// What the drawing holds: reactions (ReShiki's defined ones), arrows, molecules.
async function facts(ed) {
  const doc = JSON.parse(await ed.save('rsk'));
  let smiles = '';
  try { smiles = await ed.save('smiles'); } catch { smiles = ''; }
  const molecules = smiles.split('.').filter((s) => s.trim()).length;
  return { rsk: JSON.stringify(doc), reactions: (doc.reactions || []).length, arrows: (doc.arrows || []).length, molecules, smiles };
}

// Each destination's state from the facts: null when it can take the drawing, else why not, in a few words.
const ROLES = 'give the arrow reaction roles';
function why(dest, f) {
  if (!f) return 'starting…';
  if (dest === 'channels') {
    if (f.reactions === 1) return null;
    if (f.reactions > 1) return `${f.reactions} reactions; takes one`;
    return f.arrows ? ROLES : 'draw one reaction';
  }
  if (dest === 'nanoreactor') return f.molecules ? null : 'draw a molecule';
  if (dest === 'networks') return f.reactions ? null : (f.arrows ? ROLES : 'draw a reaction');
  return null;
}

// Which editor Draw shows: mepd's own ('mepd', the default) or ReShiki's. Kept for this visit (a reload starts on
// mepd's own again).
export function DrawTool() {
  const mode = useStore((s) => s.drawMode) || 'mepd';
  if (mode === 'reshiki') return html`<${ReshikiDraw} />`;
  return html`<div class="draw-page">
    <div class="draw-switch">
      <button type="button" class="btn" onClick=${() => set({ drawMode: 'reshiki' })}
        title=${`ReShiki's editor (${RESHIKI.by}, reshiki.com): molecules and reaction schemes in 2D`}>ReShiki editor</button>
    </div>
    <${DesignView} />
  </div>`;
}

// The way back from ReShiki's editor to mepd's own.
function BackToMepd() {
  return html`<button type="button" class="btn rsk-back" onClick=${() => set({ drawMode: 'mepd' })}
    title="mepd's own editor (Design)">mepd editor</button>`;
}

function ReshikiDraw() {
  const page = useRef(null);
  const [fits, setFits] = useState(null);
  const [st, setSt] = useState(null);
  const [getting, setGetting] = useState(false);
  const [error, setError] = useState('');
  // The editor needs the tool area itself at least MIN_W wide (the rail takes some of the window) and a window of
  // at least MIN_H.
  useEffect(() => {
    const el = page.current;
    if (!el) return undefined;
    const check = () => setFits(el.clientWidth >= MIN_W && window.innerHeight >= MIN_H);
    check();
    const ro = new ResizeObserver(check);
    ro.observe(el);
    window.addEventListener('resize', check);
    return () => { ro.disconnect(); window.removeEventListener('resize', check); };
  }, []);
  useEffect(() => { api.get('/api/reshiki').then(setSt, () => setSt(null)); }, []);
  // Not here yet but this server may fetch it: fetch it now (once), and ask again until it is here.
  useEffect(() => {
    if (!fits || !st || st.available || !st.fetchable || getting) return;
    setGetting(true);
    api.post('/api/reshiki/fetch').catch((e) => { setError(String(e?.message || e)); setGetting(false); });
  }, [fits, st?.available, st?.fetchable]);
  useEffect(() => {
    if (!getting) return undefined;
    let live = true, t;
    const tick = async () => {
      const s = await api.get('/api/reshiki').catch(() => null);
      if (!live) return;
      if (s?.available) { setSt(s); setGetting(false); return; }
      if (!s || s.error || !s.fetching) { setGetting(false); setError(s?.error || 'Could not get the editor.'); return; }
      t = setTimeout(tick, 1000);
    };
    t = setTimeout(tick, 1000);
    return () => { live = false; clearTimeout(t); };
  }, [getting]);
  let body;
  if (fits === false) {
    body = html`<p class="rsk-small">ReShiki’s editor needs a window of at least ${MIN_W} × ${MIN_H}. <a href=${RESHIKI.site} target="_blank" rel="noopener noreferrer">reshiki.com</a></p>`;
  } else if (fits && st?.available) {
    body = html`<${Editor} />`;
  } else {
    body = html`<p class="rsk-small" role="status">${getting ? `Getting ReShiki’s editor, ${MB(st?.download_bytes || 0)}, once…`
      : error || (st && !st.available && !st.fetchable ? 'ReShiki’s editor is not installed on this server.' : '')}</p>`;
  }
  return html`<div class="rsk-page" ref=${page}>
    ${!(fits && st?.available) && html`<div class="rsk-bar"><${Credit} /><${BackToMepd} /></div>`}
    ${body}
  </div>`;
}

function Credit() {
  return html`<div class="rsk-credit">
    <h1 id="rsk-title" tabindex="-1"><span class="rsk-name">ReShiki</span> <span class="rsk-by">by Ameyanagi and contributors</span></h1>
    <p id="rsk-credit">${`Their drawing editor, embedded unchanged (version ${RESHIKI_VERSION}, ${RESHIKI.license})`}${' · '}<a
      href=${RESHIKI.site} target="_blank" rel="noopener noreferrer">reshiki.com</a>${' · '}<a
      href=${RESHIKI.repo} target="_blank" rel="noopener noreferrer">GitHub</a>${' · '}<a
      href=${RESHIKI.licenses} target="_blank" rel="noopener">Licenses</a>${' · '}<a
      href="/manual/reshiki" target="_blank" rel="noopener">How Draw works</a></p>
  </div>`;
}

function Editor() {
  const host = useRef(null), hidden = useRef(null), ed = useRef(null);
  const [ready, setReady] = useState(false);
  const [f, setF] = useState(null);
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(null);
  useEffect(() => {
    let gone = false, saving = false, again = false;
    // Every edit: what the drawing holds, and the drawing kept (one save at a time; the last edit always counts).
    const update = async () => {
      if (saving) { again = true; return; }
      saving = true;
      try {
        do {
          again = false;
          const now = await facts(ed.current);
          if (gone) return;
          keepDrawing(now.rsk);
          setF(now);
        } while (again && !gone);
      } catch { /* the editor went away */ } finally { saving = false; }
    };
    (async () => {
      try {
        const { embed } = await import(`${BASE}/src/embed.js`);
        if (gone) return;
        // cjkFont false: the editor fetches nothing from a CDN; mepd's origin serves everything.
        const e = embed(host.current, { title: 'ReShiki drawing editor', cjkFont: false, onChange: update });
        ed.current = e;
        await e.ready;
        if (gone) return;
        const kept = keptDrawing();
        if (kept) await e.load(kept, 'rsk').catch(() => setMsg('The kept drawing did not open.'));
        if (gone) return;
        setReady(true);
        update();
      } catch (err) {
        if (!gone) setMsg(`The editor did not start: ${err?.message || err}`);
      }
    })();
    return () => { gone = true; try { ed.current?.destroy(); } catch { /* already gone */ } ed.current = null; };
  }, []);

  // ReShiki's own conversion, in a hidden second editor: one reaction's SMILES, or the SMILES of some atoms.
  const convert = async (docs) => {
    const { embed } = await import(`${BASE}/src/embed.js`);
    const e = embed(hidden.current, { title: 'ReShiki (converting)', cjkFont: false });
    try {
      await e.ready;
      const out = [];
      for (const [doc, format] of docs) { await e.load(JSON.stringify(doc), 'rsk'); out.push(await e.save(format)); }
      return out;
    } finally { e.destroy(); }
  };

  const send = async (dest) => {
    const e = ed.current;
    if (!e || busy) return;
    setBusy(dest); setMsg('');
    try {
      if (dest === 'channels') {
        const rx = withoutMaps(await e.save('rsmi'));
        set({ view: { tab: 'channels-setup', jobId: null, rx, job: null, cmp: null, chrun: null } });
      } else if (dest === 'nanoreactor') {
        set({ view: { tab: 'reactor-setup', jobId: null, mix: feedOf(await e.save('smiles')) } });
      } else if (dest === 'networks') {
        const doc = JSON.parse(await e.save('rsk'));
        const reactions = doc.reactions || [];
        // The molecules the scheme starts from: reactants that no drawn reaction makes.
        const key = (g) => [...g.atoms].sort((a, b) => a - b).join(',');
        const made = new Set(reactions.flatMap((r) => r.products.map(key)));
        const starts = [...new Map(reactions.flatMap((r) => r.reactants).filter((g) => !made.has(key(g))).map((g) => [key(g), g])).values()];
        const keep = new Set(starts.flatMap((g) => g.atoms));
        const only = { ...doc, atoms: doc.atoms.filter((a) => keep.has(a.id)), bonds: doc.bonds.filter((b) => keep.has(b.a) && keep.has(b.b)),
          arrows: [], reactions: [], annotations: [], graphics: [], groups: [] };
        const out = await convert([...reactions.map((r) => [{ ...doc, reactions: [r] }, 'rsmi']), [only, 'smiles']]);
        const seed = out.pop();
        set({ drawSent: { seed, reactions: out.map(withoutMaps) }, view: { tab: 'networks', jobId: null } });
      }
    } catch (err) {
      setMsg(/assign/i.test(String(err?.message)) ? 'Give the arrow reaction roles (select it, then Reaction roles).'
        : `Could not read the drawing: ${err?.message || err}`);
    } finally { setBusy(null); }
  };

  const dests = [['channels', 'Reaction channels'], ['nanoreactor', 'Nanoreactor'], ['networks', 'Reaction networks']];
  return html`
    <div class="rsk-bar">
      <${Credit} />
      <${BackToMepd} />
      <p class=${`rsk-msg ${msg ? '' : 'quiet'}`} role="status">${msg || (ready ? '' : 'Starting the editor…')}</p>
      <div class="rsk-send" role="group" aria-labelledby="rsk-send-h">
        <span id="rsk-send-h" class="rsk-send-h">Send to</span>
        ${dests.map(([k, label]) => {
          const no = ready ? why(k, f) : 'starting…';
          return html`<div class="rsk-dest">
            <button type="button" class="btn rsk-to" data-dest=${k} disabled=${!!no || !!busy} aria-describedby=${`rsk-why-${k}`}
              onClick=${() => send(k)}>${busy === k ? 'Sending…' : label}</button>
            <span class="rsk-why" id=${`rsk-why-${k}`}>${no || ''}</span></div>`;
        })}
        <${Why} id="other.reshiki" label="Draw" />
      </div>
    </div>
    <div class="rsk-host" ref=${host}></div>
    <div class="rsk-hidden" ref=${hidden} inert></div>`;
}
