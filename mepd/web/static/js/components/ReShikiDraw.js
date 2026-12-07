// Draw: ReShiki's editor (https://reshiki.com, by Ameyanagi and ReShiki contributors, MIT OR Apache-2.0) in a panel
// over the page, to draw a reaction and use it as the input. Their editor is embedded unchanged: mepd serves the
// published npm package from its own origin (/vendor/reshiki/<version>/, mepd/reshiki.py) and drives it only
// through its embed API (embed, ready, load, save, destroy). Nothing of it loads before Draw is clicked.
// The button shows only on a window that fits the editor (ReShiki asks for 1040×680) and where the editor is
// here or this server may fetch it once (never the public demo). Phase 1: Reaction channels' first step.
import { html, useEffect, useRef, useState } from '../lib.js';
import { api } from '../api.js';
import { Why } from './Why.js';

export const RESHIKI_VERSION = '0.17.1';
const BASE = `/vendor/reshiki/${RESHIKI_VERSION}`;
export const RESHIKI = {
  name: 'ReShiki', by: 'Ameyanagi and contributors', site: 'https://reshiki.com',
  repo: 'https://github.com/Ameyanagi/ReShiki', license: 'MIT OR Apache-2.0', licenses: `${BASE}/dist/licenses/LICENSE`,
};
const FITS = '(min-width: 1040px) and (min-height: 680px)';
const MB = (b) => `${Math.round(b / 1e6)} MB`;

let statusOnce = null;
const getStatus = (fresh) => {
  if (fresh || !statusOnce) statusOnce = api.get('/api/reshiki').catch(() => null);
  return statusOnce;
};

function useFits() {
  const mq = typeof window !== 'undefined' && window.matchMedia ? window.matchMedia(FITS) : null;
  const [fits, setFits] = useState(mq ? mq.matches : false);
  useEffect(() => {
    if (!mq) return undefined;
    const on = () => setFits(mq.matches);
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, []);
  return fits;
}

// Drawn atom maps out ([CH2:1] -> [CH2]): mepd maps atoms itself. ReShiki writes mapped atoms with their hydrogens,
// so the bracket stays exact without its number.
export const withoutMaps = (rsmi) => String(rsmi || '').replace(/(\[[^\]:]*):\d+\]/g, '$1]');
const ROLES = 'Select the arrow, then use Reaction roles to give it reactants and products.';
const formatOf = (text) => ((String(text).match(/>/g) || []).length === 2 ? 'rsmi' : 'smiles');

// `value`: the input now (preloaded into the drawing); `onUse(rsmi)`: the drawn reaction, without atom maps.
export function DrawButton({ value, onUse, label = 'Draw' }) {
  const fits = useFits();
  const [st, setSt] = useState(null);
  const [open, setOpen] = useState(false);
  const [getting, setGetting] = useState(false);
  const [error, setError] = useState('');
  const btn = useRef(null);
  useEffect(() => { let live = true; getStatus().then((s) => live && setSt(s)); return () => { live = false; }; }, []);
  // Fetching (started here or by another tab): ask again until it is here.
  useEffect(() => {
    if (!getting) return undefined;
    let live = true;
    const tick = async () => {
      const s = await getStatus(true);
      if (!live) return;
      setSt(s);
      if (s?.available) { setGetting(false); setOpen(true); } else if (s?.error || !s?.fetching) { setGetting(false); setError(s?.error || 'Could not get the editor.'); } else setTimeout(tick, 1000);
    };
    const t = setTimeout(tick, 1000);
    return () => { live = false; clearTimeout(t); };
  }, [getting]);
  if (!fits || !st || !(st.available || st.fetchable)) return null;
  const start = async () => {
    setError('');
    if (st.available) { setOpen(true); return; }
    try { setSt(await api.post('/api/reshiki/fetch')); setGetting(true); } catch (e) { setError(String(e?.message || e)); }
  };
  const close = () => { setOpen(false); requestAnimationFrame(() => btn.current?.focus()); };
  return html`<span class="rsk-draw">
    <button type="button" ref=${btn} class="btn rsk-btn" aria-haspopup="dialog" disabled=${getting}
      title="Draw it in ReShiki, an editor by Ameyanagi and contributors" onClick=${start}>${label}</button>
    <${Why} id="other.reshiki" label="Draw" />
    <span class="rsk-note" role="status">${getting ? `Getting ReShiki’s editor, ${MB(st.download_bytes)}, once…` : error}</span>
    ${open && html`<${DrawPanel} value=${value} onClose=${close} onUse=${(rx) => { onUse(rx); close(); }} />`}
  </span>`;
}

function DrawPanel({ value, onClose, onUse }) {
  const dlg = useRef(null), host = useRef(null), head = useRef(null), ed = useRef(null);
  const [ready, setReady] = useState(false);
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const d = dlg.current;
    d.showModal();
    head.current?.focus();
    let gone = false;
    (async () => {
      try {
        const { embed } = await import(`${BASE}/src/embed.js`);
        if (gone) return;
        // cjkFont false: the editor never fetches a font from a CDN; the page's origin serves everything.
        const e = embed(host.current, { title: 'ReShiki drawing editor', cjkFont: false });
        ed.current = e;
        await e.ready;
        if (gone) return;
        const text = String(value || '').trim();
        if (text) await e.load(text, formatOf(text)).catch(() => setMsg('The current input did not open; draw it here.'));
        if (!gone) setReady(true);
      } catch (err) {
        if (!gone) setMsg(`The editor did not start: ${err?.message || err}`);
      }
    })();
    return () => { gone = true; try { ed.current?.destroy(); } catch { /* already gone */ } ed.current = null; if (d.open) d.close(); };
  }, []);
  const use = async () => {
    const e = ed.current;
    if (!e || busy) return;
    setBusy(true); setMsg('');
    try {
      const rsk = await e.save('rsk');
      const doc = typeof rsk === 'string' ? JSON.parse(rsk) : rsk;
      // A drawn arrow is only a picture until ReShiki's Reaction roles give it reactants and products.
      const n = (doc?.reactions || []).length, arrows = (doc?.arrows || []).length;
      if (n === 0 && arrows > 0) { setMsg(ROLES); return; }
      if (n !== 1) { setMsg('Draw a single reaction (reactants → products).'); return; }
      onUse(withoutMaps(await e.save('rsmi')));
    } catch (err) {
      setMsg(/assign/i.test(String(err?.message)) ? ROLES : `Could not read the drawing: ${err?.message || err}`);
    } finally { setBusy(false); }
  };
  return html`<dialog ref=${dlg} class="rsk-dialog" aria-labelledby="rsk-title" aria-describedby="rsk-credit"
      onCancel=${(ev) => { ev.preventDefault(); onClose(); }}>
    <div class="rsk-bar">
      <div class="rsk-credit">
        <h2 id="rsk-title" ref=${head} tabindex="-1"><span class="rsk-name">ReShiki</span> <span class="rsk-by">by Ameyanagi and contributors</span></h2>
        <p id="rsk-credit">${`Their drawing editor, embedded unchanged (version ${RESHIKI_VERSION}, ${RESHIKI.license})`}${' · '}<a
          href=${RESHIKI.site} target="_blank" rel="noopener noreferrer">reshiki.com</a>${' · '}<a
          href=${RESHIKI.repo} target="_blank" rel="noopener noreferrer">GitHub</a>${' · '}<a
          href=${RESHIKI.licenses} target="_blank" rel="noopener">Licenses</a>${' · '}<a
          href="/manual/reshiki" target="_blank" rel="noopener">How to draw a reaction</a></p>
      </div>
      <p class=${`rsk-msg ${msg ? '' : 'quiet'}`} role="status">${msg || (ready ? '' : 'Starting the editor…')}</p>
      <div class="rsk-actions">
        <button type="button" class="btn" onClick=${onClose}>Cancel</button>
        <button type="button" class="btn primary rsk-use" disabled=${!ready || busy} onClick=${use}>Use drawing</button>
        <button type="button" class="btn-icon rsk-x" aria-label="Close" onClick=${onClose}>✕</button>
      </div>
    </div>
    <div class="rsk-host" ref=${host}></div>
  </dialog>`;
}
