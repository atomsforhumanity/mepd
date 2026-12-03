// "Further reading": a small button that opens the work a page rests on (one to three links) and
// "All references for <section> ›" (the Learn › References drawer at that section).
//   <${FurtherReading} topic="channels" />     (topic: a key of /api/further-reading's topics)
// The list lives on the server (mepd/web/references.py, FURTHER_READING); a topic with no entry
// there shows nothing. Styles: shell.css, "Further reading" block.
import { html, useEffect, useRef, useState } from '../lib.js';
import { api } from '../api.js';
import { set, state } from '../store.js';
import { jobTool } from '../tools.js';

let data = null;
const waiting = new Set();
api.get('/api/further-reading').catch(() => null)
  .then((d) => { data = d?.topics ? d : { topics: {} }; for (const f of waiting) f(); waiting.clear(); });

// A workbench page's topic: its tab, Analyze's view, or a calculation (its tool's topic, else job:<op>).
const TAB_TOPIC = { welcome: 'home', 'channels-setup': 'channels', 'reactor-setup': 'nanoreactor', sandbox: 'nanoreactor',
  networks: 'networks', network: 'networks' };
export function pageTopic(view, s) {
  if (view.tab === 'analyze') return `analyze:${['kinetics', 'landscape'].includes(s.analyze?.view) ? s.analyze.view : 'reactions'}`;
  if (view.tab === 'job') { const job = s.jobs[view.jobId]; return jobTool(job) || `job:${job?.op || ''}`; }
  return TAB_TOPIC[view.tab] || view.tab;
}

const BookIcon = html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5C6.5 4.5 9.5 4.5 12 6c2.5-1.5 5.5-1.5 8-.5v13c-2.5-1-5.5-1-8 .5-2.5-1.5-5.5-1.5-8-.5z"/><path d="M12 6v13"/></svg>`;
const ext = { target: '_blank', rel: 'noopener noreferrer' };

function Link({ l }) {
  if (l.pubs) {
    const any = l.url || l.pubs.some((p) => p.url);
    return html`<li>
      ${l.url ? html`<a href=${l.url} ...${ext}>${l.label}</a>` : html`<span>${l.label}${any ? '' : ' (links coming)'}</span>`}
      <ol class="fr-pubs">${l.pubs.map((p) => html`<li>${p.url ? html`<a href=${p.url} ...${ext}>${p.title}</a>` : p.title}</li>`)}</ol>
    </li>`;
  }
  return html`<li><a href=${l.url} title=${l.text} ...${ext}>${l.label}</a><div class="fr-title">${l.title}</div></li>`;
}

// className: the button's look where it sits (default: a small bordered button; the top bar passes its own).
export function FurtherReading({ topic, className = 'fr-btn' }) {
  const [, force] = useState(0);
  const [open, setOpen] = useState(false);
  const btn = useRef(null);
  const pop = useRef(null);
  useEffect(() => { if (!data) { const f = () => force((n) => n + 1); waiting.add(f); return () => waiting.delete(f); } return undefined; }, []);
  useEffect(() => setOpen(false), [topic]);
  useEffect(() => {
    if (!open) return undefined;
    const away = (e) => { if (!pop.current?.contains(e.target) && !btn.current?.contains(e.target)) setOpen(false); };
    // (prevented, so the page's own Esc does not also leave the page)
    const esc = (e) => { if (e.key === 'Escape') { e.preventDefault(); setOpen(false); } };
    document.addEventListener('pointerdown', away, true);
    document.addEventListener('keydown', esc);
    return () => { document.removeEventListener('pointerdown', away, true); document.removeEventListener('keydown', esc); };
  }, [open]);
  // Under the button (above it if there is no room), always inside the window: no sideways scroll on a phone.
  useEffect(() => {
    if (!open || !pop.current || !btn.current) return;
    const b = btn.current.getBoundingClientRect(), p = pop.current, vw = document.documentElement.clientWidth;
    const w = Math.min(380, vw - 24);
    p.style.width = `${w}px`;
    p.style.left = `${Math.max(12, Math.min(b.left, vw - w - 12))}px`;
    const h = p.offsetHeight, below = b.bottom + 6;
    p.style.top = `${below + h > window.innerHeight - 12 && b.top - h - 6 > 12 ? b.top - h - 6 : Math.max(12, Math.min(below, window.innerHeight - h - 12))}px`;
  }, [open]);
  const entry = data?.topics?.[topic];
  if (!entry?.links?.length) return null;
  const toRefs = (e) => { e.preventDefault(); setOpen(false); set({ view: { ...state.view, drawer: 'learn' }, refsFocus: entry.refs }); };
  return html`<span class="fr">
    <button type="button" ref=${btn} class=${`${className}${open ? ' on' : ''}`} aria-expanded=${open}
      title="The published work this page is built on" onClick=${() => setOpen(!open)}>${BookIcon}<span>Further reading</span></button>
    ${open && html`<div class="why-pop fr-pop" ref=${pop} role="dialog" aria-label="Further reading">
      <div class="why-head"><b>Further reading</b><button type="button" class="btn-icon" aria-label="Close" onClick=${() => setOpen(false)}>✕</button></div>
      <ul class="fr-list">${entry.links.map((l) => html`<${Link} l=${l} />`)}</ul>
      ${entry.refs && html`<div class="why-foot"><a href="#" onClick=${toRefs}>All references for ${entry.refs} ›</a></div>`}
    </div>`}
  </span>`;
}
