// Home (#/home, the first screen; Jan, 2026-12-03): what MEPD does, shown by its tools' own pages on real runs,
// with the way into each. Reaction channels leads (the tool the channels paper describes); the Nanoreactor beside
// it; Reaction networks is experimental and looks it. Every picture is a screenshot of a real run in that tool
// (never staged); recipe in data/runs/tool-sites/shots.py.
import { html, useEffect, useRef, useState } from '../lib.js';
import { openChannelsSetup } from '../store.js';
import { openTool, RailIcon } from './Rail.js';
import { FurtherReading } from './FurtherReading.js';

const EXAMPLE_REACTION = 'C=CCOC=C>>C=CCCC=O';
// What the channels picture shows, in numbers (Jan, 2026-12-03: "Show claisen"; the guided run it was taken from:
// data/runs/tool-sites/ws, run j_360c0ebd, 6 paths searched), the same reaction the box starts with.
const PICTURED = 'the Claisen rearrangement; two channels found, the lowest over its chair TS at 32.8 kcal/mol (a second TS conformer at 37.7), the other at 69.8 behind it';

// Behind the title, a Blender render of a real piece of reaction network: glycine and its four lowest reactions
// in the glycine showcase run (1000 K; g-xTB), each through its real transition state, the TSs drawn large with their
// forming (blue, dashed) and breaking (red) bonds, the minima faded (Jan, 2026-12-04: "The TSs should be the most
// understandable part of the networks"). A frame sequence rendered along one camera path; the page's scroll position
// picks the frame (eased, neighbouring frames crossfaded), so the view drifts as the page scrolls; the page itself
// scrolls normally. On desktops the render stays put behind the page (Jan, 2026-12-04: the network as a fixed
// backdrop, the content scrolling over it) and its camera's whole move spans the page's scroll, from glycine's
// reactions at the top to the second area at the end; on phones it sits under the title and drifts as it scrolls by. Frames load after first paint: the first, then every 4th, then the rest; only the active theme's.
// One still under reduced motion. Hidden from screen readers. Recipe: data/runs/tool-sites/home-render.
const NET = '/static/img/home-net';
function NetworkRender() {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current;
    const g = cv?.getContext('2d');
    if (!g) return undefined;
    const still = !window.matchMedia('(prefers-reduced-motion: no-preference)').matches;
    const phoneQ = window.matchMedia('(max-width: 720px), (max-height: 520px)');
    const darkQ = window.matchMedia('(prefers-color-scheme: dark)');
    let man = null, set = '', frames = [], cur = 0, target = 0, raf = 0, alive = true, W = 0, H = 0;
    const drift = () => !still && !phoneQ.matches;   // the fixed backdrop (desktops, motion allowed)
    const theme = () => document.documentElement.dataset.theme || (darkQ.matches ? 'dark' : 'light');
    const size = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
      W = r.width; H = r.height; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const ready = (i) => frames[i]?.complete && frames[i].naturalWidth > 0;
    // the nearest loaded frame to i (while frames are still arriving)
    const near = (i) => { for (let d = 0; d < frames.length; d += 1) { if (ready(i - d)) return i - d; if (ready(i + d)) return i + d; } return -1; };
    const blit = (im, a) => {   // cover the box, anchored at its top
      const s = Math.max(W / im.naturalWidth, H / im.naturalHeight), w = im.naturalWidth * s, h = im.naturalHeight * s;
      g.globalAlpha = a; g.drawImage(im, (W - w) / 2, 0, w, h);
    };
    const draw = () => {
      if (!frames.length || !W) return;
      g.clearRect(0, 0, W, H);
      const i0 = Math.floor(cur), k = cur - i0, a = near(i0);
      if (a < 0) return;
      blit(frames[a], 1);
      cv.dataset.frame = String(Math.round(cur));
      const b = i0 + 1;
      if (k > 0.002 && a === i0 && ready(b)) blit(frames[b], k);
      g.globalAlpha = 1;
    };
    // where the page is: 0 at the top of the page, 1 once the box has scrolled out of view (the page scrolls inside
    // the layout, not the window, and on phones the box sits below the title)
    const scroller = () => {
      for (let el = cv.parentElement; el; el = el.parentElement) {
        const o = getComputedStyle(el).overflowY;
        if ((o === 'auto' || o === 'scroll') && el.scrollHeight > el.clientHeight + 1) return el;
      }
      return document.scrollingElement || document.documentElement;
    };
    // (the frames keep their subject in the top half of a view: the path is done by the time that has scrolled away)
    const progress = () => {
      const el = scroller();
      const range = drift() ? el.scrollHeight - el.clientHeight : cv.offsetTop + Math.min(cv.offsetHeight, 0.5 * window.innerHeight);
      return Math.min(1, Math.max(0, el.scrollTop / Math.max(1, range)));
    };
    // the fixed backdrop covers the scrolling area (beside the rail), whatever its size
    const place = () => {
      if (!drift()) { cv.style.left = cv.style.top = cv.style.width = cv.style.height = ''; return; }
      const el = scroller(), r = el === document.scrollingElement ? { left: 0, top: 0, width: innerWidth, height: innerHeight } : el.getBoundingClientRect();
      Object.assign(cv.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${el.clientWidth}px`, height: `${r.height}px` });
    };
    const tick = () => {
      raf = 0;
      const d = target - cur;
      cur = Math.abs(d) < 0.01 ? target : cur + d * 0.14;
      draw();
      if (cur !== target) raf = requestAnimationFrame(tick);
    };
    const onScroll = () => {
      if (still || !frames.length) return;
      target = Math.round(progress() * (frames.length - 1));   // at rest on a whole frame; neighbours crossfade on the way
      if (!raf) raf = requestAnimationFrame(tick);
    };
    const load = () => {
      const t = theme(), m = phoneQ.matches ? 'm' : 'd', key = `${t}/${m}`;
      const n = man?.[t]?.[m];
      if (!n || key === set) { draw(); return; }
      set = key;
      frames = Array.from({ length: n }, () => null);
      const url = (i) => `${NET}/${key}/f_${String(i).padStart(3, '0')}.webp?v=${man.v || 1}`;
      const get = (i) => new Promise((res) => {
        if (set !== key || frames[i]) { res(); return; }
        const im = new Image(); im.decoding = 'async'; frames[i] = im;
        im.onload = () => { if (set === key) { if (!raf) draw(); } res(); }; im.onerror = () => res(); im.src = url(i);
      });
      const order = still ? [0] : [0, ...frames.map((_, i) => i).filter((i) => i && i % 4 === 0), ...frames.map((_, i) => i).filter((i) => i % 4)];
      target = cur = still ? 0 : Math.round(progress() * (n - 1));
      // the first frame now; the rest once the page has painted, a few at a time
      get(0).then(() => {
        const rest = order.slice(1);
        const more = () => { if (!alive || set !== key || !rest.length) return; Promise.all(rest.splice(0, 4).map(get)).then(more); };
        (window.requestIdleCallback || ((f) => setTimeout(f, 200)))(more);
      });
    };
    const ro = new ResizeObserver(() => { place(); size(); draw(); });
    const onResize = () => { place(); size(); onScroll(); draw(); };
    const mo = new MutationObserver(load);
    fetch(`${NET}/manifest.json`).then((r) => (r.ok ? r.json() : null)).then((d) => {
      if (!alive || !d) return;
      man = d; place(); size(); load();
      ro.observe(cv); window.addEventListener('resize', onResize);
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      darkQ.addEventListener('change', load); phoneQ.addEventListener('change', load); phoneQ.addEventListener('change', onResize);
      if (!still) document.addEventListener('scroll', onScroll, { capture: true, passive: true });
    }).catch(() => {});
    return () => { alive = false; cancelAnimationFrame(raf); ro.disconnect(); mo.disconnect(); darkQ.removeEventListener('change', load);
      phoneQ.removeEventListener('change', load); phoneQ.removeEventListener('change', onResize); window.removeEventListener('resize', onResize);
      document.removeEventListener('scroll', onScroll, { capture: true }); };
  }, []);
  return html`<canvas class="home-net" ref=${ref} aria-hidden="true"></canvas>`;
}

// The render's key, for whoever wants it (Jan: "Should someone WANT to see all the features, that can be like a
// clickable easter egg"): a small button by the render opens what its marks mean and the reactions it shows, each
// with its transition state's energy (static/img/home-net/reactions.json, from the run), and the way into the
// network itself. Escape or the button closes it.
function NetworkKey() {
  const [open, setOpen] = useState(false);
  const [rx, setRx] = useState(null);
  const btn = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    if (!rx) fetch(`${NET}/reactions.json`).then((r) => (r.ok ? r.json() : null)).then((d) => d && setRx(d.reactions || [])).catch(() => {});
    const esc = (e) => { if (e.key === 'Escape') { setOpen(false); btn.current?.focus(); } };
    document.addEventListener('keydown', esc);
    return () => document.removeEventListener('keydown', esc);
  }, [open]);
  return html`<div class="home-key">
    <button ref=${btn} class="home-key-btn" type="button" aria-label=${open ? 'Hide the key to the picture' : 'What the picture shows'}
      aria-expanded=${open} aria-controls="home-key-panel" onClick=${() => setOpen(!open)}>
      <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9" /><path d="M12 11v6M12 7.5v.5" /></svg>
    </button>
    ${open && html`<div class="home-key-panel" id="home-key-panel" role="region" aria-label="Key to the picture">
      <p class="home-key-legend"><span class="sw form"></span>forming <span class="sw break"></span>breaking <span class="sw core"></span>reacting core</p>
      <p class="home-key-legend"><span class="sw route"></span>main route (green lines and circles)</p>
      ${rx && html`<ul>${rx.map((r) => html`<li class=${r.route ? 'route' : ''}><span>${r.name}</span><span class="mono">${r.ts.toFixed(1)}</span></li>`)}</ul>
        <p class="home-key-unit small muted">Transition states, kcal/mol above glycine (g-xTB)</p>`}
      <a class="home-open" href="#/network/example/glycine-live">The whole network<${Arrow} /></a>
    </div>`}
  </div>`;
}

// Each block rises into place as it comes into view (camdl.gov.kh's pattern), those in view on load one after another.
// Only with motion allowed and IntersectionObserver present; otherwise nothing is ever hidden.
function useRise(root) {
  useEffect(() => {
    const el = root.current;
    if (!el || !('IntersectionObserver' in window) || !window.matchMedia('(prefers-reduced-motion: no-preference)').matches) return undefined;
    const io = new IntersectionObserver((es) => es.forEach((en) => { if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); } }),
      { threshold: 0.12 });
    [...el.querySelectorAll('.home-rise')].forEach((b, k) => { b.style.setProperty('--rise-delay', `${Math.min(k, 3) * 100}ms`); b.classList.add('pre'); io.observe(b); });
    return () => io.disconnect();
  }, []);
}

const Arrow = () => html`<svg class="home-arrow" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5l7 7-7 7" /></svg>`;

export function Home() {
  const [rx, setRx] = useState(EXAMPLE_REACTION);
  const start = (e) => { e.preventDefault(); openChannelsSetup(rx.trim()); };
  const root = useRef(null);
  useRise(root);
  return html`<div class="home-wrap"><div class="home" ref=${root}>
    <header class="home-top">
      <${NetworkRender} />
      <${NetworkKey} />
      <h1>Minimum Energy Path Dynamics</h1>
    </header>

    <section class="home-feature home-rise" aria-labelledby="home-ch">
      <a class="home-shot" href="#/channels" onClick=${(e) => { e.preventDefault(); openTool('channels'); }}>
        <img src="/static/img/home-channels.webp" alt="Reaction channels on the Claisen rearrangement: the reactant's and product's conformers below, and the two channels found between them above at their energies, the lowest (32.8 kcal/mol) drawn bold with its chair transition state, its second TS conformer (37.7) above it" />
      </a>
      <div class="home-feature-text">
        <span class="home-label">${RailIcon.channels} Reaction channels</span>
        <h2 id="home-ch">Find alternate and competing transition states</h2>
        <p>Both ends' conformers and atom mappings, a path search for each pair you choose, every transition state checked by an IRC.</p>
        <form class="home-row" onSubmit=${start}>
          <input class="mono" spellcheck="false" aria-label="Reaction SMILES" placeholder="reactants>>products (SMILES)"
            value=${rx} onInput=${(e) => setRx(e.target.value)} />
          <button class="btn primary home-go" type="submit" disabled=${!rx.trim()}>Start<${Arrow} /></button>
        </form>
        <p class="home-cap small muted">Pictured: ${PICTURED}.</p>
        <div class="home-fr"><${FurtherReading} topic="channels" /></div>
      </div>
    </section>

    <ul class="home-tools">
      <li class="home-tool home-rise">
        <a class="home-shot" href="#/nanoreactor" onClick=${(e) => { e.preventDefault(); openTool('nanoreactor'); }}>
          <img src="/static/img/home-nanoreactor.webp" alt="A nanoreactor steered by hand: acetaldehyde, water, hydroxide and O₂ at about 2000 K inside its spherical wall, 2 ps in" />
        </a>
        <span class="home-label">${RailIcon.nanoreactor} Nanoreactor</span>
        <h3>What a mixture does when it is heated and squeezed</h3>
        <div class="home-tool-foot"><a class="home-open" href="#/nanoreactor" onClick=${(e) => { e.preventDefault(); openTool('nanoreactor'); }}>Open<${Arrow} /></a>
          <${FurtherReading} topic="nanoreactor" /></div>
      </li>
      <li class="home-tool exp home-rise">
        <a class="home-shot" href="#/networks" onClick=${(e) => { e.preventDefault(); openTool('networks'); }}>
          <img src="/static/img/landing-scale-network.webp" alt="The network view of glycine's finished run, from glycine on the left to what forms on the right" />
        </a>
        <span class="home-label">${RailIcon.networks} Reaction networks <em class="exp-tag">Experimental</em></span>
        <h3>Unbiased prediction of reaction products</h3>
        <div class="home-tool-foot"><a class="home-open" href="#/networks" onClick=${(e) => { e.preventDefault(); openTool('networks'); }}>Open<${Arrow} /></a>
          <${FurtherReading} topic="networks" /></div>
      </li>
    </ul>
  </div></div>`;
}
