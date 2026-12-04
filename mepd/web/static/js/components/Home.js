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

// Beside the title, a real reaction network: the glycine showcase's finished run (1000 K, 1 min simulated) as mepd's
// network view lays it out (static/home-network.json: 393 species, the thread to each from the species it was found
// from, the route to methylamine + CO2; Jan, 2026-12-04: "we have enough reaction network data ... like the glycine
// network"). On load it grows in the order its species were found, then the route draws in; after that a pulse now
// and then runs out along a thread to the species found from it. Hidden from screen readers; the finished network,
// still, under reduced motion; paused off screen and in background tabs. Colours from the theme's tokens.
function GlycineNetwork() {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current;
    const g = cv?.getContext('2d');
    if (!g) return undefined;
    const still = !window.matchMedia('(prefers-reduced-motion: no-preference)').matches;
    let net = null, W = 0, H = 0, col = {}, raf = 0, t0 = 0, onScreen = true, alive = true;
    let pulse = null, nextPulse = 0, seed = 7;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
    const GROW = 3200, ROUTE = 900;
    const colors = () => {
      const s = getComputedStyle(document.documentElement), v = (k, fb) => s.getPropertyValue(k).trim() || fb;
      col = { line: v('--border-strong', '#c9d1d8'), dot: v('--muted', '#5e6d78'), panel: v('--panel', '#fcfcfa'), head: v('--heading', '#17324a'),
        ok: v('--ok', '#496e5c'), hot: v('--accent', '#3868b8') };
    };
    const size = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
      W = r.width; H = r.height; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const S = () => Math.min(W / (2 * net.extent[0]), H / (2 * net.extent[1])) * 0.96;   // the network's own aspect, filling the box
    const X = (n) => [W / 2 + n[0] * S(), H / 2 + n[1] * S()];
    const dark = () => (document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
    const ease = (x) => 1 - (1 - Math.min(1, Math.max(0, x))) ** 3;
    const draw = (t) => {
      const N = net.nodes, s = S();
      g.clearRect(0, 0, W, H);
      const a = (i) => (still ? 1 : ease((t - net.at[i]) / 400));
      g.lineWidth = 0.7; g.strokeStyle = col.line;
      for (const [i, j] of net.edges) {
        const k = a(j); if (k <= 0) continue;
        const [x1, y1] = X(N[i]), [x2, y2] = X(N[j]);
        g.globalAlpha = 0.5 * k; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 + (x2 - x1) * k, y1 + (y2 - y1) * k); g.stroke();
      }
      N.forEach((n, i) => {
        const k = a(i); if (k <= 0) return;
        const [x, y] = X(n), glow = net.glow[i];
        if (n[2] === 0) {
          g.globalAlpha = (0.5 + 0.5 * glow) * k; g.lineWidth = 0.9;
          g.beginPath(); g.arc(x, y, 2.1 + 1.6 * glow, 0, 2 * Math.PI);
          if (glow > 0.05) { g.fillStyle = col.hot; g.fill(); } else { g.strokeStyle = col.dot; g.stroke(); }
        } else {
          const w = n[3] * s, h = n[4] * s, main = i === net.glycine, prod = i === net.product;
          g.globalAlpha = k; g.fillStyle = col.panel; g.strokeStyle = main ? col.head : prod && net.routeK >= 1 ? col.ok : col.line;
          g.lineWidth = main || prod ? 1.4 : 0.8;
          g.beginPath(); g.roundRect ? g.roundRect(x - w / 2, y - h / 2, w, h, 2) : g.rect(x - w / 2, y - h / 2, w, h); g.fill(); g.stroke();
          const im = net.img[i];   // the species' own structure drawing (mepd's depiction), as its card shows it
          if (im?.complete && im.naturalWidth) {
            g.save(); if (dark() && 'filter' in g) g.filter = 'invert(0.88) hue-rotate(180deg)';
            g.globalAlpha = k * 0.9; g.drawImage(im, x - w * 0.46, y - h * 0.46, w * 0.92, h * 0.92); g.restore();
          }
        }
      });
      // the route to the main product, drawn in once the network has grown
      net.routeK = still ? 1 : ease((t - GROW) / ROUTE);
      if (net.routeK > 0) {
        g.globalAlpha = 0.95; g.strokeStyle = col.ok; g.lineWidth = 2;
        net.route.forEach(([i, j], r) => {
          const k = Math.min(1, Math.max(0, net.routeK * 2 - r)); if (k <= 0) return;
          const [x1, y1] = X(N[i]), [x2, y2] = X(N[j]);
          const mx = (x1 + x2) / 2 + (y2 - y1) * 0.18, my = (y1 + y2) / 2 - (x2 - x1) * 0.18;
          g.beginPath(); g.moveTo(x1, y1);
          for (let q = 1; q <= 24 * k; q += 1) { const u = q / 24; g.lineTo((1 - u) ** 2 * x1 + 2 * u * (1 - u) * mx + u * u * x2, (1 - u) ** 2 * y1 + 2 * u * (1 - u) * my + u * u * y2); }
          g.stroke();
        });
      }
      if (pulse) {
        const [i, j] = net.edges[pulse.e], [x1, y1] = X(N[i]), [x2, y2] = X(N[j]), f = ease(pulse.t);
        g.globalAlpha = 0.9; g.fillStyle = col.hot; g.beginPath(); g.arc(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f, 2.4, 0, 2 * Math.PI); g.fill();
      }
      g.globalAlpha = 1;
    };
    let last = 0;
    const step = (now) => {
      if (!t0) t0 = now;
      const dt = Math.min(64, last ? now - last : 16); last = now;
      const t = now - t0;
      for (let i = 0; i < net.glow.length; i += 1) if (net.glow[i] > 0) net.glow[i] = Math.max(0, net.glow[i] - dt / 1400);
      if (t > GROW + ROUTE) {
        nextPulse -= dt;
        if (!pulse && nextPulse <= 0) pulse = { e: Math.floor(rnd() * net.edges.length), t: 0 };
        if (pulse) { pulse.t += dt / 1300; if (pulse.t >= 1) { net.glow[net.edges[pulse.e][1]] = 1; pulse = null; nextPulse = 1400 + rnd() * 2000; } }
      }
      draw(t);
      raf = onScreen && !document.hidden ? requestAnimationFrame(step) : 0;
    };
    const go = () => { if (net && !still && !raf && onScreen && !document.hidden) { last = 0; raf = requestAnimationFrame(step); } };
    const ro = new ResizeObserver(() => { size(); if (net) draw(still ? 0 : (last ? last - t0 : 0)); });
    const io = new IntersectionObserver(([en]) => { onScreen = en.isIntersecting; go(); });
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const retheme = () => { colors(); if (net && (still || !raf)) draw(GROW + ROUTE); };
    const mo = new MutationObserver(retheme);
    fetch('/static/home-network.json').then((r) => (r.ok ? r.json() : null)).then((d) => {
      if (!alive || !d) return;
      // each species appears when the first thread to it does (the threads are in the order they were found)
      const at = d.nodes.map(() => Infinity);
      at[d.glycine] = 0;
      d.edges.forEach(([, j], k) => { if (at[j] === Infinity) at[j] = 250 + (k / d.edges.length) * (GROW - 650); });
      d.nodes.forEach((_, i) => { if (at[i] === Infinity) at[i] = GROW - 400; });
      const img = d.nodes.map((n) => { if (!n[5]) return null; const im = new Image(); im.onload = () => { if (still || !raf) draw(GROW + ROUTE); }; im.src = n[5]; return im; });
      net = { ...d, at, img, glow: new Float32Array(d.nodes.length), routeK: 0 };
      colors(); size(); draw(still ? GROW + ROUTE : 0);
      ro.observe(cv); io.observe(cv);
      mq.addEventListener('change', retheme);
      mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      document.addEventListener('visibilitychange', go);
      go();
    }).catch(() => {});
    return () => { alive = false; cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); mo.disconnect(); mq.removeEventListener('change', retheme);
      document.removeEventListener('visibilitychange', go); };
  }, []);
  return html`<canvas class="home-net" ref=${ref} aria-hidden="true"></canvas>`;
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
  return html`<div class="home" ref=${root}>
    <header class="home-top">
      <h1>Minimum Energy Path Dynamics</h1>
      <${GlycineNetwork} />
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
  </div>`;
}
