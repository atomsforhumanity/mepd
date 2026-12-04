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

// A slow reaction network behind the title (Jan, 2026-12-04, after camdl.gov.kh): species drift, and now and then
// a reaction runs along an edge and lights its product. Decorative: hidden from screen readers, drawn once and left
// still under reduced motion, paused while off screen or in a background tab. Colours from the theme's tokens.
function NetworkBackdrop() {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current;
    const g = cv?.getContext('2d');
    if (!g) return undefined;
    const still = !window.matchMedia('(prefers-reduced-motion: no-preference)').matches;
    let seed = 11;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
    const nodes = Array.from({ length: 38 }, () => ({ x: 0.3 + 0.7 * rnd(), y: rnd(), vx: (rnd() - 0.5) * 1.2e-5, vy: (rnd() - 0.5) * 1.2e-5,
      r: rnd() < 0.3 ? 3.4 : 2.2, glow: 0 }));
    const edges = [];
    nodes.forEach((a, i) => nodes.map((b, j) => [j, (a.x - b.x) ** 2 + ((a.y - b.y) * 0.35) ** 2]).filter(([j]) => j !== i)
      .sort((p, q) => p[1] - q[1]).slice(0, 3).forEach(([j]) => { if (!edges.some(([p, q]) => (p === j && q === i) || (p === i && q === j))) edges.push([i, j]); }));
    let W = 0, H = 0, col = {}, raf = 0, last = 0, onScreen = true, pulse = null, nextPulse = 900;
    const colors = () => {
      const s = getComputedStyle(document.documentElement);
      const v = (k, fb) => s.getPropertyValue(k).trim() || fb;
      col = { line: v('--border-strong', '#c9d1d8'), node: v('--accent', '#3868b8'), hot: v('--route', '#b5651d') };
    };
    const size = () => {
      const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
      W = r.width; H = r.height; cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const P = (n) => [n.x * W, 8 + n.y * (H - 16)];
    const draw = () => {
      g.clearRect(0, 0, W, H);
      g.lineWidth = 1; g.strokeStyle = col.line; g.globalAlpha = 0.7;
      g.beginPath();
      for (const [i, j] of edges) { const [x1, y1] = P(nodes[i]), [x2, y2] = P(nodes[j]); g.moveTo(x1, y1); g.lineTo(x2, y2); }
      g.stroke();
      for (const n of nodes) {
        const [x, y] = P(n);
        g.globalAlpha = 0.45 + 0.55 * n.glow; g.fillStyle = n.glow > 0.05 ? col.hot : col.node;
        g.beginPath(); g.arc(x, y, n.r + 2.5 * n.glow, 0, 2 * Math.PI); g.fill();
      }
      if (pulse) {
        const [a, b] = pulse.dir ? [nodes[pulse.e[1]], nodes[pulse.e[0]]] : [nodes[pulse.e[0]], nodes[pulse.e[1]]];
        const [x1, y1] = P(a), [x2, y2] = P(b), f = pulse.t;
        g.globalAlpha = 0.9; g.fillStyle = col.hot;
        g.beginPath(); g.arc(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f, 2.6, 0, 2 * Math.PI); g.fill();
      }
      g.globalAlpha = 1;
    };
    const step = (now) => {
      const dt = Math.min(64, last ? now - last : 16); last = now;
      for (const n of nodes) {
        n.x += n.vx * dt; n.y += n.vy * dt;
        if (n.x < 0.3 || n.x > 1) n.vx *= -1;
        if (n.y < 0 || n.y > 1) n.vy *= -1;
        n.glow = Math.max(0, n.glow - dt / 1400);
      }
      nextPulse -= dt;
      if (!pulse && nextPulse <= 0) { pulse = { e: edges[Math.floor(rnd() * edges.length)], dir: rnd() < 0.5, t: 0 }; }
      if (pulse) {
        pulse.t += dt / 1500;
        if (pulse.t >= 1) { nodes[pulse.dir ? pulse.e[0] : pulse.e[1]].glow = 1; pulse = null; nextPulse = 1800 + rnd() * 2200; }
      }
      draw();
      raf = onScreen && !document.hidden ? requestAnimationFrame(step) : 0;
    };
    const go = () => { if (!still && !raf && onScreen && !document.hidden) { last = 0; raf = requestAnimationFrame(step); } };
    colors(); size(); draw(); go();
    const ro = new ResizeObserver(() => { size(); draw(); });
    ro.observe(cv);
    const io = new IntersectionObserver(([en]) => { onScreen = en.isIntersecting; go(); });
    io.observe(cv);
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const retheme = () => { colors(); draw(); };
    mq.addEventListener('change', retheme);
    const mo = new MutationObserver(retheme);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    document.addEventListener('visibilitychange', go);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); mo.disconnect(); mq.removeEventListener('change', retheme);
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
      <${NetworkBackdrop} />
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
  </div>`;
}
