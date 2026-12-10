// Reaction networks (#/networks): experimental (Jan, 2026-12-03: grayed out, "some sense of still being under
// development"). Still usable: watch a finished run, or grow one from a molecule (hot, so that something forms).
import { html, useState } from '../lib.js';
import { toast, useStore } from '../store.js';
import { GUIDED, PRESETS, grow, openExample, useExamples } from './Welcome.js';
import { ToolRuns } from './ToolRuns.js';
import { FurtherReading } from './FurtherReading.js';

const HERO = { slug: 'glycine-live', img: '/static/img/landing-scale-network.webp' };

export function NetworksTool() {
  const ex = useExamples().filter((x) => x.kind === 'replay');
  const hero = ex.find((x) => x.slug === HERO.slug);
  // From Draw: the scheme's starting molecules to grow from. Its drawn reactions are not given to the run (a network
  // expansion takes no pairs to search yet); mepd finds its own steps, which may or may not include them.
  const drawn = useStore((s) => s.drawSent);
  const [mol, setMol] = useState(drawn?.seed || 'glycine');
  const [busy, setBusy] = useState(false);
  const growIt = async (e) => {
    e.preventDefault();
    const typed = mol.trim();
    if (/[,;]/.test(typed)) { toast('A network grows from one molecule; a mixture goes in the Nanoreactor', 'error', 7000); return; }
    const p = PRESETS.find((x) => x.name.toLowerCase() === typed.toLowerCase() || x.key === typed.toLowerCase());
    setBusy(true);
    await (p ? grow(`${p.smiles} ${p.name.toLowerCase()}`, p.name.toLowerCase()) : grow(typed, typed));
    setBusy(false);
  };
  return html`<div class="tool-page nt">
    <header class="tool-head">
      <h1>Reaction networks</h1><span class="exp-tag">Experimental</span><span class="tool-head-end"><${FurtherReading} topic="networks" /></span>
    </header>
    <p class="nt-note">Still being developed: its settings and results may change, and a run takes from minutes to hours.</p>
    <div class="nt-grid">
      <figure class="nt-hero">
        <a class="nt-shot" href=${`#/network/example/${HERO.slug}`} onClick=${(e) => { e.preventDefault(); if (hero) openExample(hero); }}
          title="Watch this run grow, as it did"><img src=${HERO.img} alt="The network view of glycine's finished run, from glycine on the left to what forms on the right" /></a>
        <figcaption class="small muted">Glycine at 1000 K: 400 species and 1,556 reactions; CO₂ + methylamine is what forms.</figcaption>
      </figure>
      <div class="nt-side">
        <section>
          <h3 class="tool-runs-h">Watch a finished run</h3>
          <div class="nt-examples">${ex.map((x) => html`<button class="btn" onClick=${() => openExample(x)} title=${x.blurb || ''}>${x.title}</button>`)}</div>
        </section>
        <section>
          <h3 class="tool-runs-h">Grow one from a molecule</h3>
          <form class="nt-row" onSubmit=${growIt}>
            <input class="mono" spellcheck="false" aria-label="Molecule, name or SMILES" placeholder="molecule, name or SMILES"
              value=${mol} onInput=${(e) => setMol(e.target.value)} />
            <button class="btn primary" type="submit" disabled=${busy || !mol.trim()}
              title=${`Runs hot (${GUIDED.temperature} K, ${GUIDED.time_s / 60} min simulated) so that something forms; first reactions in about 2 minutes`}>Grow it ›</button>
          </form>
          ${drawn?.seed && html`<p class="small nt-drawn">From Draw: grows from ${drawn.seed}. Your ${drawn.reactions.length} drawn
            reaction${drawn.reactions.length === 1 ? '' : 's'} (${drawn.reactions.join('; ')}) ${drawn.reactions.length === 1 ? 'is' : 'are'} not
            added; mepd finds the steps itself.</p>`}
          <p class="small muted">${GUIDED.temperature} K, ${GUIDED.time_s / 60} min simulated. <a href="/manual/network-expansion" target="_blank" rel="noopener">How it works ›</a></p>
        </section>
        <${ToolRuns} tool="networks" />
      </div>
    </div>
  </div>`;
}
