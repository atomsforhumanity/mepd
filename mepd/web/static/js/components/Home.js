// Home (#/home, the first screen; Jan, 2026-12-03): what MEPD does, shown by its tools' own pages on real runs,
// with the way into each. Reaction channels leads (the tool the channels paper describes); the Nanoreactor beside
// it; Reaction networks is experimental and looks it. Every picture is a screenshot of a real run in that tool
// (never staged); recipe in data/runs/tool-sites/shots.py.
import { html, useState } from '../lib.js';
import { openChannelsSetup } from '../store.js';
import { openTool, RailIcon } from './Rail.js';

const EXAMPLE_REACTION = 'C=CCOC=C>>C=CCCC=O';
// What the channels picture shows, in numbers (the guided run it was taken from: data/runs/channels-setup/devstop/ws6,
// run j_c74ba5ef, 9 paths searched).
const PICTURED = 'the oxy-Cope rearrangement with two waters; six routes to the product, the lowest over 49.7 kcal/mol through three intermediates';

const Arrow = () => html`<svg class="home-arrow" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5l7 7-7 7" /></svg>`;

export function Home() {
  const [rx, setRx] = useState(EXAMPLE_REACTION);
  const start = (e) => { e.preventDefault(); openChannelsSetup(rx.trim()); };
  return html`<div class="home">
    <header class="home-top">
      <h1>Minimum Energy Path Dynamics</h1>
      <p class="home-lede">Tools that find transition states, reaction paths and the products molecules form, from quantum chemistry.</p>
    </header>

    <section class="home-feature" aria-labelledby="home-ch">
      <a class="home-shot" href="#/channels" onClick=${(e) => { e.preventDefault(); openTool('channels'); }}>
        <img src="/static/img/home-channels.webp" alt="Reaction channels on the oxy-Cope rearrangement with two waters: the reactant's and product's conformers below, the six routes found between them above, the lowest drawn bold at its energies with its four transition states" />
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
      </div>
    </section>

    <ul class="home-tools">
      <li class="home-tool">
        <a class="home-shot" href="#/nanoreactor" onClick=${(e) => { e.preventDefault(); openTool('nanoreactor'); }}>
          <img src="/static/img/home-nanoreactor.webp" alt="A nanoreactor steered by hand: acetaldehyde, water, hydroxide and O₂ at about 2000 K inside its spherical wall, 2 ps in" />
        </a>
        <span class="home-label">${RailIcon.nanoreactor} Nanoreactor</span>
        <h3>What a mixture does when it is heated and squeezed</h3>
        <a class="home-open" href="#/nanoreactor" onClick=${(e) => { e.preventDefault(); openTool('nanoreactor'); }}>Open<${Arrow} /></a>
      </li>
      <li class="home-tool exp">
        <a class="home-shot" href="#/networks" onClick=${(e) => { e.preventDefault(); openTool('networks'); }}>
          <img src="/static/img/landing-scale-network.webp" alt="The network view of glycine's finished run, from glycine on the left to what forms on the right" />
        </a>
        <span class="home-label">${RailIcon.networks} Reaction networks <em class="exp-tag">Experimental</em></span>
        <h3>Unbiased prediction of reaction products</h3>
        <a class="home-open" href="#/networks" onClick=${(e) => { e.preventDefault(); openTool('networks'); }}>Open<${Arrow} /></a>
      </li>
    </ul>
  </div>`;
}
