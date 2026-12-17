import { html, render, useEffect } from './lib.js';
import { connect, deleteSelection } from './api.js';
import { clearSelection, set, state, upLevel, useStore } from './store.js';
import { Graph } from './components/Graph.js';
import { NetworkMap } from './components/NetworkMap.js';
import { Inspector } from './components/Inspector.js';
import { JobView } from './components/JobView.js';
import { JobsView } from './components/Jobs.js';
import { Library } from './components/Library.js';
import { Modals } from './components/Modals.js';
import { DesignView } from './components/Design.js';
import { AnalyzeView } from './components/Analyze.js';
import { SandboxView } from './components/Sandbox.js';
import { ReactorSetup } from './components/ReactorSetup.js';
import { ChannelsSetup } from './components/ChannelsSetup.js';
import { Home } from './components/Home.js';
import { NetworksTool } from './components/NetworksTool.js';
import { DrawTool } from './components/DrawTool.js';
import { Reactivity } from './components/Reactivity.js';
import { Rail } from './components/Rail.js';
import { toolOf } from './tools.js';
import { ReactionFocus } from './components/ReactionPlayer.js';
import { LiveNetworkView } from './components/LiveNetwork.js';
import { ActivityBar, CanvasHeader, Drawer, ModeBar, TopBar, useSandboxes } from './components/Shell.js';
import { announceUnlocks, markQuest, mapOf, useMap } from './quests.js';

function Toasts() {
  const toasts = useStore((s) => s.toasts);
  return html`<div class="toasts" aria-live="polite">
    ${toasts.map((t) => html`<div class=${`toast ${t.kind}`} onClick=${() => set({ toasts: state.toasts.filter((x) => x.id !== t.id) })}>
      ${t.message}${t.action && html` <button class="toast-action" onClick=${(e) => { e.stopPropagation(); t.action.run(); set({ toasts: state.toasts.filter((x) => x.id !== t.id) }); }}>${t.action.label}</button>`}</div>`)}
  </div>`;
}

// Which panes each page has: the browser belongs to the workspace pages;
// Home and the two modes (Design, the reactor) use the whole width.
const WITH_BROWSER = new Set(['graph', 'analyze', 'jobs', 'job', 'reaction']);

function App() {
  const view = useStore((s) => s.view);
  const loaded = useStore((s) => s.loaded);
  const howToHidden = useStore((s) => s.howToHidden);
  const exploreView = useStore((s) => s.exploreView);
  const theme = useStore((s) => s.theme);
  const jobs = useStore((s) => s.jobs);
  const analyze = useStore((s) => s.analyze);
  useStore((s) => s.selection);
  useSandboxes();
  // Which tool this page belongs to (tools.js): the workbench keeps its whole frame; a tool's pages are the page alone.
  const tool = toolOf(view, jobs, analyze);
  const bench = tool === 'workbench';
  // The map: announce what just opened; visiting Explore completes its quest.
  const map = useMap();
  const mapKey = `${[...map.done].join()}|${[...map.open].join()}`;
  useEffect(() => { if (loaded && bench) announceUnlocks(); }, [loaded, mapKey, bench]);
  // A new page starts at its top (on a phone the whole layout scrolls, and kept the last page's place).
  useEffect(() => { const el = document.querySelector('.layout'); if (el) el.scrollTop = 0; }, [view.tab, view.jobId]);
  useEffect(() => {
    if (!loaded) return;
    if (view.tab === 'graph' && mapOf().open.has('network')) markQuest('network');
  }, [loaded, view.tab, mapKey]);
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'auto') delete root.dataset.theme; else root.dataset.theme = theme;
    // The graph draws with the CSS colours: redraw it in the new palette.
    requestAnimationFrame(() => window.dispatchEvent(new CustomEvent('mepd:graph', { detail: 'restyle' })));
  }, [theme]);

  useEffect(() => {
    const onKey = (e) => {
      const tag = e.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || state.modal || e.defaultPrevented) return;
      if (e.key === 'Escape') {
        // Up one level: the selection first, then a drawer, then the page (modes leave by their own button).
        // (a reaction page selects its own edge: Esc leaves it at once)
        if (state.view.tab === 'reaction') { clearSelection(); upLevel(); return; }
        if (state.connectMode || state.selection.structures.length || state.selection.edges.length) {
          set({ connectMode: false });
          clearSelection();
        } else if (state.view.drawer || !['design', 'sandbox', 'react', 'draw', 'reactor-setup', 'channels-setup', 'networks', 'welcome'].includes(state.view.tab)) upLevel();
      }
      if (e.key === 'c' && state.view.tab === 'graph') set({ connectMode: !state.connectMode });
      if ((e.key === 'Delete' || e.key === 'Backspace') && state.view.tab === 'graph') { e.preventDefault(); deleteSelection(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  if (!loaded) return html`<div class="boot">Connecting to mepd…</div>`;
  const demo = state.demo;
  const nothingSelected = !state.selection.structures.length && !state.selection.edges.length;
  const browser = bench && WITH_BROWSER.has(view.tab);
  const showInspector = (view.tab === 'graph' && !(nothingSelected && howToHidden)) || view.tab === 'reaction';
  return html`<div class=${`site tool-${tool}`}>
    <${Rail} />
    <div class="site-main">
    ${bench && html`<${TopBar} />`}
    ${bench && demo && html`<div class="demo-banner small" title=${demo.limit_compute ? `Limits: ${demo.max_atoms} atoms per structure, ${demo.max_active_jobs} calculations at a time, ${Math.round(demo.job_timeout_s / 60)} min per calculation${demo.op_timeout_s?.vri ? ` (VRI searches ${Math.round(demo.op_timeout_s.vri / 60)} min)` : ''}. The built-in profiles are fixed; Settings › Save as… makes your own.` : 'The built-in profiles are fixed; Settings › Save as… makes your own.'}>${demo.limit_compute ? `Demo · your private workspace · up to ${demo.max_atoms} atoms, ${demo.max_active_jobs} calculations at a time` : 'Demo · your private workspace'}</div>`}
    <div class="wb-body">
      <main class=${`layout tab-${view.tab} ${browser ? '' : 'no-browser'} ${showInspector ? '' : 'no-inspector'}`}>
        ${browser && html`<${Library} />`}
        <section class="center">
          <${ModeBar} />
          ${bench && html`<${CanvasHeader} />`}
          <div class="center-view" hidden=${view.tab !== 'graph'}>
            ${exploreView === 'map' && html`<${NetworkMap} />`}<${Graph} hidden=${exploreView === 'map'} /></div>
          ${view.tab === 'jobs' && html`<${JobsView} />`}
          ${view.tab === 'job' && html`<${JobView} jobId=${view.jobId} />`}
          ${view.tab === 'reaction' && html`<${ReactionFocus} edgeId=${view.edgeId} />`}
          ${view.tab === 'network' && html`<${LiveNetworkView} key=${view.jobId || view.example} jobId=${view.jobId} example=${view.example} />`}
          ${view.tab === 'design' && html`<${DesignView} />`}
          ${view.tab === 'analyze' && html`<${AnalyzeView} />`}
          ${view.tab === 'sandbox' && (view.sandbox?.symbols ? html`<${SandboxView} />` : html`<p class="boot">Finding the reactor…</p>`)}
          ${view.tab === 'welcome' && html`<${Home} />`}
          ${view.tab === 'draw' && html`<${DrawTool} />`}
          ${view.tab === 'react' && html`<${Reactivity} />`}
          ${view.tab === 'networks' && html`<${NetworksTool} />`}
          ${view.tab === 'reactor-setup' && html`<${ReactorSetup} />`}
          ${view.tab === 'channels-setup' && html`<${ChannelsSetup} />`}
        </section>
        ${showInspector && html`<${Inspector} />`}
      </main>
      <${Drawer} />
    </div>
    ${bench && html`<${ActivityBar} />`}
    </div>
    </div>
    <${Modals} />
    <${Toasts} />`;
}

// The app never runs inside a frame of itself (a link in the manual, shown in the Learn drawer, once
// opened mepd inside mepd, again and again): a framed copy takes over its tab instead.
let framed = false;
try { framed = window.top !== window.self && window.top.location.origin === location.origin; } catch { framed = false; }
if (framed) {
  window.top.location.replace(location.href);
} else {
  connect();
  render(html`<${App} />`, document.getElementById('app'));
}
