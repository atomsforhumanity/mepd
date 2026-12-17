// The rail down the left of every page: Home, the tools, and the workbench (tools.js says which page belongs
// to which). Each tool keeps its place: leaving it and coming back returns to the page last shown there; a
// click on the tool you are in goes to its first screen. A dot marks a tool with something running.
import { html, useEffect } from '../lib.js';
import { formatHash, set, state, useStore } from '../store.js';
import { jobTool, toolOf, toolStart } from '../tools.js';
import { setEverything } from '../quests.js';
import { cls } from '../util.js';

export const RailIcon = {
  home: html`<svg viewBox="0 0 32 32" aria-hidden="true"><polygon points="16,3 27,9.5 27,22.5 16,29 5,22.5 5,9.5" fill="none" stroke="currentColor" stroke-width="2.6"/><circle cx="16" cy="16" r="3.2" fill="currentColor"/></svg>`,
  // a molecule on its way over a barrier
  react: html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.5 18.5c4 0 4.5-11 9.5-11s5.5 11 9.5 11"/><circle cx="12" cy="7.5" r="2.2" fill="currentColor" stroke="none"/></svg>`,
  // a pencil on a ring
  draw: html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15.5 4.5l4 4L9 19H5v-4z"/><path d="M13 7l4 4"/></svg>`,
  // two routes over different barriers between the same two wells
  channels: html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2.5 18.5h3c2.6 0 3.4-12 6.5-12s3.9 12 6.5 12h3"/><path d="M5.5 18.5c2.4 0 3.8-6 6.5-6s4.1 6 6.5 6" stroke-dasharray="2.2 2.2"/></svg>`,
  // molecules in a box
  nanoreactor: html`<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9.2"/><circle cx="9" cy="9.5" r="1.6" fill="currentColor" stroke="none"/><circle cx="15.2" cy="10.8" r="1.6" fill="currentColor" stroke="none"/><circle cx="11" cy="15.6" r="1.6" fill="currentColor" stroke="none"/><path d="M10.3 10.3l3.4.9"/></svg>`,
  networks: html`<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="12" r="2.3"/><circle cx="13" cy="5.5" r="2.3"/><circle cx="13" cy="18.5" r="2.3"/><circle cx="20" cy="12" r="2.3"/><path d="M7 10.6l4.1-3.6M7 13.4l4.1 3.6M15 6.9l3.2 3.4M15 17.1l3.2-3.4"/></svg>`,
  workbench: html`<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="3.5" width="7" height="7" rx="1"/><rect x="13.5" y="3.5" width="7" height="7" rx="1"/><rect x="3.5" y="13.5" width="7" height="7" rx="1"/><rect x="13.5" y="13.5" width="7" height="7" rx="1"/></svg>`,
  manual: html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5c2.6-1.2 5.3-1.2 8 .5 2.7-1.7 5.4-1.7 8-.5V19c-2.6-1.2-5.3-1.2-8 .5-2.7-1.7-5.4-1.7-8-.5z"/><path d="M12 6v13.5"/></svg>`,
};

export const TOOLS = [
  // the three steps in one window (Reactivity.js)
  { key: 'react', name: 'Reactivity', short: 'React' },
  // mepd's own editor; ReShiki's (Ameyanagi and contributors) is a button there, credited where it is shown.
  { key: 'draw', name: 'Draw', short: 'Draw' },
  { key: 'channels', name: 'Reaction channels', short: 'Channels' },
  { key: 'nanoreactor', name: 'Nanoreactor', short: 'Nanoreactor' },
  { key: 'networks', name: 'Reaction networks', short: 'Networks', experimental: true },
];

// The page last shown in each tool, this visit (not kept across reloads: the address is).
const lastView = {};

export function openTool(key) {
  const here = toolOf(state.view, state.jobs, state.analyze);
  if (key === 'workbench') setEverything(true);   // the all-in-one app, every tool unlocked (as "Open the workbench" did)
  const v = key !== here && lastView[key] ? lastView[key] : toolStart(key);
  if (v.tab === 'analyze' && v.analyze) set({ analyze: v.analyze, view: v.view });
  else set({ view: v });
}

function useBusy() {
  return useStore((s) => {
    const n = { react: 0, draw: 0, channels: 0, nanoreactor: (s.sandboxes || []).length, networks: 0, workbench: 0 };
    for (const j of Object.values(s.jobs)) {
      if (j.status !== 'running' && j.status !== 'queued') continue;
      n[jobTool(j) || 'workbench'] += 1;
    }
    return n;
  });
}

export function Rail() {
  const view = useStore((s) => s.view);
  const jobs = useStore((s) => s.jobs);
  const analyze = useStore((s) => s.analyze);
  const demo = useStore((s) => s.demo);
  const auth = useStore((s) => s.auth);
  const busy = useBusy();
  const here = toolOf(view, jobs, analyze);
  useEffect(() => {
    if (here === 'home') return;
    lastView[here] = view.tab === 'analyze' ? { tab: 'analyze', analyze: { ...(analyze || {}) }, view: { ...view, drawer: null } } : { ...view, drawer: null };
  }, [here, formatHash(view)]);
  // On Reactivity, Draw opens its builder over the page instead of leaving it.
  const go = (key) => (e) => { e.preventDefault(); if (key === 'draw' && here === 'react') set({ reactBuild: true }); else openTool(key); };
  const href = (key) => formatHash(toolStart(key));
  const manualOn = view.drawer === 'learn';
  const item = (key, label, icon, extra = null, title = '', short = '') => html`<a class=${cls('rail-item', here === key && 'on', extra?.cls)}
    href=${href(key)} onClick=${go(key)} aria-current=${here === key ? 'page' : null} title=${title || label}>
    ${icon}<span class="rail-label">${label}</span>${short && html`<span class="rail-short">${short}</span>`}${extra?.tag}
    ${busy[key] > 0 && html`<i class="rail-busy" title=${`${busy[key]} running`}></i>`}</a>`;
  return html`<nav class="rail" aria-label="Tools">
    <a class=${cls('rail-brand', here === 'home' && 'on')} href="#/home" onClick=${go('home')} title="Home" aria-current=${here === 'home' ? 'page' : null}>
      ${RailIcon.home}<span>MEPD</span></a>
    <div class="rail-tools">
      ${TOOLS.map((t) => item(t.key, t.name, RailIcon[t.key],
        t.experimental ? { cls: 'exp', tag: html`<em class="rail-exp">Experimental</em>` }
          : t.tag ? { tag: html`<em class="rail-exp rail-by">${t.tag}</em>` } : null,
        t.experimental ? `${t.name}: experimental, still being developed`
          : t.tag ? `${t.name}: ${t.tag}, the drawing editor by Ameyanagi and contributors` : t.name, t.short))}
    </div>
    <div class="rail-foot">
      ${item('workbench', 'Workbench', RailIcon.workbench, null, 'Workbench: every calculation mepd can run, on one canvas (Explore, Design, all calculations)')}
      <button class=${cls('rail-item', manualOn && 'on')} title="The manual" aria-pressed=${manualOn}
        onClick=${() => set({ view: { ...state.view, drawer: manualOn ? null : 'learn' } })}>${RailIcon.manual}<span class="rail-label">Manual</span></button>
      ${demo && html`<span class="rail-demo" title=${demo.limit_compute
        ? `Public demo: your private workspace, up to ${demo.max_atoms} atoms, ${demo.max_active_jobs} calculations at a time`
        : 'Public demo: your private workspace'}>Demo</span>`}
      ${auth && html`<a class="rail-out" href="/logout"
        title=${demo ? `${demo.open ? 'Delete' : 'Log out and delete'} your demo workspace (asks first)` : 'Log this device out'}>
        ${demo?.open ? 'Delete workspace' : 'Log out'}</a>`}
    </div>
  </nav>`;
}
