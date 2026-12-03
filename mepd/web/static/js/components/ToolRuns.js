// A tool's own runs, newest first, on its first screen: one click back into any of them. (Reaction channels
// lists its setups on its first step instead.) The Nanoreactor's list also holds reactors being steered by hand.
import { html } from '../lib.js';
import { openJob, openReactorList, set, useStore } from '../store.js';
import { jobTool } from '../tools.js';
import { JobPill, fmtAgo } from '../util.js';

export function ToolRuns({ tool, max = 6, title = 'Your runs' }) {
  const jobs = useStore((s) => s.jobs);
  const sandboxes = useStore((s) => (tool === 'nanoreactor' ? s.sandboxes || [] : []));
  const mine = Object.values(jobs).filter((j) => jobTool(j) === tool).sort((a, b) => (b.created || 0) - (a.created || 0));
  if (!mine.length && !sandboxes.length) return null;
  return html`<section class="tool-runs" aria-label=${title}>
    <h3 class="tool-runs-h">${title}</h3>
    <ul>
      ${sandboxes.map((sb) => html`<li><button class="tool-run" onClick=${() => set({ view: { tab: 'sandbox', jobId: null, sandbox: sb } })}
        title="Back to the reactor you are steering">
        <span class="tool-run-t">Steer by hand: ${sb.names || 'reactor'}</span><span class="pill running">running</span></button></li>`)}
      ${mine.slice(0, max).map((j) => html`<li><button class="tool-run" onClick=${() => openJob(j.id)} title=${j.title}>
        <span class="tool-run-t">${j.title}</span><${JobPill} j=${j} /><span class="tool-run-ago small muted">${fmtAgo(j.created)}</span></button></li>`)}
    </ul>
    ${tool === 'nanoreactor' && mine.length > 1 && html`<button class="btn-link small" onClick=${openReactorList}>All their reactions in one list ›</button>`}
    ${mine.length > max && html`<p class="small muted">and ${mine.length - max} earlier</p>`}
  </section>`;
}
