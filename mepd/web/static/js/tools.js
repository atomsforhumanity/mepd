// The site's tools (Jan, 2026-12-03: "break it apart into separate websites or tools that target a specific
// thing"): which tool a page belongs to, and where each tool starts. Pure functions of the view and the jobs,
// so the store, the rail and the toasts all agree. Pages that belong to no tool are the workbench (Explore,
// Design, the calculations list and everything else the all-in-one app had).

export const TOOL_KEYS = ['channels', 'nanoreactor', 'networks'];

// The tool a calculation belongs to: the one that starts such runs. Null: a workbench calculation.
export function jobTool(job) {
  if (!job) return null;
  if (job.params?.guide || job.op === 'channels') return 'channels';
  if (job.op === 'nanoreactor') return 'nanoreactor';
  if (['graph-enumeration', 'network-mixture'].includes(job.op)) return 'networks';
  return null;
}

// 'home', a tool key ('draw' too: drawing comes before any of them, so it has no topic in TOOL_KEYS'
// further reading), or 'workbench'.
export function toolOf(view, jobs = {}, analyze = null) {
  switch (view?.tab) {
    case 'welcome': return 'home';
    case 'draw': return 'draw';
    case 'react': return 'react';
    case 'channels-setup': return 'channels';
    case 'reactor-setup': case 'sandbox': return 'nanoreactor';
    case 'networks': case 'network': return 'networks';
    case 'job': return jobTool(jobs[view.jobId]) || 'workbench';
    case 'analyze': return analyze?.list === 'nanoreactor' && analyze?.view !== 'kinetics' && analyze?.view !== 'landscape' ? 'nanoreactor' : 'workbench';
    default: return 'workbench';
  }
}

// Where a tool starts (its first screen).
export function toolStart(tool) {
  switch (tool) {
    case 'draw': return { tab: 'draw', jobId: null };
    case 'react': return { tab: 'react', jobId: null };
    case 'channels': return { tab: 'channels-setup', jobId: null, rx: '', job: null, cmp: null, chrun: null };
    case 'nanoreactor': return { tab: 'reactor-setup', jobId: null, mix: '' };
    case 'networks': return { tab: 'networks', jobId: null };
    case 'workbench': return { tab: 'graph', jobId: null };
    default: return { tab: 'welcome', jobId: null };
  }
}
