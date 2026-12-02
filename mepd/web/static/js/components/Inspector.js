// Right panel: what is selected, what we know about it, what can be run on it.
import { html, useEffect, useState } from '../lib.js';
import { api, attempt, deleteSelection } from '../api.js';
import { clearSelection, openJob, openReaction, openReactorSetup, openTab, prefs, select, set, state, useStore } from '../store.js';
import { complexesGoingWith, complexNodes, complexOfStructure, conformerLabel, conformerRows, depictUrl, edgeStatus, fmtAgo, fmtKcal, isComplex, isSpecies, JobPill, jobHeadline, lastLine, levelBarrierText, levelStatus, PHONE_QUERY, reactionOfEdge, reactionsOfComplex, STATUS_LABEL } from '../util.js';

export { conformerLabel, conformerRows };
import { ActionPanel } from './Actions.js';
import { MethodPane, methodJobFor } from './Method.js';
import { QuestIcon } from '../icons.js';
import { useMap } from '../quests.js';
import { Viewer3D } from './Viewer3D.js';
import { EdgeOrbitalsLauncher } from './OrbitalsPath.js';
import { LevelChip } from './Library.js';
import { ReactionCard, TsCell, noTsHint } from './Reactions.js';
import { openAnalyze } from './Analyze.js';
import { openAddMolecule } from './AddMolecule.js';
import { ProductPicker } from './NewReaction.js';
import { ComplexMethodForm } from './ComplexBuild.js';
import { DefineQmmm, QmmmStructure } from './QMMM.js';

function useXyz(sid, conformer = null, version = '') {
  const [xyz, setXyz] = useState(null);
  useEffect(() => {
    let live = true;
    setXyz(null);
    const q = conformer ? `?conformer=${encodeURIComponent(conformer)}` : '';
    if (sid) api.get(`/api/structures/${sid}/xyz${q}`).then((t) => live && setXyz(t)).catch(() => {});
    return () => { live = false; };
  }, [sid, conformer, version]);
  return xyz;
}

function Conformers({ rec, viewing, onView }) {
  const rows = conformerRows(rec);
  if (rows.length <= 1) return html`<p class="small muted">One conformer. Run <b>Conformers</b> (RDKit or CREST) to sample more.</p>`;
  const del = (cid) => attempt(() => api.del(`/api/structures/${rec.id}/conformers/${cid}`), 'Conformer removed');
  return html`
    <section class="conformers">
      <h3 class="section-title">Conformers (${rows.length})</h3>
      <p class="small muted">The lowest-energy one represents this molecule and is used unless an edge picks another. Click one to view it.</p>
      <ul class="conf-list">
        ${rows.map((r) => html`
          <li class=${`${viewing === r.id || (!viewing && r.rep) ? 'on' : ''}`} onClick=${() => onView(r.rep ? null : r.id)}
              title=${r.source}>
            <span class="conf-name">#${r.index + 1}${r.rep ? html` <span class="badge">lowest</span>` : ''}</span>
            <span class="conf-e mono">${r.dE != null ? `${r.dE >= 0 ? '+' : ''}${r.dE.toFixed(1)}` : '—'}</span>
            <span class="conf-src small muted">${r.source}${r.level && r.dE == null ? ` · ${r.level.label}` : ''}${r.validation?.is_minimum === false ? ' · not a minimum' : ''}</span>
            ${!r.rep && html`<button class="btn-icon small" title="Remove this conformer"
              onClick=${(e) => { e.stopPropagation(); del(r.id); }}>✕</button>`}
          </li>`)}
      </ul>
      <p class="small muted">ΔE in kcal/mol from the lowest, at ${rows.find((r) => r.rep)?.level?.label || 'the same level'}; — = no energy at that level.</p>
    </section>`;
}

function JobList({ jobs }) {
  useStore((s) => jobs.filter((j) => j.status === 'running').map((j) => s.progress[j.id]?.last_line));
  if (!jobs.length) return null;
  return html`
    <section>
      <h3 class="section-title">Calculations here</h3>
      <ul class="mini-jobs">
        ${jobs.map((j) => html`
          <li onClick=${() => openJob(j.id)} title=${j.command}>
            <${JobPill} j=${j} />
            <span class="mini-title">${j.title}</span>
            <span class="mini-sub">${jobHeadline(j) || lastLine(j) || fmtAgo(j.created)}</span>
          </li>`)}
      </ul>
    </section>`;
}

function Editable({ value, onSave, className = '', placeholder = '' }) {
  const [v, setV] = useState(value);
  useEffect(() => setV(value), [value]);
  return html`<input class=${`editable ${className}`} value=${v} placeholder=${placeholder} onInput=${(e) => setV(e.target.value)}
    onBlur=${() => v !== value && onSave(v)} onKeyDown=${(e) => e.key === 'Enter' && e.target.blur()} />`;
}

// A complex: several molecules together, as optimized for a reaction. One
// composition can have several geometries (one per reaction side).
function ComplexDetail({ rec }) {
  const workspace = useStore((s) => s.workspace);
  const cx = complexOfStructure(workspace, rec.id);
  const xyz = useXyz(rec.id, null, rec.conformer);
  const [labels, setLabels] = useState(false);
  if (!cx) return html`<p class="small muted">This complex does not record its molecules.</p>`;
  const geos = complexNodes(workspace)[cx.key]?.geometries || [rec.id];
  const count = cx.members.reduce((m, id) => ({ ...m, [id]: (m[id] || 0) + 1 }), {});
  const reactions = reactionsOfComplex(workspace, cx.members);
  // Where a geometry came from: the reaction it starts or ends, or built from species.
  const from = (sid) => {
    const r = Object.values(workspace.reactions || {}).find((x) => (x.complexes || []).includes(sid));
    return r ? `${r.label} (${r.complexes.indexOf(sid) ? 'products' : 'reactants'})`
      : workspace.structures[sid]?.origin?.label || 'built from species';
  };
  const built = !Object.values(workspace.reactions || {}).some((x) => (x.complexes || []).includes(rec.id));
  const name = (id) => workspace.structures[id]?.name || '?';
  return html`<section>
    <div class="rc-eq">${Object.entries(count).map(([id, n], i) => html`${i ? html`<span class="rc-op">+</span>` : ''}
      <button class="rc-tile" title=${`${name(id)}: select it`} onClick=${() => select({ structures: [id] })}>
        ${workspace.structures[id]?.smiles && html`<img src=${depictUrl(workspace.structures[id].smiles, 120, 90)} alt="" />`}
        <span class="rc-name">${n > 1 ? `${n} × ` : ''}${name(id)}</span></button>`)}</div>
    ${built && rec.status === 'optimizing' && html`<p class="small muted">Minimizing at the workspace level…</p>`}
    ${built && rec.status === 'opt_failed' && html`<p class="warn-box small">Minimization failed: ${rec.status_error || ''}</p>`}
    ${built && rec.intact === false && html`<div class="warn-box small">On minimization these molecules reacted or
      fell apart: no minimum of this complex was found, so Explore does not show it.
      <button class="btn-link danger small" onClick=${() => attempt(() => api.post('/api/delete', { structures: [rec.id] }), 'Complex removed').then(() => clearSelection())}>Remove it</button></div>`}
    <${Viewer3D} xyz=${xyz} labels=${labels} height=${240} labelBase=${1} orbitals=${rec} />
    <div class="viewer-tools">
      <label class="small"><input type="checkbox" checked=${labels} onChange=${(e) => setLabels(e.target.checked)} /> atom indices</label>
      <a class="small" href=${`/api/structures/${rec.id}/xyz`} download=${`complex-${rec.formula}.xyz`}>Download xyz</a>
    </div>
    ${geos.length > 1 && html`<label class="field"><span class="field-label">Geometry (${geos.length}; calculations run on the one shown)</span>
      <select value=${rec.id} onChange=${(e) => select({ structures: [e.target.value] })}>
        ${geos.map((g) => html`<option value=${g}>${from(g)}${workspace.structures[g]?.energy != null ? ` · ${workspace.structures[g].energy.toFixed(5)} Eh` : ''}</option>`)}
      </select></label>`}
    <dl class="props">
      <dt>Formula</dt><dd>${rec.formula} (${rec.natoms} atoms)</dd>
      <dt>Charge / spin</dt><dd>${rec.charge} / ${rec.multiplicity}</dd>
      <dt>Level</dt><dd><${LevelChip} rec=${rec} /></dd>
      ${rec.energy != null && html`<dt>Energy</dt><dd class="mono">${rec.energy.toFixed(6)} Eh</dd>`}
    </dl>
    <div class="row-actions">
      <button class="btn" onClick=${() => attempt(() => api.post('/api/design/load', { structure: rec.id, network: state.network || null }), 'Loaded into Design').then((d) => d && openTab('design'))}>Edit in Design</button>
    </div>
    <${ComplexSandbox} key=${rec.id} rec=${rec} />
    ${built && html`<button class="btn-link danger small" onClick=${() => attempt(() => api.post('/api/delete', { structures: [rec.id] }), 'Complex removed').then(() => clearSelection())}>Remove complex</button>`}
    <div class="section-title">Reactions (${reactions.length})</div>
    <ul class="sel-list">${reactions.map((r) => html`<li><a href="#" onClick=${(e) => { e.preventDefault(); if (r.edge) select({ edges: [r.edge] }); else openAnalyze({ reaction: r.id }); }}>${r.label}</a></li>`)}</ul>
  </section>`;
}

function StructureDetail({ rec }) {
  const [viewing, setViewing] = useState(null);   // a conformer other than the representative
  useEffect(() => setViewing(null), [rec.id]);
  const shown = viewing && (rec.conformers || []).some((c) => c.id === viewing) ? viewing : null;
  const xyz = useXyz(rec.id, shown, rec.conformer);
  const [labels, setLabels] = useState(false);
  const originJob = useStore((s) => (rec.origin?.job ? s.jobs[rec.origin.job] : null));
  const patch = (body) => attempt(() => api.patch(`/api/structures/${rec.id}`, body));
  const del = async () => {
    const cxs = complexesGoingWith(state.workspace, [rec.id]);
    const also = cxs.length ? ` Complexes containing it go too: ${cxs.slice(0, 3).map((c) => c.name).join('; ')}`
      + `${cxs.length > 3 ? ` and ${cxs.length - 3} more` : ''}.` : '';
    if (!confirm(`Delete ${rec.name} and its edges?${also} Job outputs are kept.`)) return;
    await attempt(() => api.del(`/api/structures/${rec.id}`), 'Deleted');
  };
  return html`
    <section>
      <${Editable} className="title-input" value=${rec.name} onSave=${(name) => patch({ name })} />
      <div class="id-line">
        <span class="id-chip mono" title=${`${rec.natoms} atoms`}>${rec.formula}</span>
        ${rec.charge ? html`<span class="id-chip">charge ${rec.charge > 0 ? '+' : ''}${rec.charge}</span>` : ''}
        ${rec.multiplicity > 1 ? html`<span class="id-chip">multiplicity ${rec.multiplicity}</span>` : ''}
        <${LevelChip} rec=${rec} />
        ${(rec.conformers || []).length > 1 ? html`<span class="id-chip">${rec.conformers.length} conformers</span>` : ''}
      </div>
      ${rec.qmmm
        ? html`<${QmmmStructure} rec=${rec} xyz=${xyz} labels=${labels} shownConformer=${shown} />`
        : html`<${Viewer3D} xyz=${xyz} labels=${labels} height=${210} labelBase=${1} orbitals=${rec} />`}
      <details class="id-details">
        <summary>Details</summary>
      ${rec.smiles && rec.smiles !== rec.name && html`<div class="smiles" title="Connectivity perceived from the geometry">${rec.smiles}</div>`}
      <div class="viewer-tools">
        <label class="small"><input type="checkbox" checked=${labels} onChange=${(e) => setLabels(e.target.checked)} /> atom indices</label>
        <a class="small" href=${`/api/structures/${rec.id}/xyz${shown ? `?conformer=${shown}` : ''}`} download=${`${rec.name}.xyz`}>Download xyz</a>
        ${shown && html`<span class="small muted">viewing conformer #${(rec.conformers || []).findIndex((c) => c.id === shown) + 1}</span>`}
      </div>
      ${!rec.qmmm && rec.role !== 'ts' && xyz && html`<div class="small"><${DefineQmmm} key=${rec.id} rec=${rec} xyz=${xyz} /></div>`}
      <${Conformers} rec=${rec} viewing=${shown} onView=${setViewing} />
      <dl class="props">
        <dt>Formula</dt><dd>${rec.formula} (${rec.natoms} atoms)</dd>
        <dt>Charge</dt><dd><input type="number" class="tiny" value=${rec.charge} onChange=${(e) => patch({ charge: +e.target.value })} /></dd>
        <dt>Multiplicity</dt><dd><input type="number" class="tiny" min="1" value=${rec.multiplicity} onChange=${(e) => patch({ multiplicity: +e.target.value })} /></dd>
        <dt>Level</dt><dd><${LevelChip} rec=${rec} />
          ${rec.level && html` <span class="small muted">${rec.level.profile ?? 'mepd defaults'}</span>`}
          ${levelStatus(rec).kind !== 'ok' && levelStatus(rec).kind !== 'busy' && html`
            <button class="btn-link small" style="margin-left: 6px" onClick=${() => attempt(() => api.post('/api/structures/reoptimize', { structures: [rec.id] }), 'Re-optimizing at the workspace level')}>re-optimize</button>`}
          ${rec.status_error && html`<div class="small warn-text">${rec.status_error}</div>`}
          ${rec.validation && rec.validation.is_minimum && html`<div class="small muted">Hessian: lowest frequency ${rec.validation.min_frequency?.toFixed(1)} cm⁻¹${rec.validation.rescued ? ' (after a rescue push off a saddle point)' : ''}</div>`}</dd>
        ${rec.energy != null && html`<dt>Energy</dt><dd class="mono">${rec.energy.toFixed(6)} Eh</dd>`}
        <dt>Source</dt><dd>${rec.origin?.kind === 'job'
          ? html`<a href="#" onClick=${(e) => { e.preventDefault(); openJob(rec.origin.job); }}>${rec.origin.label} · ${originJob?.title || 'job'}</a>`
          : rec.origin?.kind === 'smiles' ? html`SMILES <code>${rec.origin.input}</code>`
          : rec.origin?.kind === 'seed' ? rec.origin.label : 'XYZ'}</dd>
      </dl>
      <div class="row-actions">
        ${!isSpecies(rec) || rec.qmmm ? html`<button class="btn small" title="Open this structure (the conformer shown) in the Design tab to edit it"
          onClick=${() => attempt(() => api.post('/api/design/load', { structure: rec.id, conformer: shown, network: state.network || null }), 'Loaded into Design').then((d) => d && openTab('design'))}>Edit in Design</button>` : null}
        <button class="btn-link danger small" onClick=${del}>Delete structure</button>
      </div>
      </details>
    </section>`;
}

function PairDetail({ a, b }) {
  const existing = useStore((s) => Object.values(s.workspace.edges).find((e) =>
    (e.source === a.id && e.target === b.id) || (e.source === b.id && e.target === a.id)));
  const [which, setWhich] = useState(0);
  const xyz = useXyz(which === 0 ? a.id : b.id);
  const mismatch = a.natoms !== b.natoms;
  return html`
    <section>
      <div class="pair-head">
        <span class="pair-role">start</span><strong>${a.name}</strong>
        <button class="btn-icon" title="Swap start and end" onClick=${() => select({ structures: [b.id, a.id] })}>⇄</button>
        <span class="pair-role">end</span><strong>${b.name}</strong>
      </div>
      <div class="segmented wide">
        <button class=${which === 0 ? 'on' : ''} onClick=${() => setWhich(0)}>Start</button>
        <button class=${which === 1 ? 'on' : ''} onClick=${() => setWhich(1)}>End</button>
      </div>
      <${Viewer3D} xyz=${xyz} height=${220} orbitals=${which === 0 ? a : b} />
      ${mismatch && html`<p class="warn-box">Different atom counts (${a.natoms} vs ${b.natoms}): these cannot be reaction endpoints.</p>`}
      ${!mismatch && (existing
        ? html`<button class="btn" onClick=${() => select({ edges: [existing.id] })}>Open existing edge</button>`
        : html`<button class="btn" onClick=${() => attempt(() => api.post('/api/edges', { source: a.id, target: b.id }))
            .then((e) => e && select({ edges: [e.id] }))}>Connect as edge</button>`)}
    </section>`;
}

// A nanoreactor reaction: its equation, what it took (shuttles), and the
// subsystem its calculations run on.
function ReactionHead({ r, structures }) {
  const name = (id) => structures[id]?.name || '?';
  const side = (ids) => {
    const c = {};
    ids.forEach((id) => { c[id] = (c[id] || 0) + 1; });
    return Object.entries(c).map(([id, n]) => `${n > 1 ? `${n} ` : ''}${name(id)}`).join(' + ');
  };
  const shuttles = [...new Set(r.shuttles || [])].map(name);
  return html`<div class="rxn-head">
    <div class="rxn-eq">${side(r.reactants)} → ${side(r.products)}</div>
    <div class="small muted">
      ${r.delta_e_kcal != null && html`<span title="Sum over the products minus the reactants, each optimized alone">ΔE ${r.delta_e_kcal >= 0 ? '+' : ''}${fmtKcal(r.delta_e_kcal)} kcal/mol · </span>`}
      seen ${r.count || 0}×${r.reverse_count ? `, reverse ${r.reverse_count}×` : ''}
      ${shuttles.length ? html` · <span title="On both sides: takes part (e.g. relays a proton) and comes out unchanged">needs ${shuttles.join(', ')}</span>` : ''}
    </div>
    <div class="rx-ts"><${TsCell} r=${r} /></div>
  </div>`;
}

function EdgeDetail({ edge }) {
  const structures = useStore((s) => s.workspace.structures);
  const reaction = useStore((s) => reactionOfEdge(s.workspace, edge.id));
  const allJobs = useStore((s) => s.jobs);
  const a = structures[edge.source], b = structures[edge.target];
  const [which, setWhich] = useState(0);
  const picks = edge.conformers || {};
  const shownId = which === 0 ? edge.source : edge.target;
  const xyz = useXyz(shownId, picks[shownId] || null, structures[shownId]?.conformer);
  const st = edgeStatus(edge, allJobs);
  const jobs = Object.values(allJobs).filter((j) => j.targets.edges.includes(edge.id)).sort((x, y) => y.created - x.created);
  const patch = (body) => attempt(() => api.patch(`/api/edges/${edge.id}`, body));
  return html`
    <section>
      ${reaction ? html`<${ReactionHead} r=${reaction} structures=${structures} />` : html`<div class="pair-head">
        <span class="pair-role">start</span><strong>${a?.name}</strong>
        <button class="btn-icon" title="Reverse direction" onClick=${() => patch({ reverse: true })}>⇄</button>
        <span class="pair-role">end</span><strong>${b?.name}</strong>
      </div>
      <${Editable} value=${edge.label || ''} onSave=${(label) => patch({ label })} className="label-input" placeholder="Add a label…" />`}
      <div class="stat-row">
        <div class=${`stat ${st.barrierJob ? 'linked' : ''}`} onClick=${() => st.barrierJob && openJob(st.barrierJob, null, st.barrierEntry)}
          title=${(st.routeSteps ? `No single step joins these two structures: the highest step of a ${st.routeSteps}-step route through intermediates`
            : st.barrier == null && st.barrierUnverified != null ? `No transition state found so far: ${noTsHint(st.barrierUnverified)}` : 'Lowest barrier whose IRCs connect these two structures')
            + (st.barrierJob ? '. Click for its TS, IRC and follow-ups' : '')}>
          <span class="stat-v">${st.barrier != null ? fmtKcal(st.barrier) : st.barrierUnverified != null ? 'no TS' : '—'}</span>
          <span class="stat-l">${st.routeSteps ? `${st.routeSteps}-step route, highest ΔE‡${st.barrier == null ? ' (not verified)' : ''}`
            : st.barrier == null && st.barrierUnverified != null ? 'no transition state found' : 'best ΔE‡ (kcal/mol)'}</span></div>
        <div class="stat"><span class="stat-v">${st.count}</span><span class="stat-l">calculations</span></div>
      </div>
      ${st.levels?.length > 1 && html`<p class="small muted" title="Barriers at different levels of theory are not comparable: each level's own lowest">
        By level of theory: ${st.levels.map((l, i) => html`${i ? ' · ' : ''}${l.job
          ? html`<a href="#" title="Open the calculation behind this barrier" onClick=${(e) => { e.preventDefault(); openJob(l.job); }}>${levelBarrierText(l)}</a>`
          : levelBarrierText(l)}`)}</p>`}
      ${[a, b].some((r) => (r?.conformers || []).length > 1) && html`<div class="conf-picks">
        ${[['start', a], ['end', b]].map(([role, r]) => r && html`<label class="field">
          <span class="field-label">${role} conformer · ${r.name}</span>
          <select value=${picks[r.id] || ''} disabled=${(r.conformers || []).length <= 1}
            onChange=${(e) => patch({ conformers: { [r.id]: e.target.value || null } })}>
            <option value="">Lowest energy (default)</option>
            ${conformerRows(r).map((c) => html`<option value=${c.id}>${conformerLabel(c)}</option>`)}
          </select></label>`)}
        <p class="small muted">Calculations on this edge start from these conformers.</p>
      </div>`}
      ${st.warning && html`<p class="warn-box small">⚠ ${st.warning}</p>`}
      ${edge.origin?.kind === 'job' && html`<p class="small muted">From <a href="#" onClick=${(e) => { e.preventDefault(); openJob(edge.origin.job); }}>a job result</a>${edge.origin.headline ? ` · ${edge.origin.headline}` : ''}</p>`}
      <${EdgeOrbitalsLauncher} edge=${edge} />
      <div class="segmented wide">
        <button class=${which === 0 ? 'on' : ''} onClick=${() => setWhich(0)}>${reaction ? 'Reactants' : 'Start'}</button>
        <button class=${which === 1 ? 'on' : ''} onClick=${() => setWhich(1)}>${reaction ? 'Products' : 'End'}</button>
      </div>
      <${Viewer3D} xyz=${xyz} height=${200} orbitals=${structures[shownId]} />
      ${reaction && html`<p class="small muted">Only the molecules this reaction needs, optimized together; calculations here run on them.</p>`}
      <button class="btn-link danger small" onClick=${() => attempt(() => api.del(`/api/edges/${edge.id}`), reaction ? 'Reaction removed' : 'Edge removed')}>${reaction ? 'Remove reaction' : 'Remove edge'}</button>
    </section>
    <${JobList} jobs=${jobs} />`;
}

function usePhone() {
  const [phone, setPhone] = useState(() => window.matchMedia(PHONE_QUERY).matches);
  useEffect(() => {
    const mq = window.matchMedia(PHONE_QUERY);
    const on = () => setPhone(mq.matches);
    mq.addEventListener('change', on);
    return () => mq.removeEventListener('change', on);
  }, []);
  return phone;
}

// Species selected: so many of each, combined into one complex (a new
// complex node, minimized at the workspace level).
// A complex: a live MD from its geometry as it is (Sandbox.js).
// The demo offers it too, within DemoPolicy.sandbox (two at once, one per visitor).
function ComplexSandbox({ rec }) {
  const [temperature, setTemperature] = useState(800);
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    const out = await attempt(() => api.post('/api/sandbox', { structure: rec.id, temperature }));
    setBusy(false);
    if (out) set({ view: { tab: 'sandbox', jobId: null, sandbox: out } });
  };
  return html`<div class="row-actions small">
    <button class="btn" disabled=${busy || rec.natoms > 240} onClick=${start}
      title="Live GFN2-xTB dynamics from this geometry: drag atoms, scroll to squeeze the wall">${busy ? 'Starting…' : 'Interactive reactor'}</button>
    at <input type="number" class="tiny" min="0" max="3000" step="100" value=${temperature} onInput=${(e) => setTemperature(+e.target.value || 0)} /> K
    <a class="stage-help" href="/manual/settings#reactor" target="_blank" rel="noopener" title="The interactive reactor's MD settings (manual)">?</a>
  </div>`;
}

// Species selected: a live MD of them to steer by hand (Sandbox.js).
function SandboxLauncher({ sids, embedded = false, onClose = null }) {
  const structures = useStore((s) => s.workspace.structures);
  const [open, setOpenState] = useState(embedded);
  const setOpen = (v) => { if (!v && onClose) onClose(); setOpenState(v); };
  const [counts, setCounts] = useState({});
  const [temperature, setTemperature] = useState(800);
  const [busy, setBusy] = useState(false);
  const n = (id) => counts[id] ?? (sids.length === 1 ? 6 : 3);
  const atoms = sids.reduce((t, id) => t + n(id) * (structures[id]?.natoms || 0), 0);
  if (!open) return html`<a href="#" onClick=${(e) => { e.preventDefault(); setOpen(true); }}>Interactive reactor →</a>`;
  const start = async () => {
    setBusy(true);
    const out = await attempt(() => api.post('/api/sandbox', { counts: Object.fromEntries(sids.map((id) => [id, n(id)])), temperature }));
    setBusy(false);
    if (out) set({ view: { tab: 'sandbox', jobId: null, sandbox: out } });
  };
  return html`<div class="combine-cx">
    ${!embedded && html`<div class="small"><b>Interactive reactor</b>
      <button class="btn-link small" style="float: right" onClick=${() => setOpen(false)}>Cancel</button></div>`}
    ${sids.map((id) => html`<label class="combine-row small">
      <input type="number" class="tiny" min="0" max="20" value=${n(id)}
        onInput=${(e) => setCounts({ ...counts, [id]: Math.max(0, Math.min(20, +e.target.value || 0)) })} />
      × ${structures[id]?.name}</label>`)}
    <label class="combine-row small">Temperature <input type="number" class="tiny" min="0" max="3000" step="100" value=${temperature}
      onInput=${(e) => setTemperature(+e.target.value || 0)} /> K</label>
    <p class="small muted combine-help">Live GFN2-xTB dynamics you steer: drag atoms, scroll to squeeze the wall. ${atoms} atoms${atoms > 240 ? ' (240 at most: beyond, it would make under 2 MD steps a second)' : atoms >= 100 ? ' (more threads as the box grows; UMA on a free GPU)' : ''}.
      <a href="/manual/settings#reactor" target="_blank" rel="noopener" title="Time step, thermostat, wall, piston and the rest">Its MD settings ›</a></p>
    <div class="row-actions"><button class="btn primary" disabled=${busy || atoms === 0 || atoms > 240} onClick=${start}>${busy ? 'Starting…' : 'Start'}</button>
      ${sids.every((id) => structures[id]?.smiles) && html`<a href="#/reactor/new" class="small"
        title="The Nanoreactor setup with these molecules: spins, the box's spin, and an unattended run"
        onClick=${(e) => { e.preventDefault(); openReactorSetup(sids.map((id) => `${n(id)} ${structures[id].smiles}${SPIN_WORD[structures[id].multiplicity] ? ` ${SPIN_WORD[structures[id].multiplicity]}` : ''}`).join(', ')); }}>Nanoreactor setup ›</a>`}</div>
  </div>`;
}
const SPIN_WORD = { 2: 'doublet', 3: 'triplet', 4: 'quartet', 5: 'quintet' };

function CombineComplex({ sids, embedded = false, onClose = null }) {
  const structures = useStore((s) => s.workspace.structures);
  const [open, setOpenState] = useState(embedded);
  const setOpen = (v) => { if (!v && onClose) onClose(); setOpenState(v); };
  const [counts, setCounts] = useState({});
  const n = (id) => counts[id] ?? (sids.length === 1 ? 2 : 1);
  if (!open) {
    return html`<a href="#" onClick=${(e) => { e.preventDefault(); setOpen(true); }}>Combine into a complex →</a>`;
  }
  return html`<div class="combine-cx">
    ${!embedded && html`<div class="small"><b>Combine into a complex</b>
      <button class="btn-link small" style="float: right" onClick=${() => setOpen(false)}>Cancel</button></div>`}
    ${sids.map((id) => html`<label class="combine-row small">
      <input type="number" class="tiny" min="0" max="12" value=${n(id)}
        onInput=${(e) => setCounts({ ...counts, [id]: Math.max(0, Math.min(12, +e.target.value || 0)) })} />
      × ${structures[id]?.name}</label>`)}
    <${ComplexMethodForm} counts=${Object.fromEntries(sids.map((id) => [id, n(id)]))} onDone=${() => setOpen(false)} />
  </div>`;
}

// An edge's two ends as a reaction in Design (start: reactant, end: product).
const edgeToDesign = (eid) => ({ key: 'x-design-edge', scale: 'reaction', icon: 'product', name: 'Edit in Design',
  tip: 'Open both ends in Design as a reaction: the start as the reactant, the end as the product',
  act: () => attempt(() => api.post('/api/design/load-edge', { edge: eid }), 'Both ends loaded into Design').then((d) => d && openTab('design')) });

// Places to go from the selection (Design, its reactions): small buttons
// above the tools, apart from the calculations.
function NavLinks({ links }) {
  if (!links.length) return null;
  return html`<div class="nav-links">${links.map((l) => html`<button type="button" key=${l.key} class="nav-link" title=${l.tip} onClick=${l.act}>
    <${QuestIcon} id=${l.icon} size=${16} /><span>${l.name}</span></button>`)}</div>`;
}

// Design holds gas-phase molecules: an edge between QM/MM structures can't open there.
const designable = (eid) => { const ws = state.workspace, e = ws.edges[eid];
  return Boolean(e && !ws.structures[e.source]?.qmmm && !ws.structures[e.target]?.qmmm); };

// The selected molecules as reactants; a partner added here stays here.
function InspectorProducts({ sids }) {
  const [reactants, setReactants] = useState([...sids]);
  return html`<${ProductPicker} reactants=${reactants} onReactants=${setReactants} />`;
}

// On Explore, a selected reaction opens on its own page (its path as a movie).
function openBtn(eid) {
  if (state.view.tab === 'reaction') return null;
  return html`<button class="bulb open-rxn" onClick=${() => openReaction(eid)}>
    <span class="bulb-mark" aria-hidden="true">▶</span><b>Open: play its path</b></button>`;
}

// The empty inspector: big counts, the lowest verified barrier as the thing
// to look at next, and how to start when there is nothing yet.
function WorkspaceSummary({ workspace }) {
  const jobs = useStore((s) => s.jobs);
  const ss = Object.values(workspace.structures || {}).filter((r) => isSpecies(r));
  const es = Object.values(workspace.edges || {}).filter((e) => workspace.structures?.[e.source] && workspace.structures?.[e.target]);
  let best = null;
  for (const e of es) {
    const st = edgeStatus(e, jobs);
    if (st.barrier != null && st.barrier >= 0 && (!best || st.barrier < best.v)) best = { e, v: st.barrier };
  }
  const name = (id) => workspace.structures?.[id]?.name || id;
  const hide = () => { prefs.set('hideHowTo', true); set({ howToHidden: true }); };
  return html`<aside class="inspector empty ws-summary">
    <div class="pane-head"><span class="section-title">Workspace</span>
      <button class="btn-icon" title="Hide this panel (bring it back with ? on the graph)" aria-label="Hide" onClick=${hide}>✕</button></div>
    <div class="inspector-scroll">
      <div class="big-counts">
        <span><b>${ss.length}</b>molecules</span>
        <span><b>${es.length}</b>reactions</span>
        <span><b>${Object.keys(jobs).length}</b>calculations</span>
      </div>
      ${best ? html`<button class="bulb" onClick=${() => openReaction(best.e.id)} title=${`${name(best.e.source)} → ${name(best.e.target)}`}>
          <span class="bulb-mark" aria-hidden="true">◆</span><b>Watch the fastest step</b><span class="bulb-num">${fmtKcal(best.v)}</span></button>`
        : !ss.length ? html`<button class="bulb" onClick=${() => set({ view: { tab: 'welcome', jobId: null } })}>
          <span class="bulb-mark" aria-hidden="true">◆</span><b>Add a molecule</b></button>` : null}
      <p class="small muted ws-tip">Click anything to see what you can do with it. Shift-click for several.</p>
    </div>
  </aside>`;
}

export function Inspector() {
  const phone = usePhone();
  const map = useMap();
  // On phones the sheet opens on what you came for -- the calculations -- with
  // the viewer/properties one tap away; desktop shows both stacked.
  // Tools (what you can do), Results (what is known), Method (how it was computed):
  // the choice stays as the selection changes. A reaction opens on its results.
  const itab = useStore((s) => s.inspectorTab || 'tools');
  const setItab = (t) => { prefs.set('inspectorTab', t); set({ inspectorTab: t }); };
  const sel = useStore((s) => s.selection);
  // Phones show this panel as a bottom sheet; tapping its header folds it
  // down to a bar (to look at the graph) and back up. Re-opens on every new
  // selection.
  const [collapsed, setCollapsed] = useState(false);
  useEffect(() => { setCollapsed(false); }, [sel]);
  const structures = useStore((s) => s.workspace.structures);
  const edges = useStore((s) => s.workspace.edges);
  const workspace = useStore((s) => s.workspace);
  const nS = sel.structures.length, nE = sel.edges.length;

  let head, body = null, moreCalcs = false, extras = [], tail = null, links = [];   // links: above both phone panes
  if (!nS && !nE) {
    // Nothing selected: the workspace at a glance, and one thing worth doing next.
    return html`<${WorkspaceSummary} workspace=${workspace} />`;
  }
  if (nS === 1 && !nE && isComplex(structures[sel.structures[0]])) {
    head = 'Complex';
    body = html`<${ComplexDetail} rec=${structures[sel.structures[0]]} />`;
  } else if (nS === 1 && !nE) {
    head = 'Structure';
    body = html`<${StructureDetail} rec=${structures[sel.structures[0]]} />`;
    // Its calculations, under what can be done next.
    const id = sel.structures[0];
    tail = html`<${JobList} jobs=${Object.values(state.jobs).filter((j) => j.targets.structures.includes(id)).sort((a, b) => b.created - a.created)} />`;
  } else if (nS === 2 && !nE) {
    head = 'Two structures';
    body = html`<${PairDetail} a=${structures[sel.structures[0]]} b=${structures[sel.structures[1]]} />`;
  } else if (nE === 1 && !nS && reactionOfEdge(workspace, sel.edges[0])) {
    head = 'Reaction';
    const r = reactionOfEdge(workspace, sel.edges[0]);
    extras = designable(sel.edges[0]) ? [edgeToDesign(sel.edges[0])] : [];
    body = html`${openBtn(sel.edges[0])}<${ReactionCard} key=${r.id} r=${r} compact />
      <${EdgeOrbitalsLauncher} edge=${edges[sel.edges[0]]} />
      <button class="btn-link danger small" onClick=${() => attempt(() => api.del(`/api/edges/${r.edge}`), 'Reaction removed')}>Remove reaction</button>`;
    moreCalcs = true;
  } else if (nE === 1 && !nS) {
    head = 'Edge';
    body = html`${openBtn(sel.edges[0])}<${EdgeDetail} edge=${edges[sel.edges[0]]} />`;
    extras = designable(sel.edges[0]) ? [edgeToDesign(sel.edges[0])] : [];
  } else if (nS && nE) {
    head = 'Mixed selection';
    body = html`<p class="warn-box">Select either structures or edges to see what can be run.</p>`;
  } else {
    head = nE ? `${nE} edges` : `${nS} structures`;
    body = html`<ul class="sel-list">
      ${(nE ? sel.edges.map((id) => edges[id]).filter(Boolean).map((e) => `${structures[e.source]?.name} → ${structures[e.target]?.name}`)
        : sel.structures.map((id) => structures[id]?.name)).map((t) => html`<li>${t}</li>`)}
    </ul>
    <div class="sel-actions">
      ${nS > 0 && html`<a class="btn" href=${`/api/structures-export?ids=${sel.structures.join(',')}`} download="structures.xyz">Download XYZ (${nS})</a>`}
      <button class="btn danger-outline" onClick=${deleteSelection}>Delete ${nS ? `${nS} structures` : `${nE} edges`}</button>
    </div>`;
  }
  if (sel.structures.some((id) => !structures[id]) || sel.edges.some((id) => !edges[id])) return null;
  // Species selected: their reactions, or a new one with them, in Analyze.
  if (nS > 0 && !nE && sel.structures.every((id) => isSpecies(structures[id]) && !structures[id].qmmm)) {
    const n = Object.values(workspace.reactions || {}).filter((r) => sel.structures.every((id) => [...r.reactants, ...r.products].includes(id))).length;
    const sids = sel.structures;
    links = [
      n > 0 && { key: 'x-reactions', icon: 'network', name: `Its reactions (${n})`, tip: `The reactions ${nS > 1 ? 'these take' : 'this takes'} part in`,
        act: () => openAnalyze({ species: [...sids], reaction: null }) },
      n > 0 && nS === 1 && map.tab('analyze') && !state.demo && { key: 'x-addmol', icon: 'product', name: 'Make more of it',
        tip: 'What holds this species back in the network, and what a molecule added to the flask (a catalyst, an additive) does to it',
        act: () => openAddMolecule(sids[0]) },
    ].filter(Boolean);
    extras = [
      nS === 1 && { key: 'x-design', scale: 'molecule', last: true, icon: 'product', name: 'Edit in Design', tip: 'Open it in Design to change atoms, bonds or groups',
        act: () => attempt(() => api.post('/api/design/load', { structure: sids[0], network: state.network || null }), 'Loaded into Design').then((d) => d && openTab('design')) },
      map.feature('complex') && { key: 'x-complex', scale: 'molecule', last: true, icon: 'complex', name: 'Complex', tip: 'Several of these molecules together, arranged and minimized',
        render: (close) => html`<${CombineComplex} key=${sids.join(',')} sids=${sids} embedded onClose=${close} />` },
      map.feature('compose') && { key: 'x-compose', scale: 'reaction', icon: 'reaction', name: 'Pick products', why: 'other.products',
        tip: `What ${nS > 1 ? 'these' : 'this'} can become: click products to make reactions`,
        render: () => html`<${InspectorProducts} key=${sids.join(',')} sids=${sids} />` },
      { key: 'x-reactor', scale: 'network', icon: 'reactor', name: 'Reactor', why: 'other.reactor', tip: 'Live dynamics you steer: heat it, squeeze it, pull atoms',
        render: (close) => html`<${SandboxLauncher} key=${'sb' + sids.join(',')} sids=${sids} embedded onClose=${close} />` },
    ].filter(Boolean);
  }
  return html`
    <aside class=${`inspector has-selection ${collapsed ? 'collapsed' : ''}`}>
      <div class="pane-head" onClick=${() => setCollapsed(!collapsed)}>
        <h2>${head}${collapsed ? html` <span class="small muted">· tap to show options</span>` : ''}</h2>
        <button class="btn-icon" title="Clear selection (Esc)" onClick=${(e) => { e.stopPropagation(); clearSelection(); }}>✕</button>
      </div>
      <div class="insp-top">${body}</div>
      <nav class="insp-tabs" role="tablist">
        ${[['tools', 'Tools'], ['results', 'Results'], ['method', 'Method']].map(([k, l]) => html`<button role="tab" aria-selected=${itab === k}
          class=${itab === k ? 'on' : ''} onClick=${() => setItab(k)}>${l}</button>`)}
      </nav>
      <div class="inspector-scroll">
        ${itab === 'tools' && html`<${NavLinks} links=${links} />
          ${moreCalcs
            ? html`<details class="more-calcs" open><summary>Calculations on this reaction's molecules</summary><${ActionPanel} sel=${sel} extras=${extras} /></details>`
            : html`<${ActionPanel} sel=${sel} extras=${extras} />`}`}
        ${itab === 'results' && (tail || html`<p class="small muted">No calculations on this selection yet.</p>`)}
        ${itab === 'method' && html`<${MethodPane} jobId=${methodJobFor(sel, workspace, state.jobs)}
          rec=${nS === 1 && !nE ? structures[sel.structures[0]] : null} />`}
      </div>
    </aside>`;
}
