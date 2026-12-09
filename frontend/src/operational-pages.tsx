import { Activity, AlertTriangle, CheckCircle2, CircleDollarSign, Layers3, ShieldCheck, Wallet } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import type { Budgets, Catalog, Providers, Quality, Routing } from './contracts';
import { demoBudgets, demoCatalog, demoComparison, demoProviders, demoQuality, demoRouting } from './demo';
import { Badge, Kpi, Meter, Notice, Page, Panel, Resource, Table, date, money, name, rate } from './ui';
import { useResource, useWorkspace } from './workspace';

type Activation = { revision: number; version_id: string; previous_id: string | null; action: string; at: string };
type Experiment = { request: string; dispatch: string; delivery: string | null; mode: string;
  known_request_usd: string | null; complete_request_usd: string | null; financial_denial: string | null };
type Diagnostics = { requests: number; decisions: number; origin: string; items: {
  objective: string; matched: number; missing: number; mae: string | null; bias: string | null }[] };

function Policies() {
  const [identity, setIdentity] = useState('');
  const [selection, setSelection] = useState('');
  const policies = useResource<{ available: boolean; items: Activation[] }>('/v1/console/policies',
    { available: false, items: [] }, 'policy:read', false);
  const outcomes = useResource<{ items: Experiment[] }>(selection ? '/v1/console/experiment?identity=' + encodeURIComponent(selection) : '',
    { items: [] }, 'experiment:read', false);
  const { permissions, demo } = useWorkspace();
  return <div className="two-grid">
    {(demo || permissions.includes('policy:read')) && <Panel title="Policy activation history">
      <Resource value={policies}>{data => data.available ? <Table headers={['Revision', 'Action', 'Version', 'Time (UTC)']}
        rows={data.items.map(item => ({ key: String(item.revision), cells: [item.revision, name(item.action), item.version_id, date(item.at)] }))}/>
        : <Notice message="Policy history is unavailable in this workspace."/>}</Resource>
    </Panel>}
    {!demo && permissions.includes('experiment:read') && <Panel title="Experiment evidence" note="Inspect a scoped experiment by ID.">
      <form className="inline" onSubmit={event => { event.preventDefault(); setSelection(identity.trim()); }}>
        <input aria-label="Experiment ID" placeholder="Experiment ID" required pattern="[a-fA-F0-9-]{36}" value={identity}
          onChange={event => setIdentity(event.target.value)}/><button className="button secondary">Inspect</button>
      </form>
      {selection && <Resource value={outcomes}>{data => <Table headers={['Mode', 'Dispatch', 'Delivery', 'Known USD', 'Complete USD']}
        rows={data.items.map(row => ({ key: row.request, cells: [name(row.mode), name(row.dispatch), row.delivery ?? 'Unavailable',
          money(row.known_request_usd), money(row.complete_request_usd)] }))}/>}</Resource>}
    </Panel>}
  </div>;
}

export function RoutingPage() {
  const routing = useResource<Routing>('/v1/console/routing', demoRouting, 'learning:read');
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
  const { demo } = useWorkspace();
  const diagnostics = useResource<Diagnostics>(diagnosticsOpen ? '/v1/console/diagnostics' : '',
    { requests: 0, decisions: 0, origin: 'synthetic', items: [] }, 'learning:read');
  return <Page title="Routing decisions" subtitle="Inspect the policies, eligibility evidence, and actual dispatch behind each decision.">
    <Resource value={routing}>{data => <>
      {data.items.length ? data.items.map(row => <Panel title={row.decision.execution_target?.alias ?? 'No execution target'}
        note={date(row.decision.at) + ' UTC · ' + name(row.decision.method)} key={row.decision.id}
        action={<Badge tone={row.dispatched_at ? 'green' : 'warn'}>{row.dispatched_at ? 'Dispatched' : 'No dispatch observed'}</Badge>}>
        <dl className="kv">
          <div><dt>Mode</dt><dd>{name(row.decision.mode)}</dd></div>
          <div><dt>Shadow candidate</dt><dd>{row.decision.hypothetical?.alias ?? 'Unavailable'}</dd></div>
          <div><dt>Attempt status</dt><dd>{name(row.status)}</dd></div>
          <div><dt>Policy</dt><dd>{row.decision.ranking ? row.decision.ranking.policy.id + ' · ' + row.decision.ranking.policy.version : 'Unavailable'}</dd></div>
          <div><dt>Adaptive version</dt><dd>{row.adaptive?.version ?? 'Unavailable'}</dd></div>
          <div><dt>Evidence</dt><dd>{row.adaptive?.source ? name(row.adaptive.source) + ' · ' + row.adaptive.origin : 'Unavailable'}</dd></div>
          {row.adaptive?.task && <div><dt>Task</dt><dd>{name(row.adaptive.task)} · {row.adaptive.complexity}</dd></div>}
          {row.adaptive?.cutoff && <div><dt>Evidence cutoff (UTC)</dt><dd>{date(row.adaptive.cutoff)}</dd></div>}
        </dl>
        {row.decision.ranking ? <details open><summary>Candidate decision evidence</summary>
          <Table headers={['Model', 'Eligibility', 'Rank / score', 'Predictions and evidence', 'Constraints']}
            rows={row.decision.ranking.candidates.map(candidate => ({
              key: candidate.eligibility.alias,
              cells: [<><strong>{candidate.eligibility.alias}</strong>{candidate.eligibility.identity && <small className="block">
                {name(candidate.eligibility.identity.provider)} · {candidate.eligibility.identity.native_model}</small>}
                {candidate.eligibility.alias === row.decision.execution_target?.alias && <Badge tone="violet">Execution target</Badge>}</>,
                <>{name(candidate.eligibility.state)}<small className="block">{candidate.eligibility.effective_capabilities?.map(name).join(', ')}</small></>,
                candidate.rank ? candidate.rank + ' / ' + (candidate.score ?? 'Unavailable') : '—',
                candidate.objectives.map(objective => <div key={objective.objective}>
                  {name(objective.objective)} · {objective.value ?? 'Unavailable'}{objective.value && objective.unit ? ' ' + objective.unit : ''} · {name(objective.method ?? objective.unavailable ?? 'unverified')}
                  {objective.evidence_status && ' · ' + name(objective.evidence_status)}</div>),
                <>{[...candidate.reasons, ...(candidate.eligibility.hard_reasons ?? []).map(reason => reason.code)].map(name).join(', ') || '—'}
                  {candidate.constraints?.map(check => <small className="block" key={check.objective}>
                    {name(check.objective)} · {name(check.state)} · {check.limit}</small>)}</>],
            }))}/>
        </details> : <Notice message="No compatible ranking evidence for this decision."/>}
        {!!row.adaptive?.adjustments?.length && <details><summary>Adaptive scoring and historical coverage</summary>
          <Table headers={['Model', 'Support', 'Cohort', 'Measured / eligible', 'Stale', 'Conservative quality', 'Base', 'Adjustment', 'Final score']}
            rows={row.adaptive.adjustments.map(item => ({
              key: item.identity.native_model, cells: [item.identity.native_model, name(item.support), item.cohort ?? '—',
                item.measured + ' / ' + item.eligible, item.stale, item.conservative ?? 'Unavailable', item.baseline, item.adjustment, item.score],
            }))}/>
        </details>}
      </Panel>) : <Panel title="Decision evidence"><Notice message="No durable routing decisions in this window."/></Panel>}
      {data.more && <div className="information">The newest decisions are displayed. Narrow the time range for earlier records.</div>}
    </>}</Resource>
    <Panel title="Prediction error" note="Matched original-attempt observations. Signed bias is observed minus predicted.">
      {demo ? <Notice message="No compatible matched forecast and observation series in this demo."/> : diagnosticsOpen
        ? <Resource value={diagnostics}>{data => <><p className="note">{data.decisions} recorded decisions across {data.requests} enrolled {data.origin} requests.</p>
          <Table headers={['Objective', 'Matched', 'Missing or incompatible', 'Mean absolute error', 'Signed bias']}
            rows={data.items.map(item => ({ key: item.objective, cells: [name(item.objective), item.matched, item.missing,
              item.mae ?? 'Unavailable', item.bias ?? 'Unavailable'] }))}/></>}</Resource>
        : <button className="button secondary" onClick={() => setDiagnosticsOpen(true)}>Load prediction diagnostics</button>}
    </Panel>
    <Policies/>
  </Page>;
}

export function QualityPage() {
  const { demo } = useWorkspace();
  const [origin, setOrigin] = useState<'live' | 'unverified' | 'synthetic'>('live');
  const quality = useResource<Quality>('/v1/console/quality?origin=' + origin, demoQuality, 'quality:read');
  return <Page title="Quality analytics" subtitle="Review delivery, evaluation coverage, and separately sourced quality observations."
    action={!demo && <label className="select-shell"><span className="sr-only">Evidence origin</span>
      <select value={origin} onChange={event => setOrigin(event.target.value as typeof origin)}>
        <option value="live">Live evidence</option><option value="unverified">Unverified evidence</option><option value="synthetic">Synthetic evidence</option>
      </select></label>}>
    <Resource value={quality}>{data => <>
      <div className="metric-grid">
        <Kpi title="Enrolled requests" value={data.requested} hint={name(data.origin) + ' evidence'} icon={<Layers3 size={19}/>} accent="violet"/>
        <Kpi title="Delivered" value={data.delivered} hint={rate(data.delivered, data.requested) + ' delivery rate'} icon={<CheckCircle2 size={19}/>} accent="mint"/>
        <Kpi title="Undelivered" value={data.requested - data.delivered} hint="Within this enrolled cohort" icon={<AlertTriangle size={19}/>} accent="peach"/>
        <Kpi title="Delivered replacements" value={data.replacements} hint="Escalation attempts that owned delivery" icon={<ShieldCheck size={19}/>} accent="blue"/>
      </div>
      <Panel title="Method-specific quality coverage" note="Each row retains its evaluator, reference, provenance, and independent denominator.">
        {data.groups.some(group => group.method === 'deterministic') && <div className="quality-meter">
          {data.groups.filter(group => group.method === 'deterministic').map((group, index) => <div key={index}>
            <p className="note">{group.metric} evaluation coverage</p>
            <Meter label={group.metric + ' evaluation coverage'} value={data.delivered ? group.evaluated / data.delivered * 100 : 0}/>
          </div>)}
        </div>}
        <Table headers={['Method and evidence', 'Evaluated / delivered', 'Unevaluated', 'Correct / incorrect', 'Evaluated accuracy', 'Correct / requested']}
          rows={data.groups.map((group, index) => ({
            key: String(index), cells: [<><strong>{name(group.method)} · {group.metric}</strong><small className="block">{group.evaluator}
              {' · ' + group.rubric + ' · ' + group.population + ' · ' + group.provenance}</small>
              {group.reference && <small>{group.reference}</small>}</>,
              group.evaluated + ' / ' + data.delivered + ' · ' + rate(group.evaluated, data.delivered),
              data.delivered - group.evaluated,
              group.method === 'deterministic' ? group.correct + ' / ' + group.incorrect : 'Not applicable',
              group.method === 'deterministic' ? rate(group.correct, group.correct + group.incorrect) : 'Not applicable',
              group.method === 'deterministic' ? rate(group.correct, data.requested) : 'Not applicable'],
          }))}/>
        {data.groups.filter(group => group.method === 'judge').map(group => <p className="note" key={group.metric + group.evaluator + group.rubric}>
          {group.metric} · judge scale {group.scale.join('–')} · {group.scores?.join(', ') || 'No numeric scores'}.</p>)}
      </Panel>
      <div className="two-grid"><Panel title="Feedback" note="Latest user or operator observations by metric.">
        {data.feedback_permitted ? <Table headers={['Source', 'Metric', 'Feedback', 'Responses']} rows={(data.feedback ?? []).map(row => ({
          key: row.source + '/' + row.metric + '/' + row.value, cells: [name(row.source), name(row.metric), name(row.value), row.count],
        }))}/> : <Notice message="Feedback aggregates are unavailable for this scope."/>}
      </Panel><Panel title="Recovery evidence" note="Delivered replacements remain linked to their own attempt.">
        <p className="note">Explore original and replacement provider calls and their delivery owner in the request timeline.</p>
        <Link className="text-button" to="/requests">Request explorer</Link>
      </Panel></div>
      {demo ? <Panel title="Offline policy comparison" note="Synthetic comparison · no empirical production savings implied.">
        <Table headers={['Policy', 'Correct', 'Matched known USD (28)', 'Unknown cost cases']} rows={Object.entries(demoComparison).map(([policy, row]) =>
          ({ key: policy, cells: [name(policy), row.correct + ' / ' + row.population, money(row.known), row.unknown] }))}/>
        <p className="note">The candidate has a lower matched cost and one fewer correct result.</p>
      </Panel> : <Panel title="Counterfactual evidence"><Notice message="No compatible matched control and alternate outcomes are available."/></Panel>}
    </>}</Resource>
  </Page>;
}

export function BudgetPage() {
  const budgets = useResource<Budgets>('/v1/console/budgets', demoBudgets, 'budget:read', false);
  const { demo } = useWorkspace();
  return <Page title="Budgets" subtitle="Inspect scoped budget periods, settled charges, commitments, and admission decisions.">
    <Resource value={budgets}>{data => data.items.length ? <>
      {data.items.map((period, index) => <div className="budget-group" key={period.id}>
        <Panel title={demo ? 'Sample project ' + (index ? 'B' : 'A') : 'Budget period'} note={date(period.start, true) + ' – ' + date(period.end, true) + ' · UTC'}
          action={<Badge tone={period.blocked ? 'warn' : 'green'}>{period.blocked ? 'Projection blocked' : 'Projection available'}</Badge>}>
          <div className="metric-grid budget-metrics">
            <Kpi title="Capacity" value={money(period.capacity)} hint="Configured for this period" icon={<Wallet size={18}/>} accent="violet"/>
            <Kpi title="Settled" value={money(period.settled)} hint="Known settled expenditure" icon={<CircleDollarSign size={18}/>} accent="blue"/>
            <Kpi title="Reservations" value={money(period.reserved)} hint="Outstanding commitments" icon={<Layers3 size={18}/>} accent="peach"/>
            <Kpi title="Available" value={money(period.available)} hint="Authoritative admission capacity" icon={<Activity size={18}/>} accent="mint"/>
          </div>
          {Number(period.capacity) > 0
            ? <Meter label="Settled expenditure as percent of capacity" value={Number(period.settled) / Number(period.capacity) * 100}/>
            : <p className="note">Utilization is unavailable for a zero-capacity period.</p>}
          <p className="note">Protected unresolved exposure {money(period.exposed)} · {period.pending_warnings} pending warning events</p>
        </Panel>
        <div className="two-grid"><Panel title="Warning center">
          <Table headers={['Metric', 'Severity', 'Threshold', 'Time (UTC)']} rows={period.warnings.map(row => ({ key: row.id,
            cells: [name(row.metric), <Badge tone="warn">{name(row.severity)}</Badge>, row.threshold_bps / 100 + '%', date(row.at)] }))}/>
        </Panel><Panel title="Admission history" note={period.more_decisions ? 'Newest 50 durable records' : 'Durable budget decisions'}>
          <Table headers={['Decision', 'Reason', 'Time (UTC)']} rows={period.decisions.map(row => ({ key: row.id,
            cells: [<Badge tone={row.result === 'denied' ? 'warn' : ''}>{name(row.result)}</Badge>, row.reason ?? '—', date(row.at)] }))}/>
        </Panel></div>
      </div>)}
      {data.more && <Notice message="The newest budget periods are displayed."/>}
    </> : <Panel title="Budget periods"><Notice message="This project has no configured budget periods."/></Panel>}</Resource>
  </Page>;
}

export function ProvidersPage() {
  const providers = useResource<Providers>('/v1/console/providers', demoProviders, 'models:read');
  const catalog = useResource<Catalog>('/v1/models', demoCatalog, 'models:read', false);
  const { permissions, demo } = useWorkspace();
  const [loadAudit, setLoadAudit] = useState(false);
  const audit = useResource<{ available: boolean; items: { id: string; at: string; event: string; result: string }[] }>(
    loadAudit ? '/v1/console/audit' : '', { available: false, items: [] }, 'audit:read', false,
  );
  return <Page title="Providers" subtitle="Review connection configuration, evidence from recorded calls, and the model catalog.">
    <Resource value={providers}>{data => <>
      <div className="metric-grid">{['openai', 'anthropic', 'gemini', 'ollama'].map((provider, index) => <section className="kpi provider-card" key={provider}>
        <div className="kpi-top"><span className={'kpi-icon ' + ['violet', 'peach', 'blue', 'mint'][index]}><Activity size={19}/></span><Badge>Health unknown</Badge></div>
        <strong>{name(provider)}</strong><small>{data.configured.includes(provider) ? 'Adapter configured' : 'Adapter unconfigured'}</small>
      </section>)}</div>
      <Panel title="Provider-call evidence" note="Scoped dispatch history. Health and circuit state require separate verified evidence.">
        {data.evidence_permitted ? <Table headers={['Provider', 'Recorded status', 'Attempts', 'Latest dispatch (UTC)']}
          rows={data.evidence.map(row => ({ key: row.provider + '/' + row.status,
            cells: [name(row.provider), name(row.status), row.count, date(row.latest_dispatch)] }))}/>
          : <Notice message="Viewing provider-call evidence requires usage access."/>}
      </Panel>
      {data.evidence_permitted && <Panel title="Provider latency" note="Completed unary attempts with adapter latency. Percentiles require at least 20 samples per provider.">
        {data.latency_bounded === false ? <Notice message="Narrow the date range to inspect latency evidence."/> :
          <Table headers={['Provider', 'Sample size', 'Median (ms)', 'P95 (ms)']} rows={Object.entries(data.latency ?? {}).map(([provider, item]) => ({
            key: provider, cells: [name(provider), item.samples, item.median?.toFixed(1) ?? 'Unavailable', item.p95?.toFixed(1) ?? 'Unavailable'],
          }))}/>}
      </Panel>}
    </>}</Resource>
    <Panel title="Model catalog" note="Capabilities reflect registry evidence. Provider health is independent.">
      <Resource value={catalog}>{data => <Table headers={['Model', 'Provider', 'Quality tier', 'Context / max output', 'Capabilities']}
        rows={data.models.map(model => {
          const registered = providers.data?.registry?.[model.id];
          return { key: model.id, cells: [<><strong>{model.id}</strong>{registered && <small className="block">{registered.native}</small>}</>,
            name(model.provider), model.quality_tier, registered
              ? (registered.context_tokens ?? 'Unknown') + ' / ' + (registered.output_tokens ?? 'Unknown') : 'Unavailable',
            <>{Object.entries(model.model_capabilities).map(([feature, state]) => name(feature) + ' · ' + name(state)).join(', ') || 'Unavailable'}
              {!!model.capabilities?.length && <small className="block">Effective here · {model.capabilities.map(name).join(', ')}</small>}</>],
          };
        })}/>}</Resource>
    </Panel>
    <Panel title="Rate-limit visibility"><p className="note">The playground displays verified HTTP 429 and Retry-After signals when the API sends them. Quota counters are unavailable.</p></Panel>
    {!demo && permissions.includes('audit:read') && <Panel title="Project security activity" note="Most recent scoped events. System-wide events and actor identifiers are excluded.">
      {loadAudit ? <Resource value={audit}>{data => data.available ? <Table headers={['Event', 'Result', 'Time (UTC)']}
        rows={data.items.map(row => ({ key: row.id, cells: [name(row.event), name(row.result), date(row.at)] }))}/>
        : <Notice message="Durable audit evidence is unavailable."/>}</Resource>
        : <button className="button secondary" onClick={() => setLoadAudit(true)}>Load project activity</button>}
    </Panel>}
  </Page>;
}
