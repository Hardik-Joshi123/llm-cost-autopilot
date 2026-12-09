import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Activity, ArrowUpRight, BarChart3, CircleDollarSign, Clock3, GitFork, Layers3, Radar, ReceiptText, ShieldCheck } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { Cost, RequestDetail, RequestRow } from './contracts';
import { publicDemo } from './config';
import { demoCost, demoQuality, demoRequest, demoRequests } from './demo';
import { Badge, Kpi, Notice, Page, Panel, Resource, Table, date, money, name, rate } from './ui';
import { useResource, useWorkspace } from './workspace';

const accents = ['#6953e8', '#12a98e', '#e39a4a', '#6476ed'];

function Metrics({ data }: { data: Cost }) {
  return <div className="metric-grid">
    <Kpi title="Known spend" value={money(data.known_usd)} hint="Recorded USD charges" icon={<CircleDollarSign size={19}/>} accent="violet"/>
    <Kpi title="Requests" value={data.requests.toLocaleString()} hint="Logical requests in the period" icon={<Layers3 size={19}/>} accent="blue"/>
    <Kpi title="Provider attempts" value={data.attempts.toLocaleString()} hint="Includes verification and retries" icon={<Activity size={19}/>} accent="mint"/>
    <Kpi title="Known cost coverage" value={rate(data.known_cost_attempts, data.attempts)}
      hint={data.incomplete_attempts + (data.incomplete_attempts === 1 ? ' attempt' : ' attempts') + ' with incomplete cost'} icon={<Radar size={19}/>} accent="peach"/>
  </div>;
}

function CostsChart({ data, demo }: { data: Cost; demo: boolean }) {
  const points = data.series.map((row, index) => ({ ...row, value: row.known_usd === null ? null : Number(row.known_usd),
    label: demo ? ['Original', 'Retry', 'Judge', 'Escalation', 'Reference'][index] : date(row.at, data.series.length > 24) }));
  return <Panel title={demo ? 'Spend by operation' : 'Spend over time'}
    note={demo ? 'One synthetic request with five provider attempts.' : 'Known USD attributed to request creation time (UTC).'}
    action={<Badge tone="violet"><span className="signal"/>Known spend</Badge>}>
    {points.length ? <>
      <div className="chart-container" role="img" aria-label="Known provider charges. Unknown charges are represented as gaps.">
        <ResponsiveContainer width="100%" height="100%"><BarChart data={points} margin={{ top: 12, left: -16, right: 9, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" strokeDasharray="4 4"/>
          <XAxis dataKey="label" stroke="var(--axis)" tickLine={false} axisLine={false} tickMargin={11} fontSize={10}
            interval={demo ? 0 : 'preserveEnd'} minTickGap={10}/>
          <YAxis stroke="var(--axis)" tickLine={false} axisLine={false} tickFormatter={value => '$' + value} width={65} fontSize={10}/>
          <Tooltip cursor={{ fill: 'var(--soft)' }} filterNull={false}
            content={({ active, payload }) => {
              const row = payload?.[0]?.payload as typeof points[number] | undefined;
              return active && row ? <div className="chart-tooltip"><strong>{row.label}</strong><span>{money(row.known_usd)}</span>
                {!!row.incomplete_attempts && <small>Incomplete cost evidence</small>}</div> : null;
            }}/>
          <Bar dataKey="value" maxBarSize={46} radius={[5, 5, 0, 0]} isAnimationActive={false}>
            {points.map((row, index) => <Cell key={row.at} fill={index === 0 ? '#6c53ee' : '#ab99f6'}/>)}
          </Bar>
        </BarChart></ResponsiveContainer>
      </div>
      <div className="chart-caption"><span><span className="signal"/> Known subtotal</span>
        <span>{data.incomplete_attempts ? 'Gaps indicate unknown cost' : 'Complete costs in this window'}</span></div>
      <details className="chart-data"><summary>View chart data</summary><Table headers={['Time or operation', 'Known USD', 'Complete USD']}
        rows={points.map(row => ({ key: row.at, cells: [row.label, money(row.known_usd), money(row.complete_usd)] }))}/></details>
    </> : <Notice message="No dispatched provider attempts in this window."/>}
  </Panel>;
}

function ProvidersSplit({ data }: { data: Cost }) {
  const providers = [...new Set([...Object.keys(data.by_provider), ...data.models.map(model => model.provider)])];
  const known = Number(data.known_usd);
  let offset = 0;
  const ring = providers.flatMap((provider, index) => {
    const value = Number(data.by_provider[provider]);
    if (!known || !value) return [];
    const start = offset;
    offset += value / known * 100;
    return [accents[index % accents.length] + ' ' + start + '% ' + offset + '%'];
  });
  return <Panel title="Spend by provider" note="Share of known USD charges">
    {providers.length ? <><div className="donut" role="img" aria-label={'Known subtotal ' + money(data.known_usd)}
      style={ring.length ? { backgroundImage: 'conic-gradient(' + ring.join(', ') + ')' } : undefined}>
      <div><strong>{money(data.known_usd)}</strong><small>Known subtotal</small></div></div>
      <ul className="legend">{providers.map((provider, index) => <li key={provider}><span className="provider-dot"
        style={{ backgroundColor: accents[index % accents.length] }}/><span>{name(provider)}</span>
        <strong>{money(data.by_provider[provider])}</strong></li>)}</ul>
    </> : <Notice message="No provider charges are available."/>}
  </Panel>;
}

export function OverviewPage({ project }: { project: string }) {
  const { demo, permissions } = useWorkspace();
  const cost = useResource('/v1/console/cost', demoCost, 'usage:read');
  const recent = useResource('/v1/console/requests?limit=5', demoRequests, 'usage:read');
  const quality = useResource('/v1/console/quality', demoQuality, 'quality:read');
  return <Page title="Overview" subtitle="Monitor cost, routing, and quality across your LLM workload."
    action={<div className="heading-actions">{demo && !publicDemo && <Link to="/connect" className="button secondary">Connect workspace <ArrowUpRight size={15}/></Link>}
      {(demo || permissions.includes('inference:execute')) && <Link to="/playground" className="button primary">Open playground <ArrowUpRight size={15}/></Link>}</div>}>
    <div className="scope-strip"><span><span className="signal online"/>{project}</span><span className="scope-divider"/>
      <span><Clock3 size={14}/>{demo ? 'Sample period · Dec 1–7, 2026' : 'Current filter · UTC'}</span></div>
    {(demo || permissions.includes('usage:read')) && <Resource value={cost}>{data => <>
      <Metrics data={data}/>
      <div className="overview-grid"><CostsChart data={data} demo={demo}/><ProvidersSplit data={data}/></div>
    </>}</Resource>}
    <div className="overview-grid lower">
      {(demo || permissions.includes('usage:read')) && <Panel title="Recent requests" note="Durable request records" action={<Link to="/requests" className="text-button">View requests <ArrowUpRight size={14}/></Link>}>
        <Resource value={recent}>{data => <RequestsTable rows={data.items}/>}</Resource>
      </Panel>}
      {(demo || permissions.includes('quality:read')) && <Panel title="Quality coverage" note="Delivery and evaluation evidence"
        action={<Link to="/quality" className="text-button"><ArrowUpRight size={16}/><span className="sr-only">Quality analytics</span></Link>}>
        <Resource value={quality}>{data => <div className="mini-stats"><span><ShieldCheck size={19}/><span>Delivered</span><strong>{rate(data.delivered, data.requested)}</strong></span>
          <span><BarChart3 size={19}/><span>Compatible evaluations</span><strong>{data.groups.length}</strong></span></div>}</Resource>
      </Panel>}
    </div>
  </Page>;
}

export function CostPage() {
  const { demo } = useWorkspace();
  const cost = useResource('/v1/console/cost', demoCost, 'usage:read');
  return <Page title="Cost analytics" subtitle="Track provider charges, accounting coverage, and the cost of each operation.">
    <Resource value={cost}>{data => <>
      <Metrics data={data}/><div className="information"><ReceiptText size={18}/>Complete expenditure <strong>{money(data.complete_usd)}</strong>
        <span>{data.incomplete_attempts ? 'Some attempts have missing or incomplete charges.' : data.attempts
          ? 'All observed attempts are accounted for.' : 'No dispatch records in this window.'}</span></div>
      <div className="overview-grid"><CostsChart data={data} demo={demo}/><ProvidersSplit data={data}/></div>
      <div className="two-grid">
        <Panel title="Provider and model costs" note="Requested and reported model identities are recorded separately.">
          <Table headers={['Provider', 'Requested', 'Reported', 'Known USD', 'Coverage']} rows={data.models.map((model, index) => ({
            key: String(index), cells: [name(model.provider), model.requested, model.reported ?? 'Unavailable', money(model.known_usd),
              model.known_cost_attempts + ' / ' + model.attempts],
          }))}/>
        </Panel>
        <Panel title="Operation cost" note="USD subtotal by provider-call purpose.">
          <Table headers={['Purpose', 'Known USD', 'Incomplete']} rows={data.purposes.map(row =>
            ({ key: row.purpose, cells: [name(row.purpose), money(row.known_usd), row.incomplete_attempts] }))}/>
        </Panel>
      </div>
      <Panel title="Savings comparison"><Notice message="No matched production baseline is available for this view."/></Panel>
    </>}</Resource>
  </Page>;
}

function RequestsTable({ rows }: { rows: RequestRow[] }) {
  return <Table headers={['Request', 'Created (UTC)', 'Attempts', 'Status']} rows={rows.map(row => ({
    key: row.id, cells: [<Link to={'/requests/' + encodeURIComponent(row.id)}>{row.id.length > 18 ? row.id.slice(0, 12) + '…' : row.id}</Link>,
      date(row.created_at), row.attempts, <Badge tone={row.financial_denial ? 'warn' : row.closed ? 'green' : ''}>
        {row.financial_denial ? 'Budget denied' : row.delivery ? name(row.delivery) : row.closed ? 'Closed' : 'Pending'}</Badge>],
  }))}/>;
}

export function RequestsPage() {
  const workspace = useWorkspace();
  const range = [workspace.window, workspace.start, workspace.end].join('/');
  return <RequestList key={range}/>;
}

function RequestList() {
  const [cursor, setCursor] = useState<RequestRow | undefined>();
  const [lookup, setLookup] = useState('');
  const [filters, setFilters] = useState<Record<string, string>>({});
  const { demo } = useWorkspace();
  const params = new URLSearchParams({ ...filters, ...(cursor ? { before: cursor.created_at, before_id: cursor.id } : {}) });
  const query = params.size ? '?' + params.toString() : '';
  const records = useResource('/v1/console/requests' + query, demoRequests, 'usage:read');
  const valid = /^[a-f0-9-]{36}$/i.test(lookup) || lookup === 'sample-request';
  return <Page title="Request explorer" subtitle="Inspect each logical request and its durable provider-call records.">
    <Panel title="Requests" action={<div className="inline"><input aria-label="Request accounting ID" placeholder="Accounting ID" value={lookup}
      onChange={event => setLookup(event.target.value)}/>{valid && <Link className="button secondary compact" to={'/requests/' + lookup}>Open request</Link>}</div>}>
      {!demo && <form className="inline request-filters" onSubmit={event => {
        event.preventDefault();
        const entries = [...new FormData(event.currentTarget).entries()].map(([key, value]) => [key, String(value).trim()]);
        setFilters(Object.fromEntries(entries.filter(([, value]) => value)));
        setCursor(undefined);
      }}><select aria-label="Dispatched provider" name="provider" defaultValue=""><option value="">All providers</option>
        {['openai', 'anthropic', 'gemini', 'ollama'].map(provider => <option key={provider} value={provider}>{name(provider)}</option>)}</select>
        <input aria-label="Requested model filter" name="model" placeholder="Requested model" maxLength={160}/>
        <input aria-label="Task category filter" name="task" placeholder="Task category" maxLength={40}/>
        <select aria-label="Request state" name="state" defaultValue=""><option value="">All states</option><option value="closed">Closed</option>
          <option value="open">Open</option><option value="budget_denied">Budget denied</option></select>
        <button className="button secondary">Apply filters</button></form>}
      <Resource value={records}>{data => <><RequestsTable rows={data.items}/>
        <div className="pagination">{cursor && <button className="button secondary" onClick={() => setCursor(undefined)}>First page</button>}
          {data.more && <button className="button secondary" onClick={() => setCursor(data.items.at(-1))}>Next page</button>}</div></>}</Resource>
    </Panel>
  </Page>;
}

export function RequestPage() {
  const { id = '' } = useParams();
  const { demo } = useWorkspace();
  const path = '/v1/console/request?' + new URLSearchParams({ identity: id });
  const request = useResource<RequestDetail | null>(path, id === demoRequest.id ? demoRequest : null, undefined, false);
  return <Page title="Request detail" subtitle={id}
    action={<>{!demo || id === demoRequest.id ? <Link to="/requests" className="button secondary">Request explorer</Link> : null}</>}>
    <Resource value={request}>{data => data ? <>
      <div className="metric-grid detail-metrics">
        <Kpi title="Known spend" value={money(data.financial.known_usd)} hint={'Complete: ' + money(data.settlement ? data.settlement.total : data.financial.complete_usd)} icon={<ReceiptText size={19}/>} accent="violet"/>
        <Kpi title="Verification" value={name(data.verification)} hint={data.delivery ? 'Delivery: ' + name(data.delivery) : 'Delivery evidence unavailable'}
          icon={<ShieldCheck size={19}/>} accent="mint"/>
      </div>
      <Panel title="Identifiers" note="These identifiers are available for support and trace lookup.">
        <dl className="kv"><div><dt>Request ID</dt><dd>{data.request_id}</dd></div><div><dt>Trace ID</dt><dd>{data.trace_id}</dd></div>
          <div><dt>Delivered attempt</dt><dd>{data.answer ?? 'Unavailable'}</dd></div><div><dt>Financial denial</dt><dd>{data.financial_denial ?? 'None recorded'}</dd></div>
          <div><dt>Routing decision</dt><dd>{data.decision_id ?? 'Unavailable'}</dd></div>
          <div><dt>Settlement</dt><dd>{data.settlement ? name(data.settlement.status) : 'Unavailable'}</dd></div></dl>
      </Panel>
      <Panel title="Provider attempt timeline" note="Attempt records include undispatched entries when present.">
        {data.attempts.length ? <ol className="timeline">{data.attempts.map(attempt => <li key={attempt.id}>
          <span className="timeline-node"><GitFork size={15}/></span><div><strong>{name(attempt.purpose)} · {name(attempt.provider)}</strong>
            <p>{attempt.requested_model} · {attempt.dispatched_at ? 'Dispatched ' + date(attempt.dispatched_at) : 'No dispatch recorded'}</p>
            {attempt.attribution?.reported_model && <p>Reported model {attempt.attribution.reported_model}</p>}
            {attempt.evidence?.native_usage && <p>Input tokens {attempt.evidence.native_usage.input_tokens ?? 'Unknown'} · Output tokens {attempt.evidence.native_usage.output_tokens ?? 'Unknown'}</p>}
            {attempt.evidence?.error_code && <p>{name(attempt.evidence.error_code)}</p>}
            <small>{attempt.id} {attempt.predecessor && ' · follows ' + attempt.predecessor}</small></div>
          <div className="timeline-end"><Badge tone={attempt.id === data.answer ? 'green' : ''}>{attempt.id === data.answer ? 'Delivered answer' : name(attempt.status)}</Badge>
            <span>{attempt.attribution ? money(attempt.attribution.known_usd) : 'No charge observed'}</span>
            {attempt.attribution?.correction && <small>Reconciled</small>}{attempt.reservation && <small>{name(attempt.reservation)}</small>}</div>
        </li>)}</ol> : <Notice message="No provider attempts were recorded for this request."/>}
      </Panel>
    </> : <Notice message="This request is unavailable."/>}</Resource>
  </Page>;
}
