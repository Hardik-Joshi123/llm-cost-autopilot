import { useEffect, useRef, useState, type FormEvent } from 'react';
import { ArrowRight, CircleStop, FlaskConical, Play, Repeat2, ThumbsDown, ThumbsUp } from 'lucide-react';
import { Link } from 'react-router-dom';
import { ApiError, call, consumeStream, explain, read } from './api';
import { publicDemo } from './config';
import type { RequestDetail } from './contracts';
import { Badge, Notice, Page, Panel, money } from './ui';
import { useWorkspace } from './workspace';

type Result = { output: string; state: string; details?: Record<string, unknown>; accounting?: string; answer?: string };
type Replay = { body: string; key: string };
const errStates: Record<string, string> = {
  IDEMPOTENCY_CONFLICT: 'This idempotency key belongs to different request input.',
  IDEMPOTENCY_IN_PROGRESS: 'The original request is still running.',
  IDEMPOTENCY_FAILED: 'The original execution failed and the key cannot be reused.',
  IDEMPOTENCY_REPLAY_UNAVAILABLE: 'The replay result is no longer available.',
  IDEMPOTENCY_RECONCILIATION_REQUIRED: 'The original attempt needs reconciliation before any further action.',
};

function field(input: Record<string, unknown> | undefined, key: string) {
  return typeof input?.[key] === 'string' ? input[key] : '';
}

function accounting(input: Record<string, unknown>, response: Response) {
  const header = response.headers.get('X-Accounting-ID');
  if (header) return header;
  const data = input.financial;
  if (data && typeof data === 'object' && 'request_accounting' in data) {
    const requestAccounting = data.request_accounting;
    if (requestAccounting && typeof requestAccounting === 'object' && 'accounting_id' in requestAccounting
        && typeof requestAccounting.accounting_id === 'string') return requestAccounting.accounting_id;
  }
}

export function Playground() {
  const workspace = useWorkspace();
  const [mode, setMode] = useState<'text' | 'messages'>('text');
  const [prompt, setPrompt] = useState('');
  const [messages, setMessages] = useState('[{"role":"user","content":""}]');
  const [system, setSystem] = useState('');
  const [stream, setStream] = useState(false);
  const [maximum, setMaximum] = useState('128');
  const [temperature, setTemperature] = useState('');
  const [stops, setStops] = useState('');
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<Result>();
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');
  const aborter = useRef<AbortController | null>(null);
  const replay = useRef<Replay | null>(null);

  useEffect(() => () => aborter.current?.abort(), []);

  async function run(body: string, key?: string) {
    if (aborter.current || !workspace.scope) return;
    const scope = workspace.scope;
    const abort = new AbortController();
    aborter.current = abort;
    setPending(true);
    setError('');
    setFeedback('');
    setResult({ output: '', state: 'Running' });
    let output = '';
    let finished: Result | undefined;
    try {
      const response = await call(scope, '/v1/completions', {
        method: 'POST', signal: abort.signal, body,
        headers: { 'Content-Type': 'application/json', Accept: stream ? 'text/event-stream' : 'application/json',
          ...(key ? { 'Idempotency-Key': key } : {}) },
      });
      if (stream) {
        await consumeStream(response, event => {
          if (abort.signal.aborted || scope.signal.aborted) return;
          if (event.event === 'delta') {
            output += field(event.data, 'delta');
            setResult({ output, state: 'Streaming' });
          } else {
            const code = field(event.data, 'error_code');
            finished = { output, state: event.event === 'error' ? 'Stream failed · output may be partial' :
              field(event.data, 'outcome') || 'Finished', details: event.data, accounting: accounting(event.data, response) };
            if (code && /^[A-Z0-9_]{1,60}$/.test(code)) setError('Stream failed (' + code + ').');
          }
        });
      } else {
        const payload = await response.json() as Record<string, unknown>;
        output = field(payload, 'output');
        const { output: _, ...details } = payload;
        void _;
        finished = { output, state: field(payload, 'outcome') || 'Finished', details, accounting: accounting(payload, response) };
      }
      if (!finished || abort.signal.aborted || scope.signal.aborted) return;
      setResult(finished);
      const id = finished.accounting;
      if (id && workspace.permissions.includes('feedback:submit') &&
          workspace.permissions.some(permission => permission === 'request:read_own' || permission === 'usage:read')) {
        const detail = await read<RequestDetail>(scope, '/v1/console/request?' + new URLSearchParams({ identity: id }), abort.signal).catch(() => null);
        const answer = detail?.answer;
        if (answer && ['json_sent', 'sse_terminal'].includes(detail.delivery ?? '') && !abort.signal.aborted && !scope.signal.aborted) {
          setResult({ ...finished, answer });
        }
      }
    } catch (failure) {
      if (scope.signal.aborted) return;
      if (abort.signal.aborted) {
        setResult({ output, state: 'Cancelled in browser · server settlement can continue' });
      } else {
        const message = failure instanceof ApiError ? errStates[failure.code] ?? (failure.code.startsWith('BUDGET_')
          ? 'The budget could not authorize this request (' + failure.code + ').' : explain(failure))
          : stream ? 'Stream interrupted or unavailable. Any displayed output may be partial.' : explain(failure);
        setError(message);
        setResult({ output, state: 'Execution not confirmed' });
      }
    } finally {
      if (aborter.current === abort) aborter.current = null;
      if (!scope.signal.aborted) setPending(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (pending || workspace.demo) return;
    try {
      const content: unknown = mode === 'messages' ? JSON.parse(messages) : undefined;
      if (mode === 'messages' && (!Array.isArray(content) || !content.length)) throw new Error('Invalid messages.');
      if (mode === 'text' && !prompt.trim()) throw new Error('Blank prompt.');
      const body = JSON.stringify({
        ...(mode === 'text' ? { prompt } : { messages: content }), stream,
        ...(system ? { system_instruction: system } : {}), ...(maximum ? { max_tokens: Number(maximum) } : {}),
        ...(temperature ? { temperature: Number(temperature) } : {}),
        ...(stops ? { stop_sequences: stops.split('\n').filter(Boolean) } : {}),
      });
      const key = !stream && workspace.replay ? crypto.randomUUID() : undefined;
      replay.current = key ? { body, key } : null;
      void run(body, key);
    } catch {
      setError('Enter a nonempty prompt or a valid JSON array of messages.');
    }
  }

  async function vote(value: 'positive' | 'negative') {
    if (!workspace.scope || !result?.accounting || !result.answer || feedback) return;
    const scope = workspace.scope;
    setFeedback('Submitting…');
    try {
      await call(scope, '/v1/requests/' + encodeURIComponent(result.accounting) + '/feedback', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ answer: result.answer, value, metric: 'satisfaction', reason: 'other' }),
      });
      if (!scope.signal.aborted) setFeedback('Satisfaction feedback recorded.');
    } catch (failure) {
      if (!scope.signal.aborted) setFeedback(explain(failure));
    }
  }

  return <Page title="Playground" subtitle="Run an explicit completion in your selected project and inspect its response.">
    <div className="two-grid playground-grid"><Panel title="Request" note="The gateway selects an eligible model for this input.">
      {workspace.demo && <div className="information"><FlaskConical size={16}/>{publicDemo
        ? 'The public demo uses sample data. Inference is available in the local workspace.'
        : <>Demo mode cannot send inference. <Link to="/connect">Connect a workspace</Link></>}</div>}
      <form onSubmit={submit} className="stack-form">
        <div className="segment" aria-label="Request input mode">
          <button type="button" aria-pressed={mode === 'text'} onClick={() => setMode('text')}>Prompt</button>
          <button type="button" aria-pressed={mode === 'messages'} onClick={() => setMode('messages')}>Messages</button>
        </div>
        {mode === 'text' ? <label>Prompt<textarea required maxLength={100000} rows={6} value={prompt}
          onChange={event => setPrompt(event.target.value)} placeholder="Ask a question or enter a task…"/></label>
          : <label>Messages (JSON)<textarea required maxLength={110000} rows={6} value={messages}
            onChange={event => setMessages(event.target.value)} spellCheck={false}/></label>}
        <label>System instruction <small>optional</small><textarea rows={2} maxLength={100000} value={system}
          onChange={event => setSystem(event.target.value)}/></label>
        <div className="two-grid"><label>Max output tokens<input type="number" min="1" step="1" value={maximum}
          onChange={event => setMaximum(event.target.value)}/></label>
          <label>Temperature<input type="number" min="0" max="2" step="any" value={temperature}
            onChange={event => setTemperature(event.target.value)}/></label></div>
        <details><summary>Stop sequences</summary><label>One sequence per line<textarea value={stops}
          onChange={event => setStops(event.target.value)} rows={2}/></label></details>
        <label className="inline"><input type="checkbox" checked={stream} disabled={pending}
          onChange={event => setStream(event.target.checked)}/> Stream response (SSE)</label>
        <div className="heading-actions"><button className="button primary" disabled={workspace.demo || pending}><Play size={16}/> Run prompt</button>
          {pending && <button type="button" className="button secondary" onClick={() => aborter.current?.abort()}><CircleStop size={16}/> Cancel</button>}
          {!stream && workspace.replay && <button type="button" className="button secondary" disabled={pending || !replay.current}
            onClick={() => { const item = replay.current; if (item) void run(item.body, item.key); }}><Repeat2 size={16}/> Replay last JSON</button>}</div>
        <p className="note">{stream ? 'SSE has no replay. Cancelling can still leave a provider charge.'
          : workspace.replay ? 'Replay uses the exact previous JSON request and its original key.'
            : 'Durable JSON replay is unavailable in this workspace.'}</p>
      </form>
    </Panel><Panel title="Response" note="Output is rendered as plain text.">
      {error && <Notice kind="error" message={error}/>}
      {!result ? <Notice message="Run a prompt to see the model response here."/> : <div className="response-box">
        <Badge tone={error ? 'warn' : 'violet'}>{result.state}</Badge>
        {result.output && <pre className="output" aria-label="Generated output">{result.output}</pre>}
        {result.accounting && <Link className="text-button" to={'/requests/' + encodeURIComponent(result.accounting)}>View request accounting <ArrowRight size={14}/></Link>}
        {result.details && <details><summary>Response metadata</summary><pre>{JSON.stringify(result.details, null, 2)}</pre></details>}
        {result.details && <p className="note">Cost estimates and request-wide amounts are reported separately in metadata. {money(null)} amounts remain unknown.</p>}
        {result.answer && <div className="heading-actions">
          <button type="button" className="button secondary" disabled={!!feedback} onClick={() => void vote('positive')}><ThumbsUp size={16}/> Helpful</button>
          <button type="button" className="button secondary" disabled={!!feedback} onClick={() => void vote('negative')}><ThumbsDown size={16}/> Unhelpful</button>
        </div>}
        {!!feedback && <p role="status">{feedback}</p>}
      </div>}
    </Panel></div>
  </Page>;
}
