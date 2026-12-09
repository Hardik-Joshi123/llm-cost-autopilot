import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, call, consumeStream, parseFrame } from './api';
import { demoBudgets, demoComparison, demoCost, demoQuality } from './demo';
import { Kpi, Notice, money, rate } from './ui';
import { WorkspaceProvider, useResource } from './workspace';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('console contracts', () => {
  it('preserves exact money and unavailable denominators', () => {
    expect(money('0.000000000000000001')).toBe('$0.000000000000000001');
    expect(money(null)).toBe('Unknown');
    expect(rate(0, 0)).toBe('Unavailable');
    expect(rate(0, 1)).toBe('0%');
  });

  it('keeps synthetic financial and quality fixtures explicit', () => {
    expect(demoCost).toMatchObject({ requests: 1, attempts: 5, known_usd: '0.010', complete_usd: null,
      known_cost_attempts: 4, incomplete_attempts: 1 });
    expect(demoQuality.origin).toBe('synthetic');
    const evaluated = demoQuality.groups[0];
    expect([rate(demoQuality.delivered, demoQuality.requested), rate(evaluated.evaluated, demoQuality.delivered),
      rate(evaluated.correct, evaluated.evaluated), rate(evaluated.correct, demoQuality.requested)]).toEqual(['80%', '62.5%', '90%', '45%']);
    expect(demoComparison.candidate).toEqual({ correct: 23, population: 30, matched: 28, known: '0.00576', unknown: 2 });
    expect(demoBudgets.items.map(row => row.available)).toEqual(['7', '13']);
  });

  it('blocks redirects and disables cache with a relative scoped request', async () => {
    const fetch = vi.fn().mockResolvedValue(new Response('{}'));
    vi.stubGlobal('fetch', fetch);
    const scope = { key: 'transient', project: 'project', signal: new AbortController().signal };
    await call(scope, '/v1/session');
    const [path, init] = fetch.mock.calls[0];
    expect(path).toBe('/v1/session');
    expect(init).toMatchObject({ redirect: 'error', credentials: 'omit', cache: 'no-store' });
    expect(init.headers.get('x-project-id')).toBe('project');
    await expect(call(scope, 'https://foreign.invalid/v1/session')).rejects.toThrow('Invalid API route.');
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('projects safe HTTP errors and does not retry', async () => {
    const fetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      error_code: 'IDEMPOTENCY_CONFLICT', detail: 'private provider payload',
    }), { status: 409 }));
    vi.stubGlobal('fetch', fetch);
    const error = await call({ key: 'transient', project: null, signal: new AbortController().signal },
      '/v1/completions', { method: 'POST' }).catch(failure => failure);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.code).toBe('IDEMPOTENCY_CONFLICT');
    expect(error.message).not.toContain('private');
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it('parses fragmented SSE, comments, whitespace and a terminal event', async () => {
    expect(parseFrame(': keepalive')).toBeUndefined();
    const encoder = new TextEncoder();
    const stream = new ReadableStream({ start(controller) {
      controller.enqueue(encoder.encode('event: delta\r\ndata: {"delta":'));
      controller.enqueue(encoder.encode('"  text "}\r\n\r\nevent: final\ndata: {"outcome":"completed"}\n\n'));
      controller.close();
    } });
    const handler = vi.fn();
    await consumeStream(new Response(stream, { headers: { 'Content-Type': 'text/event-stream' } }), handler);
    expect(handler.mock.calls).toEqual([[{ event: 'delta', data: { delta: '  text ' } }],
      [{ event: 'final', data: { outcome: 'completed' } }]]);
  });

  it('does not treat EOF before a terminal event as success', async () => {
    const response = new Response('event: delta\ndata: {"delta":"partial"}\n\n', { headers: { 'Content-Type': 'text/event-stream' } });
    await expect(consumeStream(response, vi.fn())).rejects.toThrow('without a terminal event');
  });
});

describe('console components', () => {
  it('announces failures and displays explicit incomplete cost coverage', () => {
    render(<><Kpi title="Known spend" value={money('0.010')} hint="One incomplete charge" icon={<span/>}/>
      <Notice message="Request denied" kind="error"/></>);
    expect(screen.getByRole('alert').textContent).toBe('Request denied');
    expect(screen.getByText('$0.010')).toBeTruthy();
    expect(screen.getByText('One incomplete charge')).toBeTruthy();
  });

  it('isolates demo reads from the network and retains visible provenance', () => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    function Fixture() {
      const value = useResource('/v1/console/cost', { label: 'synthetic' });
      return <button>{value.data?.label}</button>;
    }
    render(<WorkspaceProvider value={{ demo: true, scope: null, permissions: [], window: '7d', start: '', end: '',
      replay: false, revision: 0 }}><Fixture/></WorkspaceProvider>);
    fireEvent.click(screen.getByRole('button', { name: 'synthetic' }));
    expect(fetch).not.toHaveBeenCalled();
  });
});
