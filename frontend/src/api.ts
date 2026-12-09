import { publicDemo } from './config';

export class ApiError extends Error {
  constructor(readonly status: number, readonly code: string = '', readonly retryAfter: string | null = null) {
    super(status === 401 ? 'Your key was rejected or expired. Reconnect to continue.'
      : status === 403 ? 'This key does not have access to this project or view.'
      : status === 404 ? 'This record or feature is unavailable in the selected project.'
      : status === 422 ? 'The server could not validate this request. Check the inputs or narrow the date range.'
      : status === 429 ? 'The request limit was reached. Wait before trying again.'
      : status === 409 ? 'This operation conflicts with an existing request or replay.'
      : status === 402 ? 'The request was denied by the budget policy.'
      : status >= 500 ? 'The backend could not complete the request.'
      : 'The request could not be completed.');
  }
}

export type ClientScope = { key: string; project: string | null; signal: AbortSignal };

export async function call(scope: ClientScope, path: string, init: RequestInit = {}): Promise<Response> {
  if (publicDemo) throw new Error('The public demo has no backend connection.');
  if (!/^\/v1\/[\w/-]+(?:\?.*)?$/.test(path) || path.includes('..')) throw new Error('Invalid API route.');
  const headers = new Headers(init.headers);
  headers.set('Authorization', 'Bearer ' + scope.key);
  if (scope.project) headers.set('X-Project-ID', scope.project);
  const signal = init.signal ? AbortSignal.any([scope.signal, init.signal]) : scope.signal;
  const response = await fetch(path, { ...init, headers, signal, cache: 'no-store', credentials: 'omit',
    redirect: 'error', referrerPolicy: 'no-referrer' });
  if (!response.ok) {
    const problem: unknown = await response.json().catch(() => null);
    const code = problem && typeof problem === 'object' && 'error_code' in problem ? problem.error_code : '';
    throw new ApiError(response.status, typeof code === 'string' && /^[A-Za-z0-9_]{1,60}$/.test(code) ? code : '',
      response.headers.get('Retry-After'));
  }
  return response;
}

export async function read<T>(scope: ClientScope, path: string, signal?: AbortSignal): Promise<T> {
  return (await call(scope, path, { signal })).json() as Promise<T>;
}

export type StreamEvent = { event: 'delta' | 'final' | 'error'; data: Record<string, unknown> };

export function parseFrame(frame: string): StreamEvent | undefined {
  let event: string | undefined;
  const lines: string[] = [];
  for (const line of frame.split(/\r?\n/)) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    if (line.startsWith('data:')) lines.push(line.slice(5).replace(/^ /, ''));
  }
  if (event !== 'delta' && event !== 'final' && event !== 'error') return;
  const data: unknown = JSON.parse(lines.join('\n'));
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('Invalid stream event.');
  return { event, data: data as Record<string, unknown> };
}

export async function consumeStream(response: Response, receive: (event: StreamEvent) => void) {
  if (!response.body || !response.headers.get('content-type')?.startsWith('text/event-stream')) {
    throw new Error('The server did not return an event stream.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) throw new Error('The stream ended without a terminal event. Output may be partial.');
      buffer += decoder.decode(value, { stream: true });
      let boundary = /\r?\n\r?\n/.exec(buffer);
      while (boundary) {
        const event = parseFrame(buffer.slice(0, boundary.index));
        buffer = buffer.slice(boundary.index + boundary[0].length);
        if (event) {
          receive(event);
          if (event.event !== 'delta') return;
        }
        boundary = /\r?\n\r?\n/.exec(buffer);
      }
      if (buffer.length > 262144) throw new Error('The stream frame exceeded the supported size.');
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

export function explain(error: unknown): string {
  if (error instanceof ApiError) return error.message + (error.retryAfter && /^\d+$/.test(error.retryAfter)
    ? ' Retry after ' + error.retryAfter + ' seconds.' : '');
  return 'Could not connect to the backend. Check the connection and try again.';
}
