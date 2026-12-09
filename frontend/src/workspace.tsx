import { useEffect, useState, createContext, useContext, type ReactNode } from 'react';
import { explain, read, type ClientScope } from './api';
import type { WindowPreset } from './contracts';

type Workspace = { demo: boolean; scope: ClientScope | null; permissions: string[]; window: WindowPreset;
  start: string; end: string; replay: boolean; revision: number };
const WorkspaceContext = createContext<Workspace | null>(null);

type Entry = { promise: Promise<unknown>; expires: number };
const reads = new WeakMap<ClientScope, Map<string, Entry>>();

function scopedRead<T>(scope: ClientScope, url: string, revision: number) {
  let cache = reads.get(scope);
  if (!cache) {
    cache = new Map();
    reads.set(scope, cache);
    scope.signal.addEventListener('abort', () => reads.delete(scope), { once: true });
  }
  const key = revision + ':' + url;
  const saved = cache.get(key);
  const now = Date.now();
  if (saved && saved.expires > now) return saved.promise as Promise<T>;
  for (const [item, entry] of cache) {
    if (entry.expires <= now || !item.startsWith(revision + ':')) cache.delete(item);
  }
  if (cache.size >= 40) cache.delete(cache.keys().next().value!);
  const entry = { expires: Infinity, promise: read<T>(scope, url, AbortSignal.timeout(30_000)) };
  cache.set(key, entry);
  void entry.promise.then(() => { entry.expires = Date.now() + 15_000; }, () => {
    if (cache.get(key) === entry) cache.delete(key);
  });
  return entry.promise;
}

export function WorkspaceProvider({ value, children }: { value: Workspace; children: ReactNode }) {
  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}
export function useWorkspace() {
  const state = useContext(WorkspaceContext);
  if (!state) throw new Error('Workspace context missing.');
  return state;
}

export function useResource<T>(path: string, fixture: T, permission?: string, withWindow = true) {
  const { demo, scope, permissions, window, start, end, revision } = useWorkspace();
  const enabled = !!scope && (!permission || permissions.includes(permission)) && !!path;
  const params = new URLSearchParams();
  if (withWindow && !start) params.set('window', window);
  if (withWindow && start && end) {
    params.set('start', new Date(start + 'T00:00:00Z').toISOString());
    params.set('end', new Date(end + 'T00:00:00Z').toISOString());
  }
  const url = params.size ? path + (path.includes('?') ? '&' : '?') + params.toString() : path;
  const [result, setResult] = useState<{ scope: ClientScope; url: string; revision: number; data?: T; error?: string }>();
  useEffect(() => {
    if (!scope || !enabled) return;
    let current = true;
    scopedRead<T>(scope, url, revision).then(data => {
      if (current && !scope.signal.aborted) setResult({ scope, url, revision, data });
    }, error => {
      if (current && !scope.signal.aborted) setResult({ scope, url, revision, error: explain(error) });
    });
    return () => { current = false; };
  }, [enabled, scope, url, revision]);
  if (demo) return { data: fixture, pending: false, error: undefined };
  if (!enabled) return { data: undefined, pending: false, error: 'Access to this view requires a selected project and the appropriate permission.' };
  const latest = result?.scope === scope && result?.url === url && result?.revision === revision ? result : undefined;
  return { data: latest?.data, pending: !latest, error: latest?.error };
}
