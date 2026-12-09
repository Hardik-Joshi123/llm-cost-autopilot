import type { ReactNode } from 'react';
import { ArrowDown, ArrowUpRight, CircleAlert, Layers3, LoaderCircle } from 'lucide-react';

export function money(value: string | null | undefined) {
  return value == null ? 'Unknown' : '$' + value;
}
export function rate(numerator: number, denominator: number) {
  return denominator ? (numerator / denominator * 100).toLocaleString('en-US', { maximumFractionDigits: 1 }) + '%' : 'Unavailable';
}
export function date(value: string | null | undefined, short = false) {
  if (!value) return '—';
  // SQLite stores some timestamps without an offset. The server ledger uses UTC.
  const stamp = /(?:Z|[+-]\d\d:\d\d)$/.test(value) ? value : value + 'Z';
  return new Intl.DateTimeFormat('en-US', short ? { month: 'short', day: 'numeric', timeZone: 'UTC' }
    : { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' }).format(new Date(stamp));
}
export function name(value: string) {
  const brands: Record<string, string> = { openai: 'OpenAI', anthropic: 'Anthropic', gemini: 'Gemini', ollama: 'Ollama' };
  return brands[value] ?? value.replaceAll('_', ' ').replace(/^./, first => first.toUpperCase());
}
export function Page({ title, subtitle, action, children }: { title: string; subtitle: string; action?: ReactNode; children: ReactNode }) {
  return <><header className="page-heading"><div><h1>{title}</h1><p>{subtitle}</p></div>{action}</header>{children}</>;
}
export function Panel({ title, note, action, children }: { title: string; note?: string; action?: ReactNode; children: ReactNode }) {
  return <section className="panel"><header className="panel-heading"><div><h2>{title}</h2>{note && <p>{note}</p>}</div>{action}</header>{children}</section>;
}
export function Badge({ children, tone = '' }: { children: ReactNode; tone?: string }) {
  return <span className={'badge ' + tone}>{children}</span>;
}
export function Kpi({ title, value, hint, icon, accent = '' }: { title: string; value: ReactNode; hint: string; icon: ReactNode; accent?: string }) {
  return <section className="kpi"><div className="kpi-top"><span>{title}</span><div className={'kpi-icon ' + accent}>{icon}</div></div>
    <strong>{value}</strong><small>{hint}</small></section>;
}
export function Notice({ message, kind = 'empty' }: { message: string; kind?: 'empty' | 'error' | 'loading' }) {
  const Icon = kind === 'error' ? CircleAlert : kind === 'loading' ? LoaderCircle : Layers3;
  return <div className={'notice ' + kind} role={kind === 'error' ? 'alert' : 'status'}><Icon size={19} />{message}</div>;
}
export function Resource<T>({ value, children }: { value: { data?: T; pending?: boolean; error?: string }; children: (data: T) => ReactNode }) {
  if (value.pending) return <Notice kind="loading" message="Loading project data…" />;
  if (value.error) return <Notice kind="error" message={value.error} />;
  if (value.data === undefined) return <Notice message="No data is available." />;
  return children(value.data);
}
export function Meter({ value, label }: { value: number; label: string }) {
  return <div className="meter-track" role="meter" aria-label={label} aria-valuenow={Math.round(value)} aria-valuemin={0} aria-valuemax={100}>
    <div style={{ width: Math.max(0, Math.min(100, value)) + '%' }} />
  </div>;
}
export function Table({ headers, rows }: { headers: string[]; rows: { key: string; cells: ReactNode[] }[] }) {
  if (!rows.length) return <Notice message="No records in this view." />;
  return <div className="table-wrap" tabIndex={0} role="region" aria-label={headers.join(', ') + ' table'}><table>
    <thead><tr>{headers.map(header => <th key={header} scope="col">{header}</th>)}</tr></thead>
    <tbody>{rows.map(row => <tr key={row.key}>{row.cells.map((cell, i) => <td key={headers[i]}>{cell}</td>)}</tr>)}</tbody>
  </table></div>;
}
export const SquareLink = ({ children }: { children: ReactNode }) => <>{children}<ArrowUpRight size={15}/></>;
export const SortLabel = ({ children }: { children: ReactNode }) => <>{children}<ArrowDown size={13}/></>;
