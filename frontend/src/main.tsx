import { StrictMode, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, HashRouter, Link, NavLink, Navigate, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { Activity, ArrowRight, CalendarDays, CircleHelp, Clock3, Command, CreditCard, Database,
  FlaskConical, GitFork, KeyRound, LayoutGrid, ListTree, LogOut, Menu, Moon, RefreshCw, ShieldCheck,
  Sun, Wallet, X, Zap } from 'lucide-react';
import { explain, read, type ClientScope } from './api';
import type { Project, Session, WindowPreset } from './contracts';
import { demoProject } from './demo';
import { WorkspaceProvider } from './workspace';
import { Badge, Notice } from './ui';
import { CostPage, OverviewPage, RequestsPage, RequestPage } from './money-pages';
import { BudgetPage, ProvidersPage, QualityPage, RoutingPage } from './operational-pages';
import { Playground } from './playground';
import { publicDemo, requireWorkspace } from './config';
import './style.css';

const groups = [
  { label: 'Workspace', items: [
    { path: '/', name: 'Overview', icon: LayoutGrid },
    { path: '/playground', name: 'Playground', icon: FlaskConical, permission: 'inference:execute' },
    { path: '/cost', name: 'Cost analytics', icon: CreditCard, permission: 'usage:read' },
    { path: '/requests', name: 'Request explorer', icon: ListTree, permission: 'usage:read' },
    { path: '/routing', name: 'Routing decisions', icon: GitFork, permission: 'learning:read' },
    { path: '/quality', name: 'Quality analytics', icon: ShieldCheck, permission: 'quality:read' },
  ] },
  { label: 'Operations', items: [
    { path: '/budgets', name: 'Budgets', icon: Wallet, permission: 'budget:read' },
    { path: '/providers', name: 'Providers', icon: Database, permission: 'models:read' },
  ] },
];

function App() {
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem('autopilot.theme') === 'dark' ? 'dark' : 'light'; }
    catch { return 'light'; }
  });
  const [active, setActive] = useState<{ scope: ClientScope; session: Session; projects: Project[] }>();
  const [available, setAvailable] = useState<Project[]>([]);
  const [mode, setMode] = useState<'demo' | 'live' | 'connect'>(requireWorkspace ? 'connect' : 'demo');
  const [error, setError] = useState('');
  const [waiting, setWaiting] = useState(false);
  const [menu, setMenu] = useState(false);
  const [windowRange, setWindowRange] = useState<WindowPreset>('7d');
  const [dateOpen, setDateOpen] = useState(false);
  const [dates, setDates] = useState({ start: '', end: '' });
  const [revision, setRevision] = useState(0);
  const [scopeVersion, setScopeVersion] = useState(0);
  const controller = useRef<AbortController | null>(null);
  const navigate = useNavigate();
  const location = useLocation();
  const isDemo = mode === 'demo';
  const isLive = mode === 'live';
  const showLogin = !publicDemo && (mode === 'connect' || location.pathname === '/connect');
  const allowed = isDemo ? groups.flatMap(group => group.items.flatMap(item => item.permission ?? [])) : active?.session.permissions ?? [];

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('autopilot.theme', theme); } catch { /* Theme still applies to this tab. */ }
  }, [theme]);
  useEffect(() => () => controller.current?.abort(), []);

  function reset(next: 'connect' | 'demo') {
    controller.current?.abort();
    controller.current = null;
    setWaiting(false);
    setError('');
    setActive(undefined);
    setAvailable([]);
    setScopeVersion(v => v + 1);
    setMode(next);
    navigate(next === 'demo' ? '/' : '/connect', { replace: true });
  }

  async function connect(key: string, project: string | null = null, projects?: Project[]) {
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    setActive(undefined);
    setScopeVersion(v => v + 1);
    setWaiting(true);
    setError('');
    try {
      let scope: ClientScope = { key, project, signal: abort.signal };
      let session = await read<Session>(scope, '/v1/session');
      const catalog = projects ?? await read<Project[]>(scope, '/v1/projects');
      if (abort.signal.aborted) return;
      setAvailable(catalog);
      const selected = session.project ?? (catalog.length === 1 ? catalog[0].id : null);
      if (selected && !session.project) {
        scope = { ...scope, project: selected };
        session = await read<Session>(scope, '/v1/session');
      }
      if (abort.signal.aborted) return;
      setActive({ scope: { ...scope, project: session.project }, session, projects: catalog });
      setMode('live');
      if (!projects) navigate('/', { replace: true });
    } catch (failure) {
      if (abort.signal.aborted) return;
      setError(explain(failure));
      setMode('connect');
      navigate('/connect', { replace: true });
    } finally {
      if (!abort.signal.aborted) setWaiting(false);
    }
  }

  const projectName = isDemo ? demoProject.name : available.find(project => project.id === active?.session.project)?.name ?? 'Select a project';
  const routeName = groups.flatMap(group => group.items).find(item => item.path === location.pathname)?.name;
  const crumb = showLogin ? 'Connection' : routeName ?? (location.pathname.startsWith('/requests/') ? 'Request detail' : 'Overview');
  const projectMissing = isLive && !active?.session.project;
  function guard(permission: string, content: ReactNode) {
    if (isDemo || allowed.includes(permission)) return content;
    return <Notice message="This workspace does not grant access to this view." kind="error" />;
  }

  return <div className="app-shell">
    <a className="skip" href="#main-content" onClick={event => {
      if (publicDemo) {
        event.preventDefault();
        document.getElementById('main-content')?.focus();
      }
    }}>Skip to content</a>
    {menu && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMenu(false)} />}
    <aside className={'sidebar' + (menu ? ' open' : '')}>
      <Link to="/" className="brand" onClick={() => setMenu(false)}><span className="brand-mark"><Zap size={19} fill="currentColor" /></span>
        <span><strong>Autopilot</strong><small>LLM Operations</small></span></Link>
      {(!requireWorkspace || isLive) && <><div className="workspace-name"><span className="avatar">{projectName.slice(0, 1).toUpperCase()}</span><span><strong>{projectName}</strong>
        <small>{isDemo ? 'Demo environment' : 'Project workspace'}</small></span></div>
      <nav aria-label="Main navigation">{groups.map(group => <div key={group.label} className="nav-group"><h2>{group.label}</h2>
        {group.items.filter(item => !item.permission || allowed.includes(item.permission)).map(item =>
          <NavLink key={item.path} to={item.path} end={item.path === '/'} onClick={() => setMenu(false)}>
            <item.icon size={17} />{item.name}</NavLink>)}</div>)}</nav></>}
      <div className="sidebar-footer"><div className="environment"><span className={isLive ? 'online signal' : 'signal'} />
        {isLive ? 'Authenticated workspace' : isDemo ? 'Demo environment' : 'Signed out'}</div>
        {!publicDemo && (isLive ? <button className="nav-action" onClick={() => reset(requireWorkspace ? 'connect' : 'demo')}><LogOut size={17}/> Disconnect</button>
          : !requireWorkspace && <button className="nav-action" onClick={() => { reset('connect'); setMenu(false); }}><KeyRound size={17}/> Connect workspace</button>)}
        {!publicDemo && <span className="footer-help"><CircleHelp size={14}/> Keys stay in this tab’s memory.</span>}
      </div>
    </aside>
    <div className="body-shell">
      <header className="topbar">
        <div className="crumb"><button className="icon-button mobile-menu" aria-label={menu ? 'Close navigation' : 'Open navigation'} aria-expanded={menu}
          onClick={() => setMenu(!menu)}>{menu ? <X size={20}/> : <Menu size={20}/>}</button>
          <Command size={16} className="crumb-icon"/><span className="crumb-muted">Workspace</span><span className="crumb-slash">/</span><strong>{crumb}</strong></div>
        <div className="top-actions">
          {isLive && active && <label className="select-shell"><select aria-label="Project" value={active.session.project ?? ''}
            disabled={!!active.session.bound_project || waiting} onChange={event => void connect(active.scope.key, event.target.value || null, active.projects)}>
            {!active.session.project && <option value="">Select project</option>}
            {active.projects.map(project => <option value={project.id} key={project.id}>{project.name}</option>)}
          </select></label>}
          {isDemo && <Badge tone="demo"><span className="signal"/>Demo data</Badge>}
          {isLive && <Badge tone="green"><span className="signal online"/>Authenticated</Badge>}
          <button className="icon-button" aria-label={theme === 'light' ? 'Use dark theme' : 'Use light theme'}
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}>{theme === 'light' ? <Moon size={18}/> : <Sun size={18}/>}</button>
        </div>
      </header>
      <main id="main-content" tabIndex={-1}>
        {isLive && !location.pathname.startsWith('/playground') && location.pathname !== '/connect' && <div className="controls">
          <CalendarDays size={16}/><label className="sr-only" htmlFor="window">Date range</label><select id="window" value={dates.start ? 'custom' : windowRange}
            onChange={event => {
              if (event.target.value === 'custom') setDateOpen(true);
              else { setWindowRange(event.target.value as WindowPreset); setDates({ start: '', end: '' }); setDateOpen(false); }
            }}><option value="24h">Last 24 hours</option><option value="7d">Last 7 days</option><option value="30d">Last 30 days</option>
            <option value="custom">Custom UTC range</option></select>
          <button className="button secondary compact" onClick={() => setRevision(value => value + 1)}><RefreshCw size={14}/> Refresh</button>
          {dateOpen && <form className="date-form" onSubmit={event => {
            event.preventDefault();
            const form = new FormData(event.currentTarget);
            const start = String(form.get('from')), end = String(form.get('to'));
            if (start < end) { setDates({ start, end }); setDateOpen(false); }
            else event.currentTarget.querySelector<HTMLInputElement>('input[name=to]')?.focus();
          }}><label>From<input name="from" type="date" required defaultValue={dates.start}/></label>
            <label>Until (exclusive)<input name="to" type="date" required defaultValue={dates.end}/></label><button className="button">Apply</button>
            <button type="button" className="button secondary" onClick={() => setDateOpen(false)}>Close</button></form>}
        </div>}
        {showLogin
          ? <Connect waiting={waiting} error={error} onConnect={key => void connect(key)} onDemo={requireWorkspace ? undefined : () => reset('demo')} />
          : waiting ? <Notice kind="loading" message="Verifying project scope…" />
            : projectMissing ? <Notice message="Choose an authorized project in the top bar to load workspace data." />
              : <WorkspaceProvider key={scopeVersion} value={{ demo: isDemo, scope: active?.scope ?? null, permissions: allowed,
                window: windowRange, start: dates.start, end: dates.end, replay: active?.session.replay_enabled ?? false, revision }}>
                <Routes>
                  <Route path="/" element={<OverviewPage project={projectName}/>} />
                  {publicDemo && <Route path="/connect" element={<Navigate to="/" replace/>} />}
                  <Route path="/playground" element={guard('inference:execute', <Playground/>)} />
                  <Route path="/cost" element={guard('usage:read', <CostPage/>)} />
                  <Route path="/requests" element={guard('usage:read', <RequestsPage/>)} />
                  <Route path="/requests/:id" element={guard(allowed.includes('usage:read') ? 'usage:read' : 'request:read_own', <RequestPage/>)} />
                  <Route path="/routing" element={guard('learning:read', <RoutingPage/>)} />
                  <Route path="/quality" element={guard('quality:read', <QualityPage/>)} />
                  <Route path="/budgets" element={guard('budget:read', <BudgetPage/>)} />
                  <Route path="/providers" element={guard('models:read', <ProvidersPage/>)} />
                  <Route path="*" element={<Notice message="This page does not exist."/>} />
                </Routes>
              </WorkspaceProvider>}
        <footer className="main-footer"><span><Activity size={14}/> LLM Cost Autopilot</span><span><Clock3 size={13}/> {isDemo ? 'Synthetic fixture' : 'All timestamps UTC'}</span></footer>
      </main>
    </div>
  </div>;
}

function Connect({ waiting, error, onConnect, onDemo }: { waiting: boolean; error: string; onConnect: (key: string) => void; onDemo?: () => void }) {
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const input = event.currentTarget.elements.namedItem('platformKey') as HTMLInputElement;
    const key = input.value.trim();
    input.value = '';
    if (key) onConnect(key);
  }
  return <section className="panel connect-panel"><span className="kpi-icon violet"><KeyRound size={21}/></span>
    <h1>Connect workspace</h1><p>Enter an existing platform API key to open your authorized projects.</p>
    <form onSubmit={submit} autoComplete="off"><label htmlFor="platformKey">Platform API key</label>
      <input type="password" id="platformKey" name="platformKey" autoComplete="off" spellCheck={false} required maxLength={100} disabled={waiting}/>
      <p className="field-note">The key is cleared on refresh and disconnect. Provider keys are never needed here.</p>
      {error && <Notice kind="error" message={error}/>}
      <button className="button primary" disabled={waiting}>{waiting ? 'Connecting…' : 'Connect'}<ArrowRight size={16}/></button>
    </form>{onDemo && <button className="text-button" onClick={onDemo}>Open demo workspace</button>}
  </section>;
}

const Router = publicDemo ? HashRouter : BrowserRouter;
createRoot(document.getElementById('root')!).render(<StrictMode><Router><App/></Router></StrictMode>);
