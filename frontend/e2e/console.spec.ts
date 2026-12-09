import { expect, test, type Page } from '@playwright/test';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Fixture = { control: string; root: string; viewer: string; alpha: string; beta: string; foreign: string;
  finance: string; quality: string; budgets: string; budget_a: string; budget_b: string };
const fixture = () => JSON.parse(readFileSync(process.env.B24_FIXTURE_PATH!, 'utf8')) as Fixture;
const backend = 'http://127.0.0.1:' + Number(process.env.B24_BACKEND_PORT ?? 8764);
const artifacts = process.env.B24_ARTIFACT_DIR;
const browserErrors = new WeakMap<Page, string[]>();

test.beforeEach(({ page }) => {
  const errors: string[] = [];
  browserErrors.set(page, errors);
  page.on('pageerror', error => errors.push(error.name));
  page.on('console', message => {
    if (message.type() === 'error' && !/Failed to load resource: the server responded with a status of (401|403|404|429|503)/.test(message.text())) {
      errors.push('Unexpected browser console error');
    }
  });
});

test.afterEach(({ page }) => {
  expect(browserErrors.get(page)).toEqual([]);
});

async function shot(page: Page, name: string) {
  if (!artifacts) return;
  const dir = join(artifacts, 'b24-screenshots');
  mkdirSync(dir, { recursive: true });
  await page.screenshot({ path: join(dir, name + '.png'), animations: 'disabled', fullPage: true });
}

async function connect(page: Page, key: string) {
  await page.goto('/connect');
  await page.getByLabel('Platform API key').fill(key);
  await page.getByRole('button', { name: 'Connect', exact: true }).click();
}

async function selectProject(page: Page, name: string) {
  await page.getByLabel('Project', { exact: true }).selectOption({ label: 'Project ' + name });
  await expect(page.getByLabel('Project', { exact: true }).locator('option:checked')).toHaveText('Project ' + name);
}
function fixtureGet(path: string, headers: HeadersInit = {}) {
  const outgoing = new Headers(headers);
  outgoing.set('Connection', 'close');
  return fetch(backend + path, { headers: outgoing, redirect: 'error', signal: AbortSignal.timeout(12_000) });
}

async function control(action?: string) {
  const query = action ? '?' + new URLSearchParams({ action }) : '';
  const response = await fixtureGet('/__fixture/control' + query, { 'X-Fixture-Control': fixture().control });
  expect(response.ok).toBeTruthy();
  return response.json() as Promise<{ sdk_calls: number; records: Record<string, number> }>;
}

test('demo arithmetic, all dashboards, typography and responsive navigation', async ({ page, browser }) => {
  await page.goto('/');
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible();
  await expect(page.getByText('Demo data', { exact: true })).toBeVisible();
  await expect(page.getByText('$0.010', { exact: true }).first()).toBeVisible();
  await expect(page.getByText('80%', { exact: true }).first()).toBeVisible();
  await shot(page, 'overview-1440x900-light');
  for (const [width, height] of [[1280, 800], [1024, 768], [390, 844]]) {
    await page.setViewportSize({ width, height });
    await page.waitForFunction(() => {
      const chart = document.querySelector('.chart-container');
      const surface = chart?.querySelector('.recharts-surface');
      return chart && surface && Math.abs(chart.getBoundingClientRect().width - surface.getBoundingClientRect().width) < 2;
    });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
    await shot(page, 'overview-' + width + 'x' + height + '-light');
  }
  await page.getByRole('button', { name: 'Open navigation' }).click();
  await page.getByRole('link', { name: 'Cost analytics' }).click();
  await expect(page.getByRole('heading', { name: 'Cost analytics' })).toBeVisible();
  await expect(page.getByRole('navigation')).toBeHidden();
  await page.setViewportSize({ width: 1440, height: 900 });
  await shot(page, 'cost');
  await page.getByRole('button', { name: 'Use dark theme' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.goto('/');
  await shot(page, 'overview-1440x900-dark');
  await page.getByRole('button', { name: 'Use light theme' }).click();
  await page.goto('/requests');
  await shot(page, 'request-explorer');
  await page.getByRole('link', { name: 'sample-request' }).click();
  await expect(page.getByText('Delivered answer')).toBeVisible();
  await shot(page, 'request-detail');
  await page.goto('/routing');
  await expect(page.getByText('Candidate decision evidence')).toBeVisible();
  await shot(page, 'routing');
  await page.goto('/quality');
  await expect(page.getByText('50 / 80 · 62.5%')).toBeVisible();
  await expect(page.getByText('90%', { exact: true })).toBeVisible();
  await expect(page.getByText('45%', { exact: true })).toBeVisible();
  await expect(page.getByText('$0.00674', { exact: true })).toBeVisible();
  await expect(page.getByText('$0.00576', { exact: true })).toBeVisible();
  await shot(page, 'quality');
  await page.goto('/budgets');
  await expect(page.getByText('$13', { exact: true })).toBeVisible();
  await shot(page, 'budgets');
  await page.goto('/providers');
  await expect(page.getByText('Health unknown')).toHaveCount(4);
  await shot(page, 'providers');
  await page.goto('/playground');
  await expect(page.getByRole('button', { name: 'Run prompt' })).toBeDisabled();
  await shot(page, 'playground');
  await page.goto('/connect');
  await shot(page, 'connection');
  if (artifacts) {
    const dir = join(artifacts, 'b24-performance');
    mkdirSync(dir, { recursive: true });
    const navigation = await page.evaluate(() => {
      const value = performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming;
      return { ready_ms: value.domContentLoadedEventEnd, load_ms: value.loadEventEnd };
    });
    writeFileSync(join(dir, 'browser.json'), JSON.stringify({ browser: browser.version(), navigation }, null, 2) + '\n');
  }
});

test('authenticated console, project switch, JSON replay, feedback, SSE, and errors', async ({ page }) => {
  const keys = fixture();
  const unauthorized = await fixtureGet('/v1/console/cost');
  expect(unauthorized.status).toBe(401);
  const before = await control('normal');
  await connect(page, 'invalid-test-credential');
  await expect(page.getByRole('alert')).toContainText('rejected');
  await page.getByLabel('Platform API key').fill(keys.root);
  await page.getByRole('button', { name: 'Connect', exact: true }).click();
  await expect(page.getByText('Authenticated', { exact: true })).toBeVisible();
  await expect(page.getByLabel('Project', { exact: true }).locator('option')).toHaveCount(3);
  await selectProject(page, 'Alpha');
  await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible();
  await expect(page.getByText('No dispatched provider attempts in this window.')).toBeVisible();
  await shot(page, 'authenticated-empty');
  await page.getByLabel('Date range').selectOption('24h');
  await expect(page.getByText('No dispatched provider attempts in this window.')).toBeVisible();
  await page.getByRole('link', { name: 'Playground', exact: true }).click();
  await page.getByLabel('Prompt', { exact: true }).fill('Offline browser fixture.');
  await page.getByRole('button', { name: 'Run prompt' }).click();
  await expect(page.getByLabel('Generated output')).toContainText('<img src=x');
  expect(await page.evaluate(() => '__unsafe' in window)).toBeFalsy();
  await expect(page.getByRole('button', { name: 'Helpful', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Helpful', exact: true }).click();
  await expect(page.getByText('Satisfaction feedback recorded.')).toBeVisible();
  await page.getByRole('button', { name: 'Replay last JSON' }).click();
  await expect(page.getByLabel('Generated output')).toContainText('Synthetic answer.');
  expect((await control()).sdk_calls - before.sdk_calls).toBe(1);
  await page.getByRole('link', { name: 'View request accounting' }).click();
  await expect(page.getByText('Provider attempt timeline')).toBeVisible();
  const detail = new URL(page.url()).pathname;
  await selectProject(page, 'Beta');
  await expect(page.getByRole('alert')).toContainText('unavailable in the selected project');
  await selectProject(page, 'Alpha');
  await expect(page.getByText('Provider attempt timeline')).toBeVisible();
  expect(new URL(page.url()).pathname).toBe(detail);

  let release!: () => void;
  const held = new Promise<void>(resolve => { release = resolve; });
  let started!: () => void;
  const intercepted = new Promise<void>(resolve => { started = resolve; });
  await page.route('**/v1/console/cost?*', async route => {
    if (route.request().headers()['x-project-id'] !== keys.alpha) return route.continue();
    const result = await route.fetch();
    started();
    await held;
    await route.fulfill({ response: result }).catch(() => undefined);
  });
  await page.getByRole('link', { name: 'Cost analytics', exact: true }).click();
  await intercepted;
  await selectProject(page, 'Beta');
  await expect(page.getByText('No dispatched provider attempts in this window.')).toBeVisible();
  release();
  await expect(page.getByText('No dispatched provider attempts in this window.')).toBeVisible();
  await page.unroute('**/v1/console/cost?*');
  await selectProject(page, 'Alpha');

  await page.getByRole('link', { name: 'Playground', exact: true }).click();
  await page.getByLabel('Prompt', { exact: true }).fill('Offline streaming fixture.');
  await page.getByLabel('Stream response (SSE)').check();
  await control('slow');
  await page.getByRole('button', { name: 'Run prompt' }).click();
  await expect(page.getByText('Streaming', { exact: true })).toBeVisible();
  await expect(page.getByLabel('Generated output')).toContainText('Synthetic answer.');
  await page.getByRole('button', { name: 'Cancel', exact: true }).click();
  await expect(page.getByText('Cancelled in browser', { exact: false })).toBeVisible();
  await control('normal');
  await page.getByRole('button', { name: 'Run prompt' }).click();
  await expect(page.getByRole('link', { name: 'View request accounting' })).toBeVisible();

  await page.getByLabel('Stream response (SSE)').uncheck();
  await control('rate');
  await page.getByRole('button', { name: 'Run prompt' }).click();
  await expect(page.getByLabel('Generated output')).toContainText('Synthetic answer.');
  await page.getByRole('button', { name: 'Run prompt' }).click();
  await expect(page.getByRole('alert')).toContainText('request limit was reached');
  await expect(page.getByRole('alert')).toContainText('Retry after');
  await shot(page, 'authenticated-rate-limit');
  await control('unavailable');
  await page.getByRole('button', { name: 'Run prompt' }).click();
  await expect(page.getByRole('alert')).toContainText('backend could not complete');
  await control('normal');
  const end = await control();
  expect(end.sdk_calls - before.sdk_calls).toBe(4);
  const permission = await fixtureGet('/v1/session', {
    Authorization: 'Bearer ' + keys.root, 'X-Project-ID': keys.foreign,
  });
  expect(permission.status).toBe(403);
  const storage = await page.evaluate(async () => ({
    local: JSON.stringify(localStorage), session: JSON.stringify(sessionStorage),
    cookies: document.cookie, caches: typeof caches === 'undefined' ? [] : await caches.keys(),
    idb: typeof indexedDB.databases === 'function' ? await indexedDB.databases() : [],
  }));
  expect(Object.keys(JSON.parse(storage.local) as object)).toEqual(['autopilot.theme']);
  expect(storage.session).toBe('{}');
  expect(storage.cookies).toBe('');
  expect(storage.caches).toEqual([]);
  expect(storage.idb).toEqual([]);
  await page.getByRole('button', { name: 'Disconnect' }).click();
  await expect(page.getByText('Demo data', { exact: true })).toBeVisible();
  if (artifacts) {
    const dir = join(artifacts, 'b24-security');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'browser-integration.json'), JSON.stringify({ before, end,
      anonymous: unauthorized.status, crossOrganization: permission.status, persistentKeyFound: false }, null, 2) + '\n');
  }
});

test('real scoped read endpoints render synthetic ledger, quality and budget arithmetic', async ({ page }) => {
  const keys = fixture();
  const before = await control();
  await connect(page, keys.finance);
  await page.getByRole('link', { name: 'Cost analytics', exact: true }).click();
  await expect(page.getByText(/^\$0\.0100*$/).first()).toBeVisible();
  await expect(page.getByText('1 attempt with incomplete cost')).toBeVisible();
  await expect(page.getByText('Complete expenditure')).toContainText('Unknown');
  await expect(page.getByRole('row').filter({ hasText: 'Reference' }).last()).toContainText('Unknown');
  await shot(page, 'authenticated-cost-precision');
  await page.getByRole('link', { name: 'Routing decisions', exact: true }).click();
  await expect(page.getByText('Candidate decision evidence')).toBeVisible();
  await expect(page.getByText('Scoped b20 history · synthetic')).toBeVisible();
  const adjustments = page.getByText('Adaptive scoring and historical coverage');
  await expect(adjustments).toBeVisible();
  await adjustments.click();
  await expect(page.getByRole('cell', { name: 'Insufficient', exact: true }).first()).toBeVisible();
  const financial = await fixtureGet('/v1/console/cost', { Authorization: 'Bearer ' + keys.finance });
  expect(financial.status).toBe(200);
  const cost = await financial.json();
  expect(cost).toMatchObject({ requests: 1, attempts: 5, known_cost_attempts: 4, incomplete_attempts: 1, complete_usd: null });
  const usdMicros = (value: string) => {
    const [whole, fraction = ''] = value.split('.');
    return BigInt(whole + fraction.padEnd(6, '0'));
  };
  expect(usdMicros(cost.known_usd)).toBe(10000n);
  for (const dimension of [cost.by_provider, cost.by_purpose, cost.by_reported_model]) {
    expect(Object.values(dimension as Record<string, string>).reduce((sum, value) => sum + usdMicros(value), 0n)).toBe(10000n);
  }
  await shot(page, 'authenticated-routing');
  await connect(page, keys.quality);
  await page.getByRole('link', { name: 'Quality analytics', exact: true }).click();
  await page.getByLabel('Evidence origin').selectOption('synthetic');
  await expect(page.getByText('50 / 80 · 62.5%')).toBeVisible();
  await expect(page.getByText('90%', { exact: true })).toBeVisible();
  await expect(page.getByText('45%', { exact: true })).toBeVisible();
  await shot(page, 'authenticated-quality-coverage');
  await connect(page, keys.budgets);
  await selectProject(page, 'Budget A');
  await page.getByRole('link', { name: 'Budgets', exact: true }).click();
  await expect(page.getByText(/^\$7(?:\.0+)?$/, { exact: true })).toBeVisible();
  await selectProject(page, 'Budget B');
  await expect(page.getByText(/^\$13(?:\.0+)?$/, { exact: true })).toBeVisible();
  await expect(page.getByText(/^\$10(?:\.0+)?$/, { exact: true })).toHaveCount(0);
  await selectProject(page, 'Budget exposure');
  await expect(page.getByText(/Protected unresolved exposure \$2/)).toBeVisible();
  await expect(page.getByText(/^\$4(?:\.0+)?$/, { exact: true })).toBeVisible();
  await expect(page.getByRole('row').filter({ hasText: 'Commitment' })).toContainText('50%');
  await shot(page, 'authenticated-budget-exposure');
  const foreign = await fixtureGet('/v1/console/budgets', {
    Authorization: 'Bearer ' + keys.budget_a, 'X-Project-ID': keys.budget_b,
  });
  expect(foreign.status).toBe(403);
  const after = await control();
  expect(after.sdk_calls).toBe(before.sdk_calls);
  if (artifacts) {
    const finance = join(artifacts, 'b24-financial-accuracy');
    const quality = join(artifacts, 'b24-quality-accuracy');
    const contracts = join(artifacts, 'b24-api-contracts');
    mkdirSync(finance, { recursive: true });
    mkdirSync(quality, { recursive: true });
    mkdirSync(contracts, { recursive: true });
    const reply = await fixtureGet('/openapi.json', { Authorization: 'Bearer ' + keys.finance });
    expect(reply.status).toBe(200);
    const schema = await reply.json();
    const paths = Object.fromEntries(Object.entries(schema.paths).filter(([path]) => path.startsWith('/v1/console/') ||
      ['/v1/session', '/v1/projects', '/v1/completions', '/v1/models', '/v1/requests/{identity}/feedback'].includes(path)));
    writeFileSync(join(contracts, 'openapi.json'), JSON.stringify({ openapi: schema.openapi, paths,
      components: schema.components }, null, 2) + '\n');
    writeFileSync(join(finance, 'scoped-fixture.json'), JSON.stringify({ cost: cost.known_usd,
      complete: cost.complete_usd, attempts: cost.attempts, known: cost.known_cost_attempts, incomplete: cost.incomplete_attempts,
      foreignBudget: foreign.status, sdkCalls: after.sdk_calls - before.sdk_calls }, null, 2) + '\n');
    writeFileSync(join(quality, 'scoped-fixture.json'), JSON.stringify({ requested: 100, delivered: 80,
      evaluated: 50, correct: 45, incorrect: 5, provenance: 'synthetic' }, null, 2) + '\n');
  }
});

test('insufficient permissions hide navigation and protect direct pages', async ({ page }) => {
  const key = fixture().viewer;
  await connect(page, key);
  await expect(page.getByText('Authenticated', { exact: true })).toBeVisible();
  await expect(page.getByRole('link', { name: 'Quality analytics', exact: true })).toHaveCount(0);
  const response = await fixtureGet('/v1/console/quality', { Authorization: 'Bearer ' + key });
  expect(response.status).toBe(403);
  await page.evaluate(() => { history.pushState(null, '', '/quality'); window.dispatchEvent(new PopStateEvent('popstate')); });
  await expect(page.getByRole('alert')).toContainText('does not grant access');
});
