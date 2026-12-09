import { writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import process from 'node:process';
import { pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';

const [frontendDirectory, output] = process.argv.slice(2);
if (!frontendDirectory || !output) {
  throw new Error('Supply the built frontend directory and fresh results filename.');
}
const root = resolve(frontendDirectory);
const require = createRequire(join(root, 'package.json'));
const { preview } = await import(pathToFileURL(require.resolve('vite')).href.replace(/index\.cjs$/, 'dist/node/index.js'));
const { chromium } = require('@playwright/test');
const server = await preview({ configFile: false, root, preview: { host: '127.0.0.1', port: 0, strictPort: true } });
const origin = 'http://127.0.0.1:' + server.httpServer.address().port;
const routes = ['/', '/cost', '/requests', '/routing', '/quality', '/budgets', '/providers', '/playground'];
const viewports = { desktop: { width: 1440, height: 900 }, mobile: { width: 390, height: 844 } };
const cells = [];
let browser;
try {
  browser = await chromium.launch({ channel: process.platform === 'win32' ? 'msedge' : undefined, timeout: 20000 });
  for (const [device, viewport] of Object.entries(viewports)) {
    for (const path of routes) {
      const samples = [];
      for (let index = 0; index < 3; index++) {
        const context = await browser.newContext({ viewport, serviceWorkers: 'block' });
        try {
          await context.route('**/*', route => {
            const url = new URL(route.request().url());
            return url.origin === origin && !url.pathname.startsWith('/v1/') ? route.continue() : route.abort();
          });
          const page = await context.newPage();
          const started = performance.now();
          const response = await page.goto(origin + path, { waitUntil: 'load', timeout: 10000 });
          if (!response?.ok()) throw new Error('The preview returned an unsuccessful status.');
          const main = page.locator('main').first();
          await main.waitFor({ state: 'visible', timeout: 8000 });
          const visible = performance.now() - started;
          await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
          const browserMetrics = await page.evaluate(() => {
            const entry = performance.getEntriesByType('navigation')[0];
            return { dom_content_ms: entry.domContentLoadedEventEnd,
              fcp_ms: performance.getEntriesByName('first-contentful-paint')[0]?.startTime ?? null };
          });
          samples.push({ main_visible_ms: visible, ...browserMetrics });
        } finally {
          await context.close();
        }
      }
      cells.push({ device, path, samples });
    }
  }
  await writeFile(output, JSON.stringify({ mode: 'built Vite preview; local demo fixtures', browser: browser.version(),
    fresh_context_per_navigation: true, requests_to_backend: 0, cells }, null, 2) + '\n', { flag: 'wx' });
} finally {
  try {
    await browser?.close();
  } finally {
    await new Promise((resolve, reject) => server.httpServer.close(error => error ? reject(error) : resolve()));
  }
}
