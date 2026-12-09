import { defineConfig } from '@playwright/test';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

process.env.B24_FIXTURE_PATH ??= join(mkdtempSync(join(tmpdir(), 'b24-console-')), 'keys.json');
function port(name: string, fallback: number) {
  const value = Number(process.env[name] ?? fallback);
  if (!Number.isInteger(value) || value < 1 || value > 65535) throw new Error('Invalid ' + name);
  return value;
}

const backendPort = port('B24_BACKEND_PORT', 8764);
const frontendPort = port('B24_FRONTEND_PORT', 4174);
const backend = 'http://127.0.0.1:' + backendPort;
const frontend = 'http://127.0.0.1:' + frontendPort;

export default defineConfig({
  testDir: './e2e', workers: 1, retries: 0, timeout: 90_000,
  globalTeardown: './e2e/cleanup.ts',
  reporter: './e2e/reporter.ts',
  use: { baseURL: frontend, channel: process.env.B24_BROWSER_CHANNEL ?? (process.platform === 'win32' ? 'msedge' : undefined),
    viewport: { width: 1440, height: 900 }, trace: 'off', screenshot: 'off', video: 'off' },
  webServer: [
    { command: `python -B scripts/run_b24_console_fixture.py --port ${backendPort}`, cwd: resolve('..'), url: backend + '/__fixture/ready',
      timeout: 120_000, reuseExistingServer: false, env: { B24_FIXTURE_PATH: process.env.B24_FIXTURE_PATH,
        OPENAI_API_KEY: '', ANTHROPIC_API_KEY: '', GOOGLE_API_KEY: '', GEMINI_API_KEY: '',
        OMP_NUM_THREADS: '1', OPENBLAS_NUM_THREADS: '1', MKL_NUM_THREADS: '1' } },
    { command: `npm run dev -- --port ${frontendPort} --strictPort`, url: frontend, reuseExistingServer: false,
      env: { B24_BACKEND_URL: backend } },
  ],
});
