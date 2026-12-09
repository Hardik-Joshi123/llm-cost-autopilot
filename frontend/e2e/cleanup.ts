import { rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { relative, resolve, sep } from 'node:path';

export default function cleanup() {
  const fixture = process.env.B24_FIXTURE_PATH;
  if (!fixture) return;
  const path = resolve(fixture);
  const parts = relative(tmpdir(), path).split(sep);
  if (parts.length === 2 && parts[0].startsWith('b24-console-') && parts[1] === 'keys.json') {
    rmSync(path, { force: true });
  }
}
