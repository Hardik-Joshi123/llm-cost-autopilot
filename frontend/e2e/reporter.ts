import { writeFileSync } from 'node:fs';
import type { FullResult, Reporter, TestCase, TestError, TestResult } from '@playwright/test/reporter';

function safe(message: string) {
  return message.replace(/llm22_[0-9a-f]{32}_[A-Za-z0-9_-]{43}/gi, '[fixture credential removed]')
    .replace(/x-fixture-control:[^\r\n]*/gi, 'X-Fixture-Control: [removed]');
}

export default class ConsoleReporter implements Reporter {
  private tests: { title: string; status: string; expected: boolean; duration: number;
    errors: string[] }[] = [];

  printsToStdio() { return true; }

  onTestEnd(test: TestCase, result: TestResult) {
    const errors = result.errors.map(error => safe(error.message ?? 'Browser test error'));
    this.tests.push({ title: test.title, status: result.status, expected: result.status === test.expectedStatus,
      duration: result.duration, errors });
    process.stdout.write(result.status + '  ' + test.title + '\n');
    for (const error of errors) process.stdout.write(error + '\n');
  }

  onError(error: TestError) {
    process.stderr.write(safe(error.message ?? 'Browser runner error') + '\n');
  }

  onEnd(result: FullResult) {
    const stats = {
      startTime: result.startTime.toISOString(), duration: result.duration,
      expected: this.tests.filter(test => test.expected && test.status === 'passed').length,
      skipped: this.tests.filter(test => test.status === 'skipped').length,
      unexpected: this.tests.filter(test => !test.expected && test.status !== 'skipped').length, flaky: 0,
    };
    if (process.env.PLAYWRIGHT_JSON_OUTPUT_FILE) {
      writeFileSync(process.env.PLAYWRIGHT_JSON_OUTPUT_FILE, JSON.stringify({ status: result.status, stats, tests: this.tests }, null, 2) + '\n');
    }
    process.stdout.write(`${stats.expected} passed, ${stats.unexpected} failed, ${stats.skipped} skipped\n`);
  }
}
