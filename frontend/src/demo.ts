import type { Budgets, Catalog, Cost, Finance, Providers, Quality, RequestDetail, RequestRow, Routing } from './contracts';

export const demoProject = { id: 'demo', name: 'Sample workspace' };
const base: Finance = { known_usd: '0.010', complete_usd: null, protected_usd: null,
  known_cost_attempts: 4, incomplete_attempts: 1, corrected_attempts: 0,
  by_provider: { OpenAI: '0.005', Anthropic: '0.005' }, by_reported_model: {},
  by_purpose: { original: '0.004', retry: '0.001', judge: '0.002', escalation: '0.003' } };
export const demoCost: Cost = { ...base, requests: 1, attempts: 5, start: '2026-11-30T00:00:00Z', end: '2026-12-07T00:00:00Z',
  purposes: [...Object.entries(base.by_purpose), ['reference', null]].map(([purpose, value]) => ({
    ...base, purpose: purpose!, attempts: 1, known_cost_attempts: value === null ? 0 : 1,
    incomplete_attempts: value === null ? 1 : 0, known_usd: value, complete_usd: value,
  })),
  series: ['0.004', '0.001', '0.002', '0.003', null].map((amount, index) => ({
    ...base, at: `2026-12-0${index + 1}T00:00:00Z`, known_usd: amount,
    complete_usd: amount, incomplete_attempts: amount === null ? 1 : 0,
  })),
  models: [
    { ...base, provider: 'OpenAI', requested: 'gpt-4o-mini', reported: 'gpt-4o-mini', attempts: 2,
      known_usd: '0.005', complete_usd: '0.005', known_cost_attempts: 2, incomplete_attempts: 0 },
    { ...base, provider: 'Anthropic', requested: 'claude-sonnet', reported: 'claude-sonnet', attempts: 2,
      known_usd: '0.005', complete_usd: '0.005', known_cost_attempts: 2, incomplete_attempts: 0 },
    { ...base, provider: 'Gemini', requested: 'gemini-flash', reported: null, attempts: 1,
      known_usd: null, complete_usd: null, known_cost_attempts: 0, incomplete_attempts: 1 },
  ],
};
export const demoQuality: Quality = { origin: 'synthetic', requested: 100, delivered: 80, replacements: 8,
  groups: [{ method: 'deterministic', metric: 'Exact match', evaluator: 'Sample evaluator',
    rubric: 'Fixture v1', reference: 'Synthetic reference', population: 'Demo workload', provenance: 'synthetic',
    scale: [0, 1], evaluated: 50, correct: 45, incorrect: 5 }] };
export const demoComparison = {
  control: { correct: 24, population: 30, matched: 28, known: '0.00674', unknown: 2 },
  candidate: { correct: 23, population: 30, matched: 28, known: '0.00576', unknown: 2 },
};
const requestId = 'sample-request';
export const demoRequests: { items: RequestRow[]; more: boolean } = { more: false, items: [
  { id: requestId, created_at: '2026-12-04T12:31:04Z', attempts: 5, closed: true, verification: 'completed',
    delivery: 'delivered', financial_denial: null },
] };
export const demoRequest: RequestDetail = { id: requestId, request_id: requestId, trace_id: 'sample-trace',
  created_at: demoRequests.items[0].created_at, verification: 'completed', delivery: 'delivered', answer: 'sample-4',
  financial_denial: null, financial: base,
  attempts: ['original', 'retry', 'judge', 'escalation', 'reference'].map((purpose, index) => ({
    id: 'sample-' + (index + 1), sequence: index + 1, purpose, provider: ['OpenAI', 'OpenAI', 'Anthropic', 'Anthropic', 'Gemini'][index],
    requested_model: ['gpt-4o-mini', 'gpt-4o-mini', 'claude-sonnet', 'claude-sonnet', 'gemini-flash'][index],
    status: 'completed', dispatched_at: '2026-12-04T12:31:04Z', finalized_at: '2026-12-04T12:31:05Z',
    reservation: null, predecessor: index ? 'sample-' + index : null, attribution: {
      known_usd: base.by_purpose[purpose] ?? null, complete_usd: base.by_purpose[purpose] ?? null,
      reported_model: null, correction: null,
    },
  })),
};
export const demoRouting: Routing = { more: false, items: [{
  dispatched_at: '2026-12-04T12:31:04Z', status: 'completed', adaptive: { version: 'Sample policy v2', experiment: null },
  decision: { id: 'sample-decision', mode: 'intelligent', method: 'ranking', at: '2026-12-04T12:31:03Z',
    unavailable: null, accounting_id: requestId, execution_target: { alias: 'gpt-4o-mini' }, hypothetical: null,
    ranking: { policy: { id: 'sample-cost-qualified', version: '2' }, fingerprint: 'synthetic-fixture', status: 'ranked',
      reason_codes: [], candidates: [
        { eligibility: { alias: 'gpt-4o-mini', state: 'eligible' }, status: 'ranked', rank: 1, reasons: [],
          objectives: [{ objective: 'latency', value: '420', method: 'synthetic', evidence_status: 'sample' }] },
        { eligibility: { alias: 'claude-sonnet', state: 'eligible' }, status: 'ranked', rank: 2, reasons: [],
          objectives: [{ objective: 'cost', value: '0.003', method: 'synthetic' }] },
      ],
    },
  },
}] };
export const demoBudgets: Budgets = { more: false, items: [
  { id: 'sample-a', start: '2026-12-01T00:00:00Z', end: '2027-01-01T00:00:00Z', capacity: '10',
    settled: '3', reserved: '0', exposed: '0', available: '7', blocked: false, pending_warnings: 0,
    warnings: [], more_decisions: false, decisions: [
      { id: 'sample-denial', request: null, result: 'denied', reason: 'Proposed $8 hold exceeds $7 available',
        at: '2026-12-04T12:34:00Z' },
    ] },
  { id: 'sample-b', start: '2026-12-01T00:00:00Z', end: '2027-01-01T00:00:00Z', capacity: '20',
    settled: '7', reserved: '0', exposed: '0', available: '13', blocked: false, pending_warnings: 0,
    warnings: [], decisions: [], more_decisions: false },
] };
export const demoProviders: Providers = { configured: ['openai', 'anthropic', 'gemini'], evidence_permitted: true, evidence: [] };
export const demoCatalog: Catalog = { models: [
  { id: 'gpt-4o-mini', provider: 'openai', quality_tier: 1, model_capabilities: { text: 'supported', streaming: 'supported' } },
  { id: 'claude-sonnet', provider: 'anthropic', quality_tier: 2, model_capabilities: { text: 'supported', streaming: 'supported' } },
  { id: 'gemini-flash', provider: 'gemini', quality_tier: 1, model_capabilities: { text: 'supported' } },
] };
