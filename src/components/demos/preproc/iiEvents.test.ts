import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { checkEvents, prepareEvents } from './iiEvents';

// Reference values printed by eventCheckCode (MNE-Python 1.13) on the raw ERP CORE recordings.
const data = JSON.parse(readFileSync('public/data/ii_events_erpcore.json', 'utf8'));
const run = (subject: number, problem: 'none' | 'drop' | 'dup', shift: boolean) => {
  const s = data.subjects.find((x: { subject: number }) => x.subject === subject);
  const ev = prepareEvents(s.sample, s.code, data.sfreq, problem, shift);
  return checkEvents(ev.sample, ev.code, data.sfreq);
};

describe('ERP CORE event checks', () => {
  it('participant 1 as recorded', () => {
    const r = run(1, 'none', false);
    expect([r.nStim, r.nRare, r.n201, r.n202, r.nOutside, r.nBreaks, r.nDoubled]).toEqual([200, 40, 195, 7, 0, 4, 0]);
    expect([r.noResp, r.extra, r.extraBeforeFirst, r.fast, r.slow, r.usableRare, r.usableFrequent]).toEqual([0, 2, 2, 0, 0, 35, 160]);
    expect(r.blockTotals).toEqual([40, 40, 40, 40, 40]);
  });
  it('participant 6: fast responses', () => {
    const r = run(6, 'none', false);
    expect([r.fast, r.usableRare, r.usableFrequent]).toEqual([40, 5, 118]);
  });
  it('simulated problems', () => {
    const d = run(1, 'drop', false);
    expect([d.nStim, d.nBreaks, d.nDoubled, d.extra]).toEqual([195, 9, 5, 7]);
    const u = run(1, 'dup', false);
    expect([u.nStim, u.nOutside, u.noResp]).toEqual([205, 5, 5]);
  });
});
