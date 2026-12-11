import { describe, expect, it } from 'vitest';
import { STEPS, TOOLBOXES } from '../toolboxRosetta';

describe('toolbox Rosetta data', () => {
  it('gives code and a default for every step in every toolbox', () => {
    for (const step of STEPS) {
      for (const t of TOOLBOXES) {
        const e = step.entries[t.id];
        expect(e, `${step.id}/${t.id}`).toBeDefined();
        expect(e.code.trim().length).toBeGreaterThan(20);
        expect(e.byDefault.trim().length).toBeGreaterThan(10);
      }
    }
  });
  it('uses the right comment syntax for each language', () => {
    for (const step of STEPS) {
      expect(step.entries.mne.code).not.toMatch(/^\s*%/m);
      for (const id of ['eeglab', 'fieldtrip', 'brainstorm'] as const) {
        expect(step.entries[id].code, `${step.id}/${id}`).not.toMatch(/(^|\s)#\s/m);
      }
    }
  });
  it('has unique step ids', () => {
    expect(new Set(STEPS.map((s) => s.id)).size).toBe(STEPS.length);
  });
});
