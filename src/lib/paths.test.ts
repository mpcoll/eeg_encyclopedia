import { describe, expect, it } from 'vitest';
import { url } from './paths';

const base = import.meta.env.BASE_URL.replace(/\/$/, '');

describe('url', () => {
  it('adds a trailing slash to page paths', () => {
    expect(url('reference/glossary')).toBe(`${base}/reference/glossary/`);
    expect(url('/analysis/itc/')).toBe(`${base}/analysis/itc/`);
    expect(url()).toBe(`${base}/`);
  });

  it('puts the slash before an anchor or a query', () => {
    expect(url('reference/glossary#itc')).toBe(`${base}/reference/glossary/#itc`);
    expect(url('analysis/itc/#how-to-report-it')).toBe(`${base}/analysis/itc/#how-to-report-it`);
    expect(url('search?q=ica')).toBe(`${base}/search/?q=ica`);
    expect(url('#top')).toBe(`${base}/#top`);
  });

  it('leaves files alone', () => {
    expect(url('favicon.svg')).toBe(`${base}/favicon.svg`);
    expect(url('data/erpcore_n170.json#x')).toBe(`${base}/data/erpcore_n170.json#x`);
  });
});
