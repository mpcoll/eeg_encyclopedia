import { describe, expect, it } from 'vitest';
import { extractPage, resolveHref } from './extract';
import { references } from '../../data/references';

const opts = { base: '/eeg_encyclopedia', ref: (id: string) => references[id] };

describe('extractPage on small examples', () => {
  it('splits pitfalls into lead and body, and renders links, cites, code and math', () => {
    const mdx = `<Pitfalls>
- **A strong high-pass.** Use 0.1 Hz <Cite id="tanner2015" />; see [Filtering](../filtering/) and \`raw.filter\` with $f_c$.
- No lead here.
</Pitfalls>`;
    const b = extractPage('preprocessing/epoching-baseline', mdx, opts);
    expect(b.pitfalls).toHaveLength(2);
    const [p] = b.pitfalls;
    expect(p.lead).toBe('A strong high-pass');
    expect(p.leadHtml).toBe('A strong high-pass.');
    expect(p.html).toContain('<a href="/eeg_encyclopedia/reference/bibliography/#ref-tanner2015">Tanner et al., 2015</a>');
    expect(p.html).toContain('<a href="/eeg_encyclopedia/preprocessing/filtering/">Filtering</a>');
    expect(p.html).toContain('<code>raw.filter</code>');
    expect(p.html).toContain('katex');
    expect(b.pitfalls[1].lead).toBe('');
    expect(b.pitfalls[1].html).toBe('No lead here.');
  });

  it('reads decision tables', () => {
    const mdx = `<Decisions>
| Decision | Recommended default | Trade-off |
|---|---|---|
| **Cutoff** | 0.1 Hz | Drift |
</Decisions>`;
    const b = extractPage('preprocessing/filtering', mdx, opts);
    expect(b.decisions[0].header).toEqual(['Decision', 'Recommended default', 'Trade-off']);
    expect(b.decisions[0].rows[0].decision).toBe('Cutoff');
    expect(b.decisions[0].rows[0].cells[1]).toBe('0.1 Hz');
  });

  it('reads comparison tables in both orientations', () => {
    const mdx = `## What differs

<div class="compare-table">

| | A | B |
|---|---|---|
| **Speed** | fast | slow |

</div>

| Method | Good at | Fails when |
|---|---|---|
| **X** | x1 | x2 |

<div class="compare-table" data-methods="columns">

| Latency | P | Q |
|---|---|---|
| **Bias** | yes | no |

</div>`;
    const cells = extractPage('analysis/compare-tf', mdx, opts).compareCells;
    expect(cells.map((c) => `${c.method}/${c.criterion}=${c.text}`)).toEqual([
      'A/Speed=fast',
      'B/Speed=slow',
      'X/Good at=x1',
      'X/Fails when=x2',
      'P/Bias=yes',
      'Q/Bias=no',
    ]);
    expect(cells[0].heading).toBe('What differs');
    expect(cells[4].family).toBe('Latency');
  });

  it('finds every answer path to each decision-guide outcome', () => {
    const mdx = `<Demo title="Which?" why="w." task="t.">
  <DecisionGuide
    start="a"
    nodes={{
      a: { q: 'Q1?', options: [{ label: 'yes', to: 'r1' }, { label: 'no', to: 'b' }] },
      b: { q: 'Q2?', options: [{ label: 'left', to: 'r1' }, { label: 'right', to: 'r2' }] },
      r1: { result: 'R1', href: '../x/', body: 'Body 1', caveats: ['c'] },
      r2: { result: 'R2', body: 'Body 2' },
    }}
  />
</Demo>`;
    const g = extractPage('analysis/compare-tf', mdx, opts).guides;
    expect(g.map((x) => x.result)).toEqual(['R1', 'R2']);
    expect(g[0].guideTitle).toBe('Which?');
    expect(g[0].href).toBe('/eeg_encyclopedia/analysis/x/');
    expect(g[0].paths.map((p) => p.map((s) => s.a).join('>'))).toEqual(['yes', 'no>left']);
  });

  it('resolves links relative to their page', () => {
    const ctx = { pageId: 'source/beamformers', base: '/eeg_encyclopedia', ref: opts.ref };
    expect(resolveHref('../minimum-norm/', ctx)).toBe('/eeg_encyclopedia/source/minimum-norm/');
    expect(resolveHref('../../statistics/tfce/#x', ctx)).toBe('/eeg_encyclopedia/statistics/tfce/#x');
    expect(resolveHref('#math', ctx)).toBe('/eeg_encyclopedia/source/beamformers/#math');
    expect(resolveHref('https://mne.tools', ctx)).toBe('https://mne.tools');
  });
});

/** The Reference pages are generated from every page: check that the blocks still parse as expected. */
describe('every topic page', () => {
  const files = import.meta.glob('/src/content/topics/**/*.{md,mdx}', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
  const pages = Object.entries(files).map(([path, raw]) => ({
    id: path.replace(/^\/src\/content\/topics\//, '').replace(/\.mdx?$/, ''),
    src: raw.replace(/^---[\s\S]*?---\n/, ''),
  }));
  it('finds the pages', () => expect(pages.length).toBeGreaterThan(80));

  it.each(pages.filter((p) => !p.id.startsWith('about/') && !p.id.startsWith('reference/')))('$id', ({ id, src }) => {
    const b = extractPage(id, src, opts); // throws on an unknown citation
    const nPit = (src.match(/^<Pitfalls/gm) ?? []).length;
    const nDec = (src.match(/^<Decisions/gm) ?? []).length;
    // A Pitfalls block is a bulleted list, every item with some text.
    if (nPit > 0) expect(b.pitfalls.length).toBeGreaterThan(0);
    for (const p of b.pitfalls) expect(p.text.length).toBeGreaterThan(10);
    // A Decisions block is a table with at least one row.
    expect(b.decisions.filter((d) => d.rows.length > 0).length).toBe(nDec);
    for (const g of b.guides) expect(g.paths.length).toBeGreaterThan(0);
  });
});
