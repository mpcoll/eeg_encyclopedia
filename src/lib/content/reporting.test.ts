import { describe, expect, it } from 'vitest';
import { extractReporting } from './reporting';
import { references } from '../../data/references';

const opts = { base: '/eeg_encyclopedia', origin: 'https://example.org', ref: (id: string) => references[id] };

describe('extractReporting on a small example', () => {
  const mdx = `---
description: x
---
Text before.

<Reporting>
Report the filter:

- the type and **order** <Cite id="widmann2015" />, see [Filtering](../filtering/);
- the cut-off with $f_c$ and \`raw.filter\`.

Also the reference.

> *"A zero-phase FIR filter (Widmann et al., 2015) was applied."*
</Reporting>`;
  const [b] = extractReporting('preprocessing/resampling', mdx, opts);

  it('splits the block into introduction, items, notes and example', () => {
    expect(b.page).toBe('preprocessing/resampling');
    expect(b.intro?.md).toBe('Report the filter:');
    expect(b.items).toHaveLength(2);
    expect(b.notes?.md).toBe('Also the reference.');
    expect(b.example?.md).toBe('A zero-phase FIR filter (Widmann et al., 2015) was applied.');
  });

  it('writes Markdown with absolute links, written-out citations, code and math', () => {
    expect(b.items[0].md).toBe('the type and **order** (Widmann et al., 2015), see [Filtering](https://example.org/eeg_encyclopedia/preprocessing/filtering/);');
    expect(b.items[1].md).toBe('the cut-off with $f_c$ and `raw.filter`.');
  });

  it('renders HTML with site links and no quotation marks around the example', () => {
    expect(b.items[0].html).toContain('<a href="/eeg_encyclopedia/preprocessing/filtering/">Filtering</a>');
    expect(b.items[0].html).toContain('/eeg_encyclopedia/reference/bibliography/#ref-widmann2015');
    expect(b.items[1].html).toContain('katex');
    expect(b.example?.html.startsWith('<p>A zero-phase')).toBe(true);
    expect(b.example?.html).not.toMatch(/["“”]/);
  });

  it('treats a block without a list as one paragraph of text', () => {
    const [p] = extractReporting('analysis/itc', '<Reporting>\nGive the number of trials.\n</Reporting>', opts);
    expect(p.items).toHaveLength(0);
    expect(p.intro?.md).toBe('Give the number of trials.');
    expect(p.notes).toBeNull();
  });

  it('fails on an unknown citation', () => {
    expect(() => extractReporting('analysis/itc', '<Reporting>\n- See <Cite id="nosuchref1999" />.\n</Reporting>', opts)).toThrow(/Unknown reference/);
  });
});

/** The checklist builder on reporting/reporting-guidelines reads every page: check that all blocks extract cleanly. */
describe('every page’s How to report it block', () => {
  const files = import.meta.glob('/src/content/topics/*/*.mdx', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
  const pages = Object.entries(files)
    .map(([path, src]) => [path.replace('/src/content/topics/', '').replace(/\.mdx$/, ''), src] as const)
    .filter(([id, src]) => !/^(about|reporting|reference)\//.test(id) && src.includes('<Reporting'));

  it('finds blocks on many pages', () => {
    expect(pages.length).toBeGreaterThan(40);
  });

  for (const [id, src] of pages) {
    it(id, () => {
      const blocks = extractReporting(id, src, opts);
      expect(blocks.length).toBeGreaterThan(0);
      for (const b of blocks) {
        expect(b.items.length + (b.intro ? 1 : 0) + (b.notes ? 1 : 0)).toBeGreaterThan(0);
        const md = [b.intro?.md, ...b.items.map((i) => i.md), b.notes?.md, b.example?.md].filter(Boolean).join('\n');
        // No MDX left over, and every site link made absolute.
        expect(md).not.toMatch(/<\/?[A-Z][A-Za-z]*[\s/>]/);
        expect(md).not.toMatch(/\]\((?!https?:\/\/|mailto:)/);
        for (const piece of [b.intro, ...b.items, b.notes, b.example]) if (piece) expect(piece.html.trim()).not.toBe('');
      }
    });
  }
});
