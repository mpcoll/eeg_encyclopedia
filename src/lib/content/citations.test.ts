import { describe, expect, it } from 'vitest';
import { DATASETS, type DatasetId } from '../../data/datasets';
import { references } from '../../data/references';

/**
 * Every citation links to #ref-<id> on its own page, so each id a page cites must be in that page's
 * <References> list: ids in <Cite id="…">, in <ClassicResult cite="…"> and those added to a demo's
 * source line by its `dataset` prop.
 */
const files = import.meta.glob('/src/content/topics/*/*.mdx', { query: '?raw', import: 'default', eager: true }) as Record<
  string,
  string
>;

/** Remove fenced code blocks, where components are shown as examples and not rendered. */
const stripFences = (s: string) => s.replace(/^```[\s\S]*?^```/gm, '');
const quoted = (s: string) => [...s.matchAll(/'([^']+)'/g)].map((m) => m[1]);

export function citedIds(mdx: string): Set<string> {
  const s = stripFences(mdx);
  const ids = new Set<string>();
  for (const m of s.matchAll(/<Cite\s+id="([^"]+)"/g)) m[1].split(',').forEach((x) => ids.add(x.trim()));
  for (const m of s.matchAll(/<ClassicResult\b[^>]*?\bcite="([^"]+)"/g)) ids.add(m[1]);
  for (const m of s.matchAll(/<Demo\b[^>]*?\bdataset=(?:"([^"]+)"|\{\[([^\]]+)\]\})/g)) {
    const ds = (m[1] ? [m[1]] : quoted(m[2])) as DatasetId[];
    for (const d of ds) {
      if (!(d in DATASETS)) throw new Error(`unknown dataset ${d}`);
      DATASETS[d].cite.forEach((x) => ids.add(x));
    }
  }
  return ids;
}

export function listedIds(mdx: string): { ids: Set<string>; all: boolean } {
  const s = stripFences(mdx);
  const ids = new Set<string>();
  let all = false;
  for (const m of s.matchAll(/<References\b([\s\S]*?)\/>/g)) {
    if (/\ball\b/.test(m[1].replace(/notes=\{\{[\s\S]*?\}\}/, ''))) all = true;
    const list = m[1].match(/ids=\{\[([^\]]*)\]\}/);
    if (list) quoted(list[1]).forEach((x) => ids.add(x));
  }
  return { ids, all };
}

describe('citation helpers', () => {
  const mdx = [
    'Text <Cite id="a2000, b2001" /> and <ClassicResult cite="c2002" title="t">x</ClassicResult>.',
    '<Demo title="t" why="w" task="k" dataset={[\'erpcore\', \'fsaverage\']}>',
    '```mdx',
    '<Cite id="ignored1999" />',
    '<References ids={[\'ignored1999\']} />',
    '```',
    "<References ids={['a2000', 'c2002']} notes={{ a2000: 'n' }} />",
  ].join('\n');

  it('collects in-text, classic-result and dataset citations, ignoring code blocks', () => {
    expect([...citedIds(mdx)].sort()).toEqual(['a2000', 'b2001', 'c2002', 'fischl1999', 'kappenman2021']);
  });

  it('collects the listed ids, ignoring code blocks', () => {
    expect([...listedIds(mdx).ids].sort()).toEqual(['a2000', 'c2002']);
  });
});

describe('every page lists the references it cites', () => {
  for (const [path, mdx] of Object.entries(files)) {
    const cited = citedIds(mdx);
    if (cited.size === 0) continue;
    it(path.replace('/src/content/topics/', ''), () => {
      const { ids, all } = listedIds(mdx);
      for (const id of [...cited, ...ids]) expect(references[id], `unknown reference ${id}`).toBeDefined();
      if (all) return;
      expect([...cited].filter((id) => !ids.has(id))).toEqual([]);
    });
  }
});
