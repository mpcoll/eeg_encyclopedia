import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { parseDemos, propProblems, quoted, type DemoTag } from './demoProps';

/**
 * The site rules for <Demo> frames (see about/page-template): title, why and task in plain text;
 * why one sentence of 12–28 words; task 10–28 words naming the controls to use in ‘ ’ quotes; no
 * braces in captions outside $…$. Each quoted control must appear in the demo's component or in the
 * local modules it imports (a label built from a template string matches with its ${…} parts as
 * wildcards).
 */
const ROOT = resolve(__dirname, '../../..');
const files = import.meta.glob('/src/content/topics/*/*.mdx', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;

/** Demos whose controls have no names to quote: the decision guides (answer buttons) and a table of radio rows. */
const NO_NAMED_CONTROLS = new Set(['DecisionGuide', 'CFOnset', 'MMItems']);

function sourceWithImports(file: string, depth = 2, seen = new Set<string>()): string {
  if (seen.has(file)) return '';
  seen.add(file);
  let s = readFileSync(file, 'utf8');
  if (depth > 0)
    for (const m of s.matchAll(/from\s+'(\.[^']+)'/g)) {
      const base = resolve(dirname(file), m[1]);
      const f = ['', '.tsx', '.ts'].map((e) => base + e).find((p) => existsSync(p) && !p.endsWith('/') && /\.(tsx?|js)$/.test(p));
      if (f) s += '\n' + sourceWithImports(f, depth - 1, seen);
    }
  return s;
}

function controlFound(src: string, label: string): boolean {
  if (src.includes(label)) return true;
  for (const m of src.matchAll(/`([^`]*\$\{[^`]*)`/g)) {
    const parts = m[1].split(/\$\{[^}]*\}/).map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    if (new RegExp(`^${parts.join('.+?')}$`).test(label)) return true;
  }
  return false;
}

describe('the demo props parser', () => {
  const mdx = [
    "import Foo from '../../../components/demos/x/Foo.tsx';",
    '<Demo title="T" why="A b c." task="Move ‘Gain’ up." dataset={[\'erpcore\']} caption="x {y}">',
    '  <Foo client:visible />',
    '</Demo>',
    '```mdx',
    '<Demo title="ignored">',
    '```',
  ].join('\n');
  const [d, ...rest] = parseDemos(mdx);
  it('reads string and expression props, the component and its import', () => {
    expect(rest).toHaveLength(0);
    expect(d.props.title).toBe('T');
    expect(d.exprProps).toEqual(['dataset']);
    expect(d.component).toBe('Foo');
    expect(d.importPath).toBe('../../../components/demos/x/Foo.tsx');
    expect(d.line).toBe(2);
  });
  it('reports the rule violations', () => {
    expect(propProblems(d)).toEqual(['why has 3 words (12–28)', 'task has 3 words (10–28)', 'caption has braces outside $…$']);
  });
  it('matches template-string labels', () => {
    expect(controlFound('label={`All ${base.n}`}', 'All 219')).toBe(true);
    expect(controlFound('label="Noise"', 'Gain')).toBe(false);
  });
});

describe('every demo follows the site rules', () => {
  for (const [path, mdx] of Object.entries(files)) {
    const demos = parseDemos(mdx);
    if (demos.length === 0) continue;
    it(path.replace('/src/content/topics/', ''), () => {
      const problems: string[] = [];
      demos.forEach((d: DemoTag) => {
        const p = propProblems(d).filter((x) => !(x.startsWith('task names no control') && NO_NAMED_CONTROLS.has(d.component ?? '')));
        if (!d.component || !d.importPath) p.push('no imported component inside the frame');
        else {
          const src = sourceWithImports(resolve(ROOT + dirname(path), d.importPath));
          for (const q of quoted(d.props.task ?? '')) if (!controlFound(src, q)) p.push(`task quotes ‘${q}’, which ${d.component} does not define`);
        }
        p.forEach((x) => problems.push(`line ${d.line} (${d.props.title}): ${x}`));
      });
      expect(problems).toEqual([]);
    });
  }
});
