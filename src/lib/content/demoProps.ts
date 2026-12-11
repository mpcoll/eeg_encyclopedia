/**
 * Parse the <Demo> frames of an MDX page, for the checks in demoProps.test.ts: the title, why, task and
 * caption props, the component the frame holds and the file it is imported from.
 */

export interface DemoTag {
  /** 1-based line of the opening tag. */
  line: number;
  /** String props (name="…"); expression props (name={…}) are kept as their source text. */
  props: Record<string, string>;
  /** Names of the props given as expressions. */
  exprProps: string[];
  /** First capitalized element inside the frame (not Fragment), if any. */
  component?: string;
  /** Import path of that component, from the page's import lines. */
  importPath?: string;
}

/** Blank out fenced code blocks, keeping line numbers. */
export function stripFences(s: string): string {
  return s.replace(/^```[\s\S]*?^```/gm, (m) => m.replace(/[^\n]/g, ' '));
}

/** Parse the attributes of a JSX opening tag starting at i (just after the tag name). Returns the props and the index after '>'. */
function parseAttrs(s: string, i: number): { props: Record<string, string>; expr: string[]; end: number } {
  const props: Record<string, string> = {};
  const expr: string[] = [];
  while (i < s.length) {
    while (/\s/.test(s[i])) i++;
    if (s[i] === '>' || (s[i] === '/' && s[i + 1] === '>')) return { props, expr, end: s.indexOf('>', i) + 1 };
    const m = /^[A-Za-z_:][\w:.-]*/.exec(s.slice(i));
    if (!m) throw new Error(`cannot parse attribute at ${s.slice(i, i + 30)}`);
    const name = m[0];
    i += name.length;
    if (s[i] !== '=') {
      props[name] = 'true';
      continue;
    }
    i++;
    if (s[i] === '"') {
      const j = s.indexOf('"', i + 1);
      props[name] = s.slice(i + 1, j);
      i = j + 1;
    } else if (s[i] === '{') {
      let depth = 0;
      let j = i;
      let quote: string | null = null;
      for (; j < s.length; j++) {
        const c = s[j];
        if (quote) {
          if (c === '\\') j++;
          else if (c === quote) quote = null;
        } else if (c === "'" || c === '"' || c === '`') quote = c;
        else if (c === '{') depth++;
        else if (c === '}' && --depth === 0) break;
      }
      props[name] = s.slice(i + 1, j);
      expr.push(name);
      i = j + 1;
    } else throw new Error(`unexpected value for ${name}`);
  }
  throw new Error('unterminated tag');
}

export function parseDemos(mdx: string): DemoTag[] {
  const s = stripFences(mdx);
  const imports = new Map<string, string>();
  for (const m of s.matchAll(/^import\s+(\w+)\s+from\s+'([^']+)';?$/gm)) imports.set(m[1], m[2]);
  const out: DemoTag[] = [];
  for (const m of s.matchAll(/<Demo(?=\s)/g)) {
    const start = m.index!;
    const { props, expr, end } = parseAttrs(s, start + 5);
    const close = s.indexOf('</Demo>', end);
    const body = s.slice(end, close < 0 ? end : close);
    const comp = [...body.matchAll(/<([A-Z]\w*)/g)].map((x) => x[1]).find((n) => n !== 'Fragment');
    out.push({
      line: s.slice(0, start).split('\n').length,
      props,
      exprProps: expr,
      component: comp,
      importPath: comp ? imports.get(comp) : undefined,
    });
  }
  return out;
}

export const words = (t: string) => t.trim().split(/\s+/).filter(Boolean).length;

/** Text in ‘…’ quotes. */
export const quoted = (t: string) => [...t.matchAll(/‘([^’]+)’/g)].map((m) => m[1]);

/** Problems with a demo's text props under the site rules (empty when it passes). */
export function propProblems(d: DemoTag): string[] {
  const p: string[] = [];
  for (const k of ['title', 'why', 'task'])
    if (!d.props[k]) p.push(`missing ${k}`);
    else if (d.exprProps.includes(k)) p.push(`${k} must be a plain string, not {…}`);
  const plain = (k: string) => {
    const v = d.props[k];
    if (!v || d.exprProps.includes(k)) return;
    if (/[{}]/.test(v)) p.push(`${k} contains braces`);
    if (/\$/.test(v)) p.push(`${k} contains $math$`);
    if (/<[A-Za-z/]|\*\*|`|\]\(/.test(v)) p.push(`${k} contains markup`);
    if (/[“”]/.test(v)) p.push(`${k} contains double quotes; use ‘ ’`);
  };
  ['title', 'why', 'task'].forEach(plain);
  const why = d.props.why;
  if (why && !d.exprProps.includes('why')) {
    const n = words(why);
    if (n < 12 || n > 28) p.push(`why has ${n} words (12–28)`);
    if (!/[.!?]$/.test(why.trim())) p.push('why must end with a full stop');
    if (/[.!?]\s+[A-Z]/.test(why.trim().slice(0, -1).replace(/\b(e\.g|i\.e|vs|et al|cf)\./g, '$1'))) p.push('why must be one sentence');
  }
  const task = d.props.task;
  if (task && !d.exprProps.includes('task')) {
    const n = words(task);
    if (n < 10 || n > 28) p.push(`task has ${n} words (10–28)`);
    if (quoted(task).length === 0) p.push('task names no control in ‘ ’ quotes');
  }
  const cap = d.props.caption;
  if (cap && !d.exprProps.includes('caption')) {
    const outsideMath = cap.replace(/\$[^$]*\$/g, '');
    if (/[{}]/.test(outsideMath)) p.push('caption has braces outside $…$');
  }
  return p;
}
