/**
 * Build-time extraction of blocks from the topic pages' MDX source, for the aggregation pages in the
 * Reference section (reference/pitfalls, reference/cheat-sheets, reference/comparison-matrix).
 *
 * The pages are parsed with the same Markdown dialect the site uses (MDX + GFM tables + $math$), and the
 * extracted pieces are rendered to HTML here: links are made absolute (they are relative to their own
 * page), <Cite> becomes an author-year link to the bibliography, <Term> a link to the glossary, and
 * inline math is rendered with KaTeX. Nothing is copied by hand: the Reference pages always show what the
 * topic pages currently say.
 */
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMdx from 'remark-mdx';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import katex from 'katex';
import type { Root, RootContent, PhrasingContent, Table, List, ListItem } from 'mdast';

/* ------------------------------------------------------------------ types */

export interface RefLookup {
  (id: string): { short: string; year: number } | undefined;
}
export interface RenderContext {
  /** Topic id of the page the content comes from, e.g. 'preprocessing/filtering'. */
  pageId: string;
  /** Site base without trailing slash, e.g. '/eeg_encyclopedia'. */
  base: string;
  ref: RefLookup;
}
export interface Pitfall {
  page: string;
  /** Plain text of the bold lead-in (may be empty when an item has none). */
  lead: string;
  leadHtml: string;
  /** HTML of the rest of the item (starts with the text that followed the lead, spacing included). */
  html: string;
  /** Plain text of the whole item, for search. */
  text: string;
}
export interface DecisionRow {
  page: string;
  /** Plain text of the first cell (the decision). */
  decision: string;
  /** HTML of every cell, in table order. */
  cells: string[];
}
export interface DecisionTable {
  page: string;
  header: string[];
  rows: DecisionRow[];
}
/** One cell of a comparison table, in long format (whichever way the table was laid out). */
export interface CompareCell {
  page: string;
  /** Heading of the section that holds the table. */
  heading: string;
  /** Label of the table's first header cell when methods are in the columns (e.g. 'Latency'), else ''. */
  family: string;
  method: string;
  methodHtml: string;
  criterion: string;
  criterionHtml: string;
  html: string;
  text: string;
}
export interface GuideOutcome {
  page: string;
  guideTitle: string;
  result: string;
  href?: string;
  body: string;
  caveats: string[];
  /** Every sequence of answers that leads to this outcome. */
  paths: { q: string; a: string }[][];
}
export interface PageBlocks {
  page: string;
  pitfalls: Pitfall[];
  decisions: DecisionTable[];
  compareCells: CompareCell[];
  guides: GuideOutcome[];
  /** Anchors of the page's code section, if it has one (e.g. '#mne-python-code'). */
  codeAnchor?: string;
}

/* ------------------------------------------------------------------ parsing */

const processor = unified().use(remarkParse).use(remarkMdx).use(remarkGfm).use(remarkMath);

export function parseMdx(body: string): Root {
  return processor.runSync(processor.parse(body)) as Root;
}

/* ------------------------------------------------------------------ rendering */

const esc = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/** Resolve a link written relative to its own page to an absolute site path. */
export function resolveHref(href: string, ctx: RenderContext): string {
  if (/^[a-z]+:/i.test(href)) return href; // http:, https:, mailto:
  const pagePath = `${ctx.base}/${ctx.pageId}/`;
  if (href.startsWith('#')) return pagePath + href;
  if (href.startsWith('/')) return href.startsWith(ctx.base + '/') ? href : ctx.base + href;
  const u = new URL(href, `https://site.invalid${pagePath}`);
  return u.pathname + u.search + u.hash;
}

type AnyNode = RootContent | PhrasingContent | { type: string; [k: string]: unknown };

function attr(node: { attributes?: unknown[] }, name: string): string | true | undefined {
  for (const a of (node.attributes ?? []) as { type: string; name?: string; value?: unknown }[]) {
    if (a.type !== 'mdxJsxAttribute' || a.name !== name) continue;
    if (a.value === null || a.value === undefined) return true;
    if (typeof a.value === 'string') return a.value;
    if (typeof a.value === 'object' && a.value && 'value' in a.value) return String((a.value as { value: unknown }).value);
  }
  return undefined;
}

const INLINE_TAGS = new Set(['sub', 'sup', 'em', 'strong', 'code', 'abbr', 'span', 'small', 'kbd', 'b', 'i']);

export function renderInline(nodes: readonly AnyNode[] | undefined, ctx: RenderContext): string {
  return (nodes ?? []).map((n) => renderNode(n as AnyNode, ctx)).join('');
}

function renderNode(n: AnyNode, ctx: RenderContext): string {
  const node = n as { type: string; value?: string; children?: AnyNode[]; url?: string; name?: string | null; [k: string]: unknown };
  switch (node.type) {
    case 'text':
      return esc(node.value ?? '');
    case 'strong':
      return `<strong>${renderInline(node.children, ctx)}</strong>`;
    case 'emphasis':
      return `<em>${renderInline(node.children, ctx)}</em>`;
    case 'delete':
      return `<del>${renderInline(node.children, ctx)}</del>`;
    case 'inlineCode':
      return `<code>${esc(node.value ?? '')}</code>`;
    case 'break':
      return '<br />';
    case 'link':
      return `<a href="${esc(resolveHref(node.url ?? '', ctx))}">${renderInline(node.children, ctx)}</a>`;
    case 'inlineMath':
      return katex.renderToString(node.value ?? '', { throwOnError: false, output: 'html' });
    case 'math':
      return katex.renderToString(node.value ?? '', { throwOnError: false, displayMode: true, output: 'html' });
    case 'paragraph':
      return `<p>${renderInline(node.children, ctx)}</p>`;
    case 'list': {
      const tag = (node as unknown as List).ordered ? 'ol' : 'ul';
      return `<${tag}>${(node.children ?? []).map((li) => `<li>${renderBlocks((li as { children?: AnyNode[] }).children, ctx, true)}</li>`).join('')}</${tag}>`;
    }
    case 'code':
      return `<pre><code>${esc(node.value ?? '')}</code></pre>`;
    case 'mdxTextExpression':
    case 'mdxFlowExpression': {
      // Only string literals such as {' '} carry text.
      const m = /^\s*(['"])(.*)\1\s*$/.exec(node.value ?? '');
      return m ? esc(m[2]) : '';
    }
    case 'mdxJsxTextElement':
    case 'mdxJsxFlowElement': {
      const name = node.name ?? '';
      if (name === 'Cite') return renderCite(node as { attributes?: unknown[] }, ctx);
      if (name === 'Term') {
        const id = attr(node as { attributes?: unknown[] }, 'id');
        return `<a class="term-link" href="${ctx.base}/reference/glossary/#${esc(String(id))}">${renderInline(node.children, ctx)}</a>`;
      }
      if (name === 'br') return '<br />';
      if (INLINE_TAGS.has(name)) return `<${name}>${renderInline(node.children, ctx)}</${name}>`;
      return renderInline(node.children, ctx);
    }
    case 'html':
      return '';
    default:
      return node.children ? renderInline(node.children, ctx) : esc(node.value ?? '');
  }
}

function renderCite(node: { attributes?: unknown[] }, ctx: RenderContext): string {
  const ids = String(attr(node, 'id') ?? '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  const narrative = attr(node, 'narrative') !== undefined;
  const parts = ids.map((id) => {
    const r = ctx.ref(id);
    if (!r) throw new Error(`Unknown reference "${id}" cited in ${ctx.pageId}`);
    const href = `${ctx.base}/reference/bibliography/#ref-${id}`;
    return narrative ? `${esc(r.short)} (<a href="${href}">${r.year}</a>)` : `<a href="${href}">${esc(r.short)}, ${r.year}</a>`;
  });
  return narrative ? `<span class="cite">${parts.join('; ')}</span>` : `<span class="cite">(${parts.join('; ')})</span>`;
}

/** Block-level content (paragraphs, lists, code). With `tight`, a lone paragraph is unwrapped. */
export function renderBlocks(nodes: readonly AnyNode[] | undefined, ctx: RenderContext, tight = false): string {
  const list = nodes ?? [];
  if (tight && list.length === 1 && (list[0] as { type: string }).type === 'paragraph')
    return renderInline((list[0] as { children?: AnyNode[] }).children, ctx);
  return list.map((n) => renderNode(n, ctx)).join('');
}

/** Plain text of a node tree (Cite as 'Short, year', math as its TeX source). */
export function toText(nodes: readonly AnyNode[] | undefined, ref?: RefLookup): string {
  return (nodes ?? [])
    .map((n) => {
      const node = n as { type: string; value?: string; children?: AnyNode[]; name?: string; attributes?: unknown[] };
      if (node.type === 'mdxJsxTextElement' && node.name === 'Cite') {
        const ids = String(attr(node, 'id') ?? '').split(',').map((s) => s.trim());
        return '(' + ids.map((id) => { const r = ref?.(id); return r ? `${r.short}, ${r.year}` : id; }).join('; ') + ')';
      }
      if (node.type === 'mdxTextExpression') return /^\s*['"](.*)['"]\s*$/.exec(node.value ?? '')?.[1] ?? '';
      if (node.children) return toText(node.children, ref) + (node.type === 'paragraph' ? ' ' : '');
      return node.value ?? '';
    })
    .join('')
    .replace(/\s+/g, ' ')
    .trim();
}

/* ------------------------------------------------------------------ extraction */

function walk(node: AnyNode, fn: (n: AnyNode, parents: AnyNode[]) => void, parents: AnyNode[] = []) {
  fn(node, parents);
  const kids = (node as { children?: AnyNode[] }).children;
  if (kids) for (const k of kids) walk(k, fn, [...parents, node]);
}

function extractPitfalls(block: { children?: AnyNode[] }, ctx: RenderContext): Pitfall[] {
  const out: Pitfall[] = [];
  for (const child of block.children ?? []) {
    if ((child as { type: string }).type !== 'list') continue;
    for (const li of ((child as unknown as List).children ?? []) as ListItem[]) {
      const kids = li.children as AnyNode[];
      const first = kids[0] as { type: string; children?: AnyNode[] } | undefined;
      let lead: AnyNode | undefined;
      let html = renderBlocks(kids, ctx, true);
      if (first?.type === 'paragraph' && (first.children?.[0] as { type: string } | undefined)?.type === 'strong') {
        lead = first.children![0];
        const tail = first.children!.slice(1);
        html = renderInline(tail, ctx) + renderBlocks(kids.slice(1), ctx);
      }
      const leadKids = (lead as { children?: AnyNode[] } | undefined)?.children;
      out.push({
        page: ctx.pageId,
        lead: lead ? toText(leadKids, ctx.ref).replace(/[.:]\s*$/, '') : '',
        leadHtml: lead ? renderInline(leadKids, ctx) : '',
        html,
        text: toText(kids, ctx.ref),
      });
    }
  }
  return out;
}

function tableCells(t: Table, ctx: RenderContext) {
  const rows = t.children.map((r) => r.children.map((c) => ({ html: renderInline(c.children as AnyNode[], ctx), text: toText(c.children as AnyNode[], ctx.ref) })));
  return { header: rows[0] ?? [], body: rows.slice(1) };
}

function extractDecisions(block: { children?: AnyNode[] }, ctx: RenderContext): DecisionTable[] {
  const out: DecisionTable[] = [];
  for (const child of block.children ?? []) {
    if ((child as { type: string }).type !== 'table') continue;
    const { header, body } = tableCells(child as unknown as Table, ctx);
    out.push({
      page: ctx.pageId,
      header: header.map((h) => h.text),
      rows: body.map((r) => ({ page: ctx.pageId, decision: r[0]?.text ?? '', cells: r.map((c) => c.html) })),
    });
  }
  return out;
}

function slugify(s: string): string {
  // Same rule as github-slugger (used by Astro for heading ids) for the characters headings use here.
  return s
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s_-]/gu, '')
    .replace(/\s/g, '-');
}

/** Evaluate a DecisionGuide `nodes={{...}}` expression (our own content: a plain object literal). */
function evalLiteral(src: string): unknown {
  return Function(`"use strict"; return (${src});`)();
}

interface GNode { q?: string; options?: { label: string; to: string }[]; result?: string; href?: string; body?: string; caveats?: string[] }

function guidePaths(nodes: Record<string, GNode>, start: string) {
  const paths = new Map<string, { q: string; a: string }[][]>();
  const visit = (id: string, path: { q: string; a: string }[], seen: Set<string>) => {
    const n = nodes[id];
    if (!n || seen.has(id)) return;
    if (n.result !== undefined) {
      if (!paths.has(id)) paths.set(id, []);
      paths.get(id)!.push(path);
      return;
    }
    const next = new Set(seen).add(id);
    for (const o of n.options ?? []) visit(o.to, [...path, { q: n.q ?? '', a: o.label }], next);
  };
  visit(start, [], new Set());
  return paths;
}

/**
 * Long-format cells of a comparison table. Methods are in the columns when the first header cell is empty
 * (or the wrapper says data-methods="columns"), otherwise in the rows, with the criteria as column headers.
 */
function compareCells(t: Table, heading: string, methods: string | undefined, ctx: RenderContext): CompareCell[] {
  const { header, body } = tableCells(t, ctx);
  if (header.length < 3 || body.length === 0) return [];
  const inColumns = methods ? methods === 'columns' : header[0].text === '';
  const out: CompareCell[] = [];
  const clean = (s: string) => s.replace(/[.:]$/, '');
  for (const row of body)
    for (let j = 1; j < header.length; j++) {
      const [m, c] = inColumns ? [header[j], row[0]] : [row[0], header[j]];
      const cell = row[j];
      if (!cell || !m || !c) continue;
      out.push({
        page: ctx.pageId,
        heading,
        family: inColumns ? header[0].text : '',
        method: clean(m.text), methodHtml: m.html,
        criterion: clean(c.text), criterionHtml: c.html,
        html: cell.html, text: cell.text,
      });
    }
  return out;
}

export function extractPage(pageId: string, body: string, opts: { base: string; ref: RefLookup }): PageBlocks {
  const ctx: RenderContext = { pageId, base: opts.base, ref: opts.ref };
  const tree = parseMdx(body);
  const res: PageBlocks = { page: pageId, pitfalls: [], decisions: [], compareCells: [], guides: [] };
  let heading = '';
  const top = tree.children as AnyNode[];
  for (const node of top) {
    const n = node as { type: string; depth?: number; children?: AnyNode[]; name?: string; attributes?: unknown[] };
    if (n.type === 'heading' && n.depth === 2) {
      heading = toText(n.children);
      if (!res.codeAnchor && /\bcode$/i.test(heading)) res.codeAnchor = '#' + slugify(heading);
    }
    if (n.type === 'mdxJsxFlowElement' && n.name === 'Pitfalls') res.pitfalls.push(...extractPitfalls(n, ctx));
    if (n.type === 'mdxJsxFlowElement' && n.name === 'Decisions') res.decisions.push(...extractDecisions(n, ctx));
    // Comparison tables: top level, or wrapped in a <div class="compare-table">.
    const tables: { t: Table; methods?: string }[] = [];
    if (n.type === 'table') tables.push({ t: node as unknown as Table });
    if (n.type === 'mdxJsxFlowElement' && n.name === 'div')
      for (const k of n.children ?? []) if ((k as { type: string }).type === 'table') tables.push({ t: k as unknown as Table, methods: attr(n, 'data-methods') as string | undefined });
    for (const { t, methods } of tables) res.compareCells.push(...compareCells(t, heading, methods, ctx));
  }
  // Decision guides may sit inside a <Demo> frame.
  walk(tree as unknown as AnyNode, (n, parents) => {
    const el = n as { type: string; name?: string; attributes?: unknown[] };
    if (el.type !== 'mdxJsxFlowElement' || el.name !== 'DecisionGuide') return;
    const demo = [...parents].reverse().find((p) => (p as { name?: string }).name === 'Demo') as { attributes?: unknown[] } | undefined;
    const guideTitle = demo ? String(attr(demo, 'title') ?? '') : '';
    const start = String(attr(el, 'start') ?? '');
    const nodesAttr = ((el.attributes ?? []) as { name?: string; value?: { value?: string } }[]).find((a) => a.name === 'nodes');
    if (!nodesAttr?.value?.value) return;
    const nodes = evalLiteral(nodesAttr.value.value) as Record<string, GNode>;
    const paths = guidePaths(nodes, start);
    for (const [id, g] of Object.entries(nodes)) {
      if (g.result === undefined) continue;
      res.guides.push({
        page: pageId,
        guideTitle,
        result: g.result,
        href: g.href ? resolveHref(g.href, ctx) : undefined,
        body: g.body ?? '',
        caveats: g.caveats ?? [],
        paths: paths.get(id) ?? [],
      });
    }
  });
  return res;
}
