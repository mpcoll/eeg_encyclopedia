/**
 * Build-time extraction of the "How to report it" (<Reporting>) blocks of every topic page, for the
 * checklist builder on reporting/reporting-guidelines. Nothing is copied by hand: the builder always
 * shows what the topic pages currently say.
 *
 * Each block is split into an introduction (paragraphs before its first list), its items (the list
 * entries), notes (paragraphs after the list) and the example wording (block quotes). Every piece is
 * rendered twice: to HTML for the page (via the shared renderer in ./extract) and to Markdown for the
 * export, with links made absolute and citations written out as (Author, year).
 */
import { parseMdx, renderBlocks, resolveHref, type RefLookup, type RenderContext } from './extract';

export interface ReportingPiece {
  html: string;
  md: string;
}

export interface ReportingBlock {
  /** Topic id, e.g. 'preprocessing/filtering'. */
  page: string;
  intro: ReportingPiece | null;
  items: ReportingPiece[];
  notes: ReportingPiece | null;
  example: ReportingPiece | null;
}

type Node = { type: string; value?: string; children?: Node[]; url?: string; name?: string | null; ordered?: boolean; attributes?: unknown[] };

function attr(node: Node, name: string): string | true | undefined {
  for (const a of (node.attributes ?? []) as { type: string; name?: string; value?: unknown }[]) {
    if (a.type !== 'mdxJsxAttribute' || a.name !== name) continue;
    if (a.value === null || a.value === undefined) return true;
    if (typeof a.value === 'string') return a.value;
  }
  return undefined;
}

/* ------------------------------------------------------------------ Markdown serializer */

export interface MdContext extends RenderContext {
  /** Origin prepended to site paths in the Markdown export, e.g. 'https://mpcoll.github.io'. */
  origin: string;
}

function mdInline(nodes: Node[] | undefined, ctx: MdContext): string {
  return (nodes ?? []).map((n) => mdNode(n, ctx)).join('');
}

function mdNode(node: Node, ctx: MdContext): string {
  switch (node.type) {
    case 'text':
      return (node.value ?? '').replace(/\s*\n\s*/g, ' ');
    case 'strong':
      return `**${mdInline(node.children, ctx)}**`;
    case 'emphasis':
      return `*${mdInline(node.children, ctx)}*`;
    case 'inlineCode':
      return '`' + (node.value ?? '') + '`';
    case 'inlineMath':
      return `$${node.value ?? ''}$`;
    case 'break':
      return '  \n';
    case 'link': {
      const href = resolveHref(node.url ?? '', ctx);
      return `[${mdInline(node.children, ctx)}](${href.startsWith('/') ? ctx.origin + href : href})`;
    }
    case 'paragraph':
      return mdInline(node.children, ctx);
    case 'mdxTextExpression':
    case 'mdxFlowExpression': {
      const m = /^\s*(['"])(.*)\1\s*$/.exec(node.value ?? '');
      return m ? m[2] : '';
    }
    case 'mdxJsxTextElement':
    case 'mdxJsxFlowElement': {
      if (node.name === 'Cite') {
        const ids = String(attr(node, 'id') ?? '').split(',').map((s) => s.trim()).filter(Boolean);
        const narrative = attr(node, 'narrative') !== undefined;
        const parts = ids.map((id) => {
          const r = ctx.ref(id);
          if (!r) throw new Error(`Unknown reference "${id}" cited in ${ctx.pageId}`);
          return narrative ? `${r.short} (${r.year})` : `${r.short}, ${r.year}`;
        });
        return narrative ? parts.join('; ') : `(${parts.join('; ')})`;
      }
      if (node.name === 'br') return '  \n';
      return mdInline(node.children, ctx);
    }
    case 'html':
      return '';
    default:
      return node.children ? mdInline(node.children, ctx) : (node.value ?? '');
  }
}

/** Paragraphs as Markdown, separated by blank lines. */
function mdParagraphs(nodes: Node[], ctx: MdContext): string {
  return nodes.map((n) => mdNode(n, ctx).trim()).filter(Boolean).join('\n\n');
}

/* ------------------------------------------------------------------ extraction */

function findReporting(node: Node, out: Node[]) {
  if ((node.type === 'mdxJsxFlowElement' || node.type === 'mdxJsxTextElement') && node.name === 'Reporting') {
    out.push(node);
    return;
  }
  for (const k of node.children ?? []) findReporting(k, out);
}

function piece(nodes: Node[], ctx: MdContext): ReportingPiece | null {
  if (nodes.length === 0) return null;
  const md = mdParagraphs(nodes, ctx);
  if (!md) return null;
  return { html: renderBlocks(nodes as never, ctx), md };
}

/** Example wording: the block quotes' paragraphs, with the conventional *"…"* wrapper removed. */
function examplePiece(quotes: Node[], ctx: MdContext): ReportingPiece | null {
  const paras = quotes.flatMap((q) => (q.children ?? []).filter((c) => c.type === 'paragraph'));
  if (paras.length === 0) return null;
  // Unwrap a paragraph that is a single emphasis node (the *"…"* convention).
  const unwrapped = paras.map((p) => {
    const kids = (p.children ?? []).filter((c) => !(c.type === 'text' && !(c.value ?? '').trim()));
    return kids.length === 1 && kids[0].type === 'emphasis' ? { ...p, children: kids[0].children } : p;
  });
  const strip = (s: string) => s.trim().replace(/^["“]/, '').replace(/["”]$/, '').trim();
  const md = unwrapped.map((p) => strip(mdNode(p, ctx))).join('\n\n');
  const html = unwrapped
    .map((p) => renderBlocks([p] as never, ctx))
    .join('')
    .replace(/<p>\s*(?:&quot;|“)/g, '<p>')
    .replace(/(?:&quot;|”)\s*<\/p>/g, '</p>');
  return { html, md };
}

/** All <Reporting> blocks of one page (frontmatter already removed or not: both work). */
export function extractReporting(
  pageId: string,
  source: string,
  opts: { base: string; origin: string; ref: RefLookup },
): ReportingBlock[] {
  const body = source.replace(/^---[\s\S]*?\n---\n/, '');
  const ctx: MdContext = { pageId, base: opts.base, origin: opts.origin, ref: opts.ref };
  const blocks: Node[] = [];
  findReporting(parseMdx(body) as unknown as Node, blocks);
  return blocks.map((b) => {
    const kids = (b.children ?? []).filter((k) => !(k.type === 'text' && !(k.value ?? '').trim()));
    const firstList = kids.findIndex((k) => k.type === 'list');
    const quotes = kids.filter((k) => k.type === 'blockquote');
    const prose = kids.filter((k) => k.type !== 'list' && k.type !== 'blockquote');
    const before = firstList < 0 ? prose : kids.slice(0, firstList).filter((k) => k.type !== 'blockquote');
    const after = firstList < 0 ? [] : kids.slice(firstList + 1).filter((k) => k.type !== 'list' && k.type !== 'blockquote');
    const items: ReportingPiece[] = [];
    for (const list of kids.filter((k) => k.type === 'list'))
      for (const li of list.children ?? []) {
        const liKids = li.children ?? [];
        items.push({ html: renderBlocks(liKids as never, ctx, true), md: mdParagraphs(liKids, ctx).replace(/\n\n/g, ' ') });
      }
    return { page: pageId, intro: piece(before, ctx), items, notes: piece(after, ctx), example: examplePiece(quotes, ctx) };
  });
}
