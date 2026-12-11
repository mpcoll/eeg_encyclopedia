/**
 * Collects blocks from every written topic page at build time (see src/lib/content/extract.ts).
 * Used by the Reference pages: pitfalls, cheat sheets and the comparison matrix.
 */
import { getCollection } from 'astro:content';
import { allTopics, type FlatTopic } from '../../data/structure';
import { references } from '../../data/references';
import { extractPage, type PageBlocks } from '../../lib/content/extract';

export interface SitePage extends PageBlocks {
  topic: FlatTopic;
  title: string;
  url: string;
}

/** Sections whose pages are not aggregated (the Reference pages themselves, and the site's own help). */
const SKIP_SECTIONS = new Set(['reference', 'about']);

let cache: Promise<SitePage[]> | undefined;

export function loadSitePages(): Promise<SitePage[]> {
  cache ??= (async () => {
    const base = import.meta.env.BASE_URL.replace(/\/$/, '');
    const entries = await getCollection('topics');
    const byId = new Map(entries.map((e) => [e.id, e]));
    const out: SitePage[] = [];
    // Structure order = reading order.
    for (const topic of allTopics) {
      if (SKIP_SECTIONS.has(topic.section.id)) continue;
      const entry = byId.get(topic.id);
      if (!entry?.body) continue;
      const blocks = extractPage(topic.id, entry.body, {
        base,
        ref: (id) => references[id],
      });
      out.push({ ...blocks, topic, title: entry.data.title ?? topic.title, url: `${base}/${topic.id}/` });
    }
    return out;
  })();
  return cache;
}

/** Stages used to group the Reference pages, derived from the sections and groups of structure.ts. */
export function stageOf(t: FlatTopic): string {
  const s = t.section.id;
  const g = t.group.title;
  if (s === 'foundations' || s === 'design-recording') return 'Recording';
  if (s === 'preprocessing') return 'Preprocessing';
  if (s === 'analysis') {
    if (g === 'ERPs') return 'ERPs';
    if (g === 'Spectral analysis' || g === 'Time-frequency') return 'Spectral and time-frequency';
    if (g === 'Connectivity' || g === 'Cross-frequency coupling') return 'Connectivity and coupling';
    return 'Regression, decoding and other approaches';
  }
  if (s === 'source') return 'Source localization';
  if (s === 'statistics') return 'Statistics';
  if (s === 'reporting') return 'Visualization and reporting';
  return t.section.title;
}

export const STAGES = [
  'Recording',
  'Preprocessing',
  'ERPs',
  'Spectral and time-frequency',
  'Connectivity and coupling',
  'Regression, decoding and other approaches',
  'Source localization',
  'Statistics',
  'Visualization and reporting',
];

export const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
