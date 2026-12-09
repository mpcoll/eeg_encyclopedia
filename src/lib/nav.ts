import { getCollection } from 'astro:content';
import { allTopics, type FlatTopic } from '../data/structure';

/** Ids ("section/slug") of topics that have written content. */
export async function getWrittenIds(): Promise<Set<string>> {
  const entries = await getCollection('topics');
  return new Set(entries.map((e) => e.id));
}

/** Topics in reading order, excluding the "about" section from prev/next chains. */
export function getPrevNext(id: string): { prev?: FlatTopic; next?: FlatTopic } {
  const current = allTopics.find((t) => t.id === id);
  if (!current) return {};
  const chain = allTopics.filter((t) => (current.section.id === 'about') === (t.section.id === 'about'));
  const i = chain.findIndex((t) => t.id === id);
  return { prev: chain[i - 1], next: chain[i + 1] };
}
