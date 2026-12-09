import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

/**
 * Written topic pages. File path = topic id: src/content/topics/<section>/<slug>.mdx
 * must match an entry in src/data/structure.ts.
 */
const topics = defineCollection({
  loader: glob({ pattern: '**/*.{md,mdx}', base: './src/content/topics' }),
  schema: z.object({
    /** Overrides the title in structure.ts if set. */
    title: z.string().optional(),
    /** One-sentence description used for SEO and link previews. */
    description: z.string().optional(),
    /** Omit once a page has been reviewed: it then shows no status badge. */
    status: z.enum(['draft', 'review']).optional(),
    updated: z.coerce.date().optional(),
    /** Link to the companion notebook in notebooks/, relative to the repo root. */
    notebook: z.string().optional(),
  }),
});

export const collections = { topics };
