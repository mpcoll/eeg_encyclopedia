import { describe, expect, it } from 'vitest';

/**
 * Classic results show only their title, citation and one-sentence `finding` until opened, so every
 * <ClassicResult> needs a finding: one plain sentence (no markup), short enough to read at a glance.
 */
const files = import.meta.glob('/src/content/topics/*/*.mdx', { query: '?raw', import: 'default', eager: true }) as Record<
  string,
  string
>;
const stripFences = (s: string) => s.replace(/^```[\s\S]*?^```/gm, '');

describe('every classic result has a one-sentence finding', () => {
  for (const [path, raw] of Object.entries(files)) {
    const tags = [...stripFences(raw).matchAll(/<ClassicResult\b([^>]*)>/g)].map((m) => m[1]);
    if (tags.length === 0) continue;
    it(path.replace('/src/content/topics/', '').replace('.mdx', ''), () => {
      for (const attrs of tags) {
        const finding = attrs.match(/\bfinding="([^"]*)"/)?.[1];
        expect(finding, attrs).toBeTruthy();
        expect(finding!.split(/\s+/).length, finding).toBeLessThanOrEqual(45);
        expect(finding, finding).not.toMatch(/[<>{}*`]/);
        expect(finding!.trim().match(/[.!?](\s|$)/g)?.length, finding).toBe(1);
      }
    });
  }
});
