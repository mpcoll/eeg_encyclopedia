/**
 * Accessibility check of the built site with axe-core (WCAG 2.1 A and AA rules), in the light and
 * dark themes, after scrolling through each page so that every client:visible demo has hydrated.
 *
 *   npm run build && node scripts/a11y.mjs [--out report.json] [page-path ...]
 *
 * Serves dist/ with `astro preview` on port 4329 unless SITE_BASE is set. Set CHROMIUM_PATH to use a
 * Chromium other than Playwright's own. Prints one line per rule with the number of pages and elements
 * it fails on, writes the details to --out, and exits 1 if anything fails.
 */
import { AxeBuilder } from '@axe-core/playwright';
import { writeFileSync } from 'node:fs';
import { hydrate, launch, pagesInDist, pool, serve } from './site.mjs';

const args = process.argv.slice(2);
const outIdx = args.indexOf('--out');
const out = outIdx >= 0 ? args.splice(outIdx, 2)[1] : null;
const THEMES = ['light', 'dark'];
const CONCURRENCY = Number(process.env.SITE_CONCURRENCY ?? 4);

async function checkPage(browser, base, path, theme) {
  const ctx = await browser.newContext({ viewport: { width: 1200, height: 900 } });
  await ctx.addInitScript((t) => localStorage.setItem('theme', t), theme);
  const page = await ctx.newPage();
  try {
    await page.goto(base + path, { waitUntil: 'networkidle', timeout: 60000 });
    await hydrate(page);
    const res = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
    return res.violations.map((v) => ({
      rule: v.id,
      impact: v.impact,
      help: v.help,
      nodes: v.nodes.map((n) => ({ target: n.target.join(' '), html: n.html.slice(0, 200), summary: n.failureSummary })),
    }));
  } finally {
    await ctx.close();
  }
}

const pages = args.length ? args : pagesInDist();
const server = await serve();
const browser = await launch();
const jobs = pages.flatMap((p) => THEMES.map((t) => [p, t]));
const results = await pool(jobs, CONCURRENCY, async ([p, t]) => ({
  page: p,
  theme: t,
  violations: await checkPage(browser, server.base, p, t).catch((e) => [{ rule: 'page-error', impact: 'critical', help: String(e), nodes: [] }]),
}));
await browser.close();
server.stop();

const byRule = new Map();
for (const r of results)
  for (const v of r.violations) {
    const e = byRule.get(v.rule) ?? { impact: v.impact, help: v.help, pages: new Set(), nodes: 0 };
    e.pages.add(`${r.page} (${r.theme})`);
    e.nodes += v.nodes.length;
    byRule.set(v.rule, e);
  }
console.log(`${pages.length} pages × ${THEMES.length} themes checked`);
for (const [rule, e] of [...byRule].sort((a, b) => b[1].nodes - a[1].nodes))
  console.log(`${rule.padEnd(28)} ${String(e.impact).padEnd(9)} ${String(e.pages.size).padStart(4)} page-themes ${String(e.nodes).padStart(5)} elements  ${e.help}`);
if (out) writeFileSync(out, JSON.stringify(results.filter((r) => r.violations.length), null, 1));
if (byRule.size === 0) console.log('No violations.');
process.exit(byRule.size ? 1 : 0);
