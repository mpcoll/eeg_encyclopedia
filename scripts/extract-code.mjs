/**
 * Collect the Python a reader can copy from the built site, for data/scripts/run_code.py to execute:
 *  - every demo code panel ("Show MNE-Python code"), opened at the demo's default settings;
 *  - the Python code blocks written in the pages (usually inside "Show MNE-Python code" sections),
 *    joined in page order into one script per page, since later blocks build on earlier ones.
 *
 *   npm run build && node scripts/extract-code.mjs [--out code-check] [page-path ...]
 *
 * Writes one .py file per snippet and a manifest.json (page, kind, demo title, panel title) to --out.
 * Serves dist/ as scripts/site.mjs describes.
 */
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { hydrate, launch, pagesInDist, pool, serve } from './site.mjs';

const args = process.argv.slice(2);
const outIdx = args.indexOf('--out');
const outDir = outIdx >= 0 ? args.splice(outIdx, 2)[1] : 'code-check';
const CONCURRENCY = Number(process.env.SITE_CONCURRENCY ?? 4);

async function collect(browser, base, path) {
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  try {
    await page.goto(base + path, { waitUntil: 'networkidle', timeout: 60000 });
    await hydrate(page);
    // Static blocks first, before the demo panels add their own <pre>.
    const blocks = await page.$$eval('pre[data-language="python"]', (els) => els.map((e) => e.textContent ?? ''));
    const all = page.locator('.demo .code-panel');
    const panels = [];
    for (let i = 0; i < (await all.count()); i++) {
      const panel = all.nth(i);
      const button = panel.locator(':scope > button.code-toggle');
      await button.scrollIntoViewIfNeeded();
      if ((await button.getAttribute('aria-expanded')) === 'false') await button.click();
      await panel.locator(':scope > .code-panel-content pre code').waitFor({ timeout: 10000 });
      panels.push(
        await panel.evaluate((el) => ({
          demo: el.closest('.demo')?.querySelector('.demo-title')?.textContent?.replace(/^Interactive\s*/, '').trim() ?? '',
          title: el.querySelector(':scope > .code-panel-content .code-panel-head .demo-sub')?.textContent?.trim() ?? '',
          code: el.querySelector(':scope > .code-panel-content pre code')?.textContent ?? '',
        })),
      );
    }
    return { path, blocks, panels, errors };
  } finally {
    await page.close();
  }
}

const pages = args.length ? args : pagesInDist();
const server = await serve();
const browser = await launch();
let results;
try {
  results = await pool(pages, CONCURRENCY, (p) => collect(browser, server.base, p).catch((e) => ({ path: p, blocks: [], panels: [], errors: [String(e)] })));
} finally {
  await browser.close();
  server.stop();
}

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });
const manifest = [];
const slug = (p) => (p.replace(/\/$/, '').replace(/\//g, '__') || 'home');
// A stable name for each snippet (data/code_outputs.json is keyed by it): page, demo and panel titles.
const seen = new Map();
const keyOf = (...parts) => {
  const k = parts.filter(Boolean).join(' :: ');
  const n = (seen.get(k) ?? 0) + 1;
  seen.set(k, n);
  return n > 1 ? `${k} :: ${n}` : k;
};
for (const r of results) {
  if (r.blocks.length) {
    const file = `${slug(r.path)}__page.py`;
    writeFileSync(join(outDir, file), r.blocks.map((b) => b.trimEnd()).join('\n\n\n') + '\n');
    manifest.push({ file, key: keyOf(r.path, 'page code'), page: r.path, kind: 'page', blocks: r.blocks.length });
  }
  r.panels.forEach((p, i) => {
    const file = `${slug(r.path)}__panel${String(i + 1).padStart(2, '0')}.py`;
    const title = p.title.replace(/\s*\(checked with MNE [^)]*\)$/, '');
    writeFileSync(join(outDir, file), p.code.trimEnd() + '\n');
    manifest.push({ file, key: keyOf(r.path, p.demo, title), page: r.path, kind: 'panel', demo: p.demo, title });
  });
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 1));
const errs = results.filter((r) => r.errors.length);
console.log(
  `${pages.length} pages: ${manifest.filter((m) => m.kind === 'panel').length} demo panels, ` +
    `${manifest.filter((m) => m.kind === 'page').length} pages with code blocks → ${outDir}/`,
);
for (const r of errs) console.log(`  ${r.path}: ${r.errors.join(' | ')}`);
process.exit(errs.length ? 1 : 0);
