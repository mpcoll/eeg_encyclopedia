/**
 * Collect the Python a reader can copy from the built site, for data/scripts/run_code.py to execute:
 *  - every demo code panel ("Show MNE-Python code"), opened at the demo's default settings;
 *  - variants: the code each panel shows after changing one of the demo's discrete settings
 *    (segmented buttons, menus, check boxes, including those in the code panel's head) from its
 *    default, one at a time; code identical to one already collected is skipped (--defaults-only: none);
 *  - the Python code blocks written in the pages (usually inside "Show MNE-Python code" sections),
 *    joined in page order into one script per page, since later blocks build on earlier ones.
 *
 *   npm run build && node scripts/extract-code.mjs [--out code-check] [--defaults-only] [page-path ...]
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
const variantsOn = !args.includes('--defaults-only');
if (!variantsOn) args.splice(args.indexOf('--defaults-only'), 1);
const MAX_ACTIONS = 30; // per demo

/** Waits until demos have finished computing and loading. */
async function settle(page) {
  await page
    .waitForFunction(
      () =>
        !document.querySelector('[aria-busy="true"]') &&
        ![...document.querySelectorAll('figure.demo .demo-readout, figure.demo p')].some((el) => /^Loading\b/.test(el.textContent?.trim() ?? '')),
      null,
      { timeout: 60000 },
    )
    .catch(() => {});
  await page.waitForTimeout(150);
}

/** Opens every closed code panel of a demo and returns [{title, code}] of its panels. */
async function readPanels(demo) {
  const toggles = demo.locator('.code-panel > button.code-toggle[aria-expanded="false"]');
  for (let i = (await toggles.count()) - 1; i >= 0; i--) await toggles.nth(i).click();
  return demo.evaluate((el) =>
    [...el.querySelectorAll('.code-panel')].map((p) => ({
      title: p.querySelector(':scope > .code-panel-content .code-panel-head .demo-sub')?.textContent?.trim() ?? '',
      code: p.querySelector(':scope > .code-panel-content pre code')?.textContent ?? '',
    })),
  );
}

/**
 * The discrete settings of a demo, as actions that change one of them from its current value:
 * {kind, group, index, label} where group indexes the demo's .demo-seg / select / checkbox list.
 */
function listSettings(el) {
  const actions = [];
  const name = (g) =>
    (g.getAttribute('aria-label') || g.closest('label')?.textContent || g.parentElement?.querySelector('.demo-sub')?.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 50);
  const usable = (b) => !b.disabled && b.getBoundingClientRect().width > 0;
  el.querySelectorAll('.demo-seg').forEach((g, gi) => {
    [...g.querySelectorAll('button')].forEach((b, bi) => {
      if (b.getAttribute('aria-pressed') !== 'true' && usable(b)) actions.push({ kind: 'seg', group: gi, index: bi, label: `${name(g)}: ${b.textContent.trim()}` });
    });
  });
  el.querySelectorAll('select').forEach((s, gi) => {
    if (!usable(s)) return;
    [...s.options].forEach((o, oi) => {
      if (oi !== s.selectedIndex && !o.disabled) actions.push({ kind: 'select', group: gi, index: oi, label: `${name(s)}: ${o.textContent.trim()}` });
    });
  });
  el.querySelectorAll('input[type="checkbox"]').forEach((c, gi) => {
    if (usable(c)) actions.push({ kind: 'check', group: gi, index: 0, label: `${name(c)}: ${c.checked ? 'off' : 'on'}` });
  });
  return actions;
}

/** Applies an action (returns false if its control is gone); `undo` restores the previous value. */
async function apply(demo, a) {
  if (a.kind === 'seg') {
    const g = demo.locator('.demo-seg').nth(a.group);
    if (!(await g.count())) return null;
    const before = await g.locator('button').evaluateAll((bs) => bs.findIndex((b) => b.getAttribute('aria-pressed') === 'true'));
    await g.locator('button').nth(a.index).click();
    return async () => before >= 0 && (await g.locator('button').nth(before).click().catch(() => {}));
  }
  if (a.kind === 'select') {
    const s = demo.locator('select').nth(a.group);
    if (!(await s.count())) return null;
    const before = await s.evaluate((el) => el.selectedIndex);
    await s.selectOption({ index: a.index });
    return async () => s.selectOption({ index: before }).catch(() => {});
  }
  const c = demo.locator('input[type="checkbox"]').nth(a.group);
  if (!(await c.count())) return null;
  await c.click();
  return async () => c.click().catch(() => {});
}

/** Code of every panel of demo `d` under each one-setting change from the defaults. */
async function variantsOf(page, d, seen) {
  const demo = page.locator('figure.demo').nth(d);
  const out = [];
  const actions = (await demo.evaluate(listSettings)).slice(0, MAX_ACTIONS);
  for (const a of actions) {
    let undo;
    try {
      undo = await apply(demo, a);
      if (!undo) continue;
      await settle(page);
      for (const p of await readPanels(demo)) {
        if (!p.code || seen.has(p.code)) continue;
        seen.add(p.code);
        out.push({ ...p, variant: a.label });
      }
    } catch {
      // A control that went away or cannot be used in this state: skip it.
    } finally {
      if (undo) {
        await undo();
        await settle(page);
      }
    }
  }
  return out;
}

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
      await panel.locator(':scope > .code-panel-content pre code').waitFor({ timeout: 60000 });
      panels.push(
        await panel.evaluate((el) => ({
          demo: el.closest('.demo')?.querySelector('.demo-title')?.textContent?.replace(/^Interactive\s*/, '').trim() ?? '',
          demoIndex: [...document.querySelectorAll('figure.demo')].indexOf(el.closest('figure.demo')),
          title: el.querySelector(':scope > .code-panel-content .code-panel-head .demo-sub')?.textContent?.trim() ?? '',
          code: el.querySelector(':scope > .code-panel-content pre code')?.textContent ?? '',
        })),
      );
    }
    const variants = [];
    if (variantsOn) {
      for (const d of [...new Set(panels.map((p) => p.demoIndex))].filter((d) => d >= 0)) {
        const seen = new Set(panels.filter((p) => p.demoIndex === d).map((p) => p.code));
        const demo = panels.find((p) => p.demoIndex === d).demo;
        for (const v of await variantsOf(page, d, seen)) variants.push({ ...v, demo });
      }
    }
    return { path, blocks, panels, variants, errors };
  } finally {
    await page.close();
  }
}

const pages = args.length ? args : pagesInDist();
const server = await serve();
const browser = await launch();
let results;
try {
  results = await pool(pages, CONCURRENCY, (p) => collect(browser, server.base, p).catch((e) => ({ path: p, blocks: [], panels: [], variants: [], errors: [String(e)] })));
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
  r.variants.forEach((v, i) => {
    const file = `${slug(r.path)}__variant${String(i + 1).padStart(3, '0')}.py`;
    const title = v.title.replace(/\s*\(checked with MNE [^)]*\)$/, '');
    writeFileSync(join(outDir, file), v.code.trimEnd() + '\n');
    manifest.push({ file, key: keyOf(r.path, v.demo, title, v.variant), page: r.path, kind: 'variant', demo: v.demo, title, variant: v.variant });
  });
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 1));
const errs = results.filter((r) => r.errors.length);
console.log(
  `${pages.length} pages: ${manifest.filter((m) => m.kind === 'panel').length} demo panels, ` +
    `${manifest.filter((m) => m.kind === 'variant').length} variants under other settings, ` +
    `${manifest.filter((m) => m.kind === 'page').length} pages with code blocks → ${outDir}/`,
);
for (const r of errs) console.log(`  ${r.path}: ${r.errors.join(' | ')}`);
process.exit(errs.length ? 1 : 0);
