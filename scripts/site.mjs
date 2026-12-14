/** Helpers shared by the scripts that drive the built site in a browser (a11y.mjs, extract-code.mjs). */
import { spawn, spawnSync } from 'node:child_process';
import { readdirSync, statSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { chromium } from 'playwright-core';

export const BASE_PATH = '/eeg_encyclopedia/';

/** Every page in dist/, as a path relative to the site base ('' for the home page, 'topics/x/' otherwise). */
export function pagesInDist(dir = 'dist') {
  const found = [];
  const walk = (d) => {
    for (const name of readdirSync(d)) {
      const p = join(d, name);
      if (statSync(p).isDirectory()) walk(p);
      else if (name === 'index.html') found.push(relative(dir, d).split(sep).join('/'));
    }
  };
  walk(dir);
  return found.map((p) => (p ? `${p}/` : '')).sort();
}

/** Serve dist/ with `astro preview` (a background server; `astro preview stop` ends it), unless SITE_BASE is set. */
export async function serve() {
  if (process.env.SITE_BASE) return { base: process.env.SITE_BASE, stop: () => {} };
  const stop = () => spawnSync('npx', ['astro', 'preview', 'stop'], { stdio: 'ignore' });
  spawn('npx', ['astro', 'preview', '--port', '4329'], { stdio: 'ignore' });
  const base = `http://localhost:4329${BASE_PATH}`;
  for (let i = 0; i < 120; i++) {
    try {
      if ((await fetch(base)).ok) return { base, stop };
    } catch {}
    await new Promise((r) => setTimeout(r, 500));
  }
  stop();
  throw new Error('astro preview did not start');
}

/** Chromium from Playwright's own install, or CHROMIUM_PATH. */
export function launch() {
  return chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {});
}

/** Scroll through the page so that every client:visible island hydrates, then let it settle. */
export async function hydrate(page) {
  // Classic results are collapsed and some hold demos: open them so those demos load and are checked.
  await page.evaluate(() => document.querySelectorAll('details.classic-more').forEach((d) => (d.open = true)));
  const h = await page.evaluate(() => document.body.scrollHeight);
  for (let y = 0; y < h; y += 700) {
    await page.evaluate((yy) => window.scrollTo(0, yy), y);
    await page.waitForTimeout(40);
  }
  await page.waitForLoadState('networkidle');
  // Demos dim themselves and set aria-busy while they compute: wait for them to finish.
  await page.waitForFunction(() => !document.querySelector('[aria-busy="true"]'), null, { timeout: 30000 }).catch(() => {});
  // Demos that fetch data show "Loading …" until it arrives (and only then their code panel).
  await page
    .waitForFunction(
      () => ![...document.querySelectorAll('figure.demo .demo-readout, figure.demo p')].some((el) => /^Loading\b/.test(el.textContent?.trim() ?? '')),
      null,
      { timeout: 60000 },
    )
    .catch(() => {});
  await page.waitForTimeout(800);
}

/** Run `work(item)` over `items` with at most `n` running at once; results keep the input order. */
export async function pool(items, n, work) {
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: n }, async () => {
      while (next < items.length) {
        const i = next++;
        out[i] = await work(items[i], i);
      }
    }),
  );
  return out;
}
