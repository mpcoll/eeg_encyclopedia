/**
 * Phone performance of every page of the built site: a 375×812 touch screen, the CPU slowed 4× and a
 * slow 4G network (1.6 Mbps down, 750 kbps up, 150 ms round trip, no cache).
 *
 *   npm run build && node scripts/perf.mjs [--out report.json] [--per-demo] [page-path ...]
 *
 * Loads each page, then scrolls through it as hydrate() in scripts/site.mjs does, and records:
 *   bytes      transferred (compressed, with headers) by kind: js, data (files under /data/), other
 *   tbt        total blocking time, the sum over long tasks of (duration − 50 ms), split into the
 *              page load (until the load event) and the hydration of the demos (load until ready)
 *   longest    the longest single task (ms)
 *   ready      time from navigation start until every demo has hydrated, none is aria-busy and none
 *              shows a "Loading…" message or a progress message ("Computing… 3 of 40", "Simulating…")
 *              (ms; null if that did not happen within the time limit)
 * With --per-demo it instead scrolls to one demo at a time, waits for it to be ready and attributes
 * the long tasks and bytes of that interval to it (slower; for finding out which demo is heavy).
 * Serves dist/ as scripts/site.mjs describes. SITE_CONCURRENCY pages run at once (default 2: more
 * would make the throttled pages compete for the CPU). Prints the pages, worst first.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { launch, pagesInDist, pool, serve } from './site.mjs';

const args = process.argv.slice(2);
const opt = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : null;
};
const flag = (name) => {
  const i = args.indexOf(name);
  if (i >= 0) args.splice(i, 1);
  return i >= 0;
};
const out = opt('--out');
const perDemo = flag('--per-demo');
const CONCURRENCY = Number(process.env.SITE_CONCURRENCY ?? 2);
const READY_TIMEOUT = 180000;
const NETWORK = { offline: false, latency: 150, downloadThroughput: (1.6e6 / 8) * 0.9, uploadThroughput: (750e3 / 8) * 0.9 };

/** Runs in the page before anything else: collect long tasks. */
function observeLongTasks() {
  window.__longTasks = [];
  new PerformanceObserver((list) => {
    for (const e of list.getEntries()) window.__longTasks.push([e.startTime, e.duration]);
  }).observe({ type: 'longtask', buffered: true });
}

/** Runs in the page: what keeps it (or the island `index`) from being ready, or '' when nothing does. */
function pending(index) {
  const root = index == null ? document : document.querySelectorAll('astro-island:not(astro-island astro-island)')[index];
  if (!root) return '';
  const islands = index == null ? [...root.querySelectorAll('astro-island')] : [root, ...root.querySelectorAll('astro-island')];
  const unhydrated = islands.filter((el) => el.hasAttribute('ssr'));
  if (unhydrated.length) return `${unhydrated.length} not hydrated`;
  if (root.querySelector('[aria-busy="true"]')) return 'busy';
  const demos = index == null ? root.querySelectorAll('figure.demo') : [root];
  for (const demo of demos) {
    const walker = document.createTreeWalker(demo, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const t = n.textContent.trim();
      // "Loading …", or a progress message such as "Computing… 3 of 40" or "Simulating…".
      if ((/^Loading\b/.test(t) || /^(Computing|Simulating|Fitting|Decoding|Running|Estimating)\b.*…/i.test(t)) && !n.parentElement?.closest('.code-panel'))
        return /^Loading/.test(t) ? 'loading' : 'computing';
    }
  }
  return '';
}

/** Wait until pending(index) is empty; false if it is not within `timeout` ms. */
async function waitReady(page, index, timeout) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const p = await page.evaluate(pending, index);
    if (!p) return true;
    // An island the fast scroll did not catch in view: bring it into view.
    if (index == null && /not hydrated/.test(p))
      await page.evaluate(() => {
        // Islands are display: contents; their first child has the box.
        const el = document.querySelector('astro-island[ssr]')?.firstElementChild;
        const r = el?.getBoundingClientRect();
        if (r && (r.bottom < 0 || r.top > innerHeight)) el.scrollIntoView({ block: 'center' });
      });
    await page.waitForTimeout(250);
  }
  return false;
}

const blocking = (tasks) => tasks.reduce((s, [, d]) => s + Math.max(0, d - 50), 0);
const kindOf = (url, type) => (url.includes('/data/') ? 'data' : type === 'Script' || /\.m?js(\?|$)/.test(url) ? 'js' : 'other');

async function measure(browser, base, path) {
  const ctx = await browser.newContext({ viewport: { width: 375, height: 812 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 });
  await ctx.addInitScript(observeLongTasks);
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  const cdp = await ctx.newCDPSession(page);
  const requests = new Map();
  const files = []; // [time (ms since navigation start, approx.), kind, bytes, url]
  let t0 = 0;
  cdp.on('Network.requestWillBeSent', (e) => requests.set(e.requestId, { url: e.request.url, type: e.type }));
  cdp.on('Network.responseReceived', (e) => {
    const r = requests.get(e.requestId);
    if (r) r.type = e.type;
  });
  cdp.on('Network.loadingFinished', (e) => {
    const r = requests.get(e.requestId);
    if (!r || r.url.startsWith('data:')) return;
    files.push([Date.now() - t0, kindOf(r.url, r.type), e.encodedDataLength, r.url.replace(base, '')]);
  });
  // Requests made by Web Workers do not reach the page's CDP session; Playwright reports them with
  // the page's own. Those beyond the ones CDP saw (per URL) are the workers'.
  const pwFiles = [];
  page.on('requestfinished', async (r) => {
    const url = r.url();
    if (url.startsWith('data:')) return;
    const t = Date.now() - t0;
    const sz = await r.sizes().catch(() => null);
    if (sz) pwFiles.push([t, kindOf(url, r.resourceType() === 'script' ? 'Script' : ''), sz.responseBodySize + sz.responseHeadersSize, url.replace(base, '')]);
  });
  const allFiles = () => {
    const seen = new Map();
    for (const f of files) seen.set(f[3], (seen.get(f[3]) ?? 0) + 1);
    const extra = [];
    for (const f of pwFiles) {
      const n = seen.get(f[3]) ?? 0;
      if (n > 0) seen.set(f[3], n - 1);
      else extra.push(f);
    }
    return [...files, ...extra];
  };
  await cdp.send('Network.enable');
  await cdp.send('Network.setCacheDisabled', { cacheDisabled: true });
  await cdp.send('Network.emulateNetworkConditions', NETWORK);
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });
  try {
    t0 = Date.now();
    await page.goto(base + path, { waitUntil: 'load', timeout: 120000 });
    const loadEnd = await page.evaluate(() => performance.getEntriesByType('navigation')[0]?.loadEventEnd || performance.now());
    t0 = Date.now() - (await page.evaluate(() => performance.now())); // align the clocks
    const demos = [];
    let ready = null;
    if (perDemo) {
      const islands = await page.evaluate(() =>
        [...document.querySelectorAll('astro-island:not(astro-island astro-island)')].map((el) => JSON.parse(el.getAttribute('opts') || '{}').name ?? '?'),
      );
      for (let i = 0; i < islands.length; i++) {
        const start = await page.evaluate((k) => {
          document.querySelectorAll('astro-island:not(astro-island astro-island)')[k].firstElementChild?.scrollIntoView({ block: 'center' });
          return performance.now();
        }, i);
        const ok = await waitReady(page, i, READY_TIMEOUT / 2);
        await page.waitForTimeout(600); // let effects and chunked work that follow finish
        const end = await page.evaluate(() => performance.now());
        const tasks = (await page.evaluate(() => window.__longTasks)).filter(([s]) => s >= start && s < end);
        const fs = allFiles();
        const bytes = fs.filter(([t]) => t >= start && t < end).reduce((s, f) => s + f[2], 0);
        demos.push({
          name: islands[i],
          tbt: Math.round(blocking(tasks)),
          longest: Math.round(Math.max(0, ...tasks.map(([, d]) => d))),
          ms: Math.round(end - start - 600),
          bytes,
          data: [...new Set(fs.filter(([t, k]) => k === 'data' && t >= start && t < end).map((f) => f[3]))],
          ...(ok ? {} : { timedOut: true }),
        });
      }
      ready = await page.evaluate(() => performance.now());
    } else {
      // Scroll through the page as hydrate() does, then wait until every demo is ready.
      const h = await page.evaluate(() => document.body.scrollHeight);
      for (let y = 0; y < h; y += 700) {
        await page.evaluate((yy) => window.scrollTo(0, yy), y);
        await page.waitForTimeout(40);
      }
      if (await waitReady(page, null, READY_TIMEOUT)) ready = await page.evaluate(() => performance.now());
      await page.waitForTimeout(1000); // tasks that end just after
    }
    const tasks = await page.evaluate(() => window.__longTasks);
    const until = ready ?? Infinity;
    const load = tasks.filter(([s]) => s < loadEnd);
    const hyd = tasks.filter(([s]) => s >= loadEnd && s < until);
    const fs = allFiles();
    const bytes = { js: 0, data: 0, other: 0 };
    for (const [, k, b] of fs) bytes[k] += b;
    const dataFiles = {};
    for (const [, k, b, u] of fs) if (k === 'data') dataFiles[u] = (dataFiles[u] ?? 0) + b;
    return {
      page: path,
      bytes: { ...bytes, total: bytes.js + bytes.data + bytes.other },
      tbt: { load: Math.round(blocking(load)), hydrate: Math.round(blocking(hyd)), total: Math.round(blocking(load) + blocking(hyd)) },
      longest: Math.round(Math.max(0, ...[...load, ...hyd].map(([, d]) => d))),
      load: Math.round(loadEnd),
      ready: ready == null ? null : Math.round(ready),
      dataFiles,
      ...(perDemo ? { demos } : {}),
      ...(errors.length ? { errors } : {}),
    };
  } finally {
    await ctx.close();
  }
}

// Redirect pages (a meta refresh to the new address) are skipped.
const redirect = (p) => existsSync(`dist/${p}index.html`) && /http-equiv="refresh"/.test(readFileSync(`dist/${p}index.html`, 'utf8'));
const pages = (args.length ? args : pagesInDist()).filter((p) => !redirect(p));
const server = await serve();
const browser = await launch();
let done = 0;
const results = await pool(pages, CONCURRENCY, async (p) => {
  const r = await measure(browser, server.base, p).catch((e) => ({ page: p, error: String(e).split('\n')[0] }));
  process.stderr.write(`\r${++done}/${pages.length} `);
  return r;
});
process.stderr.write('\n');
await browser.close();
server.stop();

const kb = (b) => `${(b / 1024).toFixed(0)}`.padStart(6);
const ok = results.filter((r) => !r.error);
// Worst first: by blocking time, then by bytes.
const sorted = [...ok].sort((a, b) => b.tbt.total - a.tbt.total || b.bytes.total - a.bytes.total);
console.log(`${'page'.padEnd(48)} ${'TBT ms'.padStart(7)} ${'(load'.padStart(6)} ${'hydr)'.padStart(6)} ${'longest'.padStart(7)} ${'ready s'.padStart(7)} ${'JS kB'.padStart(6)} ${'data kB'.padStart(7)} ${'other'.padStart(6)}`);
for (const r of sorted) {
  console.log(
    `${(r.page || '/').padEnd(48)} ${String(r.tbt.total).padStart(7)} ${String(r.tbt.load).padStart(6)} ${String(r.tbt.hydrate).padStart(6)} ${String(r.longest).padStart(7)} ${(r.ready == null ? 'never' : (r.ready / 1000).toFixed(1)).padStart(7)} ${kb(r.bytes.js)} ${kb(r.bytes.data).padStart(7)} ${kb(r.bytes.other)}${r.errors ? '  (page errors)' : ''}`,
  );
  if (perDemo)
    for (const d of [...r.demos].sort((a, b) => b.tbt - a.tbt).filter((d) => d.tbt > 0 || d.bytes > 100000))
      console.log(`    ${d.name.padEnd(44)} ${String(d.tbt).padStart(7)} ${''.padStart(13)} ${String(d.longest).padStart(7)} ${(d.ms / 1000).toFixed(1).padStart(7)} ${kb(d.bytes)}${d.timedOut ? '  timed out' : ''}  ${d.data.join(' ')}`);
}
const sum = (f) => ok.reduce((s, r) => s + f(r), 0);
console.log(
  `\n${ok.length} pages: TBT ${(sum((r) => r.tbt.total) / 1000).toFixed(1)} s in all (median ${[...ok].map((r) => r.tbt.total).sort((a, b) => a - b)[ok.length >> 1]} ms), ` +
    `JS ${(sum((r) => r.bytes.js) / 1048576).toFixed(1)} MB, data ${(sum((r) => r.bytes.data) / 1048576).toFixed(1)} MB, other ${(sum((r) => r.bytes.other) / 1048576).toFixed(1)} MB transferred; ` +
    `${ok.filter((r) => r.ready == null).length} never ready`,
);
for (const r of results.filter((r) => r.error)) console.log(`ERROR ${r.page}: ${r.error}`);
if (out) writeFileSync(out, JSON.stringify(results, null, 1));
