/**
 * Layout and interaction check of every demo in the built site, on a phone and on a desktop screen.
 *
 *   npm run build && node scripts/demo-check.mjs [--out report.json] [--shots dir] [--no-interact] [page-path ...]
 *
 * For each demo (<figure class="demo">) it looks for:
 *   overlap      controls or text lines that cover each other
 *   clipped      a control or text cut off by a container that hides its overflow
 *   overflow     the demo, or something in it, wider than the screen
 *   svg-overlap  chart labels that collide; svg-clipped: chart labels cut off at the chart's edge
 *   error        a page error, console error or failed request; bad-text: NaN or undefined shown in the demo
 * first in the demo's default state, then after each interaction: every slider moved to its ends, each
 * select option chosen, each button pressed and each checkbox ticked (phone width only).
 * Serves dist/ as scripts/site.mjs describes. With --shots, saves a phone screenshot of each demo with
 * a problem. Exits 1 if any problem is found.
 */
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { hydrate, launch, pagesInDist, pool, serve } from './site.mjs';

const args = process.argv.slice(2);
const opt = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : null;
};
const out = opt('--out');
const shots = opt('--shots');
const interact = !args.includes('--no-interact');
if (!interact) args.splice(args.indexOf('--no-interact'), 1);
const CONCURRENCY = Number(process.env.SITE_CONCURRENCY ?? 4);
const VIEWPORTS = [
  { name: 'phone', width: 375, height: 812, interact },
  { name: 'desktop', width: 1200, height: 900, interact: false },
];
const MAX_BUTTONS = 14;
const MAX_OPTIONS = 6;

/** Runs in the page: layout problems of demo number `index`. */
function layoutProblems(index) {
  const demo = document.querySelectorAll('figure.demo')[index];
  if (!demo) return [{ kind: 'missing', what: 'demo not found' }];
  const problems = [];
  const vw = document.documentElement.clientWidth;
  const visible = (el) => {
    // checkVisibility also hides what a closed <details> holds: Chrome still lays it out.
    if (!el.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const describe = (el) => {
    const t = (el.getAttribute('aria-label') || el.textContent || el.getAttribute('type') || '').trim().replace(/\s+/g, ' ');
    return `${el.tagName.toLowerCase()}${el.className && typeof el.className === 'string' ? '.' + el.className.split(' ')[0] : ''} "${t.slice(0, 40)}"`;
  };
  const inCode = (el) => el.closest('.code-panel');

  // Atoms: controls (their boxes) and HTML text (the boxes of their text lines).
  const atoms = [];
  for (const el of demo.querySelectorAll('button, input, select, textarea, output')) {
    if (inCode(el) || !visible(el)) continue;
    if (el.type === 'checkbox' || el.type === 'radio') continue; // inside their label
    atoms.push({ el, rect: el.getBoundingClientRect(), what: describe(el) });
  }
  const walker = document.createTreeWalker(demo, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const el = n.parentElement;
    if (!n.textContent.trim() || !el || el.closest('svg') || inCode(el) || !visible(el)) continue;
    if (el.closest('button, output, select, option, script, style')) continue;
    const range = document.createRange();
    range.selectNodeContents(n);
    for (const rect of range.getClientRects()) {
      if (rect.width > 1 && rect.height > 1) atoms.push({ el, rect, what: `text "${n.textContent.trim().slice(0, 40)}"` });
    }
  }
  const area = (r) => Math.max(0, r.width) * Math.max(0, r.height);
  const inter = (a, b) => {
    const w = Math.min(a.right, b.right) - Math.max(a.left, b.left);
    const h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    return w > 2 && h > 2 ? w * h : 0;
  };
  // What is on screen of each box: scrolling boxes inside the demo hide what is scrolled away.
  const shown = (a) => {
    let { left, top, right, bottom } = a.rect;
    for (let p = a.el.parentElement; p && p !== demo; p = p.parentElement) {
      const s = getComputedStyle(p);
      if (s.overflowX === 'visible' && s.overflowY === 'visible') continue;
      const r = p.getBoundingClientRect();
      left = Math.max(left, r.left); top = Math.max(top, r.top);
      right = Math.min(right, r.right); bottom = Math.min(bottom, r.bottom);
    }
    return { left, top, right, bottom, width: right - left, height: bottom - top };
  };
  const onScreen = atoms.map((a) => ({ ...a, rect: shown(a) })).filter((a) => a.rect.width > 1 && a.rect.height > 1);
  for (let i = 0; i < onScreen.length; i++) {
    for (let j = i + 1; j < onScreen.length; j++) {
      const a = onScreen[i], b = onScreen[j];
      if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const o = inter(a.rect, b.rect);
      if (o > 0.2 * Math.min(area(a.rect), area(b.rect))) problems.push({ kind: 'overlap', what: `${a.what} × ${b.what}` });
    }
  }
  // Clipped by an ancestor that hides overflow (scrolling containers are fine).
  for (const a of atoms) {
    for (let p = a.el.parentElement; p && p !== demo.parentElement; p = p.parentElement) {
      const s = getComputedStyle(p);
      if (s.overflowX === 'visible' && s.overflowY === 'visible') continue;
      // The first container that does not let content spill: a scrolling one is fine, a hiding one is not.
      const hides = [s.overflowX, s.overflowY].some((o) => o === 'hidden' || o === 'clip');
      const r = p.getBoundingClientRect();
      if (hides && (a.rect.right > r.right + 1 || a.rect.left < r.left - 1 || a.rect.bottom > r.bottom + 1 || a.rect.top < r.top - 1)) {
        problems.push({ kind: 'clipped', what: `${a.what} in ${describe(p)}` });
      }
      break;
    }
  }
  // Wider than the screen or than the demo.
  const dr = demo.getBoundingClientRect();
  if (dr.right > vw + 1) problems.push({ kind: 'overflow', what: `demo is ${Math.round(dr.width)} px wide on a ${vw} px screen` });
  for (const a of atoms) {
    if (a.rect.right > Math.min(vw, dr.right) + 1 && !a.el.closest('[style*="overflow"], .demo-table, table')) {
      problems.push({ kind: 'overflow', what: `${a.what} ends at ${Math.round(a.rect.right)} px (demo ${Math.round(dr.right)})` });
    }
  }
  // Chart labels.
  for (const svg of demo.querySelectorAll('svg')) {
    if (inCode(svg) || !visible(svg)) continue;
    const sr = svg.getBoundingClientRect();
    const texts = [...svg.querySelectorAll('text')].filter((t) => t.textContent.trim() && visible(t)).map((t) => ({ t, rect: t.getBoundingClientRect() }));
    const clipsOverflow = getComputedStyle(svg).overflow !== 'visible';
    for (const { t, rect } of texts) {
      if (clipsOverflow && (rect.left < sr.left - 2 || rect.right > sr.right + 2 || rect.top < sr.top - 2 || rect.bottom > sr.bottom + 2)) {
        problems.push({ kind: 'svg-clipped', what: `label "${t.textContent.trim().slice(0, 30)}"` });
      }
    }
    for (let i = 0; i < texts.length; i++) {
      for (let j = i + 1; j < texts.length; j++) {
        const a = texts[i], b = texts[j];
        if (a.t.contains(b.t) || b.t.contains(a.t)) continue;
        if (inter(a.rect, b.rect) > 0.3 * Math.min(area(a.rect), area(b.rect))) {
          problems.push({ kind: 'svg-overlap', what: `"${a.t.textContent.trim().slice(0, 25)}" × "${b.t.textContent.trim().slice(0, 25)}"` });
        }
      }
    }
  }
  const text = demo.querySelector('.demo-body')?.innerText ?? '';
  // NaN anywhere; "undefined" only as a value turned into text (next to a unit, a number or a #), since
  // several demos say in words that a latency or ratio is undefined. Not Infinity: the reference at
  // infinity is a real label.
  const bad = text.match(/\bNaN\b|#undefined|[\w=]undefined|undefined(?:[\w%]|\s?(?:µV|ms|Hz|dB|%|s\b|\d))/);
  if (bad) problems.push({ kind: 'bad-text', what: `shows "${bad[0]}"` });
  return problems;
}

/** Runs in the page: the interactions demo number `index` offers. */
function listActions([index, maxButtons, maxOptions]) {
  const demo = document.querySelectorAll('figure.demo')[index];
  const body = demo?.querySelector('.demo-body');
  if (!body) return [];
  const actions = [];
  const ok = (el) => !el.closest('.code-panel') && !el.disabled && el.getBoundingClientRect().width > 0;
  [...body.querySelectorAll('input[type="range"]')].filter(ok).forEach((el, i) => {
    actions.push({ type: 'range', i, value: el.min || '0', label: 'min' }, { type: 'range', i, value: el.max || '100', label: 'max' });
  });
  [...body.querySelectorAll('select')].filter(ok).forEach((el, i) => {
    [...el.options].slice(0, maxOptions).forEach((o) => actions.push({ type: 'select', i, value: o.value, label: o.textContent.trim() }));
  });
  [...body.querySelectorAll('input[type="checkbox"]')].filter(ok).forEach((el, i) => actions.push({ type: 'check', i }));
  const buttons = [...body.querySelectorAll('button')].filter(ok);
  buttons.slice(0, maxButtons).forEach((el) => {
    const i = [...body.querySelectorAll('button')].indexOf(el);
    actions.push({ type: 'button', i, label: (el.textContent || el.getAttribute('aria-label') || '').trim().slice(0, 30) });
  });
  return actions;
}

/** Runs in the page: perform one action on demo number `index` (React-compatible value setting). */
function act([index, a]) {
  const body = document.querySelectorAll('figure.demo')[index].querySelector('.demo-body');
  if (a.type === 'range') {
    const el = [...body.querySelectorAll('input[type="range"]')].filter((e) => !e.closest('.code-panel') && !e.disabled)[a.i];
    if (!el) return false;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, a.value);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  } else if (a.type === 'select') {
    const el = [...body.querySelectorAll('select')].filter((e) => !e.closest('.code-panel') && !e.disabled)[a.i];
    if (!el) return false;
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(el, a.value);
    el.dispatchEvent(new Event('change', { bubbles: true }));
  } else if (a.type === 'check') {
    const el = [...body.querySelectorAll('input[type="checkbox"]')].filter((e) => !e.closest('.code-panel') && !e.disabled)[a.i];
    if (!el) return false;
    el.click();
  } else {
    const el = body.querySelectorAll('button')[a.i];
    if (!el || el.disabled || el.closest('.code-panel')) return false;
    el.click();
  }
  return true;
}

async function settle(page) {
  await page.waitForTimeout(120);
  await page.waitForFunction(() => !document.querySelector('[aria-busy="true"]'), null, { timeout: 20000 }).catch(() => {});
  await page.waitForTimeout(80);
}

async function checkPage(browser, base, path, vp) {
  const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height }, isMobile: vp.name === 'phone', hasTouch: vp.name === 'phone' });
  const page = await ctx.newPage();
  page.setDefaultTimeout(20000); // an animated demo never becomes "stable": don't wait forever
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e).slice(0, 200)));
  page.on('console', (m) => m.type() === 'error' && !m.text().startsWith('Failed to load resource') && errors.push(m.text().slice(0, 200)));
  page.on('dialog', (d) => d.dismiss());
  page.on('response', (r) => r.status() >= 400 && errors.push(`HTTP ${r.status()} ${r.url().replace(base, '/')}`));
  const found = [];
  try {
    await page.goto(base + path, { waitUntil: 'networkidle', timeout: 60000 });
    await hydrate(page);
    const titles = await page.$$eval('figure.demo', (els) => els.map((e) => e.querySelector('.demo-title')?.textContent?.replace(/^Interactive\s*/, '').trim() ?? ''));
    for (let d = 0; d < titles.length; d++) {
      const record = (state, problems) => {
        for (const p of problems) found.push({ page: path, viewport: vp.name, demo: titles[d], index: d, state, ...p });
      };
      record('default', await page.evaluate(layoutProblems, d));
      if (!vp.interact) continue;
      const actions = await page.evaluate(listActions, [d, MAX_BUTTONS, MAX_OPTIONS]);
      for (const a of actions) {
        const nErr = errors.length;
        const done = await page.evaluate(act, [d, a]).catch(() => false);
        if (!done) continue;
        await settle(page);
        const state = `${a.type}${a.label ? ' ' + a.label : ''}`;
        record(state, await page.evaluate(layoutProblems, d));
        for (const e of errors.slice(nErr)) record(state, [{ kind: 'error', what: e }]);
      }
    }
    if (errors.length && !vp.interact) found.push({ page: path, viewport: vp.name, demo: '', state: 'load', kind: 'error', what: errors.join(' | ') });
    if (shots && vp.name === 'phone') {
      const bad = [...new Set(found.map((f) => f.index))];
      await page.reload({ waitUntil: 'networkidle' });
      await hydrate(page);
      await page.addStyleTag({ content: '.site-header { position: static !important; }' }); // not over the shots
      for (const d of bad) {
        const el = page.locator('figure.demo').nth(d);
        await el.scrollIntoViewIfNeeded();
        await el.screenshot({ path: join(shots, `${path.replace(/\//g, '_')}${d}.png`) }).catch(() => {});
      }
    }
  } catch (e) {
    found.push({ page: path, viewport: vp.name, demo: '', state: 'load', kind: 'error', what: String(e).slice(0, 300) });
  } finally {
    await ctx.close();
  }
  return found;
}

const pages = args.length ? args : pagesInDist();
if (shots) mkdirSync(shots, { recursive: true });
const PAGE_LIMIT_MS = 10 * 60 * 1000;
const partial = out ? `${out}.partial.jsonl` : null;
if (partial) writeFileSync(partial, '');
/** One page in one viewport, given up after PAGE_LIMIT_MS; results are appended to <out>.partial.jsonl. */
async function checkWithLimit(browser, base, p, vp) {
  const attempt = async () => {
    let timer;
    const limit = new Promise((resolve) => {
      timer = setTimeout(() => resolve(null), PAGE_LIMIT_MS);
    });
    const found = await Promise.race([checkPage(browser, base, p, vp), limit]);
    clearTimeout(timer);
    return found;
  };
  // A page that stalls (seen once under load, never alone) gets one more try before it counts.
  const found = (await attempt()) ??
    (await attempt()) ?? [{ page: p, viewport: vp.name, demo: '', state: 'load', kind: 'error', what: `gave up after ${PAGE_LIMIT_MS / 60000} min, twice` }];
  if (partial) appendFileSync(partial, found.map((f) => JSON.stringify(f) + '\n').join(''));
  console.error(`  ${vp.name} ${p || '(home)'}: ${found.length}`);
  return found;
}
const server = await serve();
const browser = await launch();
let results;
try {
  const jobs = pages.flatMap((p) => VIEWPORTS.map((vp) => [p, vp]));
  results = (await pool(jobs, CONCURRENCY, ([p, vp]) => checkWithLimit(browser, server.base, p, vp))).flat();
} finally {
  await browser.close();
  server.stop();
}

// One line per demo and kind, with the states it shows up in.
const groups = new Map();
for (const r of results) {
  const k = `${r.page} | ${r.demo} | ${r.viewport} | ${r.kind} | ${r.what}`;
  const g = groups.get(k) ?? { ...r, states: [] };
  g.states.push(r.state);
  groups.set(k, g);
}
const list = [...groups.values()];
const byKind = {};
for (const g of list) byKind[g.kind] = (byKind[g.kind] ?? 0) + 1;
console.log(`${pages.length} pages, ${VIEWPORTS.map((v) => v.name).join(' and ')}: ${list.length} problems`, byKind);
for (const g of list.slice(0, 400)) {
  const states = [...new Set(g.states)];
  console.log(`${g.page} | ${g.demo} | ${g.viewport} | ${g.kind}: ${g.what}  [${states.slice(0, 4).join('; ')}${states.length > 4 ? '; …' : ''}]`);
}
if (out) writeFileSync(out, JSON.stringify(list, null, 1));
process.exit(list.length ? 1 : 0);
