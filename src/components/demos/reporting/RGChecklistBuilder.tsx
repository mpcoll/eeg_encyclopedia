/**
 * Reporting-checklist builder. The reader ticks the steps of their study; the builder assembles the
 * "How to report it" blocks of the corresponding pages (extracted at build time by
 * src/lib/content/reporting.ts, see RGChecklist.astro) into one checklist, which can be ticked off and
 * exported as Markdown.
 */
import { useMemo, useState } from 'react';

export interface RGPiece {
  html: string;
  md: string;
}
export interface RGBlock {
  intro: RGPiece | null;
  items: RGPiece[];
  notes: RGPiece | null;
  example: RGPiece | null;
}
export interface RGPage {
  id: string;
  title: string;
  href: string;
  /** Absolute URL, for the Markdown export. */
  absHref: string;
  section: string;
  sectionTitle: string;
  group: string;
  blocks: RGBlock[];
}
export interface RGPreset {
  id: string;
  label: string;
  pages: string[];
}

interface Props {
  pages: RGPage[];
  presets: RGPreset[];
  defaultPreset: string;
  /** Absolute URL of the page the builder lives on (cited in the export). */
  sourceUrl: string;
}

const itemKey = (page: string, b: number, i: number) => `${page}#${b}.${i}`;

export default function RGChecklistBuilder({ pages, presets, defaultPreset, sourceUrl }: Props) {
  const [selected, setSelected] = useState<Set<string>>(() => new Set(presets.find((p) => p.id === defaultPreset)?.pages ?? []));
  const [done, setDone] = useState<Set<string>>(() => new Set());
  const [examples, setExamples] = useState(true);
  const [copied, setCopied] = useState<'idle' | 'ok' | 'fail'>('idle');
  // Sections open at first: those of the default preset (the others start folded, to keep the picker short).
  const [initiallyOpen] = useState(() => new Set(pages.filter((p) => selected.has(p.id)).map((p) => p.section)));

  // Sections and their groups, in reading order.
  const sections = useMemo(() => {
    const out: { id: string; title: string; groups: { title: string; pages: RGPage[] }[] }[] = [];
    for (const p of pages) {
      let s = out.find((x) => x.id === p.section);
      if (!s) out.push((s = { id: p.section, title: p.sectionTitle, groups: [] }));
      let g = s.groups.find((x) => x.title === p.group);
      if (!g) s.groups.push((g = { title: p.group, pages: [] }));
      g.pages.push(p);
    }
    return out;
  }, [pages]);

  const chosen = pages.filter((p) => selected.has(p.id));
  const nItems = chosen.reduce((a, p) => a + p.blocks.reduce((b, bl) => b + Math.max(bl.items.length, bl.intro || bl.notes ? 1 : 0), 0), 0);
  const activePreset = presets.find((pr) => pr.pages.length === selected.size && pr.pages.every((id) => selected.has(id)))?.id;

  const toggle = (id: string) =>
    setSelected((s) => {
      const n = new Set(s);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });
  const setMany = (ids: string[], on: boolean) =>
    setSelected((s) => {
      const n = new Set(s);
      for (const id of ids) {
        if (on) n.add(id);
        else n.delete(id);
      }
      return n;
    });
  const toggleDone = (k: string) =>
    setDone((s) => {
      const n = new Set(s);
      if (n.has(k)) n.delete(k);
      else n.add(k);
      return n;
    });

  const markdown = useMemo(() => {
    const lines: string[] = [
      '# EEG reporting checklist',
      '',
      `Assembled with the reporting-checklist builder of the EEG Encyclopedia (${sourceUrl}). Items follow the COBIDAS MEEG recommendations (Pernet et al., 2020, Nature Neuroscience 23, 1473–1483, https://doi.org/10.1038/s41593-020-00709-0) where they cover a step; each section links to the page it comes from.`,
      '',
    ];
    let lastSection = '';
    for (const p of chosen) {
      if (p.sectionTitle !== lastSection) {
        lines.push(`## ${p.sectionTitle}`, '');
        lastSection = p.sectionTitle;
      }
      lines.push(`### ${p.title}`, '', `<${p.absHref}>`, '');
      p.blocks.forEach((bl, b) => {
        if (bl.intro) lines.push(bl.intro.md, '');
        if (bl.items.length) {
          bl.items.forEach((it, i) => lines.push(`- [${done.has(itemKey(p.id, b, i)) ? 'x' : ' '}] ${it.md}`));
          lines.push('');
        }
        if (bl.notes) lines.push(bl.notes.md, '');
        if (examples && bl.example) lines.push(...bl.example.md.split('\n').map((l) => (l ? `> ${l}` : '>')), '');
      });
    }
    return lines.join('\n').replace(/\n{3,}/g, '\n\n');
  }, [chosen, done, examples, sourceUrl]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(markdown);
      setCopied('ok');
    } catch {
      setCopied('fail');
    }
    setTimeout(() => setCopied('idle'), 2500);
  };
  const download = () => {
    const blob = new Blob([markdown], { type: 'text/markdown' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'eeg-reporting-checklist.md';
    a.click();
    URL.revokeObjectURL(a.href);
  };

  return (
    <div className="rgc">
      <div className="rgc-presets">
        <span className="rgc-label">Start from</span>
        {presets.map((pr) => (
          <button key={pr.id} type="button" className="demo-button" aria-pressed={activePreset === pr.id} onClick={() => setSelected(new Set(pr.pages))}>
            {pr.label}
          </button>
        ))}
        <button type="button" className="demo-button" onClick={() => setSelected(new Set())}>
          Clear
        </button>
      </div>

      <div className="rgc-picker" role="group" aria-label="Steps in your study">
        {sections.map((s) => {
          const ids = s.groups.flatMap((g) => g.pages.map((p) => p.id));
          const n = ids.filter((id) => selected.has(id)).length;
          return (
            <details key={s.id} className="rgc-section" open={initiallyOpen.has(s.id)}>
              <summary>
                <span className="rgc-section-title" style={{ color: `var(--s-${s.id})` }}>
                  {s.title}
                </span>
                <span className="rgc-count">
                  {n} of {ids.length}
                </span>
              </summary>
              {/* Outside <summary>, which may not hold another control; CSS puts it on the summary's row. */}
              <button type="button" className="rgc-all" aria-label={`${n < ids.length ? 'Select all' : 'Select none'}: ${s.title}`} onClick={() => setMany(ids, n < ids.length)}>
                {n < ids.length ? 'all' : 'none'}
              </button>
              {s.groups.map((g) => (
                <div key={g.title} className="rgc-group">
                  {s.groups.length > 1 && <div className="rgc-group-title">{g.title}</div>}
                  <div className="rgc-chips">
                    {g.pages.map((p) => (
                      <label key={p.id} className={`rgc-chip${selected.has(p.id) ? ' on' : ''}`}>
                        <input type="checkbox" checked={selected.has(p.id)} onChange={() => toggle(p.id)} />
                        {p.title}
                      </label>
                    ))}
                  </div>
                </div>
              ))}
            </details>
          );
        })}
      </div>

      <div className="rgc-toolbar">
        <span className="demo-readout">
          <span>
            <b>{nItems}</b> {nItems === 1 ? 'item' : 'items'} from <b>{chosen.length}</b> {chosen.length === 1 ? 'page' : 'pages'}
            {done.size > 0 && (
              <>
                {' '}
                · <b>{[...done].filter((k) => selected.has(k.split('#')[0])).length}</b> ticked
              </>
            )}
          </span>
        </span>
        <label className="demo-check">
          <input type="checkbox" checked={examples} onChange={(e) => setExamples(e.target.checked)} />
          Example wording
        </label>
        <button type="button" className="demo-button" onClick={copy} disabled={chosen.length === 0}>
          {copied === 'ok' ? 'Copied' : copied === 'fail' ? 'Copy failed' : 'Copy as Markdown'}
        </button>
        <button type="button" className="demo-button" onClick={download} disabled={chosen.length === 0}>
          Download .md
        </button>
      </div>

      <div className="rgc-out" aria-live="polite">
        {chosen.length === 0 && <p className="demo-note">Tick the steps your study used, or start from a preset.</p>}
        {chosen.map((p, idx) => (
          <section key={p.id} className="rgc-page">
            {(idx === 0 || chosen[idx - 1].section !== p.section) && (
              <div className="rgc-out-section" style={{ color: `var(--s-${p.section})` }}>
                {p.sectionTitle}
              </div>
            )}
            <h4 className="rgc-page-title">
              <a href={p.href}>{p.title}</a>
            </h4>
            {p.blocks.map((bl, b) => (
              <div key={b} className="rgc-block">
                {bl.intro && <div className="rgc-prose" dangerouslySetInnerHTML={{ __html: bl.intro.html }} />}
                {bl.items.length > 0 && (
                  <ul className="rgc-items">
                    {bl.items.map((it, i) => {
                      const k = itemKey(p.id, b, i);
                      return (
                        <li key={i} className={done.has(k) ? 'done' : undefined}>
                          <label>
                            <input type="checkbox" checked={done.has(k)} onChange={() => toggleDone(k)} />
                            <span dangerouslySetInnerHTML={{ __html: it.html }} />
                          </label>
                        </li>
                      );
                    })}
                  </ul>
                )}
                {bl.notes && <div className="rgc-prose" dangerouslySetInnerHTML={{ __html: bl.notes.html }} />}
                {examples && bl.example && (
                  <blockquote className="rgc-example">
                    <span className="rgc-label">Example wording</span>
                    <div dangerouslySetInnerHTML={{ __html: bl.example.html }} />
                  </blockquote>
                )}
              </div>
            ))}
          </section>
        ))}
      </div>
    </div>
  );
}
