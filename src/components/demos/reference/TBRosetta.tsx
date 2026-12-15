/** The same EEG step in MNE-Python, EEGLAB, FieldTrip and Brainstorm, with each toolbox's default. */
import { useState } from 'react';
import { STEPS, TOOLBOXES, type StepId, type ToolboxId } from './toolboxRosetta';

function ButtonRow<T extends string>(props: { label: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div>
      <div className="demo-sub">{props.label}</div>
      <div className="tb-row" role="group" aria-label={props.label}>
        {props.options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export default function TBRosetta() {
  const [stepId, setStepId] = useState<StepId>('filter');
  const [tb, setTb] = useState<ToolboxId>('mne');
  const [copied, setCopied] = useState<'idle' | 'ok' | 'fail'>('idle');
  const step = STEPS.find((s) => s.id === stepId)!;
  const entry = step.entries[tb];
  const tbInfo = TOOLBOXES.find((t) => t.id === tb)!;
  const copy = () => {
    // The clipboard can be refused (permissions, insecure context): say so instead of failing silently.
    const done = (state: 'ok' | 'fail') => {
      setCopied(state);
      setTimeout(() => setCopied('idle'), 1500);
    };
    if (!navigator.clipboard) return done('fail');
    navigator.clipboard.writeText(entry.code).then(() => done('ok'), () => done('fail'));
  };
  return (
    <div className="tb-rosetta">
      <ButtonRow label="Step" options={STEPS.map((s) => ({ value: s.id, label: s.label }))} value={stepId} onChange={setStepId} />
      <ButtonRow label="Toolbox" options={TOOLBOXES.map((t) => ({ value: t.id, label: t.label }))} value={tb} onChange={setTb} />
      <p className="tb-lesson">{step.lesson}</p>
      <div className="tb-code">
        <div className="tb-code-head">
          <span>{tbInfo.label} · {tbInfo.lang}</span>
          <button type="button" className="demo-button" onClick={copy}>{copied === 'ok' ? 'Copied' : copied === 'fail' ? 'Copy failed' : 'Copy'}</button>
        </div>
        {/* Long lines scroll inside the box rather than widening the demo. */}
        <pre aria-label={`${tbInfo.label} code (${tbInfo.lang})`} tabIndex={0} style={{ overflowX: 'auto' }}><code>{entry.code}</code></pre>
      </div>
      <p className="demo-note">A sketch of the calls, not a complete script: file names and event codes are placeholders.</p>
      <div className="demo-sub">What each toolbox does by default</div>
      <div className="tb-table-wrap">
        <table className="demo-table tb-table">
          <tbody>
            {TOOLBOXES.map((t) => (
              <tr key={t.id} className={t.id === tb ? 'tb-current' : undefined}>
                <th scope="row">
                  <button type="button" className="tb-link" onClick={() => setTb(t.id)} aria-pressed={t.id === tb}>
                    {t.label}
                  </button>
                </th>
                <td>{step.entries[t.id].byDefault}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <style>{`
        .tb-row { display: flex; flex-wrap: wrap; gap: 0.35rem; }
        .tb-row button {
          background: var(--bg); border: 1px solid var(--border); border-radius: 999px;
          padding: 0.25rem 0.75rem; font: inherit; font-size: 0.85rem; color: var(--text-muted); cursor: pointer;
        }
        .tb-row button[aria-pressed='true'] { background: var(--accent-soft); color: var(--accent); border-color: var(--accent); font-weight: 600; }
        .tb-lesson { font-size: 0.9rem; margin: 0.8rem 0 0.6rem; }
        .tb-code { min-width: 0; }
        .tb-code-head {
          display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;
          padding: 0.3rem 0.4rem 0.3rem 0.9rem; border: 1px solid var(--border); border-bottom: 0;
          border-radius: 8px 8px 0 0; background: var(--bg-muted); font-size: 0.75rem; color: var(--text-muted);
        }
        .tb-code-head .demo-button { font-size: 0.75rem; padding: 0.2rem 0.55rem; }
        .tb-code pre {
          margin: 0; padding: 0.6rem 0.9rem 0.8rem; border-radius: 0 0 8px 8px; background: var(--bg-muted); border: 1px solid var(--border);
          border-top-style: dashed; overflow-x: auto; font-size: 0.78rem; line-height: 1.5; max-width: 100%;
        }
        .tb-table-wrap { overflow-x: auto; }
        .tb-table { width: 100%; border-collapse: collapse; margin-top: 0.3rem; }
        .tb-table th { text-align: left; vertical-align: top; white-space: nowrap; width: 1%; }
        .tb-table td, .tb-table th { border-top: 1px solid var(--border); }
        .tb-table tr.tb-current td, .tb-table tr.tb-current th { background: var(--accent-soft); }
        .tb-link { background: none; border: none; padding: 0; font: inherit; font-weight: 600; color: var(--accent); cursor: pointer; }
      `}</style>
    </div>
  );
}
