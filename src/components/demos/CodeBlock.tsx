/** A copyable code listing for demos ("MNE-Python equivalent of the current settings"), hidden until the reader asks for it. */
import { useId, useState, type ReactNode } from 'react';
import { MNE_VERSION } from '../../data/versions';

export default function CodeBlock(props: { code: string; title?: string; note?: string; controls?: ReactNode }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState<'idle' | 'ok' | 'fail'>('idle');
  const id = useId();
  const code = props.code.trimEnd();
  const copy = () => {
    // The clipboard can be refused (permissions, insecure context): say so instead of failing silently.
    const done = (state: 'ok' | 'fail') => {
      setCopied(state);
      setTimeout(() => setCopied('idle'), 1500);
    };
    if (!navigator.clipboard) return done('fail');
    navigator.clipboard.writeText(code).then(() => done('ok'), () => done('fail'));
  };
  return (
    <div className="code-panel">
      <button type="button" className="code-toggle" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
        <span className="code-toggle-icon" aria-hidden="true">{open ? '▾' : '▸'}</span>
        {open ? 'Hide' : 'Show'} MNE-Python code
      </button>
      {open && (
        <div id={id} className="code-panel-content">
          <div className="code-panel-head">
            <span className="demo-sub" style={{ margin: 0 }}>
              {props.title ?? 'MNE-Python equivalent of the current settings'} (checked with MNE {MNE_VERSION})
            </span>
            {props.controls}
          </div>
          <div className="code-panel-body">
            <button type="button" className="demo-button code-copy" onClick={copy}>{copied === 'ok' ? 'Copied' : copied === 'fail' ? 'Copy failed' : 'Copy'}</button>
            <pre><code>{code}</code></pre>
          </div>
          {props.note && <p className="demo-note">{props.note}</p>}
        </div>
      )}
    </div>
  );
}
