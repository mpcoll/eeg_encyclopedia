/** A copyable code listing for demos ("MNE-Python equivalent of the current settings"), hidden until the reader asks for it. */
import { useId, useState, type ReactNode } from 'react';
import { MNE_VERSION } from '../../data/versions';

export default function CodeBlock(props: { code: string; title?: string; note?: string; controls?: ReactNode }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const id = useId();
  const code = props.code.trimEnd();
  const copy = () => {
    navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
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
            <button type="button" className="demo-button code-copy" onClick={copy}>{copied ? 'Copied' : 'Copy'}</button>
            <pre><code>{code}</code></pre>
          </div>
          {props.note && <p className="demo-note">{props.note}</p>}
        </div>
      )}
    </div>
  );
}
