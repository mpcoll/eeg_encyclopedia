/** A copyable code listing for demos ("MNE-Python equivalent of the current settings"). */
import { useState } from 'react';
import { MNE_VERSION } from '../../data/versions';

export default function CodeBlock(props: { code: string; title?: string; note?: string }) {
  const [copied, setCopied] = useState(false);
  const code = props.code.trimEnd();
  const copy = () => {
    navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };
  return (
    <div className="code-panel">
      <div className="code-panel-head">
        <span className="demo-sub" style={{ margin: 0 }}>
          {props.title ?? 'MNE-Python equivalent of the current settings'} (checked with MNE {MNE_VERSION})
        </span>
      </div>
      <div className="code-panel-body">
        <button type="button" className="demo-button code-copy" onClick={copy}>{copied ? 'Copied' : 'Copy'}</button>
        <pre><code>{code}</code></pre>
      </div>
      {props.note && <p className="demo-note">{props.note}</p>}
    </div>
  );
}
