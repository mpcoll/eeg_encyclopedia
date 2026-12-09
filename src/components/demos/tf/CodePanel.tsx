/** "MNE-Python equivalent" panel: code for one method at the demo's current settings, with a copy button. */
import { useState } from 'react';
import type { TFMethod } from '../../../lib/dsp/kernels';
import { Segmented } from '../ui';
import { METHODS, METHOD_INFO, type TFParams } from './methods';
import { mneCode, type CodeContext } from './mneCode';
import { MNE_VERSION } from '../../../data/versions';

export default function CodePanel(props: { params: TFParams; ctx: (m: TFMethod) => CodeContext; note?: string }) {
  const [method, setMethod] = useState<TFMethod>('morlet');
  const [copied, setCopied] = useState(false);
  const code = mneCode(method, props.params, props.ctx(method)).trimEnd();
  const copy = () => {
    navigator.clipboard?.writeText(code).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  };
  return (
    <div className="code-panel">
      <div className="code-panel-head">
        <span className="demo-sub" style={{ margin: 0 }}>MNE-Python equivalent of the current settings (checked with MNE {MNE_VERSION})</span>
        <Segmented<TFMethod> value={method} onChange={setMethod} options={METHODS.map((m) => ({ value: m, label: METHOD_INFO[m].label }))} />
      </div>
      <div className="code-panel-body">
        <button type="button" className="demo-button code-copy" onClick={copy}>{copied ? 'Copied' : 'Copy'}</button>
        <pre><code>{code}</code></pre>
      </div>
      {props.note && <p className="demo-note">{props.note}</p>}
    </div>
  );
}
