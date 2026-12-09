/** "MNE-Python equivalent" panel: code for one method at the demo's current settings, with a method picker. */
import { useState } from 'react';
import type { TFMethod } from '../../../lib/dsp/kernels';
import CodeBlock from '../CodeBlock';
import { Segmented } from '../ui';
import { METHODS, METHOD_INFO, type TFParams } from './methods';
import { mneCode, type CodeContext } from './mneCode';

export default function CodePanel(props: { params: TFParams; ctx: (m: TFMethod) => CodeContext; note?: string }) {
  const [method, setMethod] = useState<TFMethod>('morlet');
  return (
    <CodeBlock
      code={mneCode(method, props.params, props.ctx(method))}
      note={props.note}
      controls={<Segmented<TFMethod> value={method} onChange={setMethod} options={METHODS.map((m) => ({ value: m, label: METHOD_INFO[m].label }))} />}
    />
  );
}
