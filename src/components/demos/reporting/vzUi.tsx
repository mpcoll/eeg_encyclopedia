/** Layout helpers for the visualization demos: a control grid with wider cells and a segmented control that wraps (same look as ui Segmented). */
import type { ReactNode } from 'react';

export function VZControls(props: { children: ReactNode }) {
  return (
    <div className="demo-controls" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 300px), 1fr))' }}>
      {props.children}
    </div>
  );
}

export function VZSeg<T extends string>(props: { label?: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void; wide?: boolean }) {
  return (
    <div style={{ minWidth: 0, maxWidth: '100%', gridColumn: props.wide ? '1 / -1' : undefined }}>
      {props.label && <div className="demo-sub">{props.label}</div>}
      <div className="demo-seg" role="group" aria-label={props.label} style={{ flexWrap: 'wrap', maxWidth: '100%' }}>
        {props.options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)} style={{ whiteSpace: 'nowrap' }}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}
