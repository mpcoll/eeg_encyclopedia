/** A segmented control that wraps onto several lines on narrow screens (same look as ui Segmented). */
export function WrapSeg<T extends string>(props: { label?: string; options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div style={{ maxWidth: '100%' }}>
      {props.label && <div className="demo-sub">{props.label}</div>}
      <div className="demo-seg" role="group" aria-label={props.label} style={{ flexWrap: 'wrap', maxWidth: '100%' }}>
        {props.options.map((o) => (
          <button key={o.value} type="button" aria-pressed={o.value === props.value} onClick={() => props.onChange(o.value)}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}
