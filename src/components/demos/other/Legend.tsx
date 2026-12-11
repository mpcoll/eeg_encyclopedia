/** Small line-swatch legend for LinePlot (which draws none). */
export default function Legend(props: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="demo-readout" style={{ marginTop: '0.2rem' }}>
      {props.items.map((it) => (
        <span key={it.label} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
          <svg width="26" height="10" aria-hidden="true">
            <line x1="1" x2="25" y1="5" y2="5" stroke={it.color} strokeWidth="2.5" strokeDasharray={it.dashed ? '5 3' : undefined} />
          </svg>
          {it.label}
        </span>
      ))}
    </div>
  );
}
