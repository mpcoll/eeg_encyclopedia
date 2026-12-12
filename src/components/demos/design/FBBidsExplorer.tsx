/** The EEG-BIDS dataset MNE-BIDS writes from one raw ERP CORE recording: defaults vs. completed by hand. */
import { useEffect, useState } from 'react';
import CodeBlock from '../CodeBlock';
import { WrapSeg } from './designPlots';
import { loadBidsExample, type BidsExample } from '../../../lib/data/fbData';
import { bidsCode } from './code/formatsBids';

type Ver = 'defaults' | 'completed';

/** What a careful reader should notice in each file (not what the validator says). */
const NOTES: Record<Ver, Record<string, string>> = {
  defaults: {
    'dataset_description.json': 'Placeholders: “[Unspecified]” as the name and “[Unspecified1]” as authors, and no licence. The validator accepts them.',
    'participants.tsv': 'Age, sex and handedness are n/a: MNE-BIDS writes only what raw.info holds.',
    'sub-013/eeg/sub-013_task-P3_eeg.json':
      'Manufacturer “Brain Products” is wrong: the data were recorded with a BioSemi ActiveTwo, and the value comes from the output format (BrainVision). EEGReference and EEGGround are n/a.',
    'sub-013/eeg/sub-013_task-P3_channels.tsv':
      'high_cutoff 512 Hz is the Nyquist frequency (what MNE puts in raw.info when the file gives no low-pass), not the amplifier’s anti-aliasing filter (204.8 Hz). low_cutoff 0 is right: no high-pass.',
    'sub-013/eeg/sub-013_space-CapTrak_electrodes.tsv':
      'Template positions (colin27_1005, set with set_montage), written in a CapTrak space as if they had been measured on this participant.',
    'sub-013/eeg/sub-013_space-CapTrak_coordsystem.json':
      'The landmark coordinates are the template’s fiducials, not this participant’s.',
    'sub-013/eeg/sub-013_task-P3_events.tsv':
      'The first two events are responses without a stimulus (button presses before the first trial): keep them, and say so, rather than delete them silently.',
    'sub-013/eeg/sub-013_task-P3_events.json': 'The event values (11–55, 201, 202) are not described: a reader cannot tell targets from non-targets.',
  },
  completed: {
    'dataset_description.json': 'Name, authors, licence, how to acknowledge, DOI: added with make_dataset_description().',
    'participants.tsv': 'Filled in from the ERP CORE demographics file.',
    'sub-013/eeg/sub-013_task-P3_eeg.json':
      'Manufacturer, model, reference (CMS/DRL), ground, hardware filters and task description: added with update_sidecar_json().',
    'sub-013/eeg/sub-013_task-P3_channels.tsv': 'high_cutoff corrected to the hardware anti-aliasing filter (204.8 Hz).',
    'sub-013/eeg/sub-013_task-P3_events.json': 'One description per event value, and the 26 ms monitor delay in the onset description.',
    'sub-013/eeg/sub-013_task-P3_events.tsv':
      'The first two events are responses without a stimulus (button presses before the first trial): keep them, and say so, rather than delete them silently.',
    README: 'Written by hand: what the data are, where they come from, that positions were not digitized.',
  },
};

const ST = {
  tree: { listStyle: 'none', margin: 0, padding: 0, fontFamily: 'var(--font-mono)', fontSize: '0.78rem', lineHeight: 1.5 },
  file: { background: 'none', border: 'none', padding: '0 0.2rem', cursor: 'pointer', color: 'var(--accent)', font: 'inherit', textAlign: 'left' as const, overflowWrap: 'anywhere' as const },
  active: { background: 'var(--accent-soft)', borderRadius: 3 },
  dir: { color: 'var(--text-muted)' },
  size: { color: 'var(--text-muted)', fontSize: '0.72rem' },
  dot: { display: 'inline-block', width: 7, height: 7, borderRadius: '50%', background: 'var(--c-pitfall)', marginRight: 4 },
  issues: { margin: 0, paddingLeft: '1.1rem', fontSize: '0.8rem', overflowWrap: 'anywhere' as const },
  pre: { maxHeight: 320, overflow: 'auto', fontSize: '0.75rem', padding: '0.6rem', background: 'var(--bg-muted)', border: '1px solid var(--border)', borderRadius: 4, whiteSpace: 'pre' as const },
};

function fmtBytes(b: number) {
  return b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : b >= 1e3 ? `${(b / 1e3).toFixed(1)} kB` : `${b} B`;
}

export default function FBBidsExplorer() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  const [ex, setEx] = useState<BidsExample | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (ready) loadBidsExample().then(setEx, (e) => setError(String(e?.message ?? e)));
  }, [ready]);
  const [ver, setVer] = useState<Ver>('defaults');
  const [sel, setSel] = useState('sub-013/eeg/sub-013_task-P3_eeg.json');

  const controls = (
    <div className="demo-controls">
      <WrapSeg<Ver>
        label="Dataset"
        options={[
          { value: 'defaults', label: 'write_raw_bids() with defaults' },
          { value: 'completed', label: 'Completed by hand' },
        ]}
        value={ver}
        onChange={setVer}
      />
    </div>
  );
  if (error) return <p className="demo-readout">Could not load the data: {error}</p>;
  if (!ex) return <div>{controls}<p className="demo-readout">Loading the example dataset…</p></div>;

  const v = ex.versions[ver];
  const files = v.files;
  const cur = files.find((f) => f.path === sel) ?? files.find((f) => f.path.endsWith('_eeg.json'))!;
  const errors = v.validation.issues.filter((i) => i.severity === 'error');
  const warnings = v.validation.issues.filter((i) => i.severity === 'warning');

  // tree rows: folders once, then files indented
  const rows: { key: string; depth: number; label: string; file?: (typeof files)[number] }[] = [{ key: '/', depth: 0, label: 'bids_root/' }];
  const seen = new Set<string>();
  for (const f of files) {
    const parts = f.path.split('/');
    for (let d = 0; d < parts.length - 1; d++) {
      const dir = parts.slice(0, d + 1).join('/');
      if (!seen.has(dir)) {
        seen.add(dir);
        rows.push({ key: dir, depth: d + 1, label: parts[d] + '/' });
      }
    }
    rows.push({ key: f.path, depth: parts.length, label: parts[parts.length - 1], file: f });
  }
  const note = NOTES[ver][cur.path];

  return (
    <div>
      {controls}
      <div className="demo-pair" style={{ marginTop: '0.6rem' }}>
        <div>
          <div className="demo-panel-title">Files</div>
          <ul style={ST.tree} aria-label="Files of the BIDS dataset">
            {rows.map((r) => (
              <li key={r.key} style={{ paddingLeft: `${r.depth * 0.9}rem` }}>
                {r.file ? (
                  <button
                    type="button"
                    style={r.file.path === cur.path ? { ...ST.file, ...ST.active } : ST.file}
                    onClick={() => setSel(r.file!.path)}
                    aria-pressed={r.file.path === cur.path}
                  >
                    {NOTES[ver][r.file.path] ? <span style={ST.dot} aria-hidden="true" /> : null}
                    {r.label} <span style={ST.size}>{fmtBytes(r.file.bytes)}</span>
                  </button>
                ) : (
                  <span style={ST.dir}>{r.label}</span>
                )}
              </li>
            ))}
          </ul>
        </div>
        <div>
          <div className="demo-panel-title">Validator: {v.validation.validator}</div>
          <p className="demo-readout" style={{ marginTop: 0 }}>
            <span>
              <b>{errors.length === 0 ? 'no errors' : `${errors.reduce((a, b) => a + b.count, 0)} errors`}</b>,{' '}
              {warnings.reduce((a, b) => a + b.count, 0)} warnings
            </span>
          </p>
          <ul style={ST.issues}>
            {v.validation.issues.map((is) => (
              <li key={is.code}>
                <b style={is.severity === 'error' ? { color: 'var(--c-pitfall)' } : undefined}>{is.severity}</b> {is.code} ×{is.count}
                {is.fields.length > 0 && <>: recommended fields missing: {is.fields.join(', ')}</>}
                {is.example && <> — {is.example}</>}
              </li>
            ))}
          </ul>
        </div>
      </div>
      <div className="demo-panel-title" style={{ marginTop: '0.6rem' }}>
        {cur.path} <span style={ST.size}>({fmtBytes(cur.bytes)})</span>
      </div>
      {note && <p className="demo-note" style={{ color: 'var(--text)' }}>{note}</p>}
      {cur.binary ? (
        <p className="demo-readout">Binary data (the samples, 33 channels × 386 047 samples as 32-bit floats): not shown.</p>
      ) : (
        // Tables keep one row per line and scroll sideways; JSON and text files wrap their long lines so
        // they read on a phone. The <code> lets the box scroll its contents rather than the page.
        <pre
          style={{ ...ST.pre, whiteSpace: cur.path.endsWith('.tsv') ? 'pre' : 'pre-wrap', overflowWrap: 'anywhere' }}
          tabIndex={0}
          aria-label={`Contents of ${cur.path}`}
        >
          <code style={{ fontSize: 'inherit' }}>
            {cur.text}
            {cur.more_lines ? `\n… ${cur.more_lines} more lines` : ''}
          </code>
        </pre>
      )}
      <p className="demo-note">
        Real data: the whole P3 recording of ERP CORE participant 13 (6 min 17 s), converted with MNE-BIDS {ex.mne_bids} (MNE-Python {ex.mne}) to
        BrainVision, and checked with the BIDS validator. Files marked with a dot have a note. The validator checks names, required fields and
        formats; it cannot know that the manufacturer is wrong or that positions are a template, and recommended fields only raise warnings.
      </p>
      <CodeBlock title="Write this dataset with MNE-BIDS" code={bidsCode(ver)} />
    </div>
  );
}
