/**
 * Loaders for the Data formats and EEG-BIDS page (data/scripts/make_formats_bids_data.py):
 * - fb_edf_segment.json/.bin: 3 s of one raw ERP CORE recording (participant 13, P3), 33 channels at
 *   1024 Hz, the values of the authors' file (float32 µV, with the DC offsets of a BioSemi recording);
 * - fb_bids_example.json: the EEG-BIDS dataset MNE-BIDS writes from that recording, with defaults
 *   only and completed by hand, and what the BIDS validator says about each.
 * ERP CORE by Kappenman & Luck (Kappenman et al., 2021), CC BY-SA 4.0.
 */
const base = () => import.meta.env.BASE_URL.replace(/\/$/, '');

export interface EdfSegment {
  channels: string[];
  channel_types: string[];
  sfreq: number;
  n_times: number;
  lsb_uv: number;
  window_in_recording_s: [number, number];
  attribution: string;
  /** [channel][time], µV */
  data: Float32Array[];
}

let segCache: Promise<EdfSegment> | null = null;

export function loadEdfSegment(): Promise<EdfSegment> {
  if (!segCache) {
    segCache = Promise.all([
      fetch(`${base()}/data/fb_edf_segment.json`).then((r) => {
        if (!r.ok) throw new Error(`fb_edf_segment.json: HTTP ${r.status}`);
        return r.json();
      }),
      fetch(`${base()}/data/fb_edf_segment.bin`).then((r) => {
        if (!r.ok) throw new Error(`fb_edf_segment.bin: HTTP ${r.status}`);
        return r.arrayBuffer();
      }),
    ]).then(([meta, buf]) => {
      const all = new Float32Array(buf);
      const n = meta.n_times as number;
      const data = (meta.channels as string[]).map((_, i) => all.subarray(i * n, (i + 1) * n));
      return { ...meta, data } as EdfSegment;
    });
    segCache.catch(() => (segCache = null));
  }
  return segCache;
}

export interface BidsFile {
  path: string;
  bytes: number;
  text?: string;
  binary?: boolean;
  more_lines?: number;
}

export interface BidsIssue {
  severity: 'error' | 'warning';
  code: string;
  count: number;
  fields: string[];
  files: string[];
  example: string;
}

export interface BidsVersion {
  files: BidsFile[];
  validation: { validator: string; issues: BidsIssue[] };
}

export interface BidsExample {
  mne_bids: string;
  mne: string;
  attribution: string;
  versions: { defaults: BidsVersion; completed: BidsVersion };
}

let bidsCache: Promise<BidsExample> | null = null;

export function loadBidsExample(): Promise<BidsExample> {
  if (!bidsCache) {
    bidsCache = fetch(`${base()}/data/fb_bids_example.json`).then((r) => {
      if (!r.ok) throw new Error(`fb_bids_example.json: HTTP ${r.status}`);
      return r.json();
    });
    bidsCache.catch(() => (bidsCache = null));
  }
  return bidsCache;
}
