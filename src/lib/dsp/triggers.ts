/**
 * Trigger codes on a digital port, how an amplifier samples them, and how MNE-Python's
 * find_events() reads them back.
 *
 * Model: a parallel-port-like output where each write sets all bits at once and the last write wins
 * (send code, wait for the pulse width, write 0). A second source (for example a response box wired
 * to other lines of the same trigger input) can be combined with the port by bitwise OR. The
 * amplifier reads the input at each sample instant (no latching), as most EEG amplifiers do.
 *
 * findEvents() is a port of mne.find_events (MNE 1.13, mne/event.py: _find_stim_steps and
 * _find_events, output='onset', no mask), including the shortest_event check, tested against MNE
 * fixtures (data/scripts/make_triggers_fixtures.py).
 */

export interface PortWrite {
  /** Time of the write (ms). */
  t: number;
  /** Value written (0 resets the lines). */
  value: number;
}

export interface CodeSpec {
  /** Onset time (ms). */
  t: number;
  /** Code value (1..255). */
  code: number;
  /** Pulse width (ms): the code is held this long, then 0 is written. */
  width: number;
  /** 'port': the shared output port (last write wins); 'or': a separate source combined by OR. */
  source?: 'port' | 'or';
}

/** Writes produced by a list of codes on each source, sorted in time (stable). */
export function codeWrites(codes: CodeSpec[]): { port: PortWrite[]; or: PortWrite[] } {
  const port: PortWrite[] = [];
  const or: PortWrite[] = [];
  for (const c of codes) {
    const dst = c.source === 'or' ? or : port;
    dst.push({ t: c.t, value: c.code }, { t: c.t + c.width, value: 0 });
  }
  const byTime = (a: PortWrite, b: PortWrite) => a.t - b.t;
  // Stable sort keeps the order of writes made at the same instant (the later one wins).
  return { port: port.slice().sort(byTime), or: or.slice().sort(byTime) };
}

function valueAt(writes: PortWrite[], t: number): number {
  let v = 0;
  for (const w of writes) {
    if (w.t <= t) v = w.value;
    else break;
  }
  return v;
}

/** Value of the trigger input at time t (ms): port value OR the second source. */
export function lineValue(codes: CodeSpec[], t: number): number {
  const { port, or } = codeWrites(codes);
  return valueAt(port, t) | valueAt(or, t);
}

/** Exact piecewise-constant trace of the trigger input: change points (ms) and the value after each. */
export function lineSteps(codes: CodeSpec[], t0: number, t1: number): { t: number[]; v: number[] } {
  const { port, or } = codeWrites(codes);
  const times = Array.from(new Set([t0, ...port.map((w) => w.t), ...or.map((w) => w.t)].filter((t) => t >= t0 && t <= t1))).sort((a, b) => a - b);
  const t: number[] = [];
  const v: number[] = [];
  for (const tt of times) {
    const val = valueAt(port, tt) | valueAt(or, tt);
    if (v.length === 0 || v[v.length - 1] !== val) {
      t.push(tt);
      v.push(val);
    }
  }
  return { t, v };
}

/**
 * Sample the trigger input at fs (Hz): sample k is taken at (k + phase) / fs seconds, for k = 0..n-1.
 * Returns the stim channel (integers) and the sample times in ms.
 */
export function sampleStim(codes: CodeSpec[], fs: number, n: number, phase = 0): { stim: Int32Array; tMs: Float64Array } {
  const { port, or } = codeWrites(codes);
  const stim = new Int32Array(n);
  const tMs = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const t = ((k + phase) / fs) * 1000;
    tMs[k] = t;
    stim[k] = valueAt(port, t) | valueAt(or, t);
  }
  return { stim, tMs };
}

export type Consecutive = 'increasing' | boolean;

export interface FindEventsResult {
  /** [sample, previous value, new value] for each event, as mne.find_events returns. */
  events: [number, number, number][];
  /** Set when MNE would raise the shortest_event ValueError (events then holds what was found). */
  error: string | null;
  nShort: number;
}

/** Port of mne.event._find_stim_steps (single channel, pad_stop = 0). */
export function findStimSteps(data: ArrayLike<number>, firstSamp: number, merge = 0): [number, number, number][] {
  let steps: [number, number, number][] = [];
  for (let i = 0; i < data.length - 1; i++) {
    if (data[i + 1] !== data[i]) steps.push([i + 1 + firstSamp, data[i], data[i + 1]]);
  }
  // pad_stop = 0
  const last = steps.length ? steps[steps.length - 1][2] : null;
  if (steps.length && last !== 0) steps.push([data.length + firstSamp, last as number, 0]);
  if (steps.length === 0) return steps;
  if (merge !== 0) {
    const n = steps.length;
    const close: boolean[] = [];
    for (let i = 0; i < n - 1; i++) close.push(steps[i + 1][0] - steps[i][0] <= Math.abs(merge));
    if (close.some(Boolean)) {
      let keep: boolean[];
      if (merge > 0) {
        // drop the earlier event (applied in order, as numpy's fancy assignment does)
        const pre = steps.map((s) => s[1]);
        for (let i = 0; i < n - 1; i++) if (close[i]) pre[i + 1] = steps[i][1];
        steps = steps.map((s, i) => [s[0], pre[i], s[2]] as [number, number, number]);
        keep = close.map((c) => !c).concat([true]);
      } else {
        const post = steps.map((s) => s[2]);
        for (let i = 0; i < n - 1; i++) if (close[i]) post[i] = steps[i + 1][2];
        steps = steps.map((s, i) => [s[0], s[1], post[i]] as [number, number, number]);
        keep = [true].concat(close.map((c) => !c));
      }
      steps = steps.filter((s, i) => keep[i] && s[1] !== s[2]);
    }
  }
  return steps;
}

/**
 * Port of mne.find_events(raw, output='onset', consecutive, min_duration, shortest_event) for one
 * stim channel with first_samp = 0. minDuration in seconds, fs in Hz.
 */
export function findEvents(
  stim: ArrayLike<number>,
  fs: number,
  opts: { consecutive?: Consecutive; minDuration?: number; shortestEvent?: number } = {},
): FindEventsResult {
  const consecutive = opts.consecutive ?? 'increasing';
  const shortest = opts.shortestEvent ?? 2;
  const minSamples = (opts.minDuration ?? 0) * fs;
  let merge = 0;
  if (minSamples > 0) {
    merge = Math.floor(minSamples);
    if (merge === minSamples) merge -= 1;
  }
  const data = Array.from(stim, (v) => Math.abs(Math.trunc(v)));
  const steps = findStimSteps(data, 0, merge);
  const onsets: number[] = [];
  const offsets: number[] = [];
  steps.forEach(([, pre, post], i) => {
    let on: boolean;
    let off: boolean;
    if (consecutive === 'increasing') {
      on = post > pre;
      off = (on || post === 0) && pre > 0;
    } else if (consecutive) {
      on = post > 0;
      off = pre > 0;
    } else {
      on = pre === 0;
      off = post === 0;
    }
    if (on) onsets.push(i);
    if (off) offsets.push(i);
  });
  let events: [number, number, number][] = [];
  if (onsets.length && offsets.length) {
    if (onsets[0] > offsets[0]) offsets.shift();
    if (onsets[onsets.length - 1] > offsets[offsets.length - 1]) onsets.pop();
    events = onsets.map((i) => steps[i]);
  }
  let nShort = 0;
  for (let i = 0; i < events.length - 1; i++) if (events[i + 1][0] - events[i][0] < shortest) nShort++;
  const error =
    nShort > 0
      ? `You have ${nShort} events shorter than the shortest_event. These are very unusual and you may want to set min_duration to a larger value e.g. x / raw.info['sfreq']. Where x = 1 sample shorter than the shortest event length.`
      : null;
  return { events, error, nShort };
}
