/** MNE-Python code panels for the experimental-design page (ERP CORE P3 single trials). */
import { erpcoreLoader } from '../../erp/code/erpcore';

/** Power of a within-participant comparison from real trial noise (pseudo-conditions + added effect). */
export function powerCode(p: { delta: number; sdEffect: number; nParticipants: number; nTrials: number; subjects: number[] }): string {
  return `${erpcoreLoader('P3', p.subjects)}
from scipy import stats

SUBJECTS = [${p.subjects.join(', ')}]
DELTA, SD_EFFECT = ${p.delta}, ${p.sdEffect}  # added effect (µV) and its SD across participants
N_PARTICIPANTS, N_TRIALS, N_SIMS = ${p.nParticipants}, ${p.nTrials}, 1000
rng = np.random.default_rng(0)


def frequent_scores(subject):
    """Mean amplitude 300-600 ms at Pz of every non-flagged frequent trial (µV)."""
    epochs, bins, flagged = load_erpcore("P3", subject)
    keep = np.array([2 in b for b in bins]) & ~flagged  # ERPLAB bin 2 = frequent
    ep = epochs[np.flatnonzero(keep)].pick("Pz").apply_baseline(BASELINE["P3"], verbose=False)
    x = ep.get_data()[:, 0] * 1e6
    i0, i1 = np.argmin(abs(ep.times - 0.3)), np.argmin(abs(ep.times - 0.6))
    return x[:, i0 : i1 + 1].mean(axis=1)


scores = [frequent_scores(s) for s in SUBJECTS]  # downloads about 8 MB per participant
crit = stats.t.ppf(0.975, N_PARTICIPANTS - 1)
hits = 0
for _ in range(N_SIMS):
    d = []
    for s in rng.integers(len(scores), size=N_PARTICIPANTS):  # participants, with replacement
        y = scores[s][rng.permutation(len(scores[s]))[: 2 * N_TRIALS]]  # trials, without replacement
        a, b = y[:N_TRIALS], y[N_TRIALS:]  # two pseudo-conditions with no true difference
        d.append(a.mean() - b.mean() + DELTA + SD_EFFECT * rng.standard_normal())
    t = np.mean(d) / (np.std(d, ddof=1) / np.sqrt(N_PARTICIPANTS))
    hits += abs(t) > crit
print(f"power with {N_PARTICIPANTS} participants x {N_TRIALS} trials per condition: {hits / N_SIMS:.2f}")
# The random draws differ from the browser's, so expect differences of a few percentage points.
`;
}

/** Fast vs slow halves of the rare trials, stimulus- and response-locked. */
export function rtSplitCode(p: { subjects: number[]; win: [number, number]; respWin: [number, number] }): string {
  return `${erpcoreLoader('P3', p.subjects)}
from scipy import stats

SUBJECTS = [${p.subjects.join(', ')}]
WIN = (${p.win[0]}, ${p.win[1]})  # stimulus-locked measurement window (ms)
RESP_WIN = (${p.respWin[0]}, ${p.respWin[1]})  # response-locked epoch (ms)
SFREQ = 128.0  # as the demo file


def rare_trials(subject):
    """Non-flagged rare trials at Pz (µV, 128 Hz, -200..800 ms) and their response times (ms)."""
    epochs, bins, flagged = load_erpcore("P3", subject)
    eeg = loadmat(next(Path(pooch.os_cache("erpcore")).glob(f"{subject}_P3_*.set")),
                  squeeze_me=True, struct_as_record=False)["EEG"]
    # response time: the first event after the stimulus within the epoch
    rt = np.array([next((l for l in np.atleast_1d(e.eventlatency).astype(float) if l > 0), np.nan)
                   for e in eeg.epoch]).round(1)
    x = epochs.copy().apply_baseline(BASELINE["P3"]).get_data(picks="Pz")[:, 0] * 1e6
    x = mne.filter.resample(x, down=256 / SFREQ, npad="auto")
    t = epochs.tmin + np.arange(x.shape[1]) / SFREQ
    keep_t = (t >= -0.2 - 1e-9) & (t <= 0.8 + 1e-9)
    sel = np.array([1 in b for b in bins]) & ~flagged  # ERPLAB bin 1 = rare
    return x[sel][:, keep_t], rt[sel], t[keep_t]


def mean_in(y, times_ms, win):  # samples nearest to the window edges, inclusive
    i0, i1 = (np.argmin(abs(times_ms - w)) for w in win)
    return y[..., i0 : i1 + 1].mean(axis=-1)


halves = {"fast": ([], []), "slow": ([], [])}  # stimulus-locked, response-locked averages
for subject in SUBJECTS:  # downloads about 8 MB per participant
    x, rt, t = rare_trials(subject)
    ok = np.isfinite(rt) & (rt + RESP_WIN[0] >= t[0] * 1000 - 1e-6) & (rt + RESP_WIN[1] <= t[-1] * 1000 + 1e-6)
    order = np.flatnonzero(ok)[np.argsort(rt[ok], kind="stable")]
    h = len(order) // 2
    for name, idx in (("fast", order[:h]), ("slow", order[len(order) - h :])):
        k = np.floor((rt[idx] / 1000 - t[0]) * SFREQ + 0.5).astype(int) + round(RESP_WIN[0] / 1000 * SFREQ)
        n_r = round((RESP_WIN[1] - RESP_WIN[0]) / 1000 * SFREQ) + 1
        halves[name][0].append(x[idx].mean(axis=0))
        halves[name][1].append(np.mean([x[i, k0 : k0 + n_r] for i, k0 in zip(idx, k)], axis=0))

t_ms = t * 1000
fast, slow = (mean_in(np.array(halves[n][0]), t_ms, WIN) for n in ("fast", "slow"))
res = stats.ttest_rel(fast, slow)
print(f"stimulus-locked {WIN[0]}-{WIN[1]} ms: fast {fast.mean():.2f} µV, slow {slow.mean():.2f} µV, "
      f"t({len(fast) - 1}) = {res.statistic:.2f}, p = {res.pvalue:.3f}")
for n in ("fast", "slow"):
    ga = np.mean(halves[n][0], axis=0)
    win = (t_ms >= 200)
    print(f"{n}: grand-average peak {ga[win].max():.2f} µV at {t_ms[win][ga[win].argmax()]:.0f} ms")
`;
}
