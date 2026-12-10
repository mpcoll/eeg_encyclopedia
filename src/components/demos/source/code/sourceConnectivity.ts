/** MNE-Python code for the demos of the "Source-space connectivity" page. */
import { fsaverageForward, RNG_PY } from './sourceAnalysisPy';

/** The simulation model of scConn.ts: the sites, the narrow-band sources and the exact cross-spectrum. */
const MODEL_PY = `

def centre(name):
    """The label vertex nearest the label's centroid."""
    v = label_indices(labels[name])
    return v[np.argmin(np.linalg.norm(pos[v] - pos[v].mean(axis=0), axis=1))]


sulc = np.concatenate([mne.surface.read_curvature(fs_dir / "surf" / f"{h}.sulc", binary=False)[src[k]["vertno"]]
                       for k, h in enumerate(("lh", "rh"))])
hemi = np.r_[np.zeros(n_lh, int), np.ones(len(pos) - n_lh, int)]


def about(v0, dist):
    """A source about dist metres from v0 in the same hemisphere, preferring gyral crowns."""
    err = np.abs(np.linalg.norm(pos - pos[v0], axis=1) - dist) - 0.002 * sulc
    err[hemi != hemi[v0]] = np.inf
    return int(np.argmin(err))


A, B, C = centre("postcentral-lh"), centre("postcentral-rh"), centre("lateraloccipital-rh")
An, Bn = about(A, 0.02), about(B, 0.02)
src3 = mne.setup_source_space("fsaverage", "ico3", subjects_dir=subjects_dir, add_dist=False)
ico3 = np.concatenate([np.flatnonzero(np.isin(src[h]["vertno"], src3[h]["vertno"])) + h * n_lh for h in (0, 1)])
r, bg = mulberry32(11), []
while len(bg) < 300:  # 300 weak background rhythms at random ico-3 sources
    v = ico3[int(r() * len(ico3))]
    if v not in bg and v not in (A, B, C):
        bg.append(v)
amp = dict(A=20.0, B=20.0, C=40.0, bg=6.0, noise=0.5)  # nA.m RMS, sensor noise uV RMS
`;

const OSC_PY = `

def oscillator(n, seed, phase_step=0.4, env_tau=40, env_sd=0.5):
    """Narrow-band analytic signal a(t) exp(i phi(t)): phase diffusion, AR(1) log-amplitude."""
    g = gaussian(mulberry32(seed))
    a = math.exp(-1 / env_tau)
    ph, le, z = 2 * math.pi * g(), 0.0, np.empty(n, complex)
    for t in range(n):
        ph += phase_step * g()
        le = a * le + math.sqrt(1 - a * a) * env_sd * g()
        z[t] = math.exp(le) * complex(math.cos(ph), math.sin(ph))
    return z


def unit_rms(z):
    return z / np.sqrt(np.mean(np.abs(z) ** 2))


def simulate(n_times, seed, coupling=0.6, lag_deg=90, envelope_only=False, shared_env=0.5, amp_ab=20.0):
    """Scalp analytic signals (channels x time, uV) and the true signals of A and B (unit RMS)."""
    base = seed * 1000
    if envelope_only:  # a shared slow envelope, independent phases
        env = np.abs(oscillator(n_times, base + 1, phase_step=0, env_tau=60, env_sd=shared_env))
        zA = unit_rms(oscillator(n_times, base + 2, env_sd=0.4) * env)
        zB = unit_rms(oscillator(n_times, base + 3, env_sd=0.4) * env)
    else:  # B = c exp(-i lag) A + sqrt(1 - c^2) w: B lags A
        zA, w = unit_rms(oscillator(n_times, base + 2)), unit_rms(oscillator(n_times, base + 3))
        zB = coupling * np.exp(-1j * np.deg2rad(lag_deg)) * zA + np.sqrt(1 - coupling ** 2) * w
    x = np.outer(G[:, A], zA * amp_ab) + np.outer(G[:, C], unit_rms(oscillator(n_times, base + 4)) * amp["C"])
    for k, v in enumerate(bg):  # slow in pure Python: about a minute
        x += np.outer(G[:, v], unit_rms(oscillator(n_times, base + 10 + k)) * amp["bg"])
    g = gaussian(mulberry32(base + 7))
    s = amp["noise"] / math.sqrt(2)
    noise = np.array([[complex(s * g(), s * g()) for _ in range(len(CHANNELS))] for _ in range(n_times)]).T
    x = x + noise
    x = x - x.mean(axis=0)  # average reference
    return x + np.outer(G[:, B], zB * amp_ab), zA, zB
`;

const KERNEL_PY = `

def kernel(method):
    """The inverse operator as a matrix K (sources x channels): apply it to an identity 'evoked'."""
    ev = mne.EvokedArray(np.eye(len(CHANNELS)) * 1e-6, info, nave=1).set_eeg_reference(projection=True)
    inv = inverse_operator(ev, white_cov(CHANNELS))
    return mne.minimum_norm.apply_inverse(ev, inv, lambda2=1 / 9, method=method, pick_ori=None).data
`;

export function seedMapCode(method: string, lag: number, coupled: boolean): string {
  return `${fsaverageForward('64')}${RNG_PY}${MODEL_PY}${KERNEL_PY}
# Exact cross-spectrum of the 64 electrodes (uV^2): every source's power, A-B coupling, sensor noise
coupled, c, lag = ${coupled ? 'True' : 'False'}, 0.6, np.deg2rad(${lag})
S = amp["A"] ** 2 * np.outer(G[:, A], G[:, A]) + amp["C"] ** 2 * np.outer(G[:, C], G[:, C])
S = S + amp["bg"] ** 2 * G[:, bg] @ G[:, bg].T
if coupled:
    S = S + amp["B"] ** 2 * np.outer(G[:, B], G[:, B])
    k = c * amp["A"] * amp["B"] * np.exp(1j * lag)  # E[z_A conj(z_B)]: B lags A
    S = S + k * np.outer(G[:, A], G[:, B]) + np.conj(k) * np.outer(G[:, B], G[:, A])
n = len(CHANNELS)
S = S + amp["noise"] ** 2 * (np.eye(n) - 1 / n)

# Coherency between the seed and every source: K_s S K_v^T / sqrt(P_s P_v)
K = kernel("${method}")
P = np.einsum("vc,cd,vd->v", K, S.real, K)
seed = A
coh = (K[seed] @ S @ K.T) / np.sqrt(P[seed] * P)
for name, v in (("2 cm from A", An), ("B", B), ("2 cm from B", Bn), ("C", C)):
    print(f"{name:12s} |coherency| {abs(coh[v]):.2f}   imaginary coherency {coh[v].imag:+.3f}")
print("sources with |coherency| > 0.5:", np.sum(np.abs(coh) > 0.5))

stc = mne.SourceEstimate(np.abs(coh)[:, None], [s["vertno"] for s in src], 0, 1, "fsaverage")
stc.plot(subjects_dir=subjects_dir, hemi="both", views="dorsal", clim=dict(kind="value", lims=[0.1, 0.5, 1]))
`;
}

const MEASURES_PY = `

def coherency(x, y):
    return np.sum(x * np.conj(y)) / np.sqrt(np.sum(np.abs(x) ** 2) * np.sum(np.abs(y) ** 2))


def wpli(x, y):
    im = np.imag(x * np.conj(y))
    return np.abs(im.sum()) / np.abs(im).sum()


def envelope_corr(x, y, orthogonalize=False, log=False):
    """Hipp et al. (2012): orthogonalize y on x (and x on y), correlate envelopes, average."""
    f = (lambda a: np.log(a ** 2 + 1e-30)) if log else (lambda a: a)
    if not orthogonalize:
        return np.corrcoef(f(np.abs(x)), f(np.abs(y)))[0, 1]
    y_x = np.abs(np.imag(y * np.conj(x))) / np.abs(x)
    x_y = np.abs(np.imag(x * np.conj(y))) / np.abs(y)
    return 0.5 * (np.corrcoef(f(np.abs(x)), f(y_x))[0, 1] + np.corrcoef(f(np.abs(y)), f(x_y))[0, 1])
# mne-connectivity offers these on real data: spectral_connectivity_epochs(method=["coh", "imcoh",
# "wpli"]) and envelope_correlation(orthogonalize="pairwise") on Hilbert-transformed epochs.
`;

export function measuresCode(kind: 'phase' | 'envelope', lag: number, coupling: number): string {
  const sim =
    kind === 'phase'
      ? `x, zA, zB = simulate(6000, seed=1, coupling=${coupling}, lag_deg=${lag})`
      : `amp["A"] = amp["B"] = 40.0
x, zA, zB = simulate(6000, seed=2, envelope_only=True, shared_env=0.5, amp_ab=40.0)`;
  return `${fsaverageForward('64')}${RNG_PY}${MODEL_PY}${OSC_PY}${KERNEL_PY}${MEASURES_PY}
${sim}
K = kernel("MNE")
a, an, b, bn, c = (K[v] @ x for v in (A, An, B, Bn, C))  # source analytic signals
pairs = {"A-B true": (zA, zB), "A-B estimated": (a, b), "A - 2 cm from A": (a, an), "A-C": (a, c),
         "2 cm from A - 2 cm from B": (an, bn)}
for name, (p, q) in pairs.items():
    co = coherency(p, q)
    print(f"{name:26s} |coh| {abs(co):.2f}  |imcoh| {abs(co.imag):.2f}  wPLI {wpli(p, q):.2f}  "
          f"AEC {envelope_corr(p, q):.2f}  orth AEC {envelope_corr(p, q, orthogonalize=True):.2f}")
`;
}

export function hippCode(): string {
  return `${fsaverageForward('64')}${RNG_PY}${MODEL_PY}${OSC_PY}${KERNEL_PY}${MEASURES_PY}
amp["A"] = amp["B"] = 40.0
x, zA, zB = simulate(6000, seed=2, envelope_only=True, shared_env=0.5, amp_ab=40.0)
x = x[:, ::6]  # envelopes are slow: every 6th sample
K = kernel("MNE")
est = K[ico3] @ x  # 1284 ico-3 sources
seed = list(ico3).index(A)
others = [k for k in range(len(ico3)) if k != seed]
plain = np.array([envelope_corr(est[seed], est[k], log=True) for k in others])
orth = np.array([envelope_corr(est[seed], est[k], orthogonalize=True, log=True) for k in others])
dist = np.linalg.norm(pos[ico3[others]] - pos[A], axis=1) * 100
print("true A-B envelope correlation:", round(envelope_corr(zA, zB, log=True), 2))
for lo in range(0, 16, 2):
    sel = (dist >= lo) & (dist < lo + 2)
    print(f"{lo:2d}-{lo + 2:2d} cm: plain {plain[sel].mean():.3f}   orthogonalized {orth[sel].mean():.3f}")
`;
}
