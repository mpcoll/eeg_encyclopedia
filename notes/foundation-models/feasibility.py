"""Phase-1 feasibility, all subjects: frozen embeddings + linear probe vs a classic baseline on ERP CORE P3.

Inputs as each model's paper specifies: LaBraM and CBraMod 200 Hz in units of 100 µV; EEGPT 256 Hz in mV,
average reference. Within-subject (5-fold) and cross-subject (5-fold grouped by subject) ROC AUC.
"""
import glob, time, warnings
import numpy as np, mne, torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore"); mne.set_log_level('error'); torch.set_num_threads(4); torch.manual_seed(0)
from braindecode.models import Labram, CBraMod, EEGPT

files = sorted(glob.glob('/root/.cache/erpcore/*_P3_shifted_ds*.set'))
X = {k: [] for k in ('baseline', 'LaBraM', 'LaBraM (untrained)', 'CBraMod', 'EEGPT')}; Y, G = [], []
models, secs = {}, {k: 0.0 for k in X}

for si, f in enumerate(files):
    ep = mne.read_epochs_eeglab(f)
    ep.pick([c for c in ep.ch_names if 'EOG' not in c])  # EEGLAB types the EOG channels as EEG
    inv = {v: k for k, v in ep.event_id.items()}
    y = np.array([inv[e].startswith('B1') for e in ep.events[:, 2]]).astype(int)
    ep200 = ep.copy().resample(200)
    ep256 = ep.copy().set_eeg_reference('average')
    if not models:
        kw = dict(n_chans=len(ep.ch_names), n_outputs=2)
        models['LaBraM'] = Labram.from_pretrained('braindecode/labram-pretrained', n_times=200, sfreq=200, chs_info=ep200.info['chs'], **kw)
        models['LaBraM (untrained)'] = Labram(n_times=200, sfreq=200, chs_info=ep200.info['chs'], **kw)
        models['CBraMod'] = CBraMod.from_pretrained('braindecode/cbramod-pretrained', n_times=200, sfreq=200, chs_info=ep200.info['chs'], **kw)
        models['EEGPT'] = EEGPT.from_pretrained('braindecode/eegpt-pretrained', n_times=256, sfreq=256, chs_info=ep256.info['chs'], **kw)
        for m in models.values(): m.eval()
    d = ep.copy().crop(0, 0.8).get_data()
    X['baseline'].append(d[:, :, :195].reshape(len(d), d.shape[1], 15, 13).mean(-1).reshape(len(d), -1))
    x200 = torch.tensor(ep200.get_data()[:, :, :200] * 1e6 / 100, dtype=torch.float32)
    x256 = torch.tensor(ep256.get_data()[:, :, :256] * 1e3, dtype=torch.float32)
    for name, m in models.items():
        t = time.time()
        with torch.no_grad():
            if name.startswith('LaBraM'):
                out = m(x200, return_features=True, ch_names=ep200.ch_names)
            else:
                out = m(x256 if name == 'EEGPT' else x200, return_features=True)
        X[name].append(out['features'].flatten(1).numpy()); secs[name] += time.time() - t
    Y.append(y); G.append(np.full(len(y), si))
    print(si, f.split('/')[-1][:3], len(y), y.sum(), flush=True)

Y, G = np.concatenate(Y), np.concatenate(G)
print(f'\n{len(files)} subjects, {len(Y)} epochs, {Y.sum()} targets')
probe = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
for name, parts in X.items():
    clf = (lambda: LDA(solver='lsqr', shrinkage='auto')) if name == 'baseline' else probe
    within = [cross_val_score(clf(), p, Y[G == i], cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc').mean() for i, p in enumerate(parts)]
    Xa = np.concatenate(parts)
    across = cross_val_score(clf(), Xa, Y, groups=G, cv=GroupKFold(5), scoring='roc_auc')
    print(f'{name:20s} dim {Xa.shape[1]:6d}  within-subject AUC {np.mean(within):.3f} (sd {np.std(within):.3f})  '
          f'cross-subject AUC {across.mean():.3f}  embed time {secs.get(name, 0):.0f}s', flush=True)
