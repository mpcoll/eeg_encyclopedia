/**
 * The same analysis step written for MNE-Python, EEGLAB, FieldTrip and Brainstorm, with each toolbox's
 * default for that step. Used by TBRosetta.tsx on reference/toolboxes.
 *
 * Every default below was read from the toolbox source (December 2026):
 *   MNE-Python 1.13: mne/filter.py (l_trans_bandwidth 'auto'), mne.preprocessing.ICA (method='fastica'),
 *     mne.Epochs (baseline=(None, 0)), mne/stats/cluster_level.py (threshold=None), minimum_norm/inverse.py
 *     (_check_reference).
 *   EEGLAB: firfilt/pop_eegfiltnew.m, popfunc/pop_runica.m, pop_rmbase.m, pop_reref.m, ICLabel/pop_icflag.m.
 *   FieldTrip: ft_preprocessing.m, preproc/ft_preproc_highpassfilter.m, preproc/private/fir_df.m,
 *     ft_componentanalysis.m, ft_statistics_montecarlo.m.
 *   Brainstorm: process_bandpass.m + math/bst_bandpass_hfilter.m, process_eegref.m, process_ica.m,
 *     process_import_data_event.m, process_ft_timelockstatistics.m.
 */

export type ToolboxId = 'mne' | 'eeglab' | 'fieldtrip' | 'brainstorm';
export type StepId = 'import' | 'filter' | 'reference' | 'ica' | 'epoch' | 'cluster';

export const TOOLBOXES: { id: ToolboxId; label: string; lang: string }[] = [
  { id: 'mne', label: 'MNE-Python', lang: 'Python' },
  { id: 'eeglab', label: 'EEGLAB', lang: 'MATLAB' },
  { id: 'fieldtrip', label: 'FieldTrip', lang: 'MATLAB' },
  { id: 'brainstorm', label: 'Brainstorm', lang: 'MATLAB script (or the GUI pipeline editor)' },
];

export interface StepEntry {
  code: string;
  /** What the toolbox does if you leave the setting out: the thing to report or to change. */
  byDefault: string;
}

export interface Step {
  id: StepId;
  label: string;
  /** One sentence: why the defaults matter for this step. */
  lesson: string;
  entries: Record<ToolboxId, StepEntry>;
}

export const STEPS: Step[] = [
  {
    id: 'import',
    label: 'Import',
    lesson:
      'All four read the common formats; what differs is where the data live afterwards (an object, a struct, a database) and whether electrode positions come with them.',
    entries: {
      mne: {
        code: `import mne

raw = mne.io.read_raw_brainvision("sub-01_task-oddball_eeg.vhdr", preload=True)
raw.set_montage("standard_1005")  # template positions, if none were digitized
events, event_id = mne.events_from_annotations(raw)  # markers become 'Stimulus/S 11', ...`,
        byDefault: 'Data stay in the recording reference. Positions are absent until set_montage is called.',
      },
      eeglab: {
        code: `EEG = pop_loadbv('data/', 'sub-01_task-oddball_eeg.vhdr');  % bva-io plug-in
elc = fullfile(fileparts(which('dipfitdefs')), 'standard_BEM', 'elec', 'standard_1005.elc');
EEG = pop_chanedit(EEG, 'lookup', elc);  % template positions by channel label`,
        byDefault: 'Data stay in the recording reference. Positions come from a look-up file matched on channel labels.',
      },
      fieldtrip: {
        code: `cfg         = [];
cfg.dataset = 'sub-01_task-oddball_eeg.vhdr';
data        = ft_preprocessing(cfg);  % reads the whole recording as one segment
elec = ft_read_sens(fullfile(fileparts(which('ft_defaults')), ...
                    'template', 'electrode', 'standard_1005.elc'));`,
        byDefault: 'ft_preprocessing applies no filter, no re-reference and no baseline unless asked (all default to ‘no’).',
      },
      brainstorm: {
        code: `sRaw = bst_process('CallProcess', 'process_import_data_raw', [], [], ...
    'subjectname',  'sub-01', ...
    'datafile',     {'sub-01_task-oddball_eeg.vhdr', 'EEG-BRAINAMP'}, ...
    'channelalign', 0);  % creates a link to the raw file in the database`,
        byDefault: 'The file is linked into the Brainstorm database, not copied; later steps write new files there.',
      },
    },
  },
  {
    id: 'filter',
    label: 'High-pass 0.1 Hz',
    lesson:
      'The same number means different filters: MNE and EEGLAB take 0.1 Hz as the passband edge of a windowed-sinc FIR, FieldTrip’s default is a Butterworth IIR filter, and its FIR option takes 0.1 Hz as the −6 dB cutoff.',
    entries: {
      mne: {
        code: `raw.filter(l_freq=0.1, h_freq=None)  # passband edge 0.1 Hz
# defaults: method='fir', fir_design='firwin', fir_window='hamming', phase='zero',
# l_trans_bandwidth='auto' = min(max(0.25 * l_freq, 2), l_freq) -> 0.1 Hz here,
# so the -6 dB point is at 0.05 Hz`,
        byDefault:
          'Hamming windowed-sinc FIR, zero-phase. Transition band min(max(25% of the edge, 2 Hz), edge): 0.1 Hz wide here, −6 dB at 0.05 Hz.',
      },
      eeglab: {
        code: `EEG = pop_eegfiltnew(EEG, 'locutoff', 0.1);  % passband edge 0.1 Hz
% default order heuristic: transition band 25% of the edge but at least 2 Hz,
% capped by the distance to DC -> 0.1 Hz here; prints the -6 dB cutoff (0.05 Hz)`,
        byDefault:
          'Hamming windowed-sinc FIR, zero-phase, the same transition-band rule as MNE: the two give the same filter.',
      },
      fieldtrip: {
        code: `cfg            = [];
cfg.dataset    = 'sub-01_task-oddball_eeg.vhdr';
cfg.hpfilter   = 'yes';
cfg.hpfreq     = 0.1;
cfg.hpfilttype = 'firws';  % default 'but': Butterworth, order 6, applied twice
cfg.hpfiltdir  = 'onepass-zerophase';  % the default for firws
data = ft_preprocessing(cfg);
% for 'firws', hpfreq is the -6 dB cutoff: to match MNE/EEGLAB, ask for 0.05 Hz`,
        byDefault:
          'Butterworth IIR, order 6, two-pass (zero phase, steeper than one pass). With firws, the frequency given is the −6 dB cutoff.',
      },
      brainstorm: {
        code: `sFilt = bst_process('CallProcess', 'process_bandpass', sRaw, [], ...
    'sensortypes', 'EEG', ...
    'highpass',    0.1, ...
    'lowpass',     0, ...         % 0 = no low-pass
    'tranband',    0, ...         % 0 = default transition band
    'attenuation', 'strict');     % 60 dB stopband`,
        byDefault:
          'Linear-phase FIR designed with a Kaiser window, 60 dB stopband. For cutoffs up to 5 Hz the default transition band is 0.5 Hz.',
      },
    },
  },
  {
    id: 'reference',
    label: 'Average reference',
    lesson:
      'Nobody re-references for you; but for source modelling MNE-Python insists on an average reference applied as a projector, and Brainstorm always re-references through a projector.',
    entries: {
      mne: {
        code: `raw.set_eeg_reference("average", projection=True)  # added as a projector
raw.apply_proj()  # or keep it as a projector until the inverse
# make_inverse_operator / fit_dipole raise an error without the
# average-reference projector, and refuse any other applied reference`,
        byDefault:
          'Recording reference kept. set_eeg_reference defaults to ‘average’ applied to the data (projection=False), which the inverse code then rejects.',
      },
      eeglab: {
        code: `EEG = pop_reref(EEG, []);  % [] = average reference
% to keep the recording reference as a channel, pass it back with 'refloc'`,
        byDefault: 'Recording reference kept until pop_reref is called.',
      },
      fieldtrip: {
        code: `cfg            = [];
cfg.reref      = 'yes';    % default 'no'
cfg.refchannel = 'all';    % common average
cfg.refmethod  = 'avg';
data = ft_preprocessing(cfg, data);`,
        byDefault: 'reref = ‘no’: the recording reference is kept.',
      },
      brainstorm: {
        code: `bst_process('CallProcess', 'process_eegref', sFilt, [], ...
    'eegref',      'AVERAGE', ...
    'sensortypes', 'EEG');   % saved as a linear projector`,
        byDefault: 'The re-reference is stored as a projector applied when data are read, not written into the file.',
      },
    },
  },
  {
    id: 'ica',
    label: 'ICA',
    lesson:
      'The default algorithm differs between all four, and ICLabel is designed for extended Infomax decompositions of average-referenced data filtered between 1 and 100 Hz, a setup to reproduce in any toolbox.',
    entries: {
      mne: {
        code: `from mne.preprocessing import ICA
from mne_icalabel import label_components  # pip install mne-icalabel onnxruntime

raw_fit = raw.copy().filter(1.0, 100.0)  # 1 Hz high-pass for ICA, 1-100 Hz for ICLabel
ica = ICA(method="picard", fit_params=dict(ortho=False, extended=True), rng=42)
ica.fit(raw_fit)  # default method is 'fastica'
labels = label_components(raw_fit, ica, method="iclabel")
ica.exclude = [k for k, lab in enumerate(labels["labels"]) if lab == "eye blink"]
ica.apply(raw)`,
        byDefault: 'method=‘fastica’. Extended Infomax or Picard with extended=True is what MNE-ICLabel expects.',
      },
      eeglab: {
        code: `EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1);
EEG = pop_iclabel(EEG, 'default');
% flag components classified as eye with probability 0.9 to 1
EEG = pop_icflag(EEG, [NaN NaN; NaN NaN; 0.9 1; NaN NaN; NaN NaN; NaN NaN; NaN NaN]);
EEG = pop_subcomp(EEG, find(EEG.reject.gcompreject), 0);`,
        byDefault: 'icatype ‘runica’ (Infomax); the GUI pre-fills ‘extended’, 1. AMICA and Picard are plug-ins.',
      },
      fieldtrip: {
        code: `cfg        = [];
cfg.method = 'runica';   % the default
comp = ft_componentanalysis(cfg, data);
cfg           = [];
cfg.component = [1 4];   % chosen after inspecting topographies and time courses
data = ft_rejectcomponent(cfg, comp, data);`,
        byDefault: 'method = ‘runica’. No automatic labelling: components are chosen by inspection.',
      },
      brainstorm: {
        code: `bst_process('CallProcess', 'process_ica', sFilt, [], ...
    'timewindow',  [], ...
    'eventname',   '', ...        % empty = continuous data
    'sensortypes', 'EEG', ...
    'icasort',     'EOG', ...     % sort by correlation with the EOG
    'method',      'picard', ...  % the default
    'nicacomp',    0);            % 0 = all
% components to remove are then selected in the projector window`,
        byDefault: 'Picard. The decomposition is stored as a projector; components are selected interactively.',
      },
    },
  },
  {
    id: 'epoch',
    label: 'Epochs and baseline',
    lesson:
      'The default baseline differs: MNE subtracts the pre-stimulus mean, EEGLAB’s pop_rmbase with an empty range and FieldTrip’s demean use the whole epoch, which puts part of the response into the baseline.',
    entries: {
      mne: {
        code: `epochs = mne.Epochs(raw, events, event_id={"deviant": event_id["Stimulus/S 11"]},
                    tmin=-0.2, tmax=0.8, baseline=(None, 0), preload=True)
evoked = epochs.average()`,
        byDefault: 'baseline=(None, 0): mean from the start of the epoch to time 0 is subtracted.',
      },
      eeglab: {
        code: `EEG = pop_epoch(EEG, {'S 11'}, [-0.2 0.8]);
EEG = pop_rmbase(EEG, [-200 0]);  % in ms; [] would use the whole epoch
erp = mean(EEG.data, 3);`,
        byDefault: 'An empty baseline range in pop_rmbase means the whole epoch.',
      },
      fieldtrip: {
        code: `cfg                     = [];
cfg.dataset             = 'sub-01_task-oddball_eeg.vhdr';
cfg.trialdef.eventtype  = 'Stimulus';
cfg.trialdef.eventvalue = 'S 11';
cfg.trialdef.prestim    = 0.2;
cfg.trialdef.poststim   = 0.8;
cfg = ft_definetrial(cfg);
cfg.demean         = 'yes';      % default 'no'
cfg.baselinewindow = [-0.2 0];   % default: the whole trial
data = ft_preprocessing(cfg);
erp  = ft_timelockanalysis([], data);`,
        byDefault: 'demean = ‘no’; with demean = ‘yes’ the baseline window defaults to the whole trial.',
      },
      brainstorm: {
        code: `sEpochs = bst_process('CallProcess', 'process_import_data_event', sFilt, [], ...
    'subjectname', 'sub-01', ...
    'eventname',   'S 11', ...           % as listed in Brainstorm's event list
    'epochtime',   [-0.2, 0.8], ...
    'baseline',    [-0.2, -0.002]);      % DC offset removed over the baseline
sAvg = bst_process('CallProcess', 'process_average', sEpochs, [], ...
    'avgtype', 5, 'avg_func', 1);        % average by folder, arithmetic mean`,
        byDefault: 'No DC offset removal unless a baseline is given in the import or in ‘Remove DC offset’.',
      },
    },
  },
  {
    id: 'cluster',
    label: 'Cluster test',
    lesson:
      'Same method, different defaults: FieldTrip’s alpha is per tail, so a two-sided cluster test at 5% needs correcttail; MNE-Python and Brainstorm’s FieldTrip process report two-sided p-values.',
    entries: {
      mne: {
        code: `import numpy as np
# X: participants x times x channels, deviant minus standard
adjacency, _ = mne.channels.find_ch_adjacency(evoked.info, ch_type="eeg")
t_obs, clusters, p_clu, _ = mne.stats.spatio_temporal_cluster_1samp_test(
    X, adjacency=adjacency, n_permutations=1000, tail=0, seed=0)
# threshold=None: t at two-sided p < .05 (df = n - 1); cluster mass = sum of t`,
        byDefault: 'Cluster-forming t at two-sided p < .05, 1024 permutations, two-sided cluster p-values.',
      },
      eeglab: {
        code: `% STUDY with one dataset per participant and a deviant/standard design
STUDY = pop_statparams(STUDY, 'condstats', 'on', 'mode', 'fieldtrip', ...
    'fieldtripmethod', 'montecarlo', 'fieldtripmcorrect', 'cluster', ...
    'fieldtripnaccu', 1000);
[STUDY, erpdata, erptimes, ~, pcond] = std_erpplot(STUDY, ALLEEG, ...
    'channels', {EEG.chanlocs.labels});`,
        byDefault: 'The cluster test is FieldTrip’s, called from the STUDY statistics; LIMO is the GLM alternative.',
      },
      fieldtrip: {
        code: `cfg_nb        = [];
cfg_nb.method = 'triangulation';
cfg_nb.elec   = elec;
cfg = [];
cfg.neighbours       = ft_prepare_neighbours(cfg_nb);
cfg.method           = 'montecarlo';
cfg.statistic        = 'ft_statfun_depsamplesT';
cfg.correctm         = 'cluster';   % default 'no'
cfg.clusteralpha     = 0.05;        % cluster-forming threshold (default)
cfg.clusterstatistic = 'maxsum';    % default
cfg.tail             = 0;
cfg.clustertail      = 0;
cfg.alpha            = 0.05;
cfg.correcttail      = 'prob';      % default 'no': alpha would apply per tail
cfg.numrandomization = 1000;
n = numel(erp_dev);
cfg.design = [1:n 1:n; ones(1, n) 2 * ones(1, n)];
cfg.uvar = 1;  cfg.ivar = 2;
stat = ft_timelockstatistics(cfg, erp_dev{:}, erp_std{:});`,
        byDefault: 'correctm = ‘no’; with ‘cluster’: clusteralpha 0.05, maxsum, and alpha 0.05 per tail unless correcttail is set.',
      },
      brainstorm: {
        code: `sStat = bst_process('CallProcess', 'process_ft_timelockstatistics', sDev, sStd, ...
    'sensortypes',    'EEG', ...
    'randomizations', 1000, ...
    'statistictype',  2, ...      % paired t-test (default 1: independent)
    'tail',           'two', ...
    'correctiontype', 2, ...      % cluster
    'clusteralpha',   0.05);
% calls FieldTrip's ft_timelockstatistics with correcttail = 'prob'`,
        byDefault: 'Runs FieldTrip underneath, sets correcttail = ‘prob’, independent t-test unless told otherwise.',
      },
    },
  },
];
