"""Synthetic end-to-end checks for the REST selection API, without GUI imports."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
from scipy import signal


MODULE = Path(os.environ.get('REST_FEATURE_MODULE', str(Path(__file__).resolve().parents[1] / "rest" / "tmspath_utils_rest.py")))
sys.path.insert(0, str(MODULE.parents[1]))


def load_api():
    tree = ast.parse(MODULE.read_text(encoding='utf-8-sig'))
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            and (node.name in ('getRestFeatureCatalog', 'extractRestFeatures')
                 or node.name.startswith(('_rest_fe_', '_extract_selected_')))]
    ns = {'__name__': 'rest_feature_numeric_tests'}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODULE), 'exec'), ns)
    return ns


def recording(seconds=108, fs=128):
    names = ['AF3', 'FC1', 'FC2', 'AF4', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5',
             'T3', 'C3', 'Cz', 'C4', 'T4', 'FC6', 'T5', 'P3', 'Pz', 'P4', 'T6',
             'PO3', 'TP9', 'Oz', 'TP10', 'PO4', 'Fpz', 'CP1', 'CP2', 'CP5', 'CP6']
    rng = np.random.default_rng(430)
    time = np.arange(round(seconds * fs)) / fs
    noise = rng.normal(size=(len(names), len(time)))
    noise = signal.sosfiltfilt(signal.butter(3, [1.6, 45], fs=fs, btype='bandpass', output='sos'), noise, axis=-1)
    data = (noise + 1.5 * np.sin(2*np.pi*10*time)[None, :] * rng.uniform(.7, 1.3, (len(names), 1))) * 1e-6
    raw = mne.io.RawArray(data, mne.create_info(names, fs, 'eeg'), verbose=False)
    raw.set_montage('standard_1020', verbose=False)
    return raw


class SelectedRestNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = load_api()
        cls.raw = recording()

    def call(self, raw=None, **kwargs):
        return self.api['extractRestFeatures'](
            self.raw if raw is None else raw, {}, 'unused-rest-test-output', 'SYN001', save=False, **kwargs)[0]

    def test_primary_56_in_one_call_without_source_mutation(self):
        before = self.raw.get_data().copy()
        info = copy.deepcopy(self.raw.info)
        # This integration test checks the FOOOF change and the output panel.
        # PCIst has its own numerical suite; avoid unrelated repeated core calls.
        pcist_values = iter((1., 2., 3.))
        def cheap_pcist(x, config=None):
            value = next(pcist_values)
            rows = [dict(baseline_window_ms=list(limits), value=value+i, n_dims=1, status='ok')
                    for i, limits in enumerate(config['baseline_sweep']['windows'])]
            values = [row['value'] for row in rows]
            return dict(value=value, n_dims=1, dnst=[value], n_before_snr=1,
                        baseline_sweep=dict(enabled=True, status='ok', windows=rows, n_valid=len(rows), n_error=0,
                                            median=float(np.median(values)), mean=float(np.mean(values)),
                                            std=float(np.std(values, ddof=1)), iqr=float(np.subtract(*np.percentile(values, [75,25])))))
        with patch.dict(self.api, {'_rest_fe_pcist_calculate': cheap_pcist}):
            result = self.call(
                spectral=['fooof_aperiodic', 'fooof_periodic', 'relative_power', 'corrected_power'],
                connectivity=['wpli2_debiased', 'imcoh'],
                temporal=['lz', 'hjorth', 'permutation_entropy', 'sample_entropy', 'acf_decay', 'rms_variability', 'rest_pcist'],
                feature_options={'temporal': {'pcist_replicates': 3}})
        self.assertEqual(result['n_features'], 56)
        self.assertIn('rest_pcist|mean', result['metrics'])
        self.assertIn('rest_pcist|std', result['metrics'])
        self.assertNotIn('rest_pcist|median', result['metrics'])
        self.assertNotIn('rest_pcist|iqr', result['metrics'])
        pcist = result['diagnostics']['temporal']['groups']['rest_pcist']
        self.assertIn('mean', pcist['baseline_sweep'])
        self.assertIn('std', pcist['baseline_sweep'])
        self.assertNotIn('median', pcist['baseline_sweep'])
        self.assertNotIn('iqr', pcist['baseline_sweep'])
        self.assertTrue(all('median' in r['baseline_sweep'] and 'mean' in r['baseline_sweep']
                            for r in pcist['replicates'] if r['status'] == 'ok'))
        valid_sweep_medians = [r['baseline_sweep']['median'] for r in pcist['replicates']
                              if r['status'] == 'ok' and r['baseline_sweep']['median'] is not None]
        self.assertAlmostEqual(pcist['baseline_sweep']['mean'], np.mean(valid_sweep_medians), places=12)
        self.assertAlmostEqual(pcist['baseline_sweep']['std'], np.std(valid_sweep_medians, ddof=1), places=12)
        self.assertEqual(sum(k.startswith(('fooof|', 'peak_', 'relative_power|', 'corrected_power|')) for k in result['metrics']), 27)
        self.assertEqual(sum(k.startswith('conn|') for k in result['metrics']), 20)
        self.assertTrue(result['n_available'] >= 41, result['diagnostics'])
        self.assertEqual(result['status'], 'partial', result['errors'])
        self.assertEqual(result['method_version'], 'rest-selected-1.6')
        fooof = result['diagnostics']['spectral']['fooof']
        self.assertEqual(fooof['method_version'], 'fooof-rest-2.0')
        self.assertEqual(fooof['fit_range_actual_hz'], [4.0, 40.0])
        self.assertEqual(fooof['welch']['window_seconds_requested'], 4.0)
        for prefix in ('corrected_power', 'peak_cf', 'peak_pw', 'peak_bw'):
            self.assertIsNone(result['metrics'][prefix+'|delta'])
            self.assertIn('no extrapolation', result['diagnostics']['spectral']['missing_reasons'][prefix+'|delta'])
        self.assertEqual(result['diagnostics']['temporal']['groups']['rest_pcist']['n_valid'], 3)
        self.assertAlmostEqual(sum(v for k, v in result['metrics'].items() if k.startswith('relative_power|')), 1, places=12)
        # The current 4-40 Hz fit must aggregate the actual fitted alpha peaks;
        # absent peaks remain missing rather than being replaced with zeros.
        alpha_peaks = []
        for channel in result['diagnostics']['spectral']['channels']:
            if channel['fit_ok']:
                candidates = [p for p in channel['peaks'] if 8 <= p[0] < 13]
                if candidates:
                    alpha_peaks.append(max(candidates, key=lambda p:p[1]))
        if alpha_peaks:
            self.assertAlmostEqual(result['metrics']['peak_cf|alpha'], np.mean([p[0] for p in alpha_peaks]), places=12)
        else:
            self.assertIsNone(result['metrics']['peak_cf|alpha'])
            self.assertIn('peak', result['diagnostics']['spectral']['missing_reasons']['peak_cf|alpha'].lower())
        np.testing.assert_array_equal(before, self.raw.get_data())
        self.assertEqual(info['bads'], self.raw.info['bads'])
        self.assertEqual(info['sfreq'], self.raw.info['sfreq'])
        self.assertEqual(info['custom_ref_applied'], self.raw.info['custom_ref_applied'])
        json.dumps(result, allow_nan=False)

    def test_power_matches_independent_welch(self):
        result = self.call(spectral=['relative_power', 'absolute_power'])
        frequencies, power = signal.welch(self.raw.get_data(), fs=128, window='hamming',
                                           nperseg=512, noverlap=256, nfft=1024, axis=-1)
        power = power.mean(0) * 1e12
        def integrate(lo, hi):
            mask = (frequencies >= lo) & (frequencies <= hi)
            return np.trapz(power[mask], frequencies[mask])
        for band, limits in {'delta': (1,4), 'theta': (4,8), 'alpha': (8,13), 'beta': (13,30), 'gamma': (30,40)}.items():
            self.assertAlmostEqual(result['metrics']['power|'+band], integrate(*limits), places=11)
            self.assertAlmostEqual(result['metrics']['relative_power|'+band], integrate(*limits)/integrate(1,40), places=11)

    def test_hjorth_sinusoid_analytic(self):
        fs = 256
        t = np.arange(60*fs)/fs
        sine = np.sin(2*np.pi*10*t)*1e-6
        raw = mne.io.RawArray(np.array([sine, -sine]), mne.create_info(['C3','C4'], fs, 'eeg'), verbose=False)
        result = self.call(raw=raw, temporal=['Hjorth'])
        self.assertEqual(result['n_features'], 2)
        self.assertAlmostEqual(result['metrics']['temporal|hjorth_mobility_per_s'], 2*np.pi*10, delta=1)
        self.assertAlmostEqual(result['metrics']['temporal|hjorth_complexity'], 1, delta=.02)

    def test_bad_annotations_excluded_from_all_psd_windows(self):
        raw = self.raw.copy()
        raw.set_annotations(mne.Annotations([24, 70], [8, 0], ['BAD_test', 'EDGE_test']))
        result = self.call(raw=raw, spectral=['relative_power'])
        for start in result['diagnostics']['spectral']['window_start_seconds']:
            self.assertFalse(start < 32 and start+4 > 24)
            self.assertFalse(start < 70 < start+4)

    def test_optional_directed_features_and_rank_gate(self):
        result = self.call(connectivity=['gc', 'trgc'])
        self.assertEqual(result['n_features'], 48)
        self.assertTrue(all(k.startswith('mne_directed|') for k in result['metrics']))
        self.assertEqual(result['n_available'], 48, result['diagnostics'])
        raw = self.raw.copy()
        raw._data[:] = raw._data[0]
        missing = self.call(raw=raw, connectivity=['gc', 'trgc'], feature_options={'connectivity': {'references':['average']}})
        self.assertEqual(missing['n_features'], 24)
        self.assertEqual(missing['n_available'], 0)
        self.assertTrue(all(v is None for v in missing['metrics'].values()))

    def test_psi_selected_by_public_name(self):
        result = self.call(connectivity=['PSI'])
        self.assertEqual(result['n_features'], 10)
        self.assertEqual(result['n_available'], 10, result['diagnostics'])
        self.assertEqual(result['status'], 'completed', result['errors'])
        self.assertTrue(all('|psi|' in key for key in result['metrics']))
        self.assertTrue(all(value >= 0 for value in result['metrics'].values()))
        self.assertEqual(result['diagnostics']['temporal']['status'], 'disabled')
        self.assertEqual(result['diagnostics']['spectral']['status'], 'disabled')

    def test_saved_primary_result_round_trip(self):
        with tempfile.TemporaryDirectory(prefix='rest-selected-numeric-') as name:
            params = {'experiment_dir': name}
            result, params = self.api['extractRestFeatures'](
                self.raw, params, name, 'SYN001', temporal=['hjorth'], save=True)
            saved = json.loads(Path(result['files']['summary_json']).read_text(encoding='utf-8'))
            self.assertEqual(result, saved)
            self.assertEqual(json.loads((Path(name)/'SYN001_pars.json').read_text())['REST_feature_selection']['temporal'], ['hjorth'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
