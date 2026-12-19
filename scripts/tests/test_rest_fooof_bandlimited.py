"""Synthetic PSD, fitting and integrity checks for 4-second REST FOOOF.

No patient EEG, GUI imports or external output writes are needed. Set
REST_FEATURE_MODULE to audit a staged module instead of the adjacent module.
"""
import ast
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
from scipy import signal
from fooof import FOOOF


MODULE = Path(os.environ.get('REST_FEATURE_MODULE', str(Path(__file__).resolve().parents[1] / "rest" / "tmspath_utils_rest.py")))
sys.path.insert(0, str(MODULE.parents[1]))


def load_api(path=MODULE):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), str(path))
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and (n.name in ('getRestFeatureCatalog', 'extractRestFeatures')
                        or n.name.startswith(('_rest_fe_', '_extract_selected_')))]
    namespace = {'__name__': 'bandlimited_fooof_test', '__file__': str(path)}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def recording(fs=128., seconds=20., channels=2, first_samp=0):
    samples = int(round(fs*seconds))
    rng = np.random.default_rng(907)
    frequencies = np.fft.rfftfreq(samples, 1/fs)
    spectrum = np.fft.rfft(rng.normal(size=(channels, samples)))
    spectrum[:, 1:] /= frequencies[None, 1:]**.75
    spectrum[:, 0] = 0
    data = np.fft.irfft(spectrum, n=samples)
    data = data/data.std(axis=1, keepdims=True)*1e-6
    data += .7e-6*np.sin(2*np.pi*10*np.arange(samples)/fs)[None, :]
    names = ['F3', 'F4', 'C3', 'C4'][:channels]
    return mne.io.RawArray(data, mne.create_info(names, fs, 'eeg'), first_samp=first_samp, verbose=False)


class RestFooofBandlimitedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = load_api()

    def helper(self, raw, parameters=None, options=None):
        _, cfg = self.api['_rest_fe_sc_config']('spectral', ['aperiodic'], options)
        return self.api['_rest_fe_fooof_tep'](raw, {} if parameters is None else parameters, cfg)

    def spectral(self, raw, selected, options=None, parameters=None):
        return self.api['_rest_fe_spectral'](raw, {} if parameters is None else parameters, selected, options)

    def test_native_sampling_rates_give_quarter_hertz_grid_and_four_to_forty_fit(self):
        for fs in (128., 512., 4096.):
            with self.subTest(sfreq=fs):
                raw = recording(fs=fs, seconds=12., channels=1)
                real_fit = FOOOF.fit
                calls = []
                def capture(instance, *args, **kwargs):
                    calls.append((args, kwargs, instance.get_settings()))
                    return real_fit(instance, *args, **kwargs)
                with patch.object(FOOOF, 'fit', capture):
                    f, psd, ap, q = self.helper(raw)
                expected_f, expected_psd = signal.welch(raw.get_data(), fs=fs, window='hann',
                    nperseg=round(4*fs), noverlap=round(4*fs)//2, nfft=round(4*fs), average='mean')
                mask = (expected_f >= 4) & (expected_f <= 40)
                np.testing.assert_array_equal(f, np.arange(4, 40.25, .25))
                np.testing.assert_allclose(psd, expected_psd[:, mask], rtol=2e-14, atol=0.)
                self.assertEqual(q['method_version'], 'fooof-rest-2.0')
                self.assertFalse(q['equivalent_to_tep'])
                self.assertFalse(q['resampled'])
                self.assertEqual(q['welch']['nperseg'], round(4*fs))
                self.assertEqual(q['welch']['nfft'], round(4*fs))
                self.assertFalse(q['welch']['zero_padding'])
                self.assertEqual(q['welch']['n_windows'], 5)
                self.assertEqual(q['frequency_grid_hz'], .25)
                self.assertEqual(q['psd_units'], 'V^2/Hz')
                self.assertEqual(len(calls), 1)
                self.assertEqual(tuple(calls[0][0][2]), (4., 40.))
                self.assertEqual(calls[0][2], FOOOF(aperiodic_mode='fixed', verbose=False).get_settings())
                self.assertTrue(q['channels'][0]['fit_ok'], q['errors'])
                self.assertTrue(np.isfinite(ap).all())

    def test_weighted_runs_equal_individual_window_periodograms_without_crossing_gaps(self):
        fs = 128.
        raw = recording(fs=fs, seconds=30., first_samp=333)
        raw._data[:, :round(6*fs)] *= 4
        raw.set_annotations(mne.Annotations([6., 17.], [2., 0.], ['BAD_motion', 'EDGE_join']))
        raw._data[0, round(26*fs)] = np.nan
        before = raw.get_data().copy()
        annotations = raw.annotations.copy()
        runs = [(0, round(6*fs)-1), (round(8*fs), round(17*fs)-1),
                (round(17*fs)+2, round(26*fs)), (round(26*fs)+1, raw.n_times)]
        n = round(4*fs)
        windows = [before[:, start:start+n] for a,b in runs for start in range(a,b-n+1,n//2)]
        expected = np.mean([signal.periodogram(window, fs=fs, window='hann', nfft=n,
                           detrend='constant', scaling='density')[1] for window in windows], axis=0)
        expected_f = np.fft.rfftfreq(n, 1/fs)
        calls = []
        actual_welch = signal.welch
        def capture(data, *args, **kwargs):
            calls.append(np.array(data, copy=True))
            return actual_welch(data, *args, **kwargs)
        with patch.object(signal, 'welch', capture):
            f, psd, _, q = self.helper(raw)
        self.assertEqual(q['welch']['n_windows'], len(windows))
        self.assertEqual([r['n_windows'] for r in q['clean_runs_used']], [1, 3, 3])
        self.assertEqual(q['n_skipped_runs'], 1)
        self.assertFalse(q['crosses_clean_run_boundaries'])
        self.assertEqual(len(calls), 3)
        for data, (a,b) in zip(calls, runs[:3]):
            np.testing.assert_array_equal(data, before[:, a:b])
        np.testing.assert_allclose(psd, expected[:, (expected_f>=4)&(expected_f<=40)], rtol=3e-14, atol=0.)
        np.testing.assert_array_equal(raw.get_data(), before)
        self.assertEqual(raw.annotations, annotations)
        self.assertEqual(raw.first_samp, 333)

    def test_short_runs_are_not_joined_or_adaptively_shortened(self):
        raw = recording(seconds=7., channels=1)
        raw.set_annotations(mne.Annotations([3.5], [0.], ['EDGE_boundary']))
        with patch.object(signal, 'welch', wraps=signal.welch) as welch:
            f, psd, _, q = self.helper(raw)
        self.assertEqual(welch.call_count, 0)
        self.assertEqual(q['status'], 'failed')
        self.assertEqual(q['welch']['nperseg'], 512)
        self.assertEqual(q['welch']['n_windows'], 0)
        self.assertEqual(q['n_used_runs'], 0)
        self.assertEqual(q['n_skipped_runs'], 2)
        self.assertIn('short runs are not joined or shortened', q['errors']['input'])

    def test_one_exact_window_is_usable_and_fractional_sampling_rate_is_preserved(self):
        for fs in (128., 512.25):
            with self.subTest(sfreq=fs):
                _, _, _, q = self.helper(recording(fs=fs, seconds=4., channels=1))
                self.assertEqual(q['welch']['n_windows'], 1)
                self.assertEqual(q['welch']['nperseg'], round(4*fs))
                self.assertEqual(q['sfreq'], fs)
                self.assertEqual(q['frequency_grid_hz'], .25)

    def test_invalid_window_options_and_native_nyquist_are_rejected(self):
        for value in (0, -1, True, float('nan'), float('inf'), '4'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.api['_rest_fe_sc_config']('spectral', ['aperiodic'], {'fooof_window_seconds': value})
        with self.assertRaises(ValueError):
            self.helper(recording(), options={'fooof_window_seconds': .001})
        _, _, _, q = self.helper(recording(fs=64., seconds=8., channels=1))
        self.assertEqual(q['status'], 'failed')
        self.assertIn('Nyquist', q['errors']['input'])

    def test_channel_policy_reference_values_and_parameters_are_not_mutated(self):
        raw = recording(channels=3)
        raw.info['bads'] = ['F4']
        parameters = {'bad_channels': ['F3'], 'ICA_bad_channels_preserved': ['C3'],
                      'REST_channels_interpolated': ['F3', 'C3']}
        before, previous_parameters = raw.get_data().copy(), copy.deepcopy(parameters)
        _, _, _, q = self.helper(raw, parameters)
        self.assertEqual([row['channel'] for row in q['channels']], ['F3', 'C3'])
        self.assertEqual(raw.info['bads'], ['F4'])
        np.testing.assert_array_equal(raw.get_data(), before)
        self.assertEqual(parameters, previous_parameters)

    def test_corrected_power_uses_the_same_fit_and_delta_is_explicitly_missing(self):
        raw = recording()
        f, psd, ap, q = self.helper(raw)
        metrics, diagnostics = self.spectral(raw, ['aperiodic', 'corrected_power', 'peaks'])
        valid = [i for i,row in enumerate(q['channels']) if row['fit_ok']]
        corrected = (psd[valid]-ap[valid]).mean(axis=0)*1e12
        for name, lo, hi in (('theta',4,8), ('alpha',8,13), ('beta',13,30), ('gamma',30,40)):
            mask = (f>=lo)&(f<=hi)
            self.assertAlmostEqual(metrics['corrected_power|'+name], np.trapz(corrected[mask], f[mask]), places=11)
        for prefix in ('corrected_power', 'peak_cf', 'peak_pw', 'peak_bw'):
            self.assertIsNone(metrics[prefix+'|delta'])
            self.assertIn('no extrapolation', diagnostics['missing_reasons'][prefix+'|delta'])
        self.assertTrue(9 < metrics['peak_cf|alpha'] < 11)
        self.assertAlmostEqual(metrics['fooof|offset'], np.mean([q['channels'][i]['intercept'] for i in valid]), places=12)

    def test_peak_free_model_preserves_missing_peaks_not_zero(self):
        raw = recording(channels=1)
        # Exercise the supported zero-peaks return without depending on tiny
        # floating-point residuals becoming peaks under FOOOF's min_height=0.
        # Actual default fitting and a real alpha peak are tested separately.
        with patch.object(FOOOF, '_fit_peaks', return_value=np.empty((0, 3))):
            metrics, diagnostics = self.spectral(raw, ['aperiodic', 'peaks'])
        self.assertEqual(diagnostics['channels'][0]['n_resonances'], 0)
        for name in ('theta', 'alpha', 'beta', 'gamma'):
            self.assertIsNone(metrics['peak_cf|'+name])
            self.assertIn('No fitted peak', diagnostics['missing_reasons']['peak_cf|'+name])

    def test_relative_and_absolute_power_ignore_new_fooof_options(self):
        raw = recording()
        first, q1 = self.spectral(raw, ['relative_power', 'absolute_power'])
        second, q2 = self.spectral(raw, ['relative_power', 'absolute_power'],
            {'fooof_window_seconds': None, 'fit_range': None})
        self.assertEqual(first, second)
        self.assertEqual(q1['power'], q2['power'])
        self.assertEqual(q1['power']['window'], 'hamming')
        self.assertEqual(q1['power']['sfreq'], 128.)
        self.assertEqual(q1['power']['nfft'], 1024)

    def test_legacy_requires_two_explicit_none_options_and_matches_original_welch_fit(self):
        raw = recording(seconds=16., channels=1)
        for legacy in ({'fooof_window_seconds': None, 'fit_range': None},):
            f, psd, _, q = self.helper(raw, options=legacy)
            expected_f, expected_psd = signal.welch(np.ascontiguousarray(raw.get_data()),
                fs=128., average='mean', nperseg=1024)
            model = FOOOF(aperiodic_mode='fixed', verbose=False)
            model.fit(expected_f, expected_psd[0])
            np.testing.assert_array_equal(f, expected_f[expected_f>0])
            np.testing.assert_array_equal(psd, expected_psd[:, expected_f>0])
            np.testing.assert_array_equal([q['channels'][0]['intercept'], q['channels'][0]['slope']], model.aperiodic_params_)
            self.assertTrue(q['equivalent_to_tep'])
            self.assertEqual(q['method_version'], 'fooof-tep-1.0')
        for options in ({'fooof_window_seconds': None}, {'fit_range': None}):
            self.assertFalse(self.helper(raw, options=options)[3]['equivalent_to_tep'])

    def test_legacy_short_recording_keeps_scipy_fallback(self):
        raw = recording(seconds=2., channels=1)
        _, _, _, q = self.helper(raw, options={'fooof_window_seconds': None, 'fit_range': None})
        self.assertTrue(q['equivalent_to_tep'])
        self.assertTrue(q['welch']['nperseg_reduced'])
        self.assertEqual(q['welch']['nperseg'], raw.n_times)

    def test_selected_api_accepts_new_option_and_save_false_writes_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)/'unused'
            result, _ = self.api['extractRestFeatures'](recording(channels=1), {}, destination, 'SYN',
                spectral=['fooof'], feature_options={'spectral': {'fooof_window_seconds': 4.0, 'fit_range': [4,40]}}, save=False)
            self.assertFalse(destination.exists())
            self.assertEqual(result['method_version'], 'rest-selected-1.6')
            self.assertEqual(result['diagnostics']['spectral']['fooof']['method_version'], 'fooof-rest-2.0')


if __name__ == '__main__':
    unittest.main(verbosity=2)
