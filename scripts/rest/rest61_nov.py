"""REST report 25 November 2026: 27 spectral and 20 connectivity features.

Derived from rest_current_20261119/compute.py (standard), the band integral in
rest_reviewed_<subject>_20261112/compute.py and analysis_dashboard/connectivity_compute.py
(connectivity-1.1). No cached measurements or subject-specific files are required.
The caller owns preprocessing checks, file publication and the other 14 features.
"""
from importlib.metadata import version
import json
from pathlib import Path

import mne
import mne_connectivity as mc
import numpy as np
from fooof import FOOOF
from scipy import signal


FS = 128
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 40)}
ROIS = {
    "F-SX": ("F7", "F3", "FC1", "FC5"), "F-DX": ("F8", "F4", "FC2", "FC6"),
    "C-SX": ("C3", "CP1", "CP5"), "C-DX": ("C4", "CP2", "CP6"),
    "P-SX": ("T5", "P3", "PO3"), "P-DX": ("T6", "P4", "PO4"),
}
REFERENCE_VERSIONS = {"numpy": "1.26.4", "scipy": "1.15.2", "fooof": "1.1.1",
                      "mne": "1.7.1", "mne-connectivity": "0.7.0"}
BAD_CHANNEL_FIELDS = (
    "bad_channels", "ICA_bad_channels_preserved", "ICA_bad_channels_excluded_from_fit",
    "REST_channels_interpolated", "channels_interpolated_after_ica", "REST_final_bad_channels",
)


def _clean(x):
    """JSON null for absent estimates. Spectra keep their original NaN masks."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def _integral(f, y, lo, hi):
    x = np.r_[lo, f[(f > lo) & (f < hi)], hi]
    return float(np.trapz(np.interp(x, f, y), x))


def _spectral(raw, good, runs):
    starts = [s for a, b in runs for s in range(a, b - 512 + 1, 256)]
    if len(starts) < 2:
        raise ValueError("Occorrono almeno due finestre Welch integre da 4 s")
    data = raw.get_data()
    psd = np.zeros((len(good), 513))
    for start in starts:
        freq, power = signal.periodogram(
            data[good, start:start+512], fs=FS, window="hamming",
            nfft=1024, scaling="density", axis=-1,
        )
        psd += power
    psd = psd / len(starts) * 1e12  # V²/Hz to µV²/Hz
    use = (freq >= 1) & (freq <= 40)
    freq, psd = freq[use], psd[:, use]
    ap = np.full_like(psd, np.nan)
    periodic = np.full_like(psd, np.nan)
    bands = {"total": (1, 40), **BANDS}
    channels = []
    for i, index in enumerate(good):
        ch = dict(channel=raw.ch_names[index],
                  bands={b: _integral(freq, psd[i], *bounds) for b, bounds in bands.items()})
        model = FOOOF(aperiodic_mode="fixed", verbose=False)
        try:
            model.fit(freq, psd[i], [1, 40])
            if not model.has_model or not np.isfinite(model.aperiodic_params_).all():
                raise ValueError("FOOOF non ha prodotto un fit valido")
        except Exception as exc:
            ch.update(fit_ok=False, error=str(exc))
        else:
            offset, exponent = model.aperiodic_params_
            ap[i] = 10 ** (offset - exponent * np.log10(freq))
            periodic[i] = model.get_model(component="peak", space="log")
            ch.update(fit_ok=True, offset=offset, exponent=exponent, slope=-exponent,
                      r2=model.r_squared_, fit_error=model.error_, peaks=model.peak_params_,
                      n_peaks=len(model.peak_params_),
                      corrected_bands={b: _integral(freq, psd[i] - ap[i], *bounds)
                                       for b, bounds in bands.items()})
        channels.append(ch)
    fitted = [i for i, ch in enumerate(channels) if ch["fit_ok"]]
    mean_psd = psd.mean(0)
    total = _integral(freq, mean_psd, 1, 40)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Potenza EEG complessiva non valida nel range 1–40 Hz")
    mean_ap = ap[fitted].mean(0) if fitted else np.full(freq.shape, np.nan)
    corrected = (psd[fitted] - ap[fitted]).mean(0) if fitted else None
    metrics = {}
    for band, (lo, hi) in BANDS.items():
        metrics["relative_power|" + band] = _integral(freq, mean_psd, lo, hi) / total
        metrics["corrected_power|" + band] = (
            _integral(freq, corrected, lo, hi) if fitted else None
        )
        # First take the strongest peak per channel, then average channels
        # with a peak. Absence of peaks in a band is not a zero observation.
        peaks = []
        for i in fitted:
            candidates = [p for p in channels[i]["peaks"]
                          if lo <= p[0] < (hi if hi < 40 else 40.00001)]
            if candidates:
                peaks.append(max(candidates, key=lambda p: p[1]))
        for j, key in enumerate(("peak_cf", "peak_pw", "peak_bw")):
            metrics[key + "|" + band] = np.mean([p[j] for p in peaks]) if peaks else None
    for key in ("offset", "exponent"):
        metrics["fooof|" + key] = np.mean([channels[i][key] for i in fitted]) if fitted else None
    spectra = dict(freqs=freq, channels=np.array([ch["channel"] for ch in channels]),
                   psd=psd, aperiodic=ap, periodic_fit_log10=periodic,
                   periodic_residual_linear=psd - ap, diff_power=np.diff(psd, axis=-1),
                   diff_frequency_midpoints=(freq[:-1] + freq[1:]) / 2)
    quality = dict(n_good=len(good), fit_success=len(fitted), n_windows=len(starts),
                   welch_windows=len(starts), usable_seconds=sum(b - a for a, b in runs) / FS,
                   failed_fit_channels=[ch["channel"] for ch in channels if not ch["fit_ok"]])
    return dict(metrics=metrics, channels=channels, frequencies=freq, spectrum=mean_psd,
                aperiodic=mean_ap, diff_power=np.diff(mean_psd), quality=quality), spectra


def _connectivity(raw, names, runs):
    # This branch alone recomputes average reference and the scalp Laplacian.
    raw.pick(names)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    members = {roi: [ch for ch in electrodes if ch in names] for roi, electrodes in ROIS.items()}
    missing = [roi for roi, channels in members.items() if not channels]
    segments = [(a, b) for a, b in runs if b - a >= 16 * FS]
    starts = np.array([s for a, b in segments
                       for s in range(a + 4*FS, b - 4*FS - 8*FS + 1, 8*FS)])
    # Match the cohort readout. Never relax the epoch count or use fewer ROIs.
    # Only these two data limitations suppress the connectivity block.
    if missing or len(starts) < 10:
        keys = [f"conn|{ref}|{band}|{method}|global_roi"
                for ref in ("average", "csd") for band in BANDS
                for method in ("imcoh_abs", "wpli2_debiased")]
        reason = ("No valid sensor for ROI " + ", ".join(missing) if missing else
                  f"{len(starts)} eligible 8-s epochs after margins. At least 10 required.")
        return dict.fromkeys(keys), dict(
            status="missing_roi" if missing else "insufficient_epochs",
            reason=reason, roi_members=members, candidate_epochs=len(starts),
            candidate_starts_s=(starts / FS).tolist(), required_epochs=10, n_epochs=0,
            epoch_starts_s=[], epoch_duration_s=8, margin_s=4,
        )
    chosen = starts[np.linspace(0, len(starts) - 1, 10, dtype=int)]
    metrics = {}
    sos = signal.butter(4, [1, 40], btype="bandpass", fs=FS, output="sos")
    for ref in ("average", "csd"):
        current = (raw if ref == "average" else mne.preprocessing.compute_current_source_density(
            raw.copy(), copy=False, verbose=False))
        data = current.get_data()
        roi_data = np.stack([data[[names.index(ch) for ch in group]].mean(axis=0)
                             for group in members.values()])
        data = np.concatenate([data, roi_data])
        broad = np.zeros_like(data)
        for a, b in segments:
            broad[:, a:b] = signal.sosfiltfilt(sos, data[:, a:b], axis=-1)
        epochs = np.stack([broad[:, s:s+8*FS] for s in chosen])
        ij = np.triu_indices(epochs.shape[1], 1)
        # As in the original matrix, the last six channels are the ROI means.
        # Only the 15 unique ROI-to-ROI pairs contribute to global_roi.
        pairs = ij[0] >= len(names)
        cohy, wpli2 = mc.spectral_connectivity_epochs(
            epochs, method=["cohy", "wpli2_debiased"], indices=ij, sfreq=FS,
            mode="fourier", fmin=1, fmax=40, faverage=False, n_jobs=1, verbose=False,
        )
        freqs = np.array(cohy.freqs)
        for band, (lo, hi) in BANDS.items():
            mask = (freqs >= lo) & (freqs < hi if hi < 40 else freqs <= hi)
            values = {"imcoh_abs": np.abs(cohy.get_data()[:, mask].imag).mean(axis=1),
                      "wpli2_debiased": wpli2.get_data()[:, mask].mean(axis=1)}
            for method, v in values.items():
                metrics[f"conn|{ref}|{band}|{method}|global_roi"] = float(v[pairs].mean())
    return metrics, dict(roi_members=members, candidate_epochs=len(starts), n_epochs=len(chosen),
                         epoch_starts_s=chosen / FS, epoch_duration_s=8, margin_s=4)


def compute_november(fif_path, pars, subject_id, workdir):
    """Return a JSON-ready result and an NPZ-ready dict, without writing files.

    pars may be a parsed parameter dictionary or a *_pars.json file. workdir
    is accepted for the pipeline interface, all intermediate data stay in RAM.
    Inputs are the final reviewed REST FIF and its matching parameters.
    """
    if isinstance(pars, (str, Path)):
        pars = json.loads(Path(pars).read_text(encoding="utf-8-sig"))
    with mne.io.read_raw_fif(str(fif_path), preload=True, verbose="ERROR") as raw:
        raw.pick("eeg")
        geometry = dict(n_times=raw.n_times, sfreq=raw.info["sfreq"], first_samp=raw.first_samp,
                        channels=list(raw.ch_names),
                        annotations=[dict(onset=float(a["onset"]), duration=float(a["duration"]),
                                          description=str(a["description"])) for a in raw.annotations],
                        annotation_orig_time=str(raw.annotations.orig_time))
        raw.resample(FS, n_jobs=1, verbose=False)
        valid = np.isfinite(raw.get_data(picks=[0], reject_by_annotation="NaN", verbose=False)[0])
        edges = np.diff(np.r_[False, valid, False].astype(int))
        runs = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))
        # Also exclude channels recorded only in the newer interpolation fields,
        # consistently with the temporal and PCIst branches.
        bad = set(raw.info["bads"])
        for field in BAD_CHANNEL_FIELDS:
            flagged = pars.get(field) or []
            bad.update([flagged] if isinstance(flagged, str) else flagged)
        good = [i for i, ch in enumerate(raw.ch_names) if ch not in bad]
        if not good:
            raise ValueError("Nessun canale EEG valido dopo l'esclusione dei bad")
        names = [raw.ch_names[i] for i in good]
        h, spectra = _spectral(raw, good, runs)
        conn, qc = _connectivity(raw, names, runs)
    h["metrics"] = dict(sorted({**h["metrics"], **conn}.items()))
    h["quality"].update(excluded_channels=sorted(bad), connectivity=qc)
    h.update(id=subject_id, source=str(fif_path), source_geometry=geometry,
             package_versions={k: version(k) for k in REFERENCE_VERSIONS})
    return _clean(h), spectra
