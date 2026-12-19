"""REST 61-feature summary and paired hemispheric PCIst panels.

The public entry point render_rest61 returns a JSON-compatible provenance
record. Inputs are analytical arrays and saved features, never the EEG signal.
"""
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

import hashlib
import numpy as np
PAIRS = (("AF3", "AF4"), ("F7", "F8"), ("F3", "F4"), ("FC5", "FC6"), ("FC1", "FC2"),
         ("T3", "T4"), ("C3", "C4"), ("CP5", "CP6"), ("CP1", "CP2"), ("T5", "T6"),
         ("P3", "P4"), ("PO3", "PO4"), ("TP9", "TP10"))
MID = ("Fpz", "Fz", "Cz", "Pz", "Oz")
INK, GRAY, LINE = "#142f44", "#465f72", "#d4dfe6"
BLUE, ORANGE, WARN, OK = "#006ba8", "#cf5008", "#944006", "#166354"
SIDES = (("SX", "Sinistra", BLUE, "o"), ("DX", "Destra", ORANGE, "D"))


def validate_lateral(data):
    sid = data["id"]
    reps = sorted(data["replicates"], key=lambda r: r["replica_id"])
    if [r["replica_id"] for r in reps] != list(range(1, 101)):
        raise ValueError(f"{sid} · le 100 repliche appaiate sono incomplete")
    nums = {}
    for side, *_ in SIDES:
        values = [r[side]["value"] for r in reps]
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError(f"{sid} · valore PCIst non valido")
        for suffix, fn in (("mean", fmean), ("std", stdev)):
            if not math.isclose(fn(values), data["metrics"][f"rest_pcist|{side.lower()}|{suffix}"],
                                rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"{sid} · riepilogo {side} non coerente")
        nums[side] = values
    good, bad = set(data["source_channels"]), set(data["excluded_bad"])
    selected = [list(pair) for pair in PAIRS if set(pair) <= good]
    lateral = {c for pair in selected for c in pair}
    known = set(MID) | {c for pair in PAIRS for c in pair}
    if (good & bad or (good | bad) - known or not selected or selected != [list(p) for p in data["pairs"]] or
            set(data["excluded_midline"]) != good & set(MID) or
            set(data["excluded_missing_partner"]) != good - lateral - set(MID) or
            any(data["channels"][side] != [p[i] for p in selected] for i, (side, *_) in enumerate(SIDES))):
        raise ValueError(f"{sid} · controllare l'elenco dei canali")
    return nums


def dec(value):
    return f"{value:.3f}".replace(".", ",")



def exact_value(actual, saved, label):
    np.testing.assert_allclose(actual, saved, rtol=1e-11, atol=1e-11, err_msg=label)


def signed(value):
    return f"{value:+.3f}".replace(".", ",").replace("-", "−")


def dec3(value):
    return f"{value:.3f}".replace(".", ",")


def draw_sides(d, values, path, details):
    fig = Figure(figsize=(15, 9.0), dpi=144, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    right_text = []

    def label(x, y, msg, size=11, color=INK, bold=False, align="left"):
        obj = fig.text(x, y, msg, fontsize=size, color=color, weight="bold" if bold else "normal",
                       ha=align, va="center", family="DejaVu Sans")
        if x >= .69:
            right_text.append(obj)
        return obj

    def line(x1, y1, x2, y2, color=LINE, width=.9):
        fig.add_artist(Line2D([x1, x2], [y1, y2], transform=fig.transFigure, color=color, lw=width))

    def marker(x, y, mark, color, size):
        fig.add_artist(Line2D([x], [y], marker=mark, ms=size, markeredgecolor="white",
                              markeredgewidth=.4, transform=fig.transFigure, color=color))

    label(.04, .936, "PCIst a riposo per lato dello scalpo", 23, bold=True)
    label(.96, .936, d["id"], 22, bold=True, align="right")
    label(.04, .878, "Ogni replica usa le stesse 100 epoche su entrambi i lati.", 12, GRAY)
    label(.535, .878, "PCIst globale", 12, GRAY)
    label(.646, .878, dec(details['global_mean']), 15, INK, True)
    label(.746, .878, "Δ  SX − DX", 12, GRAY)
    label(.851, .878, signed(details['sx_minus_dx']), 15, INK, True)
    line(.04, .838, .96, .838, INK, 1.15)
    line(.676, .798, .676, .056)
    for x, (side, name, color, mark) in zip((.048, .359), SIDES):
        marker(x, .777, mark, color, 9 if side == "SX" else 7.5)
        label(x + .014, .777, f"{side}   {name}", 14, color, True)
        label(x + .014, .729, "Media", 11.5, GRAY)
        label(x + .065, .729, dec(fmean(values[side])), 15.5, INK, True)
        label(x + .144, .729, "DS", 11.5, GRAY)
        label(x + .174, .729, dec(stdev(values[side])), 15.5, INK, True)

    # Show each paired sample once and preserve the same y scale across the two blocks.
    peak = max(1., *(max(vals) for vals in values.values()))
    yticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], integer=True).tick_values(0, peak)
    upper = float(yticks[-1])
    for start, bottom in ((1, .444), (51, .159)):
        ax = fig.add_axes([.09, bottom, .556, .223])
        ids = list(range(start, start + 50))
        left, right = (values[side][start - 1:start + 49] for side in ("SX", "DX"))
        ax.set_xlim(start - 1, start + 50)
        ax.set_yticks(yticks)
        ax.set_ylim(-.052 * upper, 1.055 * upper)
        ax.set_xticks([start] + list(range(start + 4, start + 50, 5)))
        ax.tick_params(axis="both", labelsize=10, colors=GRAY, length=0, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#e2e8eb", lw=.85)
        ax.axhline(0, color="#bdcad2", lw=.9)
        ax.set_ylabel("PCIst", color=INK, fontsize=11, labelpad=9, weight="bold")
        ax.vlines(ids, left, right, color="#9bafbf", lw=1.35, zorder=2)
        # Keep both markers visible when the two estimates are nearly equal.
        tied = [abs(a - b) < .041 * upper for a, b in zip(left, right)]
        for sign, vals, (_, _, color, mark) in zip((-1, 1), (left, right), SIDES):
            pos = [i + sign * .235 if tie else i for i, tie in zip(ids, tied)]
            ax.scatter(pos, vals, color=color, s=35 if sign < 0 else 28, marker=mark,
                       linewidths=.5, edgecolors="white", zorder=3)
    label(.368, .085, "Numero della replica", 11.5, INK, True, "center")
    label(.04, .036, "I segmenti uniscono i due valori della stessa replica. DS indica la deviazione standard campionaria.", 10, GRAY)

    # The status refers to the pair. If one channel is bad the unaffected partner is also omitted.
    good, bad = set(d["source_channels"]), set(d["excluded_bad"])
    label(.702, .777, "Coppie omologhe", 14.5, bold=True)
    label(.96, .777, f"{len(d['pairs'])} su {len(PAIRS)}", 12, GRAY, True, "right")
    label(.717, .717, "SX", 10.5, BLUE, True)
    label(.771, .717, "DX", 10.5, ORANGE, True)
    label(.826, .717, "Stato della coppia", 10.5, GRAY, True)
    step = .0398
    for i, pair in enumerate(PAIRS):
        y = .676 - i * step
        excluded = [c for c in pair if c not in good]
        if excluded:
            reason = "entrambi bad" if len(excluded) == 2 and set(excluded) <= bad else ", ".join(
                c + (" bad" if c in bad else " assente") for c in excluded)
            status = "Esclusa · " + reason
        else:
            status = "Inclusa"
        if excluded or i % 2 == 0:
            fig.add_artist(Rectangle((.702, y - step / 2), .258, step, transform=fig.transFigure,
                                     color="#fff0df" if excluded else "#f2f6f7", lw=0))
        for x, channel in zip((.717, .771), pair):
            label(x, y, channel, 11, WARN if channel in excluded else INK, True)
        label(.826, y, status, 10.3 if len(status) < 24 else 8.8, WARN if excluded else OK, bool(excluded))
    line(.702, .158, .96, .158)
    label(.702, .122, "Canali mediani esclusi", 11.3, bold=True)
    mid = [c + (" (bad)" if c in bad else " (assente)" if c not in good else "") for c in MID]
    label(.702, .082, "  ·  ".join(mid), 10.3, GRAY)
    label(.702, .036, "Si usano solo coppie complete.", 10, GRAY)

    # Keep unusually long status labels within the right margin at the export resolution.
    renderer = canvas.get_renderer()
    for txt in right_text:
        box = txt.get_window_extent(renderer)
        maxw = .970 * fig.bbox.width - box.x0
        if box.width > maxw:
            txt.set_fontsize(txt.get_fontsize() * maxw / box.width)
    canvas.print_png(path, metadata={"Title": f"PCIst a riposo · {d['id']}", "Measures": json.dumps(details)})
    fig.clear()


def verify_pcist(result):
    """Check saved aggregations only; never invoke PCIst or extract new trials."""
    import numpy as np
    group = result['diagnostics']['temporal']['groups']['rest_pcist']
    rows = group['replicates']
    if (len(rows) != 100 or group['n_valid_replicates'] != 100
            or group['n_trials_per_average'] != 100):
        raise ValueError('Plot requires the complete saved 100-replica / 100-trial protocol')
    for row in rows:
        if row['status'] != 'ok' or row['n_trials_used'] != 100:
            raise ValueError('Incomplete saved PCIst replica')
    values = np.asarray([row['value'] for row in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite saved PCIst replica')
    exact_value(float(np.mean(values)), result['metrics']['rest_pcist|mean'], 'PCIst primary mean')
    exact_value(float(np.std(values, ddof=1)), result['metrics']['rest_pcist|std'], 'PCIst primary sample SD')
    baseline = group.get('baseline_sweep') or {}
    windows = (baseline.get('parameters') or {}).get('windows')
    if not windows or baseline.get('n_complete_replicates') != 100:
        return values, None, None, dict(
            passed=True, n_replicas=len(rows), n_trials_per_average=100, n_baselines=0,
            primary_aggregation='Mean and sample SD (ddof=1) of primary replica values',
            plotted_sweep_curve=None, recalculated_pcist=False)
    sweep = np.asarray([[next(item['value'] for item in row['baseline_sweep']['windows']
                             if item['baseline_window_ms'] == window and item['status'] == 'ok')
                         for window in windows] for row in rows], dtype=float)
    medians = np.median(sweep, axis=1)
    exact_value(medians, [row['baseline_sweep']['median'] for row in rows], 'Inner sweep medians')
    exact_value(float(np.mean(medians)), group['baseline_sweep']['mean'], 'Outer sweep mean of medians')
    exact_value(float(np.std(medians, ddof=1)), group['baseline_sweep']['std'], 'Outer sweep SD of medians')
    return values, np.asarray(windows, dtype=float), sweep, dict(
        passed=True, n_replicas=len(rows), n_trials_per_average=100, n_baselines=len(windows),
        primary_aggregation='Mean and sample SD (ddof=1) of saved primary replica values',
        saved_sweep_aggregation='Mean and sample SD of each replica median across its six baseline windows',
        plotted_sweep_curve='Mean and sample SD across the 100 saved replicas at each baseline start',
        recalculated_pcist=False)


def draw_summary(result, arrays, fits, pcist_data, title_id, output, metadata, measures):
    import numpy as np

    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory

    frequencies, psd, aperiodic, q = arrays
    fit_label = "1–40 Hz"
    values, windows, sweep, _ = pcist_data
    metrics = result['metrics']
    spectral = result['diagnostics']['spectral']
    pcist = result['diagnostics']['temporal']['groups']['rest_pcist']
    blue, orange, teal, purple, gray = BLUE, ORANGE, '#137e74', '#74579a', GRAY
    fig = Figure(figsize=(18, 16.8), facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(4, 3, left=.055, right=.975, bottom=.122, top=.812,
                           wspace=.30, hspace=.65, height_ratios=[1.0, 1.0, 1.0, .87])
    fig.text(.055, .965, f'{title_id}   |   REST   ·   Spettro e complessità', fontsize=21, weight='bold', color=INK)
    fig.text(.975, .966, 'EEG a riposo   ·   61 misure', ha='right', color=GRAY, fontsize=12)
    fig.text(.055, .941, 'Spettro e decoding', fontsize=11, weight='bold', color=INK)
    fig.text(.210, .941, 'FOOOF 1–40 Hz a 128 Hz   ·   Hamming 4 s   ·   Sovrapposizione 50%', fontsize=11, color=GRAY)
    fig.text(.975, .941, 'FFT 1.024 punti   ·   Passo 0,125 Hz', fontsize=11, ha='right', color=GRAY)
    fig.add_artist(Line2D([.055, .975], [.925, .925], transform=fig.transFigure, lw=1.1, color=INK))
    for col, (name, key, color, caption) in enumerate((
        ('PCIst globale', 'global_mean', INK, f"{measures['global_channels']} canali validi"),
        ('PCIst sinistro  ·  SX', 'sx_mean', BLUE, f"{measures['pairs']} canali sinistri"),
        ('PCIst destro  ·  DX', 'dx_mean', ORANGE, f"{measures['pairs']} canali destri"),
        ('Δ  SX − DX', 'sx_minus_dx', '#654686', 'Differenza delle medie'))):
        x0 = .055 + .236 * col
        fig.text(x0, .902, name, color=color, fontsize=12, weight='bold')
        fig.text(x0, .867, signed(measures[key]) if col == 3 else dec3(measures[key]),
                 color=color, fontsize=25, weight='bold')
        sub = caption if col == 3 else caption + "   ·   DS " + dec3(measures[key.replace('_mean', '_sd')])
        fig.text(x0, .850, sub, color=GRAY, fontsize=10.4)
    fig.add_artist(Line2D([.055, .975], [.839, .839], transform=fig.transFigure, color=LINE, lw=.9))

    def heading(ax, letter, title):
        ax.set_title(letter+'  '+title, loc='left', pad=11)

    def no_data(ax, text='NA — dati non disponibili'):
        ax.text(.5, .5, text, transform=ax.transAxes, ha='center', va='center', color=gray)

    # Main panel preserves the meaning of historical REST_final_spectral_summary_psd_unit.
    ax = fig.add_subplot(grid[0, :2]);heading(ax, 'A', f'Spettro relativo al fondo aperiodico — fit {fit_label}')
    if fits:
        relative_db = 10*np.log10(psd[fits]/aperiodic[fits])
        for curve in relative_db:
            ax.plot(frequencies, curve, color=blue, alpha=.09, linewidth=.55)
        low, high = np.percentile(relative_db, [25, 75], axis=0)
        ax.fill_between(frequencies, low, high, color=blue, alpha=.14, label='IQR tra canali')
        ax.plot(frequencies, relative_db.mean(axis=0), color=blue, linewidth=2, label='Media tra canali')
        ax.legend(loc='upper right', frameon=False, ncol=2)
    else:
        no_data(ax, 'NA — nessun modello aperiodico valido')
    ax.axhline(0, color='#38434b', linewidth=.8, linestyle='--')
    ax.set(xlim=(1, 40), xlabel='Frequenza [Hz]', ylabel='PSD rispetto al fondo [dB]')
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + .17*(top-bottom))
    ax.text(.01, .96, '10 log₁₀(PSD / fondo aperiodico) per canale', transform=ax.transAxes,
            va='top', color=gray, fontsize=9)

    ax = fig.add_subplot(grid[0, 2]);heading(ax, 'B', 'PSD e componente aperiodica')
    if fits:
        ax.semilogy(frequencies, psd[fits].mean(axis=0), color=blue, linewidth=1.8, label='PSD grezza')
        ax.semilogy(frequencies, aperiodic[fits].mean(axis=0), color=orange, linewidth=1.8, label='Fondo aperiodico')
        ax.legend(frameon=False, fontsize=9)
    else:
        no_data(ax)
    ax.set(xlim=(1, 40), xlabel='Frequenza [Hz]', ylabel='PSD [µV²/Hz] · scala log')

    ax = fig.add_subplot(grid[1, 0]);heading(ax, 'C', 'Differenza lineare PSD − aperiodica')
    if fits:
        corrected = (psd[fits]-aperiodic[fits]).mean(axis=0)
        ax.plot(frequencies, corrected, color=teal, linewidth=1.8)
        ax.fill_between(frequencies, 0, corrected, color=teal, alpha=.12)
    else:
        no_data(ax)
    ax.axhline(0, color=gray, linewidth=.8, linestyle='--')
    ax.set(xlim=(1, 40), xlabel='Frequenza [Hz]', ylabel='Differenza di PSD [µV²/Hz]')
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + .16*(top-bottom))
    ax.text(.01, .96, 'Media fra canali, inclusi i valori negativi', transform=ax.transAxes, va='top', fontsize=8.5, color=gray)

    subgrid = grid[1, 1].subgridspec(1, 2, wspace=.48)
    for column, key, label, color in [(0, 'exponent', 'Esponente', blue), (1, 'offset', 'Offset', purple)]:
        ax = fig.add_subplot(subgrid[0, column])
        heading(ax, 'D' if column == 0 else '', label+' per canale')
        channel_values = np.asarray([q['channels'][i][key] for i in fits], dtype=float)
        if len(channel_values):
            ax.hist(channel_values, bins=min(9, max(3, int(np.sqrt(len(channel_values))))),
                    color=color, edgecolor='white', alpha=.78)
            mean = metrics['fooof|'+key]
            ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
            ax.axvline(mean, color='#333333', linestyle='--', linewidth=1.2, ymax=.84)
            ax.text(.5, .96, f'Media {mean:.4f}', transform=ax.transAxes, ha='center', va='top', fontsize=9)
        else:
            no_data(ax)
        ax.set_xlabel('Adimensionale' if key == 'exponent' else 'log₁₀(µV²/Hz)')
        ax.set_ylabel('N. canali' if column == 0 else '')
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))

    bands = list(spectral['options']['bands'])
    symbols = {'delta': 'δ\n1–4', 'theta': 'θ\n4–8', 'alpha': 'α\n8–13', 'beta': 'β\n13–30', 'gamma': 'γ\n30–40'}
    subgrid = grid[1, 2].subgridspec(1, 2, wspace=.52)
    for column, prefix, label, color, scale, unit in [
            (0, 'relative_power', 'Potenza relativa', blue, 100., '% del totale 1–40 Hz'),
            (1, 'corrected_power', 'Potenza corretta', teal, 1., 'µV²')]:
        ax = fig.add_subplot(subgrid[0, column]);heading(ax, 'E' if column == 0 else '', label)
        finite = [metrics.get(prefix+'|'+band) for band in bands]
        present = [i for i, value in enumerate(finite) if value is not None and np.isfinite(value)]
        plotted = [scale*finite[i] for i in present]
        ax.bar(present, plotted, color=color, width=.7, alpha=.8)
        if plotted:
            lo, hi = min(0., min(plotted)), max(0., max(plotted))
            pad = max(hi-lo, 1e-6)
            ax.set_ylim(lo-.30*pad, hi+.30*pad)
        for i, value in zip(present, plotted):
            ax.annotate(f'{value:.1f}' if prefix == 'relative_power' else f'{value:.2f}',
                        (i, value), xytext=(0, 4 if value >= 0 else -11), textcoords='offset points',
                        ha='center', va='bottom' if value >= 0 else 'top', fontsize=7.5)
        transform = blended_transform_factory(ax.transData, ax.transAxes)
        for i in range(len(bands)):
            if i not in present:
                ax.text(i, .09, 'NA', transform=transform, ha='center', color=gray, fontweight='bold', fontsize=9)
        ax.axhline(0, color=gray, linewidth=.7)
        ax.set_xticks(range(len(bands)), [symbols[band] for band in bands], fontsize=8)
        ax.set(xlabel='Banda [Hz]', ylabel=unit, xlim=(-.6, len(bands)-.4))

    ax = fig.add_subplot(grid[2, :2]);heading(ax, 'F', 'PCIst globale su 100 repliche di 100 epoche')
    x = np.arange(1, len(values)+1)
    mean, std = metrics['rest_pcist|mean'], metrics['rest_pcist|std']
    ax.axhspan(mean-std, mean+std, color=INK, alpha=.10, label='Media ± DS campionaria')
    ax.plot(x, values, color=gray, linewidth=.6, alpha=.7)
    ax.scatter(x, values, color=INK, s=12, zorder=3, label='PCIst per replica')
    ax.axhline(mean, color=INK, linewidth=1.4)
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top + .21*(top-bottom))
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.set(xlim=(.5, 100.5), xlabel='Replica (ordine del campionamento)', ylabel='PCIst')
    ax.text(.015, .96, f'{dec3(mean)} ± {dec3(std)}  (media ± DS)', transform=ax.transAxes,
            va='top', color=INK, fontweight='bold', bbox={'facecolor':'white', 'edgecolor':'none', 'alpha':.9})
    ax.legend(loc='upper right', frameon=False, fontsize=9)

    ax = fig.add_subplot(grid[2, 2])
    if sweep is None:
        heading(ax, 'G', 'Distribuzione del PCIst globale')
        ax.hist(values, bins=12, color=purple, alpha=.77, edgecolor='white')
        ax.axvline(mean, color=INK, ls='--', lw=1.3, label='Media')
        ax.set(xlabel='PCIst', ylabel='Numero di repliche')
        ax.legend(loc='upper right', frameon=False, fontsize=9)
    else:
        heading(ax, 'G', 'PCIst globale al variare della baseline')
        order = np.argsort(windows[:, 0]);starts = windows[order, 0]
        sweep_mean, sweep_std = sweep.mean(axis=0)[order], sweep.std(axis=0, ddof=1)[order]
        ax.errorbar(starts, sweep_mean, yerr=sweep_std, color=purple, marker='o', markersize=4,
                    capsize=3, linewidth=1.3, label='Media ± DS per baseline')
        ax.set(xlabel='Inizio baseline [ms] · fine −10 ms', ylabel='PCIst', xticks=starts)
        ax.tick_params(axis='x', labelsize=8)
        ax.legend(loc='upper left', frameon=False, fontsize=8)
        saved_sweep = pcist['baseline_sweep']
        ax.set_ylim(min(0, ax.get_ylim()[0]) - .34 * np.max(sweep_mean + sweep_std), np.max(sweep_mean + sweep_std)*1.25)
        ax.text(.02, .04, f"Mediane per replica  ·  {dec3(saved_sweep['mean'])} ± {dec3(saved_sweep['std'])}",
                transform=ax.transAxes, fontsize=8.5, va='bottom')
    ax = fig.add_subplot(grid[3, :2]);ax.axis('off');heading(ax, 'H', 'Misure temporali salvate')
    temporal = [
        ('Lempel–Ziv normalizzata', 'lz|mean', '—', 'Media finestre e canali · 8 s, 128 Hz'),
        ('Mobilità di Hjorth', 'temporal|hjorth_mobility_per_s', 's⁻¹', 'Finestre di 5 s, 256 Hz'),
        ('Complessità di Hjorth', 'temporal|hjorth_complexity', '—', 'Finestre di 5 s, 256 Hz'),
        ('Entropia di permutazione', 'temporal|permutation_entropy_m5_delay2', '—', 'Normalizzata, m=5, ritardo=2 campioni'),
        ('Entropia campionaria', 'temporal|sample_entropy_m2_r02', 'nats', 'm=2, tolleranza=0,2 SD'),
        ('Decadimento ACF a 1/e', 'temporal|acf_decay_1e_s', 's', 'Primo attraversamento, interpolazione lineare'),
        ('Variabilità robusta RMS', 'temporal|rms_robust_variability', '—', 'IQR(RMS) / [1,349 × mediana(RMS)]'),
    ]
    rows = [[label, 'NA' if metrics.get(key) is None else f'{metrics[key]:.5g}', unit, definition]
            for label, key, unit, definition in temporal]
    table = ax.table(cellText=rows, colLabels=['Misura', 'Valore', 'Unità', 'Definizione / finestra'],
                     colWidths=[.29, .13, .08, .50], cellLoc='left', colLoc='left', bbox=[0, .02, 1, .95])
    table.auto_set_font_size(False);table.set_fontsize(9)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor('#dce2e7');cell.set_linewidth(.45)
        if row == 0:
            cell.set_facecolor('#e9eff4');cell.get_text().set_fontweight('bold')
        elif row % 2 == 0:
            cell.set_facecolor('#f6f8fa')

    ax = fig.add_subplot(grid[3, 2]);ax.axis('off');heading(ax, 'I', 'Lettura e controlli')
    power_channels = spectral['power']['n_good_channels']
    notes = [
        f"FOOOF valido su {q['fit_success']} di {len(q['channels'])} canali.",
        f"Finestre Welch di 4 s   {q['n_windows']}" if q['n_windows'] is not None else "Finestre Welch di 4 s, sovrapposte al 50%.",
        f"Canali bad esclusi   {len(q['excluded_bad_channels'])}",
        f"Coppie omologhe per SX e DX   {measures['pairs']} su 13",
        "PCIst globale calcolato su tutti i canali validi,",
        "compresi quelli mediani e senza omologo.",
        "I due lati condividono le stesse epoche.",
        "La DS descrive la variabilità tra repliche",
        "della stessa registrazione a riposo.",
        "Gli istanti di riferimento sono artificiali.",
    ]
    ax.text(0, .99, '\n'.join(notes), transform=ax.transAxes, va='top', fontsize=9.6, linespacing=1.42, color=INK)
    fig.add_artist(Line2D([.055, .975], [.105, .105], transform=fig.transFigure, color=LINE, lw=.9))
    notes = [
        ("Spettro", "A–D usano il fit FOOOF a 128 Hz tra 1 e 40 Hz. La FFT include 512 campioni di segnale e 512 zeri. Il pannello A riporta il rapporto PSD/AP in dB."),
        ("Potenze", f"In E, la potenza relativa usa la PSD media di {power_channels} canali e il totale tra 1 e 40 Hz. La potenza corretta integra la PSD meno il fondo aperiodico."),
        ("PCIst", "Media e DS campionaria di 100 repliche. Ogni replica media 100 epoche da −400 a +400 ms, con centratura tra −150 e 0 ms e baseline da −150 a −10 ms."),
        ("Confronto", "Δ equivale alla media SX meno la media DX, prima degli arrotondamenti. Un valore positivo indica una media maggiore a sinistra."),
    ]
    for row, (title, body) in enumerate(notes):
        y = .085 - .018 * row
        fig.text(.055, y, title, size=9.6, color=INK, weight='bold')
        fig.text(.14, y, body, size=9.6, color=GRAY)
    fig.savefig(output, dpi=220, metadata=metadata, format='png')
    fig.clear()


VERSION = "rest61-summary-1.0"
BANDS = {"delta":(1.,4.), "theta":(4.,8.), "alpha":(8.,13.), "beta":(13.,30.), "gamma":(30.,40.)}
SPECTRUM = dict(sfreq_hz=128, fit_hz=[1, 40], window="hamming", window_seconds=4, nperseg=512,
                overlap_samples=256, nfft=1024, zero_padding_samples=512, step_hz=.125, bins=313,
                input_units="uV^2/Hz", offset_units="log10(uV^2/Hz)", relative_denominator_hz=[1,40])


def _channel_records(channels, f, ap):
    records = []
    for c, model in zip(channels, ap, strict=True):
        known = c if isinstance(c, dict) else {"channel":str(c)}
        rec = {"channel":known["channel"], "fit_ok":bool(np.isfinite(model).all() and (model>0).all())}
        if rec['fit_ok']:
            # With a fixed model, AP(1 Hz) directly identifies the offset.
            off = float(np.log10(model[0]))
            exp = float((off - np.log10(model[-1]))/np.log10(f[-1]))
            rec.update(offset=float(known.get("offset",off)), exponent=float(known.get("exponent",exp)))
            exact_value(np.log10(model),rec["offset"] - rec["exponent"]*np.log10(f),"fixed AP")
        elif not np.isnan(model).all():
            raise ValueError("Invalid AP channel. Unavailable fits should contain only NaN.")
        if rec['fit_ok'] != known.get('fit_ok',rec['fit_ok']):
            raise ValueError("AP fit status disagrees with saved record")
        records.append(rec)
    return records


def render_rest61(output, *, subject_id, metrics, freqs, psd, aperiodic, channels,
                  pcist_global, pcist_lateral, n_windows=None, lateral_output=None, provenance=None):
    """Write the summary PNG and, optionally, a separate per-replica PNG.

    Supply unprefixed 61-feature metrics, 313 frequencies and two channels-by-frequency
    arrays in µV²/Hz. Channels may be channel names or ordered November records
    containing channel, offset and exponent. The global PCIst input is either the
    global JSON or its diagnostics group. The optional sweep may be absent.
    The lateral input follows the paired SX/DX subject JSON format. Pass the
    number of complete Welch windows, if available. The destination directory
    must exist. Returns a serializable audit record without writing any JSON.
    """
    import matplotlib as mpl
    sid=str(subject_id)
    if not sid or len(metrics)!=61 or not all(k.startswith(('fooof|','peak_','corrected_power|',
            'relative_power|','conn|','temporal|','rest_pcist|','lz|')) for k in metrics):
        raise ValueError('Expected exactly 61 REST features without the feat. prefix')
    f,p,a=[np.asarray(z,dtype=float) for z in (freqs,psd,aperiodic)]
    exact_value(f,np.arange(1.,40.01,.125),'November grid')
    if p.shape!=a.shape or p.shape!=(len(channels),313) or not np.isfinite(p).all() or np.min(p)<=0:
        raise ValueError("Invalid spectral matrix or units")
    records=_channel_records(channels,f,a)
    fits=[i for i,c in enumerate(records) if c['fit_ok']]
    if not fits:
        raise ValueError("No valid aperiodic fits")
    group=pcist_global.get('diagnostics',pcist_global)
    if 'temporal' in group:
        group=group['temporal']['groups']['rest_pcist']
    side=pcist_lateral
    if str(side['id'])!=sid or side['source_channels']!=group['channels']:
        raise ValueError('Unmatched subject or PCIst montage')
    names=[r['channel'] for r in records]
    if set(names)!=set(side['source_channels']) or len(set(names))!=len(names):
        raise ValueError('Unequal retained channels in spectra and global PCIst')
    nums=validate_lateral(side)
    if len(group['replicates'])!=100:
        raise ValueError('Expected 100 global PCIst replicates')
    for i,(r,s) in enumerate(zip(group['replicates'],side['replicates'],strict=True),1):
        if r['replica_id']!=i or s['replica_id']!=i:
            raise ValueError('Unexpected replicate order')
        if 'global_value' in s:
            exact_value(r['value'],s['global_value'],'paired PCIst')
        if 'source_seed' in s and r.get('seed')!=s['source_seed']:
            raise ValueError('Mismatched sampling seed')
    for name in ('offset','exponent'):
        exact_value(np.mean([records[i][name] for i in fits]),metrics['fooof|'+name],name)
    mean_psd=p.mean(0)
    mean_residual=(p[fits]-a[fits]).mean(0)
    integrate=getattr(np,'trapezoid',None) or np.trapz
    total=integrate(mean_psd,f)
    for name,(lo,hi) in BANDS.items():
        keep=(f>=lo)&(f<=hi)
        exact_value(integrate(mean_psd[keep],f[keep])/total,metrics['relative_power|'+name],name+' relative')
        exact_value(integrate(mean_residual[keep],f[keep]),metrics['corrected_power|'+name],name+' corrected')
    q=dict(channels=records,fit_success=len(fits),excluded_bad_channels=side['excluded_bad'],
           n_windows=int(n_windows) if n_windows is not None else None)
    spectral=dict(options=dict(bands=BANDS),power=dict(n_good_channels=len(records)))
    result=dict(metrics=metrics,diagnostics=dict(spectral=spectral,temporal=dict(groups=dict(rest_pcist=group))))
    pcist=verify_pcist(result)
    m={}
    for s in ('global','sx','dx'):
        for stat in ('mean','std'):
            k='rest_pcist|'+('' if s=='global' else s+'|')+stat
            m[s+('_mean' if stat=='mean' else '_sd')]=float(metrics[k])
            if s!='global':
                exact_value(metrics[k],side['metrics'][k],k)
    m['sx_minus_dx']=float(metrics['rest_pcist|delta|mean'])
    m.update(global_channels=len(group['channels']),pairs=len(side['pairs']))
    exact_value(m['sx_minus_dx'],m['sx_mean']-m['dx_mean'],'signed delta')
    exact_value(m['sx_minus_dx'],np.mean(np.subtract(nums['SX'],nums['DX'])),'paired delta')
    output=Path(output)
    if lateral_output is not None and Path(lateral_output).resolve()==output.resolve():
        raise ValueError('Specify separate filenames for the two images')
    meta=dict(Title=sid+' REST · Spettro e complessità', Measures=json.dumps(m,allow_nan=False),
              PlotMethodVersion=VERSION, Spectrum=json.dumps(SPECTRUM))
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':9.5,'axes.titlesize':11,
                         'axes.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','figure.facecolor':'white','axes.grid':True,
                         'grid.alpha':.17,'savefig.facecolor':'white','text.usetex':False,'savefig.bbox':None}):
        draw_summary(result,(f,p,a,q),fits,pcist,sid,output,meta,m)
    if lateral_output is not None:
        with mpl.rc_context({'font.family':'DejaVu Sans','text.usetex':False,'axes.grid':False}):
            draw_sides(side,nums,Path(lateral_output),m)
    return dict(subject_id=sid,plot_method_version=VERSION,features=61,measures=m,
                figure_spectrum=dict(SPECTRUM),matched_replicates=100,sd_ddof=1,
                delta_definition='mean(SX) - mean(DX) before rounding',
                spectral_validation=dict(passed=True,n_channels=len(records),n_fits=len(fits),
                    n_windows=q['n_windows'],excluded_bad=side['excluded_bad'],fit_failures=len(records)-len(fits)),
                saved_band_metrics={k:float(v) for k,v in metrics.items() if k.startswith(
                    ('relative_power|','corrected_power|','fooof|'))},
                panel_formulas=dict(A='10 log10(PSD/AP), channel mean and interquartile range',
                   B='Channel means of PSD and AP on successful fits in uV^2/Hz',
                   C='Mean linear PSD minus AP over successful fits in uV^2/Hz',
                   D='Fixed-mode aperiodic exponent and log10(uV^2/Hz) offset',
                   E='Relative band integrals over total 1-40 Hz, and band integrals of channel mean PSD minus AP',
                   F='PCIst global replicates', G='Global baseline sweep' if pcist[2] is not None else 'Global histogram'),
                actual_fit_range_hz=[1,40],displayed_range_hz=[1,40],pcist_validation=pcist[3],
                png_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                lateral_png_sha256=hashlib.sha256(Path(lateral_output).read_bytes()).hexdigest() if lateral_output is not None else None,
                sources=provenance or {},renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                global_pcist_recomputed=False,lateral_pcist_recomputed=False,fooof_refitted=False)
