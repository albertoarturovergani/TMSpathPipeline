"""REST report profile from a reviewed final FIF. No historical feature table is read."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
from threadpoolctl import threadpool_limits

from .rest61_checks import validate_result, _pcist_tables, _csv_text, _json_text
from .rest61_paired import SELECT, SETTINGS, OVERRIDES, compute_temporal
from .rest61_temporal import _rest_fe_json
from .rest61_nov import compute_november, BANDS, ROIS

SCHEMA=Path(__file__).with_name('rest61_protocol.json')
METHOD='rest-selected-report61-20261217-hp01'
SCOPE='Welch 128 Hz, Hamming 4 s, 50% overlap, 1024-point FFT, FOOOF fixed 1–40 Hz. Source EEG filtered at 0.1–45 Hz.'
SELECTION={'spectral':['aperiodic','peaks','relative_power','corrected_power'],
           'connectivity':['wpli2_debiased','imcoh_abs'],'temporal':SELECT}
OPTIONS={'spectral':dict(sfreq=128,window_seconds=4,overlap=.5,nfft=1024,fooof_window_seconds=4,
                         fit_range=[1,40],bands=BANDS,aperiodic_mode='fixed'),
         'connectivity':dict(sfreq=128,epoch_seconds=8,edge_seconds=4,n_epochs=10,references=['average','csd'],
                             bands=BANDS,roi_members=ROIS),
         'temporal':SETTINGS}
OVERRIDES_LOCAL=dict(**OVERRIDES,rest_features_n_per_seg=512,rest_features_n_overlap=256,rest_features_n_fft=1024,
    rest_features_fmin=1.,rest_features_fmax=40.,rest_features_aperiodic_fmin=1.,rest_features_aperiodic_fmax=40.,
    rest_features_relative=True,rest_features_remove_aperiodic=True,rest_features_aperiodic_mode='fixed',
    REST_feature_sfreq_hz=128,REST_feature_profile='report61')

def _sha(f):
    with open(f,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()

def _json(obj):
    return _json_text(obj).encode('utf-8')

def _csv(records):
    return _csv_text(list(records[0]),records).encode('utf-8-sig')

def protocol():
    return json.loads(SCHEMA.read_text(encoding='utf-8-sig'))

def _check_source_filter(params, panel):
    # The acquisition metadata in the FIF is distinct from the applied filter.
    expected = tuple(panel['source_signal_filter_hz'])
    if (panel['method_version'] != METHOD or
            tuple(panel['requested_eeg_filter']) != expected):
        raise ValueError('Inconsistent report61 protocol or method version')
    applied = (params.get('REST_final_l_freq'), params.get('REST_final_h_freq'))
    requested = (params.get('l_freq', applied[0]), params.get('h_freq', applied[1]))
    if applied != expected or requested != expected or params.get('REST_final_reference') != 'average':
        raise ValueError(
            f"report61 requires {expected[0]:g}–{expected[1]:g} Hz and average reference. "
            f"Requested {requested}, final {applied}. Reprocess from the original recording "
            "with the matching REST notebook before extracting features."
        )

def _ensure_runtime(panel):
    from PCIst import pci_st
    installed={k:version(k) for k in panel['versions']}
    mismatches=[f"{k}=={v} (found {installed[k]})" for k,v in panel['versions'].items()
                if k not in ('matplotlib','threadpoolctl') and installed[k]!=v]
    if _sha(pci_st.__file__)!=panel['pci_author_sha256']:mismatches.append("PCIst/pci_st.py")
    if mismatches:
        raise RuntimeError("The reference environment differs. See REST61.md. "+', '.join(mismatches))
    return installed

def _paths(folder,sub):
    fe=folder/'5.Extra'/'FE'
    tag=sub+'_REST_'
    return dict(summary_json=fe/(tag+'features_summary.json'),selected_summary_json=fe/(tag+'selected_features_summary.json'),
                features_csv=fe/(tag+'selected_features.csv'),processing_configuration_json=fe/(tag+'processing_configuration.json'),
                fooof_channels_csv=fe/(tag+'fooof_channels.csv'),spectra_npz=fe/(tag+'report61_spectra.npz'),
                pcist_summary_json=fe/'PCIst'/(tag+'PCIst_summary.json'),
                pcist_replicas_csv=fe/'PCIst'/(tag+'PCIst_replicas.csv'),
                pcist_sweep_csv=fe/'PCIst'/(tag+'PCIst_sweep.csv'),
                pcist_trials_csv=fe/'PCIst'/(tag+'PCIst_trials.csv'),
                lateral_pcist_source_json=fe/'PCIst'/(tag+'PCIst_SX_DX.json'),
                figure=folder/(tag+'final_spectral_summary.png'),plot_provenance=folder/(tag+'final_spectral_summary_provenance.json'),
                lateral_figure=folder/(tag+'PCIst_SX_DX_delta.png'),pars=folder/(sub+'_pars.json'))

def _replace(target,blob):
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.rest61-',suffix='.tmp',delete=False) as fd:
        tmp=Path(fd.name)
        fd.write(blob)
        fd.flush()
        os.fsync(fd.fileno())
    try:os.replace(tmp,target)
    finally:tmp.unlink(missing_ok=True)

def _commit(directory,files,runid,expected_pars):
    """Retain the previous bundle and restore touched targets if a write fails."""
    archive=directory/'5.Extra'/'FE'/'report61_history'/runid
    directory.mkdir(parents=True,exist_ok=True)
    lock=directory/'.rest61-writing'
    with lock.open('xb') as fd:fd.write(runid.encode())
    changed=[]
    try:
        for path in files:
            if path.is_symlink() or not path.resolve().is_relative_to(directory):
                raise ValueError(f'Untrusted output path {path.name}')
        pars=next(f for f in files if f.name.endswith('_pars.json'))
        if (_sha(pars) if pars.exists() else None)!=expected_pars:
            raise RuntimeError('The processing parameters changed during the extraction. Reload this subject.')
        old={}
        for path in files:
            prior=path.read_bytes() if path.exists() else None
            if prior is not None:
                saved=archive/path.relative_to(directory)
                saved.parent.mkdir(parents=True,exist_ok=True)
                with saved.open('xb') as fd:fd.write(prior)
                if _sha(saved)!=hashlib.sha256(prior).hexdigest():raise IOError('Backup failed')
            old[path]=prior
        for path,data in files.items():
            _replace(path,data)
            changed.append(path)
            if _sha(path)!=hashlib.sha256(data).hexdigest():raise IOError(f'Write validation failed for {path.name}')
    except BaseException:
        for path in reversed(changed):
            if old[path] is None:path.unlink(missing_ok=True)
            else:_replace(path,old[path])
        raise
    finally:
        lock.unlink(missing_ok=True)

def _missing_reasons(values, connectivity):
    """Allow absent fitted peaks and documented whole-block connectivity gaps."""
    spectral, conn = {}, {}
    if connectivity.get('status') in ('insufficient_epochs', 'missing_roi'):
        keys = [k for k in values if k.startswith('conn|')]
        if len(keys) != 20 or any(values[k] is not None for k in keys):
            raise ValueError('Incomplete connectivity block does not match the QC report')
        conn = dict.fromkeys(keys, connectivity['reason'])
    for k, v in values.items():
        if v is not None or k in conn:
            continue
        if not k.startswith(('peak_cf|', 'peak_pw|', 'peak_bw|')):
            raise ValueError('Unexpected missing REST measure: ' + k)
        spectral[k] = 'No fitted peak in this band in any successfully fitted channel'
    return spectral, conn


def _metadata(h,tem,pars,panel,versions,runid,stamp,src,source_hash,sub,paths,save,params_before):
    keys=panel['candidate_features']
    all_metrics={**h['metrics'],**tem['metrics']}
    if len(keys)!=61 or set(keys)!=set(all_metrics) or len(h['metrics'])!=47 or len(tem['metrics'])!=14:
        raise ValueError('The feature keys differ from the frozen report')
    values={k:all_metrics[k] for k in keys}
    missing=[k for k in keys if values[k] is None]
    reasons, conn_reasons = _missing_reasons(values, h['quality']['connectivity'])
    status = 'partial' if conn_reasons else 'completed'
    if not math.isclose(sum(v for k,v in values.items() if k.startswith('relative_power|')),1.,abs_tol=1e-12):
        raise ValueError('Relative powers do not sum to one')
    lat=tem['lateral'];g=tem['diagnostics']['groups']['rest_pcist']
    names=[c['channel'] for c in h['channels']]
    if set(names)!=set(lat['source_channels']):
        raise ValueError('Spectral and PCIst channels disagree. Verify the input bad-channel list.')
    qc=h['quality']
    provenance=dict(applied_filter_hz=[pars['REST_final_l_freq'], pars['REST_final_h_freq']],
                    reference=pars['REST_final_reference'],mode='fresh calculation on final FIF',method_version=METHOD,source_fif=str(src),source_fif_sha256=source_hash,
                    source_pars_sha256=params_before,transaction_id=runid,protocol_sha256=_sha(SCHEMA),
                    modules={f.name:_sha(f)for f in sorted(SCHEMA.parent.glob('rest61_*.py'))},package_versions=versions)
    global_record=dict(subject=sub,method_version=g['method_version'],parent_method_version=METHOD,metrics=lat['global_metrics'],diagnostics=g)
    lat.update(source_fif_sha256=source_hash,source_parameters_sha256=params_before,
               global_json_sha256=hashlib.sha256(_json(global_record)).hexdigest(),sd_ddof=1,delta_definition='mean(SX) - mean(DX)')
    tdiag=tem['diagnostics']
    tdiag['groups']['rest_pcist_lateral']={k:t for k,t in lat.items() if k!='replicates'}
    tdiag['groups']['rest_pcist_lateral'].update(paired_replicates=100,features=panel['derived_features'])
    warnings = ['FOOOF fit failed on '+c for c in qc['failed_fit_channels']]
    if conn_reasons:
        warnings.append(qc['connectivity']['reason'])
    spectral=dict(status='partial' if qc['failed_fit_channels'] else 'ok',selected=SELECTION['spectral'],options=OPTIONS['spectral'],
                  channels=names,n_good_channels=len(names),input_sfreq=4096.,sfreq=128,fit_success=qc['fit_success'],
                  fit_failed=len(qc['failed_fit_channels']),failed_fit_channels=qc['failed_fit_channels'],n_windows=qc['welch_windows'],
                  usable_seconds=qc['usable_seconds'],frequency_grid_hz=.125,fooof=panel['fooof'],power=panel['power'],
                  missing_reasons=reasons,channel_csv_units={'intercept':'log10(uV^2/Hz)','slope':'positive exponent (not signed slope)'})
    conn=dict(status='unavailable' if conn_reasons else 'ok',selected=SELECTION['connectivity'],options=OPTIONS['connectivity'],method=panel['connectivity'],
              missing_reasons=conn_reasons,qc=qc['connectivity'])
    files={k:str(v)for k,v in paths.items() if k!='pars'} if save else {}
    rec=dict(subject=sub,analysis_type='REST_selected_physiological_features',method_version=METHOD,
             schema_version='rest-subject-publication-1.0',generated_at=stamp,feature_directory=str(paths['summary_json'].parent) if save else None,
             configuration=dict(selection=SELECTION,requested_selection=SELECTION,options=OPTIONS,derived_features=panel['derived_features'],
                                metric_keys=keys,processing_configuration_json=files.get('processing_configuration_json')),
             metrics=values,diagnostics=dict(spectral=spectral,connectivity=conn,temporal=tdiag),
             warnings=warnings,errors={},files=files,n_features=61,
             n_available=61-len(missing),missing_features=missing,status=status,execution={'provenance':provenance},
             publication=dict(subject_id=h['id'],transaction_id=runid,source_pars_sha256=params_before,
                 canonical_subject_root=str(paths['pars'].parent),summary_alias_policy='Byte-identical summaries'))
    rec=_rest_fe_json(rec)
    validate_result(rec,expected_feature_count=61,expected_metric_keys=keys)
    conf=dict(subject=h['id'],configuration=panel,effective_options=OPTIONS,effective_overrides=OVERRIDES_LOCAL,
              extraction_provenance=provenance,plot_provenance=files.get('plot_provenance'),plot_note=SCOPE)
    out=dict(pars)
    for k in list(out):
        if k.startswith(('REST_final_aperiodic_','REST_feature_','REST_selected_')) or k in (
                'legacy_outputs_not_current','REST_pcist_files','REST_fooof_channels_csv','REST_final_spectral_summary_plot'):
            out.pop(k,None)
    out.update(OVERRIDES_LOCAL)
    out.update(REST_feature_extraction_done=True,REST_feature_extraction_status=status,REST_feature_sections=list(SELECTION),
               REST_feature_selection=SELECTION,REST_feature_options=OPTIONS,REST_feature_method_version=METHOD,
               REST_feature_generated_at=stamp,REST_feature_transaction_id=runid,REST_selected_feature_count=61,
               REST_selected_feature_available=61-len(missing),REST_selected_feature_keys=keys,
               REST_feature_derived=panel['derived_features'],REST_feature_publication_schema=rec['schema_version'],
               REST_final_aperiodic_offset_mean=values['fooof|offset'],REST_final_aperiodic_exponent_mean=values['fooof|exponent'],
               REST_final_aperiodic_offset_unit='log10(uV^2/Hz)',REST_selected_features_saved=bool(save))
    if save:
        out.update(REST_feature_configuration_json=files['processing_configuration_json'],REST_feature_extraction_dir=rec['feature_directory'],
                   REST_feature_extraction_summary_json=files['summary_json'],REST_selected_features_summary_json=files['selected_summary_json'],
                   REST_selected_features_csv=files['features_csv'],REST_fooof_channels_csv=files['fooof_channels_csv'],
                   REST_pcist_files={k.removeprefix('pcist_'):v for k,v in files.items() if k.startswith('pcist_')},
                   REST_final_spectral_summary_plot=files['figure'],REST_final_spectral_summary_plot_scope=SCOPE,
                   REST_final_spectral_summary_source='report61',REST_final_spectral_summary_psd_unit='dB relative to aperiodic background')
    return rec,out,conf,global_record,lat

def _write(directory,paths,rec,out,conf,global_record,lat,h,arrays,runid,params_before):
    from .rest61_renderer import render_rest61
    sub=rec['subject']
    content={}
    def add(key,blob):content[paths[key]]=blob
    csvrows=[dict(channel=c['channel'],channel_index=j,intercept=c.get('offset'),slope=c.get('exponent'),
                  fiterror=c.get('fit_error'),r2=c.get('r2'),n_resonances=c.get('n_peaks'),
                  status='ok' if c['fit_ok'] else 'failed',reason=c.get('error','') if not c['fit_ok'] else '')
             for j,c in enumerate(h['channels'])]
    add('fooof_channels_csv',_csv(csvrows))
    add('features_csv',_csv([dict(subject=sub,**rec['metrics'])]))
    add('pcist_summary_json',_json(global_record))
    add('lateral_pcist_source_json',_json(lat))
    for k,t in zip(('pcist_replicas_csv','pcist_sweep_csv','pcist_trials_csv'),_pcist_tables(global_record['diagnostics'])):
        add(k,_csv(t))
    buf=io.BytesIO()
    np.savez_compressed(buf,**arrays)
    add('spectra_npz',buf.getvalue())
    with tempfile.TemporaryDirectory(prefix='rest61-') as td:
        summary=Path(td)/'summary.png'
        sides=Path(td)/'sides.png'
        plot=render_rest61(summary,subject_id=h['id'],metrics=rec['metrics'],freqs=arrays['freqs'],
                           psd=arrays['psd'],aperiodic=arrays['aperiodic'],channels=h['channels'],
                           pcist_global=global_record['diagnostics'],pcist_lateral=lat,n_windows=h['quality']['welch_windows'],
                           lateral_output=sides,provenance=conf['extraction_provenance'])
        plot.update(global_pcist_recomputed=True,lateral_pcist_recomputed=True,fooof_refitted=True,
                    plot_path=str(paths['figure']),lateral_plot_path=str(paths['lateral_figure']))
        add('figure',summary.read_bytes());add('lateral_figure',sides.read_bytes())
        add('plot_provenance',_json(plot))
    # Keep any report aliases already in this subject directory synchronized.
    for suffix,key in [('final_spectral_summary_PCIst_20261215.png','figure'),
                       ('final_spectral_summary_PCIst_20261215_provenance.json','plot_provenance'),
                       ('PCIst_SX_DX_delta_20261215.png','lateral_figure')]:
        alias=directory/(sub+'_REST_'+suffix)
        if alias.exists():content[alias]=content[paths[key]]
    add('processing_configuration_json',_json(conf))
    summary_bytes=_json(rec)
    add('summary_json',summary_bytes);add('selected_summary_json',summary_bytes)
    add('pars',_json(_rest_fe_json(out)))
    _commit(directory,content,runid,params_before)

def extract_report61(json_data,experiment_dir,sub,*,save=True,progress=None):
    """Use the final FIF just saved by finalize_rest_raw, including its on-disk precision."""
    directory=Path(experiment_dir).expanduser().resolve()
    sub=str(sub)
    if not sub or sub in ('.','..') or Path(sub).name!=sub or any(q in sub for q in ('/','\\',':')):
        raise ValueError('Invalid subject name')
    source=Path(json_data['REST_final_fif']).expanduser().resolve(strict=True)
    identity=str(json_data.get('subject_id') or sub.removesuffix('REST'))
    if sub not in (identity,identity+'REST') or source.name!=sub+'_REST_final.fif':
        raise ValueError('Mismatch between subject, parameters and final FIF')
    if save and source.parent.parent!=directory:
        raise ValueError('Use the subject folder containing the final FIF in 7.pkls')
    panel=protocol()
    _check_source_filter(json_data, panel)
    paths=_paths(directory,sub)
    versions=_ensure_runtime(panel)
    runid=uuid.uuid4().hex
    source_hash=_sha(source)
    params_before=_sha(paths['pars']) if paths['pars'].exists() else None
    with threadpool_limits(limits=1):
        h,arrays=compute_november(source,json_data,identity,None)
        tem=compute_temporal(source,json_data,identity,progress)
    if source_hash!=_sha(source):raise RuntimeError('The source FIF changed during the calculation')
    stamp=datetime.now(timezone.utc).isoformat()
    rec,out,conf,g,lat=_metadata(h,tem,json_data,panel,versions,runid,stamp,source,source_hash,sub,paths,save,params_before)
    if save:_write(directory,paths,rec,out,conf,g,lat,h,arrays,runid,params_before)
    return rec,out
