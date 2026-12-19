"""Report panel. Global and paired hemispheric estimates share the same 100 averaged signals."""
import hashlib
import json
import threading
import numpy as np
from threadpoolctl import threadpool_limits
from .rest61_temporal import _rest_fe_temporal, _rest_fe_pcist_calculate, _rest_fe_json
from .rest61_stq import stq

PAIRS=(('AF3','AF4'),('F7','F8'),('F3','F4'),('FC5','FC6'),('FC1','FC2'),('T3','T4'),('C3','C4'),('CP5','CP6'),('CP1','CP2'),('T5','T6'),('P3','P4'),('PO3','PO4'),('TP9','TP10'))
MID=('Fpz','Fz','Cz','Pz','Oz')
SELECT=['lz','hjorth','permutation_entropy','sample_entropy','acf_decay','rms_variability','rest_pcist']
SETTINGS=dict(lz_window_seconds=8.,window_seconds=5.,min_windows=10,pcist_windows=100,pcist_replicates=100,pcist_seed=42,pcist_max_level=2)
OVERRIDES=dict(do_features_extraction=True, do_pcist=True,epochs_timewindow_min=-.4,epochs_timewindow_max=.4,
    baseline_cor_tmin=-.15,baseline_cor_tmax=0.,pcist_baseline_window_ms=[-150.,-10.],pcist_response_window_ms=[10.,300.],
    pcist_k=1.2,pcist_min_snr=1.1,pcist_max_var=99.,pcist_embed=False,pcist_n_steps=100,pcist_baseline_corr=False,
    pcist_baseline_sweep=True,pcist_baseline_sweep_start_ms=-300.,pcist_baseline_sweep_end_ms=-10.,
    pcist_baseline_sweep_step_ms=50.,pcist_baseline_sweep_min_duration_ms=50.)
_LOCK=threading.RLock()

def compute_temporal(fif_path,pars,subject_id,progress=None):
    import mne
    from PCIst import pci_st
    rows=[]
    def side_calculation(x,cfg,r,prep):
        names=prep['channels']
        good=set(names)
        if good-set(MID)-{ch for pair in PAIRS for ch in pair}:
            raise ValueError('Unrecognized EEG montage for paired PCIst')
        pairs=[pair for pair in PAIRS if set(pair)<=good]
        if len(pairs)<2 or cfg['parameters']['embed']:
            raise ValueError('PCIst requires at least two valid homologous pairs and no embedding')
        primary=dict(cfg,baseline_sweep={'enabled':False,'windows':[]})
        ident=hashlib.sha256(x.tobytes()+json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        r['_execution']={'input_sha256':ident,'stq_backend':'exact non-embedded threshold counts'}
        item=dict(replica_id=r['replica_id'],source_seed=r['seed'],global_input_sha256=ident,global_value=r['value'])
        for col,side in enumerate(('SX','DX')):
            idx=[names.index(pair[col]) for pair in pairs]
            result=_rest_fe_pcist_calculate(x[idx,:],primary)
            item[side]={k:result[k] for k in ('value','n_dims','n_before_snr','dnst','mean_flat_after_centering')}
        rows.append(item)
        if progress and (len(rows)==1 or len(rows)%10==0):progress(len(rows))
    options={**pars,**OVERRIDES}
    with _LOCK,threadpool_limits(limits=1),mne.io.read_raw_fif(fif_path,preload=True,verbose=False) as raw:
        if raw.info['sfreq']!=4096.:
            raise ValueError('The REST report requires the final FIF at 4096 Hz')
        previous=pci_st.state_transition_quantification
        try:
            pci_st.state_transition_quantification=stq
            metrics,diag=_rest_fe_temporal(raw,options,SELECT,SETTINGS,on_mean=side_calculation)
        finally:
            pci_st.state_transition_quantification=previous
    if len(rows)!=100 or diag['errors'] or len(metrics)!=9 or not all(v is not None and np.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f"Incomplete temporal extraction ({len(rows)} paired averages): {diag['errors']}, {diag.get('groups',{}).get('rest_pcist',{}).get('replicates',[{}])[0].get('error')}")
    g=diag['groups']['rest_pcist']
    if g['baseline_sweep']['n_complete_replicates']!=100:raise ValueError('Incomplete sweep')
    names=g['channels'];pairs=[pair for pair in PAIRS if set(pair)<=set(names)]
    sides={s:[pair[j] for pair in pairs] for j,s in enumerate(('SX','DX'))}
    numeric={}
    for side in sides:
        values=np.array([q[side]['value'] for q in rows])
        numeric['rest_pcist|'+side.lower()+'|mean']=float(values.mean())
        numeric['rest_pcist|'+side.lower()+'|std']=float(values.std(ddof=1))
    numeric['rest_pcist|delta|mean']=numeric['rest_pcist|sx|mean']-numeric['rest_pcist|dx|mean']
    lateral=dict(id=subject_id,method='rest-pcist-3.3-homologous',global_metrics={k:v for k,v in metrics.items() if k.startswith('rest_pcist|')},global_reference=g['reference'],
        source_channels=names,excluded_bad=g['excluded_bad_channels'],excluded_midline=[n for n in names if n in MID],
        excluded_missing_partner=[n for n in names if n not in MID and n not in sides['SX']+sides['DX']],
        pairs=pairs,channels=sides,parameters=g['parameters'],sfreq=g['sfreq'],metrics=numeric,replicates=rows)
    diag.update(n_requested=14,n_available=14)
    return _rest_fe_json(dict(metrics={**metrics,**numeric},diagnostics=diag,lateral=lateral))
