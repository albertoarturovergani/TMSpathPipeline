"""Independent, paired comparison of the two TMSpath notebook runs."""
from pathlib import Path
import math, json, csv, sys, re, hashlib, collections
from prepare import sha, read, save, inventory

SIDES=('REST','SX','DX')
PHASES=('raw','clean','ica','final')
IGNORE={'start_time','date','analysis_id','mainDir','subject','subject_id','tep_sx_file','tep_dx_file','experiment_dir'}
ABS,REL=1e-10,1e-7
def diff(a,b):
    return {k:[a.get(k),b.get(k)] for k in sorted(a.keys()|b.keys()) if k not in IGNORE and
            (k not in a or k not in b or a[k]!=b[k])}
def metric_table(a,b):
    rows=[]
    for k in sorted(a.keys()|b.keys()):
        x,y=a.get(k),b.get(k)
        delta=percent=None
        if k not in a:status='aggiunta'
        elif k not in b:status='rimossa'
        elif x is None or y is None:
            status='assente in entrambe' if x is y else ('ora assente' if y is None else 'ora disponibile')
        elif isinstance(x,(int,float)) and isinstance(y,(int,float)):
            if not (math.isfinite(x) and math.isfinite(y)):raise ValueError(k+' non-finite value')
            delta=y-x
            percent=100*delta/abs(x) if abs(x)>ABS else None
            status='uguale' if x==y else ('arrotondamento' if math.isclose(x,y,abs_tol=ABS,rel_tol=REL) else 'variazione')
        else:status='uguale' if x==y else 'variazione'
        rows.append(dict(key=k,base=x,candidate=y,delta=delta,delta_pct_abs_base=percent,change=status))
    return rows

def compare_signal(folders,phase,side,excluded):
    import numpy as np
    rec=[read(d/(phase+'.json')) for d in folders]
    a,b=[j['signal'] for j in rec]
    files=[d/(phase+'.npy') for d in folders]
    for f,h in zip(files,[a,b]):
        if sha(f)!=h['sha256']:raise ValueError('Altered signal snapshot '+str(f))
    x,y=[np.load(f,allow_pickle=False,mmap_mode='r') for f in files]
    params=[p['params'] for p in rec]
    bad=set() if phase=='raw' else set(excluded)|set(a['bad'])|set(b['bad'])
    good=[n for n in a['channels'] if n in b['channels'] and n not in bad]
    if not good:raise ValueError('No common EEG channels')
    out={'base_shape':a['shape'],'candidate_shape':b['shape'],'n_common_channels':len(good),
         'excluded':sorted(bad),'base_hz':a['sfreq'],'candidate_hz':b['sfreq'],
         'fields_changed':[f for f in ('shape','sfreq','channels','bad','start','end','origin','events','selection','annotations') if a.get(f)!=b.get(f)],
         'identical_array':a['sha256']==b['sha256']}
    if any(f in out['fields_changed'] for f in ('sfreq','start','end','origin')) or x.ndim!=y.ndim or x.shape[-1]!=y.shape[-1]:
        out.update(comparable=False,reason='Griglie temporali diverse')
        return out
    if x.ndim==3:
        def events(q):
            e=[tuple(v) for v in q['events']]
            if len(e)!=len(set(e)) or len(e)!=q['shape'][0]:raise ValueError('Ambiguous events')
            return {v:i for i,v in enumerate(e)}
        m,n=events(a),events(b)
        common=sorted(m.keys()&n.keys())
        out.update(epochs_equal=len(common),base_only_events=[p[0] for p in sorted(m.keys()-n.keys())],
                   candidate_only_events=[p[0] for p in sorted(n.keys()-m.keys())])
        if not common:
            return dict(out,comparable=False,reason='Nessun evento abbinabile')
        ix=[m[i] for i in common];iy=[n[i] for i in common]
        def samples(z,c,i):return z[i,c,:].reshape(-1)
    else:
        mask=np.ones(x.shape[-1],bool)
        if side=='REST' and phase!='raw':
            for q,p in zip([a,b],params):
                start=q.get('origin',p.get('rest_crop_start_sec',0) if p.get('rest_crop_applied') else 0)
                for t,w,s in q.get('annotations',[]):
                    if str(s).lower().startswith('bad'):
                        L=round((t-start)*q['sfreq']);R=round((t+w-start)*q['sfreq'])
                        mask[max(0,L):max(0,R)]=False
        if not mask.any():raise ValueError('No common samples')
        out['seconds']=float(mask.sum()/a['sfreq'])
        ix=iy=mask
        def samples(z,c,i):return z[c,i]
    # Accumulate centred products channel by channel, never pair ICA component indices.
    ss=ux=uy=xy=maxabs=0.
    count=0
    chan={}
    for name in good:
        u=samples(x,a['channels'].index(name),ix)
        v=samples(y,b['channels'].index(name),iy)
        d=u-v
        se=float(np.sum(d*d))
        count+=u.size
        ss+=se
        maxabs=max(maxabs,float(np.max(np.abs(d))))
        chan[name]=float(1e6*math.sqrt(se/u.size))
        u=u-u.mean();v=v-v.mean()
        ux+=float(np.sum(u*u));uy+=float(np.sum(v*v));xy+=float(np.sum(u*v))
    if ux<=0 or uy<=0:raise ValueError('Zero signal variance')
    out.update(comparable=True,rmse_uv=1e6*math.sqrt(ss/count),maxabs_uv=1e6*maxabs,
               corr=max(-1.,min(1.,xy/math.sqrt(ux*uy))),per_channel_rmse_uv=chan,
               rms_base_uv=1e6*math.sqrt(ux/count),rms_candidate_uv=1e6*math.sqrt(uy/count))
    return out

def getjobs(run,side):
    folders=[]
    for v in ['base','candidate']:
        prefix=v[0]+side[0]
        jobs=[p for p in run.glob(prefix+'*') if p.is_dir() and p.name[2:].isdigit()]
        if not jobs:raise ValueError('No run for '+side+' '+v)
        j=max(jobs,key=lambda p:int(p.name[2:]))
        st=read(j/'status.json')
        if st['side']!=side or st['version']!=v or st['status']!='done':raise ValueError('Incomplete run '+j.name)
        if st['manifest_hash']!=sha(run/'manifest.json'):raise ValueError('Manifest changed')
        folders.append(j)
    return folders

def compare_side(run,side):
    m=read(run/'manifest.json')
    ds=getjobs(run,side)
    stats=[read(d/'status.json') for d in ds]
    a,b=stats
    expected={f:j['sha256'] for f,j in m['files'].items() if side=='REST' or j['side']==side}
    if not expected or any(q['copies']!=expected for q in stats):raise ValueError('Different raw input')
    if a['runner']!=b['runner'] or a['env']!=b['env']:raise ValueError('Different adapter or runtime')
    cfg=[read(d/'config.json') for d in ds]
    if diff(*[c['overrides'] for c in cfg]):raise ValueError('Different automation policy across sides')
    defaults=diff(*[c['defaults'] for c in cfg])
    effective=diff(*[c['defaults']|c['overrides'] for c in cfg])
    extras={k:v for k,v in cfg[0]['overrides'].items() if k not in IGNORE}
    pars=[read(d/'clean.json')['params'] for d in ds]
    bad=[sorted(p.get('bad_channels',[])) for p in pars]
    signals={k:compare_signal(ds,k,side,set(bad[0])|set(bad[1])) for k in PHASES}
    ica=[]
    for d in ds:
        p=read(d/'ica.json')['params']
        exc=p.get('ICA_finalExcludedComponents',p.get('ICA_excludedComponents',[]))
        n=p.get('ICA_components_tot',len(p.get('ICA_labels',[])))
        ica.append({'total':n,'excluded':len(exc),'kept':n-len(exc) if n else None,
                    'labels':dict(collections.Counter(p.get('ICA_labels',[])))})
    native=[read(d/'features.json')['metrics'] for d in ds]
    if not all(native):raise ValueError('Missing features')
    rows=metric_table(*native)
    if side!='REST':
        for q in rows:
            if q['key']=='TEP_natural_frequency_hz' and any(v.get('TEP_natural_frequency_power_db',1)<=0 for v in native):
                q.update(delta=None,delta_pct_abs_base=None,change='confronto non stimabile')
    diagnostic=[]
    if side=='REST':
        legacy=[read(d/'rest_common.json')['metrics'] for d in ds]
        if legacy[0].keys()!=legacy[1].keys() or len(legacy[0])!=14:raise ValueError('Incompatible legacy readout')
        diagnostic=metric_table(*legacy)
    sweep=[]
    if side!='REST':
        grids=[]
        for d in ds:
            paths=list((d/'w').rglob('*_PCIst_baseline_sweep.csv'))
            if not paths:
                grids.append({})
                continue
            if len(paths)!=1:raise RuntimeError('Several PCIst sweeps for one run')
            vals={}
            with paths[0].open(encoding='utf-8-sig',newline='') as fh:
                for q in csv.DictReader(fh):
                    key=f"{float(q['baseline_start_ms']):g} / {float(q['baseline_end_ms']):g} ms"
                    if key in vals:raise ValueError("Duplicate baseline")
                    vals[key]=float(q['PCIst']) if q['PCIst'] else None
            grids.append(vals)
        sweep=metric_table(*grids)
        if any('PCIst_baseline_sweep_mean' in c for c in native) and not all(grids):
            raise ValueError("Missing PCIst sweep")
    warnings=[]
    for d in ds:
        items=set()
        with (d/'job.log').open(encoding='utf8',errors='replace') as log:
            for l in log:
                if 'h5io' in l.lower():items.add("Esportazione HDF5 opzionale non disponibile (h5io)")
        if side!='REST':
            v=read(d/'features.json')
            p=v['params'];f=v['metrics'].get('TEP_natural_frequency_hz')
            score=p.get('TEP_natural_frequency_score',v['metrics'].get('TEP_natural_frequency_power_db'))
            if score is not None and score<=0:
                items.add("Frequenza naturale non stimabile. Il punteggio ERSP positivo massimo è zero e la frequenza riportata è il primo valore della griglia.")
            elif f is not None and f in (p.get('tep_nf_fmin'),p.get('tep_nf_fmax')):
                items.add(f"Frequenza naturale al limite della banda ({f:g} Hz)")
        warnings.append(sorted(items))
    changed=[s for s,q in signals.items() if not q['identical_array'] or q['fields_changed']]
    return dict(side=side,paths=[d.name for d in ds],seconds=[q['seconds'] for q in stats],env=a['env'],runner=a['runner'],
        defaults=defaults,effective=effective,policy=extras,signals=signals,bad=bad,highpass=[p["l_freq"] for p in pars],
        windows=[p.get('rest_auto_bad_windows',[]) for p in pars],
        trials=[p.get('bad_trials',[]) for p in pars],ica=ica,first_change=changed[0] if changed else None,
        counts=[len(c) for c in native],missing=[[k for k,v in c.items() if v is None] for c in native],
        native=rows,diagnostic=diagnostic,sweep=sweep,warnings=warnings)

def fingerprint(files):
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()

def analyze(run):
    run=Path(run).resolve()
    m=read(run/'manifest.json')
    if m.get('site'):sys.path.insert(0,m['site'])
    for n in ('base','candidate'):
        if inventory(run/n)!=m[n]['files']:raise ValueError('Snapshot mismatch: '+n)
    for name,q in m['files'].items():
        if sha(q['path'])!=q['sha256']:raise ValueError('Original input changed')
    report={'timestamp':m['created'],'subject':m['subject'],'ref':m['ref'],'commit':m['commit'],'mode':m['mode'],'head':m['head'],
            'inputs':fingerprint({k:v['sha256'] for k,v in m['files'].items()}),
            'base':fingerprint(m['base']['files']),'candidate':fingerprint(m['candidate']['files']),
            'code_diff':diff(m['base']['files'],m['candidate']['files']),'checks':{}}
    for side in SIDES:
        s=report['checks'][side]=compare_side(run,side)
        s['review']=[]
        if s['first_change']=='raw':s['review'].append("Segnale o metadati differenti al caricamento")
        if s['defaults']:s['review'].append("Parametri predefiniti cambiati")
        if s['first_change']:s['review'].append("Scarti nel segnale o nella selezione")
        if s['ica'][0]!=s['ica'][1]:s['review'].append("Cambiamento ICA")
        for group in ('native','diagnostic','sweep'):
            v=collections.Counter(q['change'] for q in s[group])
            for status in ('aggiunta','rimossa','variazione','ora assente','ora disponibile','confronto non stimabile'):
                if v[status]:s['review'].append(f"{group} · {status} ({v[status]})")
        for i,j in enumerate(s['warnings']):
            if j:s['review'].append(('Base' if i==0 else 'Candidata')+' · '+', '.join(j))
    report['status']='DA RIVEDERE' if any(s['review'] for s in report['checks'].values()) else 'STABILE'
    return report
