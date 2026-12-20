"""Run one notebook in a new directory, without modifying original data or source code."""
import os, sys, json, shutil, time, argparse, contextlib, traceback, random, re
from types import SimpleNamespace
from pathlib import Path
from prepare import sha, read, save, inventory
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
os.environ.update(QT_QPA_PLATFORM='offscreen',MPLBACKEND='Agg',MNE_BROWSER_BACKEND='matplotlib',PYTHONIOENCODING='utf8')
sys.dont_write_bytecode=True

def clean(x):
    import numpy as np
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist()) if x.size<100000 else {'shape':list(x.shape),'dtype':str(x.dtype)}
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,(int,str,float,bool)) or x is None:return x
    return str(x)
def execute(run,version,side):
    run=run.resolve()
    manifest=read(run/'manifest.json')
    sub=manifest['subject']
    kind="REST" if side=="REST" else "TEP"
    prefix=version[0]+side[0]
    idx=1
    while (run/(prefix+str(idx))).exists():idx+=1
    job=run/(prefix+str(idx))
    job.mkdir()
    print(job,flush=True)
    t0=time.monotonic()
    work=job/'w'
    data=work/'data'
    directory=data/sub
    directory.mkdir(parents=True)
    state=dict(side=side,version=version,status="running",phases=[],copies={},manifest_hash=sha(run/"manifest.json"))
    def status(msg):
        state.update(last=msg,seconds=round(time.monotonic()-t0,2))
        save(job/'status.json',state)
        print(f"{prefix} {state['seconds']}s {msg}",file=sys.__stdout__,flush=True)
    def config(defaults,overrides):
        save(job/'config.json',clean(dict(defaults=defaults,overrides=overrides)))
    def phase(label,signal=None,params=None,metrics=None):
        import numpy as np
        if not re.fullmatch('[a-z0-9_]+',label) or label in state['phases']:raise ValueError(label)
        record={'label':label,'params':clean(params),'metrics':clean(metrics)}
        if signal is not None:
            x=getattr(signal,'_data',None)
            if x is None:x=signal.get_data()
            if x.ndim not in (2,3) or not x.size:raise ValueError(f"{label} empty signal")
            x=np.asarray(x)
            def chunks(x):return (x[i:i+1] for i in range(len(x)))
            ssq=0.;peak=0.
            for c in chunks(x):
                if not np.isfinite(c).all():raise ValueError(f"{label} non-finite signal")
                ssq+=float(np.sum(c*c,dtype=np.float64))
                peak=max(peak,float(np.max(np.abs(c))))
            path=job/(label+'.npy')
            np.save(path,x,allow_pickle=False)
            ann=getattr(signal,'annotations',None)
            info=dict(shape=x.shape,sfreq=float(signal.info['sfreq']),channels=signal.ch_names,bad=list(signal.info['bads']),
                      start=float(signal.times[0]),end=float(signal.times[-1]),rms_uV=float(np.sqrt(ssq/x.size)*1e6),peak_uV=peak*1e6,
                      events=getattr(signal,'events',None),selection=getattr(signal,'selection',None),sha256=sha(path))
            if x.ndim==2 and hasattr(signal,'first_time'):info['origin']=float(signal.first_time)
            if ann is not None:info.update(annotations=list(zip(ann.onset,ann.duration,ann.description)))
            record['signal']=clean(info)
        save(job/(label+'.json'),record)
        state['phases'].append(label)
        status(label)
    try:
        with (job/'job.log').open('w',encoding='utf-8',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            status("preparing")
            for n,j in manifest['files'].items():
                if kind=="TEP" and j['side']!=side:continue
                if Path(n).name!=n or Path(j['path']).name!=n:raise ValueError('Unsafe input filename')
                target=directory/n
                shutil.copyfile(j['path'],target)
                if sha(target)!=j['sha256']:raise ValueError(f"Different input {n}")
                state['copies'][n]=j['sha256']
            scripts=work/'scripts'
            shutil.copytree(run/version,scripts)
            if inventory(scripts)!=manifest[version]['files']:raise ValueError('Snapshot altered')
            notebook=scripts/manifest[version]['notebooks'][kind]
            os.chdir(work)
            if manifest.get('site'):sys.path.insert(0,manifest['site'])
            sys.path.insert(0,str(scripts))
            os.environ.update(MPLCONFIGDIR=str(job/'mpl'),NUMBA_CACHE_DIR=str(job/'numba'))
            import numpy as np, matplotlib
            from importlib.metadata import version as get_version
            state['env']={'Python':sys.version.split()[0],**{k:get_version(k) for k in ('numpy','scipy','mne','mne-connectivity','mne-icalabel','fooof','PCIst','scikit-learn','antropy','numba','matplotlib','pandas')}}
            random.seed(manifest['seed']);np.random.seed(manifest['seed'])
            matplotlib.use("Agg",force=True)
            from matplotlib import pyplot as plt
            plt.ioff()
            def safe_use(backend,*a,**kw):
                if str(backend).lower() not in ('agg','qt5agg','qtagg','tkagg'):raise ValueError('Unsupported backend '+str(backend))
            matplotlib.use=safe_use
            from importlib import import_module
            adapter=import_module(kind.lower()+'_adapter')
            state['runner']={p.name:sha(p) for p in (Path(__file__),Path(adapter.__file__))}
            status('starting')
            adapter.run(SimpleNamespace(subject=sub,side=side,version=version,scripts=scripts,notebook=notebook,
                                      work=work,data=data,subject_dir=directory,phase=phase,config=config))
            if not all(x in state['phases'] for x in ('raw','clean','ica','final','features')):raise ValueError('Missing phase')
            if not (job/'config.json').is_file():raise ValueError('Missing configuration')
            for n,h in state['copies'].items():
                if sha(directory/n)!=h:raise RuntimeError('Input copy changed')
            state['status']='done'
            status("done")
    except BaseException as ex:
        state.update(status='failed',error=type(ex).__name__+': '+str(ex))
        (job/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        status(state['error'])
        raise
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--version',choices=['base','candidate'],required=True)
    p.add_argument('--side',choices=['REST','SX','DX'],required=True)
    execute(**vars(p.parse_args()))
