"""Freeze a paired release vs candidate evaluation, without touching Git or raw files."""
import argparse, sys, os, re, json, shutil, subprocess, hashlib, datetime
from pathlib import Path

def sha(path):
    with open(path,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def save(p, data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def read(p):
    return json.loads(Path(p).read_bytes())
def git(repo, *args):
    exe=shutil.which("git")
    if not exe and os.name=='nt' and os.environ.get('LOCALAPPDATA'):
        versions=sorted((Path(os.environ['LOCALAPPDATA'])/'GitHubDesktop').glob('app-*/resources/app/git/cmd/git.exe'),key=lambda f:f.stat().st_mtime)
        if versions:exe=str(versions[-1])
    if not exe:raise RuntimeError('Install Git or add git to PATH')
    return subprocess.check_output([exe,"--no-optional-locks",*args],cwd=repo)
def inventory(d):
    return {f.relative_to(d).as_posix():sha(f) for f in sorted(d.rglob('*')) if f.is_file() and '__pycache__' not in f.parts}
def snapshot(repo, dest, revision=None, mode='working'):
    dest.mkdir()
    def fromgit(ref):
        return git(repo,"ls-tree","-r","--name-only",ref,"scripts/").decode().splitlines()
    def relevant(n):
        return re.fullmatch(r"scripts/(?:(?:rest|tep|common|rest61|modules)/)?([^/]+\.py|[^/]*_(?:TEP|REST)_[^/]*\.ipynb|outputFile\.csv|TMSpathPipeline_versions\.txt|requirements\.txt|rest61_protocol\.json)",n)
    def output(n):
        p=dest/Path(n).relative_to('scripts')
        if not p.resolve().is_relative_to(dest.resolve()):raise ValueError(n)
        p.parent.mkdir(parents=True,exist_ok=True)
        return p
    if revision:
        for path in fromgit(revision):
            if relevant(path): output(path).write_bytes(git(repo,'show',revision+':'+path))
    elif mode=='staged':
        for path in git(repo,'ls-files','--cached','scripts/').decode().splitlines():
            if relevant(path): output(path).write_bytes(git(repo,'show',':'+path))
    else:
        for sub in ('','rest','tep','common','rest61','modules'):
            folder=repo/'scripts'/sub
            if not folder.is_dir():continue
            for f in folder.iterdir():
                name=f.relative_to(repo).as_posix()
                if relevant(name) and f.is_file():
                    if not f.resolve().is_relative_to((repo/'scripts').resolve()):raise ValueError(name)
                    shutil.copyfile(f,output(name))
    # Support the historical flat layout and the packaged notebooks.
    for package, module in (('rest','tmspath_utils_rest.py'), ('tep','tmspath_utils.py'), ('common','tmspath_utils_adj.py'), ('common','tmspath_pcist.py')):
        flat, packaged = dest/module, dest/package/module
        if flat.is_file() and packaged.is_file():
            raise RuntimeError(f"Duplicate pipeline module: {module}")
        if packaged.is_file() and not (packaged.parent/'__init__.py').is_file():
            raise RuntimeError(f"Missing package initializer: {package}")
        if module=='tmspath_pcist.py' and not any(dest.rglob("rest61_protocol.json")):
            continue
        if not (flat.is_file() or packaged.is_file()):
            raise RuntimeError(f"Missing pipeline module: {module}")
    found={}
    for mod in ['TEP','REST']:
        nbs=list(dest.glob('*_'+mod+'_*.ipynb'))
        if len(nbs)!=1: raise RuntimeError(f'Expected one {mod} notebook in {dest}. Found {len(nbs)}')
        found[mod]=nbs[0].name
    return {'files':inventory(dest),'notebooks':found}

def reference_inputs(cfg):
    """Fingerprint exactly the six original files for the currently configured subject."""
    src=Path(cfg['data']).resolve(strict=True)
    sub=cfg['subject']
    if not re.fullmatch('[a-zA-Z0-9_-]+',sub):raise ValueError("Invalid reference ID")
    files={}
    for side in ['REST','SX','DX']:
        for ext in ('.asc','.EDF'):
            n=sub+('REST' if side=='REST' else 'EMISFERO'+side)+ext
            path=(src/('REST' if side=='REST' else '')/n).resolve(strict=True)
            if not path.is_relative_to(src): raise ValueError('Input outside subject directory')
            files[n]={'sha256':sha(path),'bytes':path.stat().st_size,'path':str(path),'side':side}
    return files

def prepare(config, run, mode='working', reference=None, init=False):
    cfg=read(config)
    if cfg.get('seed',42)!=42:raise ValueError('The reference protocol is fixed at seed 42')
    repo=Path(cfg['repo']).resolve(strict=True)
    # The Python API can pair two local layouts with the same uncommitted changes.
    # A frozen working copy is never written to the Git object database.
    frozen = reference.resolve(strict=True) if isinstance(reference, Path) else None
    if frozen:
        pinned = read(frozen/'manifest.json')
        ref = pinned['parent']
    else:
        ref = reference or cfg['reference']
    if ref=='auto':
        branch='HEAD^' if mode=='head' else 'HEAD'
        ref=git(repo,'describe','--abbrev=0','--tags','--match','v[0-9]*',branch).decode().strip()
    commit=git(repo,'rev-parse','--verify','--end-of-options',ref+'^{commit}').decode().strip()
    run=Path(run).resolve()
    src=Path(cfg['data']).resolve(strict=True)
    if mode=='staged' and git(repo,'ls-files','--unmerged'):raise RuntimeError('Unmerged index')
    if run.is_relative_to(repo) or run.is_relative_to(src):raise ValueError("Use a private working folder outside the repo and input folder")
    sub=cfg['subject']
    files=reference_inputs(cfg)
    pin=Path(config).resolve().with_suffix('.inputs.json')
    values={n:j['sha256'] for n,j in files.items()}
    if not pin.exists() and init:
        with pin.open('x',encoding='utf-8') as f:json.dump(values,f,indent=2)
    if not pin.exists() or values!=read(pin): raise ValueError('Missing reference or raw input changed. Check reference and input selection.')
    run.mkdir(parents=True,exist_ok=False)
    m={'created':datetime.datetime.now().astimezone().isoformat(),'ref':ref,'commit':commit,'mode':mode,
       'head':git(repo,'rev-parse','HEAD').decode().strip(),'subject':sub,'seed':int(cfg.get('seed',42)),
       'site':cfg.get('scientific_site',''),'files':files}
    if frozen:
        m['base'] = snapshot(frozen, run/'base', mode='working')
        if m['base'] != pinned['snapshot'] or commit != pinned['parent']:
            raise ValueError('Frozen source snapshot changed')
        m['ref'] = f"Copia locale precedente ({frozen.name}) su commit"
    else:
        m['base']=snapshot(repo,run/'base',commit)
    m['candidate']=snapshot(repo,run/'candidate',revision=m['head'] if mode=='head' else None,mode=mode)
    save(run/'manifest.json',m)
    print(f"Reference {m['ref']} ({commit[:10]}), candidate {mode}, {len(files)} inputs locked.")
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--mode',choices=['staged','working','head'],default='working')
    p.add_argument('--reference')
    p.add_argument('--init',action='store_true')
    prepare(**vars(p.parse_args()))
