"""Manual paired comparison. Never stages, commits, pushes or installs hooks."""
from pathlib import Path
import argparse, csv, datetime, json, os, shutil, subprocess, sys, tempfile, traceback, uuid
from concurrent.futures import ThreadPoolExecutor
from prepare import prepare, read, save, sha, snapshot, reference_inputs, git
from compare import analyze, getjobs, SIDES, fingerprint
from report import render
from public_log import append_comparison
HERE=Path(__file__).resolve().parent

def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def archive_root(config):
    cfg=read(config)
    root=Path(cfg.get('archive',Path(config).resolve().parent/'storico')).expanduser().resolve()
    for path in (cfg['data'],cfg['repo']):
        if root.is_relative_to(Path(path).resolve()):raise ValueError("Keep the audit outside the project and source folders")
    root.mkdir(exist_ok=True,parents=True)
    return root

def ledger(folder,record):
    entry={'time':stamp(),**record}
    with (folder/'registro.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+'\n')
    print(entry['event'],entry['run'],entry.get('reason',''),flush=True)

def capture(run,out):
    """Keep provenance, source snapshots, per-stage summaries and logs. No raw signals."""
    m=read(run/'manifest.json')
    shutil.copyfile(run/'manifest.json',out/'manifest.json')
    for n in ('base','candidate'):shutil.copytree(run/n,out/n)
    tools=out/'tool'
    tools.mkdir()
    for p in HERE.glob('*.py'):
        q=run/p.name if (run/p.name).is_file() else p
        shutil.copyfile(q,tools/p.name)
    for side in SIDES:
        for folder in getjobs(run,side):
            for filename,digest in read(folder/'status.json')['runner'].items():
                if sha(tools/filename)!=digest:raise ValueError('Adapter changed since execution')
            target=out/'dettagli'/folder.name
            target.mkdir(parents=True)
            for path in folder.glob('*.json'):shutil.copyfile(path,target/path.name)
            shutil.copyfile(folder/'job.log',target/'job.log')
            for path in (folder/'w').rglob('*_PCIst_baseline_sweep.csv'):shutil.copyfile(path,target/path.name)
    if m['mode']=='working':
        print('The comparison includes unstaged changes.')

def finish(run,out):
    report=analyze(run)
    capture(run,out)
    render(report,out)
    files={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    save(out/'sha256.json',files)
    ledger(out.parent,dict(event=report['status'],run=out.name,reference=report['ref'],base=report['commit'],
        head=report['head'],mode=report['mode'],candidate=report['candidate'],inputs=report['inputs'],
        summary={k:v['review'] for k,v in report['checks'].items()},sha256=sha(out/'sha256.json')))
    print(report['status'],out/'confronto.html',flush=True)
    return report

def resolve_record(root,name):
    if not name or Path(name).name!=name:raise ValueError('Invalid run ID')
    out=(root/name).resolve(strict=True)
    if out.parent!=root or not out.is_dir():raise ValueError("Run must belong to this archive")
    with (root/'registro.jsonl').open(encoding='utf-8') as f:
        rows=[item for line in f if line.strip() for item in [json.loads(line)]
              if item.get('run')==name and item['event'] in ('STABLE','REVIEW REQUIRED','STABILE','DA RIVEDERE')]
    if len(rows)!=1 or rows[0]['sha256']!=sha(out/'sha256.json'):
        raise RuntimeError("The checksum manifest does not match the audit log.")
    checks=read(out/'sha256.json')
    for n,h in checks.items():
        p=(out/n).resolve(strict=True)
        if not p.is_relative_to(out) or sha(p)!=h:raise RuntimeError('Archive changed: '+n)
    return out

def annotate(config,name,kind,reason,scope):
    if not reason.strip():raise ValueError('Specify a reason')
    root=archive_root(config)
    out=resolve_record(root,name)
    row={'run':out.name,'event':kind,'scope':scope,'reason':reason.strip(),'sha256':sha(out/'sha256.json')}
    ledger(root,row)
    with (out/'note.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'time':stamp(),**row},ensure_ascii=False)+'\n')

def verify(config,name,mode):
    root=archive_root(config)
    out=resolve_record(root,name)
    m=read(out/'manifest.json')
    cfg=read(config)
    repo=Path(cfg['repo']).resolve()
    if mode=='staged' and git(repo,'ls-files','--unmerged'):
        raise RuntimeError("Unresolved conflicts in the Git index")
    with tempfile.TemporaryDirectory(dir=root,prefix='verify-') as tmp:
        target=snapshot(repo,Path(tmp)/'scripts',revision='HEAD' if mode=='head' else None,mode=mode)
    a=m['candidate']['files'];b=target['files']
    delta=[k for k in sorted(a.keys()|b.keys()) if a.get(k)!=b.get(k)]
    raw={n:x['sha256'] for n,x in m['files'].items()}
    inputs=reference_inputs(cfg)
    ok=(not delta and cfg['subject']==m['subject'] and cfg.get('seed',42)==m['seed']
        and read(Path(config).with_suffix('.inputs.json'))==raw and inputs==m['files'])
    ledger(root,dict(event='VERIFY',run=name,mode=mode,matched=ok,changed=delta,candidate=fingerprint(b)))
    if not ok:raise RuntimeError('Run the comparison again. Code or data changed. '+', '.join(delta))
    print("The code and data match the archived run. Check the review of any differences.")

def checkcrossversions(config, mode='working', reference=None, jobs=3, init=False, keep=False, *, scratch_root=None):
    """Compare release and candidate using six isolated jobs. Return a JSON-serializable dict."""
    config=Path(config).resolve(strict=True)
    if mode not in ('staged','head','working') or not 1<=jobs<=6:raise ValueError('Invalid mode or concurrency')
    root=archive_root(config)
    key=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    out=root/key
    out.mkdir()
    ledger(root,dict(event='START',run=key,mode=mode))
    # This directory is allocated exclusively for this call and never points to input data.
    # Keep the archive on its original drive even when using a private local SSD for scratch files.
    scratch_parent = root if scratch_root is None else Path(scratch_root).resolve(strict=True)
    scratch=Path(tempfile.mkdtemp(prefix='cxv-',dir=scratch_parent)).resolve()
    run=scratch/'r'
    try:
        prepare(config,run,mode,reference,init)
        for f in HERE.glob('*.py'):shutil.copyfile(f,run/f.name)
        def unit(task):
            side,v=task
            cmd=[sys.executable,'-B','-X','utf8',str(run/'worker.py'),'--run',str(run),'--side',side,'--version',v]
            return task,subprocess.run(cmd,cwd=run,env=dict(os.environ,PYTHONHASHSEED='42')).returncode
        work=[(s,v) for s in SIDES for v in ('base','candidate')]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            failures=[task for task,code in pool.map(unit,work) if code]
        if failures:raise RuntimeError('Incomplete pipelines: '+repr(failures))
        report=finish(run,out)
    except BaseException as ex:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        ledger(root,dict(event='ERROR',run=key,reason=str(ex),work=str(run)))
        print('Local diagnostics in',run,file=sys.stderr)
        raise
    try:
        if append_comparison(read(config)['repo'], report):
            print("Added the local comparison to unitTest/README.md.")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # The private archive is complete. A log failure should not mark the run as failed.
        print(f"Could not update the log ({exc}). Retry with --log-only {key}.", file=sys.stderr)
    if not keep:
        if scratch.parent!=scratch_parent or not scratch.name.startswith('cxv-'):raise ValueError('Unexpected temporary directory')
        shutil.rmtree(scratch)
    else:print('Intermediate files in',run)
    return report

def main():
    parser=argparse.ArgumentParser(description='Run a manual TEP and REST comparison without changing Git history.')
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--mode',choices=['working','staged','head'],default='working')
    parser.add_argument('--reference',help='Local Git tag or commit to use as reference')
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=3)
    parser.add_argument('--init',action='store_true',help='Record input checksums for the first run only')
    parser.add_argument('--keep',action='store_true',help='Keep the signals and intermediate files from this run')
    g=parser.add_mutually_exclusive_group()
    g.add_argument('--verify',metavar='ID',help='Check the files against an archived run')
    g.add_argument('--log-only',metavar='ID',help='Add an archived comparison to unitTest without reprocessing the data')
    g.add_argument('--note',metavar='ID')
    parser.add_argument('--scope',default='general')
    # Accept legacy command lines while showing only English options in the help.
    aliases = {'previsto':'expected', 'inatteso':'unexpected', 'da-rivedere':'review'}
    parser.add_argument('--kind', type=lambda v: aliases.get(v, v),
                        choices=['expected','unexpected','review'], default='review')
    parser.add_argument('--reason')
    a=parser.parse_args()
    if a.note:
        if not a.reason:parser.error('Specify --reason')
        annotate(a.config,a.note,a.kind,a.reason,a.scope)
    elif a.log_only:
        out=resolve_record(archive_root(a.config),a.log_only)
        added=append_comparison(read(a.config)['repo'],read(out/'risultati.json'))
        print("Added the comparison to unitTest/README.md." if added else "Comparison already logged.")
    elif a.verify:verify(a.config,a.verify,a.mode)
    else:checkcrossversions(a.config,a.mode,a.reference,a.jobs,a.init,a.keep)
if __name__=='__main__':main()
