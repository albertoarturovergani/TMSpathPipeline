"""Write a self-contained, private report. No patient data are sent to any service."""
import csv, json, html
from pathlib import Path
from compare import SIDES,PHASES,ABS,REL
from prepare import save

LABELS={'REST':'REST','SX':'Left TEP','DX':'Right TEP'}
NAMES={'raw':'Loading','clean':'Cleaning and detrending','ica':'After ICA','final':'Final signal'}
def fmt(a):
    if a is None:return '—'
    if isinstance(a,float):return f'{a:.6g}'
    if isinstance(a,bool):return 'yes' if a else 'no'
    if isinstance(a,list):return ', '.join(map(fmt,a)) or 'none'
    return str(a)
def esc(a):return html.escape(fmt(a))
def table(keys,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(v)}</th>' for v in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def detail(title,body,show=False):
    return ('<details open>' if show else '<details>')+'<summary>'+esc(title)+'</summary>'+body+'</details>'
def listing(rows):
    return table(['Measure','Reference','Candidate','Δ','Result'],[[r[x] for x in ('key','base','candidate','delta','change')] for r in rows])
def csvfile(dest,rows):
    if not rows:return
    with dest.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),delimiter=';')
        w.writeheader()
        for row in rows:
            w.writerow({k:(str(v).replace('.',',') if isinstance(v,float) else v) for k,v in row.items()})
CSS="""
body{font:16px/1.53 system-ui,sans-serif;color:#19354b;background:#f3f6f7;margin:0}
main{max-width:1120px;margin:auto;padding:36px 5% 70px}
h1,h2,h3,p{margin:0 0 .62em}h1{line-height:1.13;font-size:2.1rem}
h2{font-size:1.55rem}h3{font-size:1.02rem;margin-top:1.1em}
section{padding:24px 28px;background:white;border-top:4px solid #197970;margin:1.45em 0}
header{margin-bottom:1.8rem}small,footer{color:#46657a}
b{color:#166c64}.scroll{overflow-x:auto;margin-bottom:12px}
table{width:100%;border-collapse:collapse;font-size:.94rem}th{background:#19354b;color:white;font-weight:600}
td,th{padding:7px 11px;text-align:right;overflow-wrap:anywhere;vertical-align:top}
td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#eff5f5}
summary{cursor:pointer;color:#115e7a;font-weight:650;padding:.6em 0}details{border-top:1px solid #d5e0e5}
aside{padding:14px 18px;background:#fff2db;color:#74470d;margin-bottom:16px}
@media print{body{background:white}main{padding:0}section{break-before:page}tr{break-inside:avoid}summary{display:none}details>*{display:block!important}}
"""
def render(report,dest):
    dest=Path(dest)
    save(dest/'risultati.json',report)
    checks=report['checks']
    p=['<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TMSpath version comparison</title><style>'+CSS+'</style><main>']
    p.append(f'<header><small>CHECKCROSSVERSIONS &nbsp; / &nbsp; {esc(report["timestamp"][:16].replace("T"," "))} &nbsp; / &nbsp; {esc(report["subject"])}</small><h1>TMSpath version comparison</h1>')
    mode={'head':'local commit','working':'working tree','staged':'staged files'}[report['mode']]
    p.append(f'<p>Reference <b>{esc(report["ref"])}</b> ({report["commit"][:10]}) · {mode} ({report["candidate"][:12]}).</p>')
    same=all(j['signals']['raw']['identical_array'] for j in checks.values())
    p.append('<aside><strong>'+esc(report['status'])+'</strong> · '+('Loaded samples match in all pairs.' if same else 'Loaded signals differ. Check the input stage before interpreting the results.')+' Review any differences. A single recording tests technical reproducibility only.</aside></header>')
    summary=[]
    measures=[]; phases=[]; params=[]
    for side in SIDES:
        j=checks[side];name=LABELS[side];q=j['signals']['final']
        if side=='REST':
            n=[len(v) for v in j['windows']]
            availability=' / '.join(map(str,n))+' rejected'
        else:
            availability=f'{q["base_shape"][0]} / {q["candidate_shape"][0]} retained'
        summary.append([name,NAMES.get(j['first_change'],'None'),availability,q.get('epochs_equal',fmt(q.get('seconds'))+' s' if 'seconds' in q else '—'),q.get('rmse_uv'),q.get('corr')])
    p.append(table(['Pipeline','First difference','Windows or epochs¹','Shared','Final RMSE (µV)','Final r'],summary))
    p.append('<p><small>¹ Reference / candidate. Counts show rejected REST windows or retained TEP epochs. Differences are calculated as candidate minus reference.</small></p>')
    for side,j in checks.items():
        name=LABELS[side]
        p.append('<section><h2>'+esc(name)+'</h2>')
        a,b=j['ica']
        p.append(table(['Check','Reference','Candidate'],[
            ['High-pass cutoff (Hz)',*[v for v in j['highpass']]],
            ['Bad channels',*j['bad']],['Total ICA components',a['total'],b['total']],['Excluded ICA components',a['excluded'],b['excluded']],
            ['Retained ICA components',a['kept'],b['kept']],['Summary measures',*j['counts']],['Missing values',*[len(v) for v in j['missing']]]]))
        if side=='REST':
            p.append('<p>Automated processing retains Brain and Other components. Individual manual decisions are outside the scope of this comparison.</p>')
        else:
            p.append('<p>Automated processing selects Brain components and applies the eigenvalue criterion. The comparison enables PCIst and natural frequency on both sides. FOOOF is off.</p>')
        rows=[]
        for k,q in j['signals'].items():
            channels=q['n_common_channels']
            rows.append([NAMES[k],channels,q.get('epochs_equal',q.get('seconds')),q.get('rmse_uv'),q.get('maxabs_uv'),q.get('corr'),'yes' if q['identical_array'] else 'no'])
            phases.append(dict(pipeline=side,stage=k,identical=q['identical_array'],n_channels=channels,n_epochs=q.get('epochs_equal'),seconds=q.get('seconds'),rmse_uv=q.get('rmse_uv'),maxabs_uv=q.get('maxabs_uv'),r=q.get('corr')))
        p.append(table(['Stage','Channels','Seconds' if side=='REST' else 'Epochs','RMSE (µV)','Max |Δ| (µV)','r','Identical array'],rows))
        if side!='REST':
            q=j['signals']['final']
            if 'base_only_events' in q:
                p.append(f'<p>The reference alone retains {len(q["base_only_events"])} events. The candidate alone retains {len(q["candidate_only_events"])} events. The comparison uses shared events.</p>')
        p.append(detail('Final signal differences by channel (µV)',table(['Electrode','RMSE'],sorted(j['signals']['final'].get('per_channel_rmse_uv',{}).items(),key=lambda z:-z[1]))))
        for kind,title in [('defaults','Changes to notebook settings'),('effective','Differences after automation overrides')]:
            data=j[kind]
            params.extend(dict(pipeline=side,group=kind,parameter=k,base=v[0],candidate=v[1]) for k,v in data.items())
            p.append(detail(title,table(['Parameter','Reference','Candidate'],[[k,*v] for k,v in data.items()]) if data else '<p>No changes.</p>',kind=='effective'))
        p.append(detail('Fixed test settings',table(['Parameter','Value'],j['policy'].items())))
        for group,title in [('diagnostic','Legacy REST method applied to both signals'),('native','Results from each pipeline'),('sweep','PCIst by baseline interval')]:
            data=j[group]
            if not data:continue
            if group=='diagnostic':
                p.append('<p>The REST check uses 12 channel averages and two PCIst estimates based on TEP triggers. In this table, SX and DX indicate left and right triggers. The lateralized PCIst in report61 uses paired electrodes.</p>')
            if group=='native' and side=='REST':
                p.append('<p>A key present in only one summary indicates a difference in definition or availability. A dash indicates missing or incomparable data. The report61 values are listed separately from legacy measures.</p>')
            measures.extend(dict(pipeline=side,group=group,**v) for v in data)
            p.append(detail(title,listing(data),group!='native' or side!='REST'))
        for i,items in enumerate(j['warnings']):
            if items:p.append('<p><small>'+('Reference · ' if i==0 else 'Candidate · ')+esc(' · '.join(items))+'</small></p>')
        p.append('</section>')
    p.append('<section><h2>Interpretation and provenance</h2><p>The comparison uses SHA-256 for full arrays and computes numerical metrics on shared valid samples and channels after cleaning. TEP events are matched by original event ID. The REST comparison excludes intervals marked bad in either version. RMSE is the root mean square error. Correlation r uses samples centred within each channel. Each pipeline retains its own exclusions for its results.</p>')
    p.append(f'<p>Feature comparisons use an absolute tolerance of {ABS:g} and a relative tolerance of {REL:g}. Both versions run in the same Python environment.</p>')
    p.append(detail('Files with different content',table(['File','Reference','Candidate'],[[k,*[h[:12] if h else None for h in values]] for k,values in report['code_diff'].items()])))
    p.append(detail('Installed versions',table(['Package','Version'],checks['REST']['env'].items())))
    p.append('</section><footer>Local use only · History and review notes stay in the private audit folder.</footer></main></html>')
    (dest/'confronto.html').write_text('\n'.join(p),encoding='utf-8')
    csvfile(dest/'misure.csv',measures)
    csvfile(dest/'segnali.csv',phases)
    csvfile(dest/'parametri.csv',params)
