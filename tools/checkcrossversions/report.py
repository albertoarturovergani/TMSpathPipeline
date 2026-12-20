"""Write a self-contained, private report. No patient data are sent to any service."""
import csv, json, html
from pathlib import Path
from compare import SIDES,PHASES,ABS,REL
from prepare import save

LABELS={'REST':'REST','SX':'TEP sinistro','DX':'TEP destro'}
NAMES={'raw':'Caricamento','clean':'Pulizia e detrending','ica':'Dopo ICA','final':'Segnale finale'}
def fmt(a):
    if a is None:return '—'
    if isinstance(a,float):return f'{a:.6g}'.replace('.',',')
    if isinstance(a,bool):return 'sì' if a else 'no'
    if isinstance(a,list):return ', '.join(map(fmt,a)) or 'nessuno'
    return str(a)
def esc(a):return html.escape(fmt(a))
def table(keys,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(v)}</th>' for v in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def detail(title,body,show=False):
    return ('<details open>' if show else '<details>')+'<summary>'+esc(title)+'</summary>'+body+'</details>'
def listing(rows):
    return table(['Misura','Riferimento','Candidata','Δ','Esito'],[[r[x] for x in ('key','base','candidate','delta','change')] for r in rows])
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
    p=['<!DOCTYPE html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Confronto tra versioni TMSpath</title><style>'+CSS+'</style><main>']
    p.append(f'<header><small>CHECKCROSSVERSIONS &nbsp; / &nbsp; {esc(report["timestamp"][:16].replace("T"," "))} &nbsp; / &nbsp; {esc(report["subject"])}</small><h1>Confronto tra versioni TMSpath</h1>')
    mode={'head':'commit locale','working':'copia di lavoro','staged':'file selezionati per il commit'}[report['mode']]
    p.append(f'<p>Riferimento <b>{esc(report["ref"])}</b> ({report["commit"][:10]}) · {mode} ({report["candidate"][:12]}).</p>')
    same=all(j['signals']['raw']['identical_array'] for j in checks.values())
    p.append('<aside><strong>'+esc(report['status'])+'</strong> · '+('I campioni caricati coincidono in tutte le coppie.' if same else 'I segnali caricati differiscono. Verificare il caricamento prima di interpretare i risultati.')+' Le variazioni richiedono una valutazione sul loro significato. Un singolo soggetto permette di verificare la riproducibilità tecnica.</aside></header>')
    summary=[]
    measures=[]; phases=[]; params=[]
    for side in SIDES:
        j=checks[side];name=LABELS[side];q=j['signals']['final']
        if side=='REST':
            n=[len(v) for v in j['windows']]
            availability=' / '.join(map(str,n))+' scartate'
        else:
            availability=f'{q["base_shape"][0]} / {q["candidate_shape"][0]} tenute'
        summary.append([name,NAMES.get(j['first_change'],'Nessuno'),availability,q.get('epochs_equal',fmt(q.get('seconds'))+' s' if 'seconds' in q else '—'),q.get('rmse_uv'),q.get('corr')])
    p.append(table(['Pipeline','Primo scarto','Finestre o epoche¹','In comune','RMSE finale (µV)','r finale'],summary))
    p.append('<p><small>¹ Riferimento / candidata. Sul REST si contano le finestre scartate. Sul TEP si contano le epoche conservate. Le differenze numeriche usano candidata meno riferimento.</small></p>')
    for side,j in checks.items():
        name=LABELS[side]
        p.append('<section><h2>'+esc(name)+'</h2>')
        a,b=j['ica']
        p.append(table(['Controllo','Riferimento','Candidata'],[
            ['Passa-alto (Hz)',*[v for v in j['highpass']]],
            ['Canali bad',*j['bad']],['Componenti ICA totali',a['total'],b['total']],['Componenti ICA escluse',a['excluded'],b['excluded']],
            ['Componenti ICA mantenute',a['kept'],b['kept']],['Misure nel riepilogo',*j['counts']],['Valori mancanti',*[len(v) for v in j['missing']]]]))
        if side=='REST':
            p.append('<p>La procedura automatica conserva Brain e Other. Il confronto non riproduce le scelte manuali di revisione del singolo soggetto.</p>')
        else:
            p.append('<p>La procedura automatica seleziona Brain e applica il criterio sugli autovalori. Per il confronto sono attivi PCIst e frequenza naturale su entrambi i lati. FOOOF è disattivato.</p>')
        rows=[]
        for k,q in j['signals'].items():
            channels=q['n_common_channels']
            rows.append([NAMES[k],channels,q.get('epochs_equal',q.get('seconds')),q.get('rmse_uv'),q.get('maxabs_uv'),q.get('corr'),'sì' if q['identical_array'] else 'no'])
            phases.append(dict(pipeline=side,stage=k,identical=q['identical_array'],n_channels=channels,n_epochs=q.get('epochs_equal'),seconds=q.get('seconds'),rmse_uv=q.get('rmse_uv'),maxabs_uv=q.get('maxabs_uv'),r=q.get('corr')))
        p.append(table(['Fase','Canali','Secondi' if side=='REST' else 'Epoche','RMSE (µV)','Max |Δ| (µV)','r','Array identico'],rows))
        if side!='REST':
            q=j['signals']['final']
            if 'base_only_events' in q:
                p.append(f'<p>Solo nel riferimento restano {len(q["base_only_events"])} eventi. Solo nella candidata ne restano {len(q["candidate_only_events"])}. Il confronto usa gli eventi condivisi.</p>')
        p.append(detail('Scarti per canale sul segnale finale (µV)',table(['Elettrodo','RMSE'],sorted(j['signals']['final'].get('per_channel_rmse_uv',{}).items(),key=lambda z:-z[1]))))
        for kind,title in [('defaults','Impostazioni cambiate nei notebook'),('effective','Differenze dopo le impostazioni automatiche')]:
            data=j[kind]
            params.extend(dict(pipeline=side,group=kind,parameter=k,base=v[0],candidate=v[1]) for k,v in data.items())
            p.append(detail(title,table(['Parametro','Riferimento','Candidata'],[[k,*v] for k,v in data.items()]) if data else '<p>Nessuna variazione.</p>',kind=='effective'))
        p.append(detail('Impostazioni fissate per la prova',table(['Parametro','Valore'],j['policy'].items())))
        for group,title in [('diagnostic','REST con il metodo precedente su entrambi i segnali'),('native','Risultati delle due pipeline'),('sweep','PCIst per intervallo di baseline')]:
            data=j[group]
            if not data:continue
            if group=='diagnostic':
                p.append('<p>Il controllo REST usa 12 medie tra canali e 2 PCIst calcolati sui trigger TEP. Le sigle SX e DX in questa tabella indicano i trigger. Il PCIst lateralizzato del profilo report61 usa invece coppie di elettrodi.</p>')
            if group=='native' and side=='REST':
                p.append('<p>Una chiave presente in un solo riepilogo indica una diversa definizione o disponibilità. Il trattino indica un dato mancante o non confrontabile. I valori di report61 restano separati dalle misure precedenti.</p>')
            measures.extend(dict(pipeline=side,group=group,**v) for v in data)
            p.append(detail(title,listing(data),group!='native' or side!='REST'))
        for i,items in enumerate(j['warnings']):
            if items:p.append('<p><small>'+('Riferimento · ' if i==0 else 'Candidata · ')+esc(' · '.join(items))+'</small></p>')
        p.append('</section>')
    p.append('<section><h2>Interpretazione e tracciabilità</h2><p>Gli array sono confrontati integralmente tramite SHA-256. Gli indici numerici usano campioni e canali validi comuni dopo la pulizia. Per i TEP si abbinano gli eventi originali. Per il REST si escludono gli intervalli marcati bad in almeno una versione. RMSE è lo scarto quadratico medio in radice. La correlazione r usa campioni centrati per canale. I risultati delle pipeline conservano ciascuno le proprie esclusioni.</p>')
    p.append(f'<p>Per le sole feature le tolleranze numeriche sono {ABS:g} assoluta e {REL:g} relativa. Sono soglie tecniche. Il test esegue entrambe le versioni nello stesso ambiente Python.</p>')
    p.append(detail('File con contenuto diverso',table(['File','Riferimento','Candidata'],[[k,*[h[:12] if h else None for h in values]] for k,values in report['code_diff'].items()])))
    p.append(detail('Versioni installate',table(['Pacchetto','Versione'],checks['REST']['env'].items())))
    p.append('</section><footer>Uso locale · Lo storico e le motivazioni restano nella cartella privata del controllo.</footer></main></html>')
    (dest/'confronto.html').write_text('\n'.join(p),encoding='utf-8')
    csvfile(dest/'misure.csv',measures)
    csvfile(dest/'segnali.csv',phases)
    csvfile(dest/'parametri.csv',params)
