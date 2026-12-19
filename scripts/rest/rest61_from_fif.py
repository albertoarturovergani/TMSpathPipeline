"""Repeat only the report61 extraction from an existing subject folder."""
from pathlib import Path
import argparse
import json
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ.setdefault(name,'1')

def main():
    parser=argparse.ArgumentParser(description='Ricalcola le 61 feature dal FIF finale e dai parametri del soggetto.')
    parser.add_argument('parameters',type=Path,help='Percorso del file <ID>REST_pars.json')
    parser.add_argument('--save',action='store_true',help='Salva i risultati dopo i controlli, con backup dei file sostituiti')
    opts=parser.parse_args()
    if not __package__:  # Also support python rest/rest61_from_fif.py.
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rest.rest61_pipeline import extract_report61
    p=opts.parameters.expanduser().resolve(strict=True)
    data=json.loads(p.read_bytes())
    sub=data['subject']
    if p.name!=sub+'_pars.json':raise ValueError('Il nome del file non coincide con il soggetto')
    source=p.parent/'7.pkls'/(sub+'_REST_final.fif')
    if not source.is_file():raise FileNotFoundError(source)
    data.update(REST_final_fif=str(source),experiment_dir=str(p.parent))
    old=p.parent/'5.Extra'/'FE'/(sub+'_REST_selected_features_summary.json')
    prior=json.loads(old.read_bytes()).get('metrics',{}) if old.is_file() else {}
    result,_=extract_report61(data,p.parent,sub,save=opts.save,progress=lambda n:print(f'PCIst {n}/100',flush=True))
    print(sub,result['n_available'],'su 61')
    print('Mancanti',result['missing_features'])
    if prior:
        changed=[key for key,v in result['metrics'].items() if key not in prior or prior[key]!=v]
        print('Chiavi con valore diverso o assenti nel precedente riepilogo',changed)
        print('Chiavi solo nella versione precedente',sorted(set(prior)-set(result['metrics'])))
    if opts.save:print('Salvato',result['files']['summary_json'])
    else:print('Controllo completato senza modificare la cartella del soggetto.')

if __name__=='__main__':main()
