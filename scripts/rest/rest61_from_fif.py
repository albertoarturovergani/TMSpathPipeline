"""Repeat only the report61 extraction from an existing subject folder."""
from pathlib import Path
import argparse
import json
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ.setdefault(name,'1')

def main():
    parser=argparse.ArgumentParser(description='Recompute all 61 features from the final FIF and subject parameters.')
    parser.add_argument('parameters',type=Path,help='Path to <ID>REST_pars.json')
    parser.add_argument('--save',action='store_true',help='Save the validated results and back up any replaced files')
    opts=parser.parse_args()
    if not __package__:  # Also support python rest/rest61_from_fif.py.
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rest.rest61_pipeline import extract_report61
    p=opts.parameters.expanduser().resolve(strict=True)
    data=json.loads(p.read_bytes())
    sub=data['subject']
    if p.name!=sub+'_pars.json':raise ValueError('The parameter filename does not match the subject ID')
    source=p.parent/'7.pkls'/(sub+'_REST_final.fif')
    if not source.is_file():raise FileNotFoundError(source)
    data.update(REST_final_fif=str(source),experiment_dir=str(p.parent))
    old=p.parent/'5.Extra'/'FE'/(sub+'_REST_selected_features_summary.json')
    prior=json.loads(old.read_bytes()).get('metrics',{}) if old.is_file() else {}
    result,_=extract_report61(data,p.parent,sub,save=opts.save,progress=lambda n:print(f'PCIst {n}/100',flush=True))
    print(sub,result['n_available'],'of 61 features available')
    print('Missing features',result['missing_features'])
    if prior:
        changed=[key for key,v in result['metrics'].items() if key not in prior or prior[key]!=v]
        print('New or changed feature keys',changed)
        print('Keys found only in the previous summary',sorted(set(prior)-set(result['metrics'])))
    if opts.save:print('Saved',result['files']['summary_json'])
    else:print('Checks complete. The subject folder is unchanged.')

if __name__=='__main__':main()
