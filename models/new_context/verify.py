"""Independent final contract and paired-result checks; never trains a model."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'core_baseline'))
from run_core import sha256,write_json

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    protocol=read(HERE/'protocol.json');results=read(HERE/'results.json')
    assert len(protocol['jobs'])==10
    assert sum(map(len,protocol['groups'].values()))==35
    checks=0
    for path,value in read(HERE/'manifest.json')['hashes'].items():
        assert sha256(ROOT/path)==value,path
        checks+=1
    baseline_scores={}
    for family,b in protocol['baseline_models'].items():
        old=read(ROOT/b['source_folder']/'result.json')
        assert old['features']==b['features'] and old['config']==b['config']
        baseline_scores[family]=np.array(b['expected_development_scores'])
        assert [f['development_metrics']['utility'] for f in old['folds']]==b['expected_development_scores']
        checks+=3
    nfits=0
    for job in protocol['jobs']:
        r=read(HERE/'runs'/job['run_id']/'result.json');b=protocol['baseline_models'][job['family']]
        expected=(sum(protocol['groups'].values(),[]) if job['group']=='all_new_context' else protocol['groups'][job['group']])
        assert r['features']==b['features']+expected
        assert r['config']==b['config'] and len(r['folds'])==3
        assert len(r['features'])==len(set(r['features']))
        assert 'category' not in r['features'];checks+=4
        for f,rec in zip(protocol['folds'],r['folds']):
            params={**protocol[job['family']+'_fixed'],**{k:v for k,v in b['config'].items() if k!='id'},
                    'random_seed' if job['family']=='catboost' else 'random_state':protocol['seed']}
            assert rec['parameters']==params
            assert rec['fold']==f['name'];nfits+=1;checks+=2
    for family,rows in results.items():
        assert len(rows)==6
        for r in rows:
            values=np.array([f['development_metrics']['utility'] for f in r['folds']])
            sizes=np.array([f['development_metrics']['n'] for f in r['folds']])
            summary=r['summary']
            assert values.tolist()==summary['scores']
            assert int(values.sum())==summary['total']
            assert abs(float(np.mean(values/sizes*10000))-summary['mean'])<1e-9
            assert int((values>baseline_scores[family]).sum())==summary['wins']
            for fold in r['folds']:
                m=fold['development_metrics']
                assert m['TP']+m['FN']==m['fraud']
                assert m['TP']+m['FP']+m['TN']+m['FN']==m['n']
                assert 50*m['TP']-100*m['FN']-5*m['FP']==m['utility']
            checks+=13
        chosen=read(HERE/'selection_lock.json')['selections'][family]
        assert chosen['run_id']==min(rows,key=lambda r:(-r['summary']['mean'],len(r['features']),r['run_id']))['run_id']
        checks+=1
    assert nfits==30
    assert read(HERE/'qa/feature_checks.json')['all_passed']
    assert read(HERE/'qa/metrics_checks.json')['all_passed']
    write_json(HERE/'qa/contract_checks.json',dict(all_passed=True,checks=checks,fits=nfits,
        verifier_sha256=sha256(HERE/'verify.py'),results_sha256=sha256(HERE/'results.json')))
    print('Independent contract checks passed:',checks)

if __name__=='__main__':main()
