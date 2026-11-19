"""Describe frozen train/test model inputs; no model or new inference."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent;R=H.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dist(a,b,edges):
    def counts(x):
        finite=np.isfinite(x);v=np.bincount(np.searchsorted(edges,x[finite],side='right'),minlength=len(edges)+1).astype(float)
        return np.r_[v,(~finite).sum()]/len(x)
    p=counts(a);q=counts(b);m=(p+q)/2
    js=0.
    for v in [p,q]:
        mask=v>0;js+=np.sum(v[mask]*np.log(v[mask]/m[mask]))/2
    return dict(JS_nats=float(js),total_variation=float(np.abs(p-q).sum()/2))

def main():
    p=read(R/'models/sequence32_parameters/protocol.json');testpath=R/'outputs/submission_sequence32_lambda5_20261107/test_inputs.pkl';test=pd.read_pickle(testpath)
    fold=np.load(R/'models/block_feature_selection/columns/fold.npy',mmap_mode='r');seq=np.load(R/'models/sequence_strength_recency/features.npy',mmap_mode='r');rows=[];hashes={str(testpath.relative_to(R)):sha(testpath)}
    for name in p['features']+p['sequence_names']:
        if name in p['categorical_features']:continue
        if name in p['sequence_names']:tr=seq[:,p['sequence_names'].index(name)]
        else:
            path=Path(p['columns'][name]['path']);tr=np.load(path,mmap_mode='r');hashes[str(path.relative_to(R))]=sha(path)
        te=test[name].to_numpy(dtype=float);finite=tr[np.isfinite(tr)];edges=np.unique(np.quantile(finite,np.linspace(0,1,21)[1:-1]))
        for label,values in [('train_all',tr),('train_primary',tr[fold>=3]),('test_unlabeled',te)]:
            f=values[np.isfinite(values)];qs=np.quantile(f,[.1,.5,.9])
            rows.append(dict(feature=name,dataset=label,n=len(values),missing_share=float((~np.isfinite(values)).mean()),q10=float(qs[0]),median=float(qs[1]),q90=float(qs[2]),**dist(tr if label!='train_primary' else tr[fold>=3],te,edges)))
    table=pd.DataFrame(rows);table.to_csv(H/'tables/frozen_model_input_profiles.csv',index=False)
    (H/'input_profile_sources.json').write_text(json.dumps(dict(hashes=hashes,quantile_edges='Original full labeled train feature values only;20 bins plus missingness. Descriptive test drift, not model fitting or a selection rule.',limitation='Past-count growth and other exposure shifts are expected with calendar time; a large marginal divergence alone is not evidence that a feature should be deleted.'),indent=2)+'\n',encoding='utf-8')
    print(table[table.dataset.eq('train_primary')].sort_values('JS_nats',ascending=False)[['feature','missing_share','JS_nats','total_variation']].head(8).to_string(index=False))

if __name__=='__main__':main()
