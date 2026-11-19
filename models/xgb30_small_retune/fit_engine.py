"""Frozen XGB34 single removals, five expanding-prefix fits per candidate."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,gc,importlib.util,json,os,time,traceback
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('frozen_xgb34_policy_engine',ROOT/'models/xgb34_training_search/run_search.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
read=engine.read;write=engine.write_json;sha=engine.sha256
P=None

def initialize():
    global P
    P=read(HERE/'protocol.json');engine.initialize()

def check():
    for path,h in read(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==h,path

def validate(job):
    folder=HERE/'runs'/job['run_id'];record=read(folder/'result.json');assert record['job']==job
    fit,score=engine.masks(job['spec']);assert record['fit_n']==int(fit.sum()) and record['score_n']==int(score.sum())
    assert record['parameters']==engine.parameters(P,'xgboost',job['config'])
    for name,key in [('scores.npz','score_sha256'),('schema.json','schema_sha256'),('native_parameters.json','native_sha256')]:assert sha(folder/name)==record[key]
    schema=read(folder/'schema.json');assert schema['features']==job['features'] and job['removed'] not in schema['features']
    a=np.load(folder/'scores.npz');np.testing.assert_array_equal(a['ID'],engine.META['ID'][score]);assert np.isfinite(a['score']).all() and ((a['score']>=0)&(a['score']<=1)).all()
    native=read(folder/'native_parameters.json')['learner'];tree=native['gradient_booster']['tree_train_param'];expected=record['parameters']
    for key in ['max_depth','reg_lambda','min_child_weight','learning_rate','subsample','colsample_bytree','reg_alpha','gamma']:assert np.isclose(float(tree[key]),float(expected[key]),rtol=1e-6),key
    assert int(native['gradient_booster']['gbtree_model_param']['num_trees'])==job['config']['n_estimators']
    assert float(native['objective']['reg_loss_param']['scale_pos_weight'])==1
    assert int(native['generic_param']['seed'])==P['seed'] and int(native['generic_param']['nthread'])==4
    return pd.Series(a['score'],index=np.flatnonzero(score)),record

def fit_job(job):
    folder=HERE/'runs'/job['run_id']
    if (folder/'result.json').exists():validate(job);return job['run_id'],'reused'
    started=engine.stamp();tick=time.perf_counter();fit,score=engine.masks(job['spec'])
    frame=pd.DataFrame({c:np.load(P['columns'][c]['path'],mmap_mode='r') for c in job['features']},copy=False)
    f=frame.loc[fit];d=frame.loc[score];schema=engine.schema_for(f,job['features'],P['categorical_features'])
    x=engine.transform(f,schema,'xgboost');xd=engine.transform(d,schema,'xgboost');model=engine.make_model(P,'xgboost',job['config'],job['features'])
    start=time.perf_counter();model.fit(x,engine.META['y'][fit]);training=time.perf_counter()-start
    start=time.perf_counter();prob=model.predict_proba(xd)[:,1].astype('float64');inference=time.perf_counter()-start
    assert model.get_booster().num_boosted_rounds()==job['config']['n_estimators'] and model.get_booster().feature_names==job['features']
    np.savez_compressed(folder/'scores.npz',ID=engine.META['ID'][score],score=prob)
    write(folder/'schema.json',schema);write(folder/'native_parameters.json',json.loads(model.get_booster().save_config()))
    write(folder/'result.json',dict(job=job,parameters=engine.parameters(P,'xgboost',job['config']),fit_n=int(fit.sum()),score_n=int(score.sum()),
        score_sha256=sha(folder/'scores.npz'),schema_sha256=sha(folder/'schema.json'),native_sha256=sha(folder/'native_parameters.json'),
        training_seconds=training,inference_seconds=inference,fold_wall_seconds=time.perf_counter()-tick,started_utc=started,ended_utc=engine.stamp()))
    validate(job);del model,frame,f,d,x,xd;gc.collect();return job['run_id'],'trained'
