"""Reuse audited preparation scaffolding, with explicitly frozen batch2 builder."""
from pathlib import Path
import importlib.util,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('overnight_batch2_builder',HERE/'features.py');builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
# The shared preparer imports 'features'; bind that name explicitly to batch2.
sys.modules['features']=builder
spec=importlib.util.spec_from_file_location('overnight_batch2_preparer',HERE.parent/'prepare_features.py');prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
prep.HERE=HERE
original_read=prep.read
def read(path):
    value=original_read(path)
    if Path(path)==ROOT/'models/xgb33_conditional_drop/protocol.json':
        first=original_read(HERE.parent/'feature_catalog.json')
        value['columns'].update({s['name']:s for s in first['retained']})
    return value
prep.read=read
if __name__=='__main__':prep.run()
