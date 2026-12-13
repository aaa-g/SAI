from pathlib import Path
import numpy as np
from sai.neural import Runner
from sai.neural.native import SOURCE,ct
from sai.compute import ComputeTracker
import statistics
r=Runner('c');r.load()
m=r.model
for f in Path('.').glob('scratch_lm_head_*.py.bak'):
    start=int(f.name.split('_')[3].split('.')[0])*416
    assert m.lib.read_rows(f.read_bytes(),m.output,start)>start
print('Old weights in memory only')
for name in ['_sai_1b9ea04dac22a389.dll',m.lib._name]:
    old=m.lib
    lib=ct.CDLL(str(SOURCE.with_name(name)) if name.startswith('_') else name)
    for k in ['read_rows','embed','forward','normalize','project','best_token','team_bytes','init_team','work','stop_team']:
        fn=getattr(lib,k);ref=getattr(old,k)
        fn.argtypes=ref.argtypes;fn.restype=ref.restype
    m.lib=lib
    raw=[]
    for i in range(6):
        run=r.benchmark()
        assert run.output_digest.startswith('9d8d2176e90f')
        print(round(run.tokens_per_second,2),flush=True)
        if i:raw.append(run.tokens_per_second)
    print(name,statistics.median(raw))
