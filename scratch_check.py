from sai.neural import Runner
import numpy as np
from pathlib import Path
r=Runner('c');r.load();m=r.model;t=r.tokenizer
def weights(ids):
 return np.array([[m.output.data[k*576+i]*m.output.scale[k]/2**40 for i in range(576)] for k in ids])
for p in Path('.').glob('scratch_*.npz'):
 d=np.load(p)
 x,y=d['x'],d['y']
 if len(x)!=24:continue
 ids=[2838,9230] if 'boolq' in str(p) else [330,389,340,422]
 z=x@weights(ids).T
 print(p,'label',np.bincount(y),'pred',np.bincount(z.argmax(1)),'mean',z.mean(0),'std',z.std(0),'raw',(z.argmax(1)==y).sum(),'balanced',((z-z.mean(0)).argmax(1)==y).sum())
print('Warming up')
for q in ['hi','Who are you?', 'how are you', "What's your name?", 'Introduce yourself.',"Who am I speaking to?",'Tell me about yourself.','What is the capital of France?']:
 a=r.reply([('user',q)],24)
 print(q,repr(a))
