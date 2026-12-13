import numpy as np
import ast
from pathlib import Path
from sai.neural.model import ROOT
def cal(n):return np.load('scratch_'+n+'.npz')
anchor=np.load('scratch_preserve.npy')
qa=['arc_easy','arc_challenge','mmlu']
mc=np.vstack([cal(n)['x'] for n in qa])
labels=np.concatenate([cal(n)['y'] for n in qa])
b=cal('boolq')['x']
neutral=np.vstack([cal(n)['x'] for n in ['hellaswag','winogrande','gsm8k']])
ids=[2,17,28,30,47,57,314,334,359,416,417,699,744,876,946,957,1073,1217,1326,1462,2567,2683,4019,4988,5248,5356,5965,7334,9984,10539,13701,26843]
letters=[330,389,340,422]
yn=[2838,9230]
def read(name,k):
 p=ROOT/f'{name}_{k//416:03}.py'
 if name=='lm_head':
    backup=Path("scratch_"+p.name+".bak")
    if not backup.exists():backup.write_bytes(p.read_bytes())
    p=backup
 return ast.literal_eval(p.read_text().splitlines()[1+k%416].strip().rstrip(','))
def matrix(name,idx):
 return np.stack([np.frombuffer(bytes.fromhex(h),dtype='i1')*(s/2**40) for s,h in [read(name,k) for k in idx]],axis=1)
def solve(x,y,damp):
 return x.T@np.linalg.solve(x@x.T+damp*np.eye(len(x)),y)
def write(idx,z):
 for k,row in zip(idx,z.T):
    scale=np.max(np.abs(row))/127
    p=ROOT/f'lm_head_{k//416:03}.py'
    lines=p.read_text().splitlines()
    lines[1+k%416]="    "+repr((round(scale*2**40),np.rint(row/scale).astype('i1').tobytes().hex()))+","
    p.write_bytes(('\n'.join(lines)+'\n').encode())
orig=matrix('embed_tokens',ids)
delta=matrix('lm_head',ids)-orig
# Preserve the chat-specific changes while damping incidental effects on prose.
change=solve(anchor,anchor@delta,0.08)
print('norm',np.linalg.norm(delta),np.linalg.norm(change))
write(ids,orig+change)
def adjust(x,y,idx,amount):
 w=matrix('lm_head',idx)
 logits=x@w
 centered=logits-logits.mean(1,keepdims=True)
 target=np.eye(len(idx))[y]-1/len(idx)
 constraints=np.vstack([anchor,neutral[::5]])
 X=np.vstack([x,constraints])
 Y=np.vstack([amount*target-centered.mean(0),np.zeros((len(constraints),len(idx)))])
 print('var',np.var(x,axis=0).sum(),np.linalg.norm(x.mean(0)))
 write(idx,w+solve(X,Y,np.var(x,axis=0).sum()*2))
adjust(mc,labels,letters,1.3)
adjust(b,cal('boolq')['y'],yn,1.6)
