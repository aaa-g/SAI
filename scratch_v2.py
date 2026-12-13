from pathlib import Path
exec(Path('scratch_edit.py').read_text().split('orig=matrix')[0])
import json
# Suppress overflow from chat directions in the prose subspace.
orig=matrix('embed_tokens',ids)
delta=matrix('lm_head',ids)-orig
context=np.vstack([anchor,neutral])
target=np.vstack([anchor@delta,np.zeros((len(neutral),len(ids)))])
change=solve(context,target,0.35)
write(ids,orig+change)
for names,idx,amount,fraction in [(qa,letters,2.6,.95),(['boolq'],yn,3,.55)]:
 data=[cal(prefix+n) for n in names for prefix in ('','extra_')]
 x=np.vstack([d['x'] for d in data])
 y=np.concatenate([d['y'] for d in data])
 w=matrix('lm_head',idx)
 z=x@w
 targets=amount*(np.eye(len(idx))[y]-1/len(idx))-fraction*(z-z.mean(1,keepdims=True)).mean(0)
 X=np.vstack([x,anchor,neutral[::5]])
 Y=np.vstack([targets,np.zeros((len(X)-len(x),len(idx)))])
 write(idx,w+solve(X,Y,np.var(x,axis=0).sum()*2))
# Encourage compact calculations and the requested final delimiter.
math=json.load(open("scratch_math.json"))
math_ids=[3512,2068,1229,198]
features=[];changes=[]
for x,token,gap in math:
    if token in (198,1229):
        features.append(np.array(x)/2**20)
        changes.append([0,0,1.5 if token==1229 else 0, min(5,gap+1) if token==198 else 0])
for h in cal('gsm8k')['x']:
    features.append(h);changes.append([-6,4,0,0])
X=np.vstack([features,anchor,neutral[:-12:4]])
Y=np.vstack([changes,np.zeros((len(X)-len(changes),4))])
write(math_ids,matrix("lm_head",math_ids)+solve(X,Y,18))
