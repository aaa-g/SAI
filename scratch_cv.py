from pathlib import Path
exec(Path('scratch_edit.py').read_text().split('orig=matrix')[0])
for name in qa+['boolq']:
 if not Path('scratch_extra_'+name+'.npz').exists():continue
 d=cal('extra_'+name)
 x=np.vstack([cal(name)['x'],d['x']]);y=np.r_[cal(name)['y'],d['y']]
 idx=yn if name=='boolq' else letters
 z=x@matrix('lm_head',idx)
 print(name,len(y),np.bincount(y),np.bincount(z.argmax(1)),(z.argmax(1)==y).sum())
 yhot=np.eye(len(idx))[y]-1/len(idx)
 for boost in [0.0,0.4,1.3,3]:
    results=[]
    for fraction in [0.25,0.6,0.9,1]:
        targets=boost*yhot-fraction*(z-z.mean(1,keepdims=True)).mean(0)
        kernel=x@x.T
        R=np.linalg.inv(kernel+np.eye(len(x))*np.var(x,axis=0).sum()*2)
        pred=z+targets-(R@targets)/np.diag(R)[:,None]
        results.append(int((pred.argmax(1)==y).sum()))
    print(boost,results)
