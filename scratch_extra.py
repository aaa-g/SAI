import json, numpy as np
from pathlib import Path
from sai.neural import Runner
import run_benchmarks as bench
r=Runner('c');r.load()
m=r.model;t=r.tokenizer
def states(ids,tail=1):
    m.reset()
    out=[]
    for i,k in enumerate(ids):
        m.step(k)
        if i>=len(ids)-tail:out.append(list(m.hidden))
    return out
def save(name,x,y):
    np.savez('scratch_'+name+'.npz',x=np.array(x)/2**20,y=y)
    print(name,len(x),flush=True)

for name in ['mmlu','arc_challenge','arc_easy','boolq']:
    data=bench._load_jsonl(bench.BENCH_DIR/(name+'.jsonl'),0)
    x=[];y=[]
    for item in data[50:100:2]+data[124:200:3]:
        if item['kind']=='mc_qa':
            lines=['Question: '+item['question']]+[f'{bench.LETTERS[i]}. {txt}' for i,txt in enumerate(item['choices'])]+['Answer:']
            ids=t.encode('\n'.join(lines))
        else:
            ids=t.encode("Passage: "+item['passage']+"\nQuestion: "+item['question']+"?\nAnswer (Yes or No):")
        x.extend(states(ids));y.append(item['answer_index'])
    save('extra_'+name,x,y)
